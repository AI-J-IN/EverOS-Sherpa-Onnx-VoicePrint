# sherpa_voice — sherpa-onnx 声纹编排包（P0+P1）

VoxLock v2（隔离）+ CAM++（声纹）+ SenseVoiceSmall int8（ASR）+ Silero VAD，
全部经 sherpa-onnx / ONNX Runtime 本地推理。2026-12-26 由测试脚本升级，
落地优化审计的 P0 四项 + P1 并行优化。现有测试脚本与历史报告未改动。

## 四项落地

1. **编排模块化**（`orchestrator.py`）：多候选探针隔离为默认路径
   （2026-12-26 audio_v2 后修订，见 `FIX_REPORT（内部测试报告，未随仓库发布）`：
   注册表 7 人后单探针只探第二名会探错人、真第二人原始分可跌到 0.20）。
   规则：非第一名原始分 ≥门控 0.20 的候选全部探（原始分序、并行分块、
   任一验证通过即双人，验证线自分≥0.45 + margin≥0.08 + ASR≥4 字）；
   探针全失败时，原始最高分≥0.55 且 margin≥0.20、无未解释探针内容、
   残差≤0.20 才判 `single` 且 eligible（干净单人探针轨只是抽出占优者
   内容、相似度≈1；陌生人原始最高分 0.47–0.50 过不了 0.55 线）。
   路径：`single` / `single_degraded`（无候选但未达单人接受线，
   speaker=unknown 不归属）/ `probe` / `probe_degraded`（未解释内容/
   残差过高/margin 不足，unknown 不入记忆）/ `multi`（margin<0.08 或
   最高分<0.45 时逐候选隔离验证+转写相似度去假轨）/ `visitor`。
   短指令 <3s 标记且不入记忆。每段决策结构化日志（分数/路径/耗时/
   探针候选与验证证据，可选 JSONL 落盘）。注册表 JSON 持久化
   （声纹向量+参考音路径+质量报告）。
   代价：7 人注册表下干净单人平均探 2.14 个候选（门控 0.29 时 1.0），
   单人耗时明显上升（见 FIX_REPORT 耗时表）；误触发只多算、不误判。
2. **注册质量门**（`quality.py`）：时长≥3s、有效语音≥1.5s、估计 SNR、
   削波比例、音量、静音比例；不合格返回明确原因+重录建议。SNR 门限依据：
   注册音真值 SNR10 会让 VoxLock 锁错人（CER 54%）；估计值比真值高约
   4.5dB，拒绝线设估计 18dB，干净注册实测 31–43dB 不误拒。
3. **VAD 分段**（`vad.py`）：Silero VAD（`models/silero_vad.onnx`，
   643,854 B，2026-12-26 下载自 k2-fsa/sherpa-onnx GitHub release
   asr-models，sha256 9e2449e1…cbb1fd6）；模型缺失时能量 VAD 兜底。
   分段加 padding、合并、超 6s 切块，逐段走编排，结果带时间戳合并。
4. **阈值校准**（`tests/calibration.py` → `CALIBRATION.md`）：4 人×11 变体
   本人分 min 0.653 / 模拟陌生人 max 0.300，隔离轨验证线 0.45+0.08
   维持；2026-12-26 audio_v2 真陌生人（4 女声同语料）原始最高分达
   0.498，快判单人接受线与隔离线分开定标为 0.55/0.20，探针门控
   0.29→0.20（真第二人原始分实测 0.2025）。样本仍小，扩样后复核，
   依据与局限见 CALIBRATION.md 末节与 FIX_REPORT.md。

5. **并行优化**（P1，`PERF.md`）：轨级 worker 池
   （`parallel_workers=2` 默认）。probe 路径推测并行（探针与第一名
   同时隔离，探针被拒丢弃第一名轨，语义不变）、multi 候选并行；
   每模型 `num_threads=1`。双人叠音 RTF 1.10→0.77–0.79，输出与
   串行逐字一致；共享 Engine 实例并发安全已实测，只有 denoiser
   LRU 缓存加锁。`parallel_workers=1` 回到 P0 串行行为。

## 用法

```python
import sys; sys.path.insert(0, ".")
from sherpa_voice import Engine, Registry, Orchestrator
from sherpa_voice.audio_utils import load_audio

engine = Engine()
registry = Registry("sherpa_voice/registry.json")
print(registry.register(engine, "张三", "zhangsan_enroll.wav", sex="male"))
# 质量门不合格时 registered=False，quality.rejects 给原因和重录建议

orch = Orchestrator(engine, registry, log_path="sherpa_voice/orchestration_log.jsonl")
# 用完 orch.close() 关 worker 池（或 with Orchestrator(...) as orch:）
samples, sr = load_audio("meeting.wav")
result = orch.process_long(samples, sr)   # 长录音：VAD 分段后逐段编排
# 或单段：orch.process_segment(samples, sr)
for seg in result["segments"]:
    print(seg["start_s"], seg["path"], seg["speakers"],
          "memory_eligible=", seg["memory_eligible"])
```

运行环境：`.venv/bin/python`（sherpa-onnx 2.0.4）。
模型路径与阈值都在 `config.py`，校准后改配置不改逻辑。

## HTTP 服务层

零新依赖标准库 `http.server`（venv 无 FastAPI；瓶颈在 CPU 推理不在 HTTP）。
默认只绑 `127.0.0.1:8766`，未设 `SHERPA_VOICE_TOKEN` 时无鉴权、只限本机，
不要暴露公网。接口：`GET /health`、`POST /api/register`（质量门拦截 422）、
`GET /api/speakers`、`DELETE /api/speakers/{id}`、`POST /api/utterance`、
`POST /api/process_long`、`POST /api/quality`。音频 multipart `audio`
字段为主、base64 JSON 备选；推理限流队列满 429、超时 504。

```bash
sherpa_voice/run_service.sh            # 启动（Ctrl+C 优雅停机）
curl http://127.0.0.1:8766/health
curl -X POST http://127.0.0.1:8766/api/utterance -F audio=@mix.wav
```

完整接口文档、错误码、配置项见 `API.md` 与 `.env.example`；
端到端冒烟 `tests/api_smoke.py`（需新鲜注册表，见其 docstring）。

## EverOS 记忆层（adapter 已写，真实 Cloud 已实测）

`everos_adapter.py`：零依赖标准库，key 只读环境变量 `EVEROS_API_KEY`
（`EVEROS_BASE_URL` 可覆盖，自托管时指向本地服务）。
`write_utterance(speaker_id, text, memory_eligible, session_id)`
门控 false 不发请求；`search_memory(user_id, query, method='hybrid')`；
`flush(session_id)`。注意 EverOS 同 session 多 sender 是共享 episode，
按人隔离要用 per-user session。

```bash
# 冒烟：虚构 Maya/Jules 数据测写入/召回/串话/门控，key 走 stdin 不进参数
echo '<key>' | python3 sherpa_voice/tests/everos_smoke.py
python3 sherpa_voice/tests/everos_smoke.py --dry-run   # mock 自测
```

状态：2026-12-26 真实 Cloud 实测通过（结果 `EVEROS_SMOKE.json`；
dry-run mock 亦全过）。虚构 Maya/Jules 各 3 条、共 6 条写入全部成功，
两人 flush 成功；Maya 召回空调 21 度、Jules 召回 23 度，互不串话；
Maya 咖啡偏好（无糖黑咖啡）召回；`memory_eligible=false` 的门控条
未写入、不可检索。耗时：首写 42.3s（疑似冷启动/首次抽取），后续写
1.2–6.2s，flush 约 3s，search 约 0.4–0.9s（不含轮询等待）。
注意 EverOS 抽取会把中文数字归一成阿拉伯数字（「二十一」→「21」），
召回判定须双查。测试数据留在新空间，user/session 带 `test_` 前缀；
本次用 per-user session 隔离。共享 session（同 session 多 sender）
2026-12-26 已实测（`tests/everos_shared_session.py`，
`EVEROS_SHARED.json`）：共享 session = 共享记忆，对方事实互相可见，
但归属表述正确、共同决议两人可召回。个人偏好走 per-user session，
会议决议可走共享 session 或给参与者各写一份。

语音端到端（叠音拆轨 → 写入记忆 → 按人召回）：

```bash
# 必须用 venv python（sherpa_onnx 在 .venv 里），key 走 stdin
echo '<key>' | .venv/bin/python sherpa_voice/tests/everos_e2e.py
.venv/bin/python sherpa_voice/tests/everos_e2e.py --dry-run
# dry-run 语音真跑、EverOS mock；结果 EVEROS_E2E(.dryrun).json
```

流程：会议室+座舱两段叠音经 Orchestrator 拆轨，eligible 的轨按
per-user session 写入（user 带 `test_e2e` 前缀），flush 后验证
Maya 召回崩溃率+21 度、Jules 召回闪退+23 度且无串话，记录
语音/写入/flush/search 全链路耗时。状态：真实 key 端到端已通
（2026-12-26，9 项 checks 全 true：room=probe、drive=multi，两段
均认出两人且 eligible，Maya/Jules 召回正确无串话；总耗时 27.9s，
其中语音 10.8s、写入 4.4s、flush 7.9s、search 2.4s）。

## 回归与校准

```bash
.venv/bin/python sherpa_voice/tests/calibration.py   # -> CALIBRATION.md/json
.venv/bin/python sherpa_voice/tests/regression.py    # -> REGRESSION.md/json
.venv/bin/python sherpa_voice/tests/perf.py          # -> PERF.md/json（约12分钟）
```

回归要点（2026-12-26，多候选探针修订后复跑）：单人 4/4 CER 0；
双人 3 段叠音认出 6/6、加权 CER 3/152=1.97%，不退化；访客/短指令/
男男降级行为正确；4 人 aligned 仍 2/4（已知上限，不解决）；
staggered 整段认出 2/4 但降级不入记忆，VAD 分段后认出 A/B/Jules 3 人；
拼接长音频 4 人全认出。audio_v2 修复回归（7 人注册表）见
`FIX_REPORT（内部测试报告，未随仓库发布）`：陌生人 4/4 unknown 不入记忆、
新 3 人单人 eligible 恢复、异性混音不漏人。代价是单人耗时上升：
4 人注册表单人 0.75–8.67s（探针候选数决定），双人 RTF 约 0.78–1.31。
峰值 RSS 约 1.35GB。

## 能力边界（不要超卖）

- 双人异性叠音可用（占优悬殊+强噪声时真第二人原始分可跌破 0.20 门控，
  SNR0 实测静默漏人 1 例）；女女本批可用（CER 10%），男男同性、
  3 人以上同时说话、强噪声不可靠，编排层只能降级标注、不写记忆，
  救不回模型上限。真实远场会议拒识可靠，但 VAD 分段≠说话人分段。
- 声纹分数只做记忆路由，不是身份认证。
- 校准样本仍小：基础说话人 7 人、真陌生人只有 4 个女声同语料，
  无男性/跨语料陌生人，FAR/FRR 不是生产指标；0.55/0.20/0.20 三个
  新数字是小样本定标，扩样后必须复核。
- EverOS adapter 已真实 Cloud 实测（小样本虚构数据）；共享 session
  = 共享记忆已实测，个人内容用 per-user session 隔离；语音端到端
  真实 key 已通（2026-12-26，9 项全过，总耗时 27.9s）。`memory_eligible` 是
  写入前门控信号，接入时只写 eligible 的段。
