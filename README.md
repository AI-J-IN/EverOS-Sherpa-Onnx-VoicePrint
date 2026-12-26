# sherpa_voice — 双人叠音拆轨 + 声纹识别 + 转写 + 按人长期记忆

[![CI](https://github.com/AI-J-IN/EverOS-Sherpa-Onnx-VoicePrint/actions/workflows/test.yml/badge.svg)](https://github.com/AI-J-IN/EverOS-Sherpa-Onnx-VoicePrint/actions/workflows/test.yml)
[![Version](https://img.shields.io/badge/version-0.3.0-blue)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue)](pyproject.toml)

两个人同时说话的录音，进来后拆成每人一条轨，认出是谁、转成文字，
再按人写入 EverOS 长期记忆，之后可按人检索。全部语音推理本地 CPU
运行（sherpa-onnx / ONNX Runtime），不依赖 GPU。

链路：VoxLock v2 目标说话人隔离 → CAM++ 声纹验证 → SenseVoice 转写
→ `memory_eligible` 门控 → EverOS 按人写入/召回。编排核心是
「残差主判据 + 多候选探针隔离」：先隔离占优者看残差能量判断有几个人
（原始声纹分答不了人数，注册人多时撞脸分会误触发），残差高再按
残差 embedding 序逐个隔离验证第二人，避免官方式快判在叠音时静默
漏掉一个人；认不准、访客、降级、短指令一律不写长期记忆。

## 能力边界（如实写，不超卖）

- **可用**：双人异性叠音拆轨（实测加权 CER 0.66%，含 ASR 去重）、单人识别、
  错峰插话（VAD 分段后逐段处理）、陌生人拒识。
- **硬伤**：男男同性叠音（隔离模型串扰，CER 约 60%）、3 人以上
  同时说话、强噪声、注册音带噪、2 秒短指令。这些场景只做降级标注、
  不写个人记忆，救不回模型上限。
- 声纹分数只做记忆路由，**不是身份认证**。
- 阈值为小样本定标（陌生人样本有限），换场景/扩注册人数后须复核，
  见 `docs/CALIBRATION.md`。
- EverOS 共享 session 等于共享记忆；个人内容请走 per-user session。

## 测评结论（2026-12-26 同机实测）

环境：1.5 共享 CPU、6GB 内存、无 GPU。材料：AISHELL-1 真实人声
（Apache-2.0）+ EverOS-VoicePrint 官方演示合成音 + AliMeeting 远场
片段 + MUSAN 噪声。样本小（每因素 1–2 个混音），方向可信、绝对值
不可外推；完整报告见 `docs/REGRESSION.md`、`docs/CALIBRATION.md`、
`docs/PERF.md`。


**复杂全流程测试（10 人注册表 / 44 音频用例 / 100 条记忆事实 / 31 问）**：记忆层 31/31 全对（召回、更新、拒答、零串话）。音频编排初测在 10 人同语料注册表下召回崩塌（单人 7/10、异性双人 8/16；多认 0、陌生人 6/6，安全守住），根因是第二名撞脸分升到 0.42–0.50 误触发探针+候选截断整段降级、真第二人原始排名可到第 10 名。残差主判据修复后同套 44 用例复测：单人 **10/10**、异性双人 **16/16**、±6dB 8/8、噪声 SNR10 双人 4/4、长音频 5/5 人，多认 0、陌生人拒识 6/6，总耗时 479→351s；男男 4/8、女女 6/8、混响 2/4 仍为模型硬伤（安全降级）。

### 与官方 EverOS-VoicePrint 对比（同机同音频）

| 指标 | 本方案（sherpa-onnx） | 官方方案 |
|---|---|---|
| 峰值内存 | 约 579MB（服务常驻约 1.3GB） | 约 3.9GB |
| 运行时磁盘 | 约 480MB | 约 3.98GB |
| 双人叠音自动拆轨 | 3/3 段完整拆出（多候选探针） | 1/3（快判自信时不拆轨，静默漏人） |
| 隔离轨转写 CER（受控同条件） | 1.97%（3/152） | 1.97%（无 trim）/ 2.63%（官方 trim） |
| 单人识别 | CER 0%，判断全对 | CER 0%，判断全对 |
| 双人处理速度 | RTF 约 0.77–0.79（并行后） | RTF 约 1.48 |

受控对照结论：两版 VoxLock 隔离质量基本相同（输出相关系数 >0.9999），
参考音都只用最响 3 秒；原 CER 差距是 ASR 不同 + 量化临界翻转的
测量口径假象。**真正拉开差距的是编排**：官方式单人快判在叠音时
漏 2/6 人、CER 51.97%，本方案多候选探针做到 6/6 不漏不多认。

### 场景边界实测

| 场景 | 结果 |
|---|---|
| 双人异性叠音 | 可用，CER 0.66%（1/152，去重后），6/6 认出 |
| 女女同性叠音 | 基本可用，CER 10% |
| 男男同性叠音 | 硬伤，CER 约 60%，只认 1/2（隔离模型串扰） |
| 3 人 / 4 人同时说话 | 失效：CER 88.2% / 最好 2/4，降级标注不入记忆 |
| 陌生人拒识 | 扩样 24 条/13–14 人（含男性+THCHS-30 跨域）24/24 判 visitor，零误认；陌生人最高分 0.499 vs 本人最低 0.785 |
| 真实会议远场（AliMeeting 60s，注册其中 2 人） | 单人段认对、未注册单人判访客、重叠段降级不入记忆；未注册污染曾使 eligible 段 4/7 含未注册人声，加 eligible 分窗门后复测 eligible 2 段、含未注册人声 0 段（注册与评测同录音，分数偏乐观；弱未注册声全程叠强声下仍可能漏过） |
| 强噪声 / 注册音带噪 | 大影响；注册质量门拦截带噪注册音 |
| 2 秒短指令 | 出现误判；<3 秒标记不入记忆 |
| 单人延迟 | 7 人表残差预筛后 2.6–3.3s；10 人表单人均 5.8s（隔离差单人 14–16s）、异性双人均 7.5s，仍非实时 |
| EverOS 记忆端到端 | 叠音拆轨→按人写入→召回 9/9 判定全过、无串话 |
| ASR 去重 | 隔离轨结巴重复（驾驶设置设置）自动去除，drive 轨 CER 8%→0；看看/谢谢/妈妈妈妈等正常叠词保留 |
| 多参考音 | 每人 2 条参考：本人分均值 0.809→0.842、最低分 0.721→0.804，2s 短指令最低分 0.691→0.768；陌生人最高分基本不变（0.498→0.496） |


## 功能（对齐官方 EverOS-VoicePrint 应用层）

| 功能 | 状态 | 说明 |
|---|---|---|
| 声纹注册（多参考音+质量门） | ✅ | 每人多条参考音平均，带噪/过短拦截 |
| 双人叠音拆轨+转写 | ✅ | 多候选探针，CER 0.66% |
| EverOS 按人写入 | ✅ | `write_memory=true`，eligible 门控，per-user/shared session；默认异步队列（本地 SQLite 落盘毫秒返回、后台批量消化+退避重试+重启恢复，`GET /api/write_queue` 查状态），`write_mode=sync` 可切同步 |
| 记忆检索问答 Ask | ✅ | `POST /api/ask` 录音认人后按人检索，访客拒答不检索；文本模式需指定已注册 speaker_id；答案带依据 episodes；依据相关度硬门控（Cloud 默认 0.15、自托管 deepseek 抽取建议 0.17–0.18）无命中直接拒答不调 LLM；合并本地最近原文缓存，刚说的话未抽取完也能答 |
| 语音回复 | ✅ | 前端浏览器 `speechSynthesis` 朗读（中文语音优先，依赖本机语音），Stop/Esc/开口打断，90 秒短追问带上下文 |
| LLM 综合回复 | ✅（可选） | `REPLY_BASE_URL/REPLY_MODEL/REPLY_API_KEY` 接 OpenAI 兼容端点（如 Ollama）综合多条记忆；失败回退摘要拼接 |
| 交接单 handoff | ✅ | `POST /api/handoff` 按人汇总记忆生成 Markdown，前端可下载；只含个人记忆，团队知识库/Agent 案例暂无数据源 |
| 访客认领 Claim | ✅ | 未知说话人暂存为访客（声纹+转写，不写记忆），`GET /api/guests` 查看、`POST /api/guests/{id}/claim` 绑定 speaker_id（新建或追加参考音），可把暂存文本写入 EverOS；前端有认领/删除按钮 |
| 3D 场景演示 | ❌ | 实用演示页，非官方五大场景 |

Ask 未配置 EverOS 时可先靠本地队列缓存答（勾选写入记忆后入队）；
交接单需服务端配置 `EVEROS_API_KEY`，未配置时返回 `enabled=false`。
接口细节见 `docs/API.md`。

2026-12-26 真实全链路实测（虚构 Maya/Jules）：叠音拆轨写入 EverOS →
Ask 按人召回并由 LLM 综合回答（第三方中转 `glm-5.3-flash`，答案带依据、
访客拒答、无命中不编造、追问带上下文）→ 交接单 Markdown 生成，均通过；
EverOS search 约 0.4–0.5s，Ask 总耗时约 9–15s 主要在 LLM 生成。
语音回复 TTS 真朗读仍未测（依赖本机浏览器中文语音，需本地实听）。

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
scripts/download_models.sh   # 下载模型到 models/（约340MB）
scripts/run_service.sh          # HTTP API + 演示页，默认 http://127.0.0.1:8766/
```

无鉴权时切勿暴露公网；设置 `SHERPA_VOICE_TOKEN` 后启用 Bearer 鉴权，
见 `.env.example` 与 `docs/API.md`。
编排原理、阈值依据、性能与回归见 `docs/package-readme.md`、
`docs/CALIBRATION.md`、`docs/PERF.md`、`docs/REGRESSION.md`。

## 模型下载

模型不入库（合计约 340MB），下载后按下表路径放置（`config.py` 默认值）：

| 模型 | 放置路径 | 大小 | 来源 |
|---|---|---:|---|
| VoxLock v2 enroll（sherpa 专用导出） | `models/voxlock-v2-sherpa/voxlock_enroll.onnx` | 21.0MB | https://github.com/arbazsiddiqui/voxlock/releases/download/sherpa-onnx-models-v2/voxlock_enroll.onnx |
| VoxLock v2 chunk int8（sherpa 专用导出） | `models/voxlock-v2-sherpa/voxlock_chunk_int8.onnx` | 56.6MB | https://github.com/arbazsiddiqui/voxlock/releases/download/sherpa-onnx-models-v2/voxlock_chunk_int8.onnx |
| CAM++ 声纹（3D-Speaker，中英 advanced） | `models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` | 28.3MB | https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx |
| SenseVoiceSmall int8（ASR） | `models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/`（解压后目录，含 `model.int8.onnx` 239MB + `tokens.txt`） | 约 230MB | https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 |
| Silero VAD | `models/silero_vad.onnx` | 0.64MB | https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx |
| pyannote segmentation-3.0（说话人日志，k2-fsa ONNX 转换，MIT） | `models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | 5.8MB | https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2（解压） |

注意：VoxLock 必须用上表 sherpa 专用导出文件；Hugging Face 上的原始
`onnx/v2` 文件缺 sherpa 元数据，加载会失败。Silero VAD 缺失时自动
降级为能量 VAD；segmentation 模型缺失时长音频回退 VAD 分段
（无访客簇标签），其余模型必需。

```bash
mkdir -p models/voxlock-v2-sherpa
curl -L -o models/voxlock-v2-sherpa/voxlock_enroll.onnx \
  https://github.com/arbazsiddiqui/voxlock/releases/download/sherpa-onnx-models-v2/voxlock_enroll.onnx
curl -L -o models/voxlock-v2-sherpa/voxlock_chunk_int8.onnx \
  https://github.com/arbazsiddiqui/voxlock/releases/download/sherpa-onnx-models-v2/voxlock_chunk_int8.onnx
curl -L -o models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2 \
  | tar -xj -C models/
curl -L -o models/silero_vad.onnx \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx
```

## EverOS 记忆（可选）

`everos_adapter.py` 零依赖，key 只读环境变量 `EVEROS_API_KEY`
（`EVEROS_BASE_URL` 可覆盖以便自托管复用）。端到端验证脚本在
`tests/everos_e2e.py`（`--dry-run` 不发请求）。API 服务也可直接写入：设 `EVEROS_API_KEY` 后请求加 `write_memory=true`（`session_strategy=per_user|shared`）；问答走 `POST /api/ask`、交接单走 `POST /api/handoff`，见 `docs/API.md`。

## 目录结构

```
sherpa_voice/   核心代码（编排/引擎/质量门/VAD/注册表/API/EverOS适配）
docs/           API、阈值校准、性能、回归报告
tests/          回归与 EverOS 验证脚本（--dry-run 无需 key）
scripts/        run_service.sh、download_models.sh
web/            前端演示页（原生 HTML/JS，服务根路径托管）
models/         模型（不入库，脚本下载）
CHANGELOG.md    更新日志（Keep a Changelog）
CONTRIBUTING.md 贡献指南
SECURITY.md     安全政策与使用须知
```

## 更新日志

见 [CHANGELOG.md](CHANGELOG.md)。当前版本 v0.3.0。

## 贡献

欢迎 Issue 与 PR，请先读 [CONTRIBUTING.md](CONTRIBUTING.md) 与
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)；安全问题见
[SECURITY.md](SECURITY.md)。

## License

MIT，见 `LICENSE`。
