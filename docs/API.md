# sherpa_voice HTTP API

VoxLock v2 隔离 + CAM++ 声纹 + SenseVoice ASR + Silero VAD 的本地 HTTP 服务。
零新依赖：Python 标准库 `http.server`（venv 里没有 FastAPI；单人维护、本地
可控、瓶颈在 CPU 推理不在 HTTP，所以不用重框架。需要 OpenAPI/流式/高并发
时再换 FastAPI）。

## 启动

```bash
cd .
scripts/run_service.sh                 # 默认 127.0.0.1:8766
scripts/run_service.sh --port 9000     # 改端口
SHERPA_VOICE_TOKEN=xxxx scripts/run_service.sh   # 开鉴权
```

等价命令：`.venv/bin/python -m sherpa_voice.service`（在 `./`
目录下）。Ctrl+C / SIGTERM 优雅停机。配置项见 `.env.example`
（环境变量）或 `--help`（命令行参数优先）。

> ⚠️ 安全：默认只绑 `127.0.0.1`。未设 `SHERPA_VOICE_TOKEN` 时**无鉴权**，
> 只限本机使用，**不要暴露到公网/局域网**。声纹是生物特征数据，分数只做
> 记忆路由、不是身份认证。设 token 后所有 `/api/*` 需
> `Authorization: Bearer <token>`；`/health` 公开但不含说话人细节。

## 前端演示页

服务根路径 `GET /` 返回 `web/index.html`（原生 HTML/CSS/JS，零依赖）：
录音/上传注册、追加参考音、说话人列表/删除、录音/上传识别、长音频分段、
write_memory 开关与 session 策略；Remember/Ask 模式切换、Ask 录音/文本提问+浏览器 TTS 朗读（Stop/Esc 打断、90 秒追问带上下文）、交接单生成与 .md 下载。
2026-12-26 演示页升级（可信感可视化，不做 3D 粒子）：录音实时波形条
（Web Audio analyser + 时长/音量）、说话人卡片（头像色块、声纹分数条、
入记忆/降级/访客/污染拦截徽章与中文原因）、拆轨路径步骤条与候选声纹分
排行（探针门控线、残差比）、写入队列状态面板（轮询
`GET /api/write_queue`，pending/processing/done/dead + 最近记录）、
Ask 答案卡（依据标注本地缓存/EverOS 来源、相关度条、门控拒答状态）、
顶部健康状态徽章；深色响应式布局，全部原有功能保留。页面本身公开（不含数据），`/api/*`
仍按 token 鉴权；页面里可填 Bearer token（存 sessionStorage）。
麦克风录音需通过 localhost 或 https 打开（浏览器限制），录音以 32kbps Opus（WebM/OGG）直传，体积约 WAV 的 1/8；
浏览器不支持 Opus 时回退转 16kHz WAV 上传。

## 通用约定

- 音频入参（主）：`multipart/form-data`，文件字段名 `audio`。
  备选：`application/json`，`{"audio_base64": "...", ...其他字段}`。
- 音频格式：WAV/FLAC/OGG/MP3（libsndfile 解码）；WebM/Opus 经服务端
  ffmpeg 管道解码（libsndfile 不支持 WebM 容器，OGG/Opus 可直解；
  无 ffmpeg 时 WebM 返回 415）。多声道自动混为单声道，
  8000–48000Hz 自动重采样到 16kHz。演示页录音默认 32kbps Opus
  （实测单人声纹分仅降 0.006、转写不变、双人拆轨与 WAV 一致，
  体积约 1/8）；文件上传仍推荐 16kHz 单声道 WAV。
- 上限：register/quality/utterance 请求体 ≤10MB、process_long ≤50MB；
  时长 register ≤60s、utterance ≤30s（更长用 process_long）、
  process_long ≤600s。超限 413。
- 并发：推理默认 1 个在跑 + 4 个排队（1.5 核 VM，编排内部已做轨并行）；
  队列满返回 429；排队+执行超过 120s 返回 504（任务无法安全杀掉，会在
  后台跑完并继续占用名额）。
- 错误格式统一：`{"error": {"code": "...", "message": "...", "details": {...}},
  "request_id": "..."}`。响应头带 `X-Request-Id`。日志只记方法/路径/状态/
  耗时，不记音频和声纹向量。
- `memory_eligible=false` 的段（访客/降级/短指令）不要写入长期记忆。

## 接口

### GET /health

```bash
curl http://127.0.0.1:8766/health
```
```json
{"status":"ok","version":"0.3.0","models_ready":true,
 "model_load_times_s":{"campplus_s":0.5,"sensevoice_s":1.9},
 "models":{"voiceprint":"CAM++ zh-en advanced","asr":"SenseVoiceSmall int8",
           "isolation":"VoxLock v2 (sherpa export)","vad":"Silero"},
 "registered_speakers":4,"parallel_workers":2,"auth_enabled":false,"everos_write_configured":false,
 "uptime_s":12.3}
```

### POST /api/register

字段：`speaker_id`（必填，1–64 位字母/数字/._-）、`name`（可选，默认=id）、
`sex`（可选 male/female/other/unknown）、`overwrite`（可选 true 覆盖已有）、`append`（可选 true 追加参考音，多参考音声纹取平均、隔离用质量最好一条）、
`audio`（注册音频，建议 ≥5s 干净语音）。

质量门不合格 → **422**，`error.details.quality.rejects` 给原因和重录建议，
不注册。已存在且未 overwrite/append → 409。成功 201（覆盖/追加 200，响应含 reference_count），参考音存到
`data/references/<speaker_id>.wav`，注册表持久化到 registry JSON。

```bash
curl -X POST http://127.0.0.1:8766/api/register \
  -F speaker_id=zhangsan -F name=张三 -F sex=male \
  -F audio=@zhangsan_enroll.wav
# 带鉴权时加：-H "Authorization: Bearer $SHERPA_VOICE_TOKEN"
```

### GET /api/speakers

列出已注册说话人（id/name/sex/注册时间/质量摘要，**不返回声纹向量**）。

```bash
curl http://127.0.0.1:8766/api/speakers
```

### DELETE /api/speakers/{speaker_id}

删除注册记录并淘汰隔离模型缓存；参考音若是本服务上传保存的（在
`data/references/` 下）一并删除，指向外部路径的旧记录只删记录不删文件。
不存在 → 404。

```bash
curl -X DELETE http://127.0.0.1:8766/api/speakers/zhangsan
```

### POST /api/utterance

短音频（≤30s）单段编排：快判 → 探针/多候选隔离 → 每轨转写。

```bash
curl -X POST http://127.0.0.1:8766/api/utterance -F audio=@mix.wav
```
```json
{"audio":{"format":"WAV","original_sample_rate":16000,"channels":1,
          "duration_s":5.256,"resampled_to_16k":false},
 "path":"probe","degraded":false,"degrade_reasons":[],
 "memory_eligible":true,"short_utterance":false,
 "raw_scores":{"A":0.41,"B":0.72},"top_speaker_id":"B","top_score":0.72,
 "second_speaker_id":"A","second_score":0.41,"margin":0.31,
 "tracks":[
   {"speaker_id":"B","name":"B","text":"由于中国城镇化率提升将拉动住房需求",
    "self_score":0.75,"margin":0.42,"verified":true,"visitor":false,
    "memory_eligible":true,"degraded":false},
   {"speaker_id":"A","name":"A","text":"通过收缩产品线来应对利润率不断滑坡的困境",
    "self_score":0.73,"margin":0.40,"verified":true,"visitor":false,
    "memory_eligible":true,"degraded":false}],
 "elapsed_s":4.1,"rtf":0.78,"timings":{...}}
```

`path` 取值：`single` 单人 / `probe` 双人探针确认 / `multi` 快判失败
逐候选隔离 / `visitor` 未注册访客（不入记忆）/ `probe_degraded`
疑似重叠未分离、只返回占优者（不入记忆）。注册表为空 → 409。

可选记忆写入（EverOS）：服务环境变量设 `EVEROS_API_KEY` 后，请求加
`write_memory=true` 即把 `memory_eligible` 的轨按人写入 EverOS；
`session_strategy=per_user`（默认，每人一个 `sherpa-<speaker_id>` session，
记忆按人隔离）或 `shared`（同一 session，参与者互相可见；可传
`session_id` 指定）。未设 key 时 eligible 轨仍入本地队列缓存
（`enabled=true`、`everos_configured=false`），Ask 可立刻靠本地
原文答，长期记忆待配置 EverOS 后由后台消化；未传
`write_memory` 时行为与响应不变。`EVEROS_BASE_URL` 可指向自托管 EverOS。

**异步写入队列（默认）**：自托管 EverOS 抽取要多轮串行调用远程
LLM，实测 100 条事实写入 930–1455s，同步写会卡住语音请求。
默认 `write_memory` 只把 eligible 轨落本地 SQLite 队列
（`data/write_queue.db`，毫秒返回，轨上带
`memory_queued`/`memory_queue_id`，顶层 `memory{mode:"async",
queued,deduped,skipped,sessions}`），后台 worker 按 session
批量 add+flush 消化，失败指数退避重试、超限标 `dead` 可查；
同 speaker+session+文本 10 分钟内去重；重启后 pending/processing
自动恢复消化。`GET /api/write_queue`（可带 `?status=pending|
processing|done|dead&limit=N`）查队列状态与最近记录。
同步模式保留：请求传 `write_mode=sync`，或服务设
`SHERPA_VOICE_WRITE_ASYNC=0` 全局切回同步 add+flush
（响应 `memory{mode:"sync",written,...}`，轨上 `memory_written`）。
队列相关环境变量：`SHERPA_VOICE_WRITE_QUEUE`（DB 路径）、
`SHERPA_VOICE_WRITE_QUEUE_MAX_RETRIES`（默认 5）、
`SHERPA_VOICE_WRITE_QUEUE_BACKOFF_S`（默认 2，指数退避上限 300s）、
`SHERPA_VOICE_CACHE_PER_SPEAKER`（Ask 本地缓存扫描条数，默认 50）。

```bash
EVEROS_API_KEY=... scripts/run_service.sh   # 或 sherpa_voice/run_service.sh
curl -X POST http://127.0.0.1:8766/api/utterance \
  -F audio=@mix.wav -F write_memory=true -F session_strategy=per_user
```

base64 备选：
```bash
curl -X POST http://127.0.0.1:8766/api/utterance \
  -H 'Content-Type: application/json' \
  -d "{\"audio_base64\": \"$(base64 -w0 mix.wav)\"}"
```

### POST /api/process_long

长音频（≤600s）：说话人日志（diarization，pyannote segmentation-3.0
ONNX + CAM++ 聚类）分段 → 逐段编排（声纹匹配/叠音探针/污染门不变）
→ 带时间戳合并。轮流说无停顿也能分段；未注册簇标 `访客1/访客2/…`
（同一录音内稳定）并分开暂存待认领。diarization 模型缺失或
`diarization_enabled=False` 时自动回退 Silero/能量 VAD。

```bash
curl -X POST http://127.0.0.1:8766/api/process_long -F audio=@meeting.wav
```
返回 `segmentation_backend`（`diarization`/`vad`）、`diarization`
（簇数/耗时/访客标签映射，VAD 路径为 null）、`vad_backend`
（diarization 路径为 null）、`timeline[]`（按时间排序的逐人文本：
`start_s/end_s/speaker_id/name/label/cluster/overlap/text/
memory_eligible/guest_id`）、`duration_s`、`segments[]`（每段同
utterance 结构 + `start_s/end_s/cluster/guest_label/overlap`）、
`speakers{}`（按人汇总发言）、`recognized_speaker_ids`、`elapsed_s`。

### POST /api/quality

只查注册质量不注册，永远 200（音频本身非法除外）：
`{"passed": false, "metrics": {...}, "rejects": [{"code":"noisy",
"message":"...","advice":"..."}], "warnings": [...], "audio": {...}}`

```bash
curl -X POST http://127.0.0.1:8766/api/quality -F audio=@enroll.wav
```

### POST /api/ask

记忆检索问答（Ask）。两种入参：

- **录音提问**：multipart `audio`（或 JSON `audio_base64`）。先走编排
  识别说话人，用转写文本按 `user_id` 检索 EverOS；访客/认不准/
  降级（无已验证轨）返回 `refused=true`，**不检索个人记忆**。
  双人双验证时按占优轨回答，`recognition.tracks` 列全部轨。
- **文本提问**：JSON `{"speaker_id": "alice", "question": "我空调喜欢多少度？"}`，
  说话人须已注册（未注册 404）。文本模式信任调用方指定身份，
  对外暴露时务必开 token 鉴权。

可选 `previous_question`：90 秒内短追问的上一句问题，拼入检索
query 并传给 LLM（前端自动带）。

响应：`{enabled, refused, speaker_id, name, question,
previous_question, answer, answer_source, evidence[], evidence_gate,
local_cache_used, recognition}`。
`evidence` 为依据（`text`/`timestamp`/`score`/`source`）：
`source="everos"` 是 EverOS 抽取后记忆，`source="local_cache"`
是本地写入队列里的最近原文——刚说的话还没被 EverOS 抽取完
也能立刻答（按原文 bigram 相关性过滤、按说话人隔离）。
EverOS 检索失败但本地缓存命中时仍用缓存作答
（`search_error` 带原因）。
无命中时 `answer="我还没有这条记忆。"`、`answer_source="none"`。

**证据硬门控**：EverOS 对无命中问题也会返回低分依据。依据相关度
top 低于 `ASK_MIN_EVIDENCE_SCORE` 时直接拒答、不调 LLM，
`answer_source="gated"`、`evidence=[]`，`evidence_gate` 给出
`{min_score, top_score, kept, gated_out, local_cache_kept}`。
过线时低于线的依据条目也不进答案；无 score 的依据无法门控、保留；
本地缓存证据不走这条线（自有相关性过滤）。
门控线随后端/抽取模型变，须按部署校准：EverOS Cloud 默认
0.15（校准：命中 top 0.318–0.933、无命中 top 0.063）；自托管 +
deepseek-flash 抽取建议 0.17–0.18（实测命中最低 0.207、无答案
最高 0.148）；自托管 + glm 抽取分数更低（命中低至 0.129），
需约 0.10–0.12 量级并扩样复核。
未设 `EVEROS_API_KEY` 时先查本地队列缓存，命中照常答
（`source="local_cache"`）；无相关本地原文才 `enabled=false`、
`answer=null`（录音模式仍返回识别结果）。

**LLM 综合回复（可选）**：设 `REPLY_BASE_URL` + `REPLY_MODEL`
（OpenAI 兼容 Chat Completions，如本机 Ollama
`http://127.0.0.1:11434/v1`；`REPLY_API_KEY` 可选、只读环境变量）
后，用检索到的多条记忆综合生成自然回复，`answer_source="llm"`；
未配置或调用失败回退摘要拼接，`answer_source="summary"`。
LLM 只依据检索到的记忆作答，prompt 明确禁止编造。

前端演示页 Ask 模式：录音/文本提问、答案+依据展示、浏览器
`speechSynthesis` 朗读（中文语音优先，依赖本机语音）、Stop 按钮
与 Esc 打断、开口提问自动打断朗读。

**流式 Ask**：`POST /api/ask/stream`（入参同 `/api/ask`，含
multipart 音频）返回 SSE：`meta`（认人/证据，answer 为空）→
`delta`（`{"text": ...}` 答案增量）→ `done`（与 `/api/ask`
相同的完整结果，另带 `llm_ttft_s`/`llm_total_s`）。拒答/门控/
无 LLM 时 delta 整段一次；LLM 首增量前失败回退摘要拼接。
演示页逐字显示并逐句送 TTS（首句即读）。延迟旋钮：
`REPLY_MAX_TOKENS`（默认 200）、`REPLY_TEMPERATURE`（0.2）、
`REPLY_THINKING=disabled`（发送 thinking.type=disabled，部分
中转会忽略）。实测见仓库外报告 results/llm_latency/REPORT.md
要点：推理模型延迟大头在思考，关思考参数可能被中转忽略。

```bash
curl -X POST http://127.0.0.1:8766/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"speaker_id":"alice","question":"我空调喜欢多少度？"}'
curl -X POST http://127.0.0.1:8766/api/ask -F audio=@question.wav
```

### 访客认领 /api/guests

未知说话人（`visitor` / `single_degraded` 单未知轨、时长 ≥2s）
会被暂存为访客记录：声纹向量 + 参考音 + 转写文本，**不写、不查
长期记忆**。同一未知人再次说话按声纹 ≥0.55 合并到同一访客。
utterance / process_long 响应轨上带 `guest_id` / `guest_created`。
含已验证轨的降级段不暂存（未知轨可能混有已注册人的话）。

- `GET /api/guests`：访客列表（不返回声纹向量/文件路径），
  每条含暂存文本，认领前可人工核对。
- `POST /api/guests/{guest_id}/claim`：JSON
  `{"speaker_id": "alice", "name": "Alice", "sex": "female",
  "write_memory": true}`。speaker_id 不存在则新建说话人，
  已存在则把访客参考音追加为其多参考音之一。
  `write_memory=true` 时把暂存文本（≥3s 的）写入 EverOS 该
  说话人记忆（`session_strategy` 同 utterance）。认领后访客
  记录删除，响应带回全部暂存文本，不静默丢失。
- `DELETE /api/guests/{guest_id}`：删除访客及暂存文本/参考音。

访客上限 50 个、每访客暂存 50 句。前端演示页有访客列表与
认领/删除按钮。全部接口同 `/api/*` token 鉴权。

### POST /api/handoff

交接单：按说话人汇总 EverOS 记忆生成 Markdown。

入参 JSON：`{"speaker_ids": ["alice", "bob"], "query": "空调偏好"}`
（`query` 可选；有则 search，无则 get 近期记忆；最多 20 人）。
响应：`{enabled, query, markdown, speakers[{speaker_id, name,
evidence_count, error}]}`。每人一节：要点 + 依据原文（时间/相关度
有则带）。未设 `EVEROS_API_KEY` 时 `enabled=false`、`markdown=null`。

边界：**只汇总个人记忆**。官方交接单还引用团队知识库与 Agent
案例，本项目暂无该数据源，生成文档中已注明，不冒充。前端可
一键生成、预览并下载 `.md`。

### 数据治理（导出 / 删人 / 保留期限）

声纹只是记忆路由、不是删除授权；以下接口靠 Bearer token +
显式二次确认。EverOS 自托管 1.8.0 实测（2026-12-27）：按
user_id 删除后检索/画像全空、重启不复活；input_log 原文默认
保留 30 天自动清，索引二进制物理残留不保证擦除。

- `GET /api/speakers/{id}/export?format=json|md`：导出某人全部
  记忆（EverOS episode+profile 分页拉全 + 本地队列原文），
  以附件下载。atomic facts 无法单独 get，不在导出内。
- `POST /api/governance/delete_person`：删人全链路。JSON
  `{"speaker_id": "alice", "confirm_speaker_id": "alice"}`
  （或 `confirm: true`）。顺序：停写入 worker 并删队列该人
  全部行（防 pending 写回、本地缓存还能答）→ EverOS 按
  user_id 删记忆 → 删注册表与参考音 → 清绑定的访客暂存。
  返回每步计数。未注册的 user_id 也可删（清孤儿记忆）。
  别名：`DELETE /api/speakers/{id}/memory?confirm_speaker_id=alice`。
  注意 `DELETE /api/speakers/{id}` 只删声纹注册、不删记忆。
- `GET /api/governance/retention`：保留期限配置与上次清理报告。
- `POST /api/governance/retention/run`：清理超期 episode。JSON
  `{"days": 365, "dry_run": true}` 只计数；真删需
  `{"days": 365, "confirm": true}`。画像不自动删、只报告。
  服务端设 `RETENTION_DAYS`（默认关）后每日自动清理。


## 错误码

| HTTP | code | 含义 |
|---|---|---|
| 400 | bad_speaker_id / bad_sex / missing_audio / bad_json / bad_base64 / bad_multipart | 参数问题 |
| 401 | unauthorized | token 缺失或错误 |
| 404 | not_found / speaker_not_found | 路径或说话人不存在 |
| 405 | method_not_allowed | 方法不支持 |
| 409 | speaker_exists / no_speakers | 重复注册 / 注册表为空就识别 |
| 413 | payload_too_large / audio_too_long | 超大小/时长上限 |
| 415 | unsupported_audio / unsupported_sample_rate / unsupported_content_type | 格式不支持 |
| 422 | quality_gate_rejected / empty_audio / audio_too_short / invalid_audio | 内容不合格 |
| 429 | too_many_requests | 推理队列满 |
| 500 | internal_error | 内部错误（细节只进服务端日志） |
| 504 | request_timeout | 排队+执行超时 |
| 502 | everos_error | EverOS 检索失败（ask） |

## 能力边界（不要超卖）

双人异性叠音可用；同性双人、3 人以上同时说话、强噪声不可靠，编排层
降级标注、不入记忆。阈值校准样本只有 4 个基础说话人。EverOS 记忆写入为可选（见上），`memory_eligible` 是写入前门控信号。详见 README.md / PERF.md /
CALIBRATION.md。
