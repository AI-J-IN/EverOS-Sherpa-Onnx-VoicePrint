# 更新日志

本项目所有重要变更记录于此文件，格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 新增

- **数据治理：删人全链路 + 导出 + 保留期限**：EverOS adapter
  新增 `delete_user` / `delete_by_ids`（自动分批）/ `get_all`
  分页导出。服务新增 `POST /api/governance/delete_person`
  （二次确认；顺序为停 worker 删写入队列行 → EverOS 按 user_id
  删记忆 → 删注册表/参考音 → 清绑定访客，返回每步计数）、
  `GET /api/speakers/{id}/export?format=json|md`（episode+
  profile+本地队列原文附件下载）、保留期限
  `GET/POST /api/governance/retention[/run]`（dry_run 计数、
  真删需 confirm，画像只报告不自动删；`RETENTION_DAYS`
  配置后每日自动清理，默认关）。演示页新增数据治理区
  （选人导出、删人输入确认、保留期限计数/清理）。依据
  2026-12-27 自托管 EverOS 1.8.0 实测：按人删后检索/画像
  全空且重启不复活，input_log 原文 30 天自动清。
- **Ask 流式输出 + 流式 TTS**：新增 `POST /api/ask/stream`
  SSE 接口（meta→delta→done，判定逻辑与 `/api/ask` 共用，
  原接口不变）；LLM 客户端 `generate_stream` 只外发 content
  增量（reasoning 不外发），首增量前失败回退摘要。演示页逐字
  显示，增量按句切分逐句送 `speechSynthesis` 朗读（首句即读，
  Esc/停止/新提问打断）。延迟配置 `REPLY_MAX_TOKENS`（默认
  200）、`REPLY_TEMPERATURE`（0.2）、`REPLY_THINKING=disabled`。
  实测（某 OpenAI 兼容中转的 deepseek-flash，虚构证据 15 组×3 次）：
  延迟大头是模型思考（总耗时中位约 2.4–3.9s），六种关思考
  参数形式均被中转忽略，提示词长短/证据条数/温度无显著影响，
  正文 content 在流式下整批到达（TTFT≈总耗时）；max_tokens
  过小会截断正文。回归：reply_mock 新增流式用例、api_smoke
  新增 SSE 用例全 PASS。

### 修复

- **长音频段边界尾音污染**：diarization/VAD 段界误差把邻段
  说话人尾音带进本段，探针可能假认邻人并标 eligible 污染
  记忆（纯 Jules 6s 段假认 Maya 轨 self 0.57–0.67），单轨
  eligible 文本也会串入邻段词。`process_long` 新增边界守卫：
  非占优轨需内部窗口声纹支持 ≥0.22（假轨实测 0.133、真第二
  人 ≥0.344），不足标 `boundary_suspect` 不入记忆并排除出
  timeline/recognized；eligible 单人段边缘窗 top 为邻段说话人
  时裁边 0.5s 重跑，确认不了干净单人则降级。短音频路径未动。
  回归：双人 6/6 CER 0.66% 不变、长音频认出 4 人、api_smoke
  全 PASS、audio_v2 ALL_PASS。

### 新增

- **说话人日志（diarization）接入长音频**：pyannote
  segmentation-3.0 的 k2-fsa ONNX 转换版（MIT，5.8MB，无需
  Hugging Face 授权/PyTorch）+ 现有 CAM++ embedding +
  FastClustering（阈值 0.5）。`process_long` 先按谁何时说分段，
  逐段仍走原编排（声纹匹配/叠音探针/污染门不变）；未注册簇标
  `访客1/访客2/…` 并分开暂存待认领；新增 `timeline[]` 带时间轴
  逐人文本，API 只加字段。模型缺失/关闭时自动回退 VAD。
  实测：AliMeeting 远场 60s（4 人重叠）簇数 4/4、DER 29.0%
  （0.25s collar 21.9%）、计算 7.8s；轮流说 4 人拼接簇数正确、
  回头说话人并回原簇；短时双访客叠音仍只标 1 簇（只标段不拆声）。
  回归：api_smoke 全 PASS、双人 6/6 CER 0.66% 不变、audio_v2
  断言 ALL_PASS。

### 新增

- **Opus 32kbps 压缩上传**：演示页录音改 `MediaRecorder`
  `audio/webm;codecs=opus`（或 ogg）32kbps 直传，不支持 Opus 的
  浏览器回退转 WAV；服务端 `decode_audio` 对 libsndfile 解不了的
  WebM/Opus 走 ffmpeg 管道解码（固定参数、无 shell、输出按时长
  上限截断；无 ffmpeg 返回 415 并说明），WAV 等原格式兼容不变。
  动机：公网隧道上行约 15–20KB/s 时 WAV 上传占总耗时 83%。
  实测：Opus 32k 体积比 0.125–0.135，单人 5/5、声纹分
  0.854→0.847、转写不变，双人拆轨 7/8 与 WAV 一致
  （24k/16k 双人掉人，故定 32k）；api_smoke 新增 WebM/Opus
  单人+双人上传用例全过。

### 新增

- **演示页升级（可信感可视化）**：`web/index.html` 原生零依赖重做——
  录音实时波形条（Web Audio analyser + 时长/音量指示）、说话人卡片
  （头像色块、声纹分数条、已入队列/可入记忆/降级/访客/污染拦截徽章
  与中文原因说明）、拆轨路径步骤条（单人/探针/多人/访客/降级）+
  候选声纹分排行条形图（探针门控线、残差比）、写入队列状态面板
  （轮询 `/api/write_queue`）、Ask 答案卡（依据标注本地缓存/EverOS
  来源、相关度条、门控拒答状态）、顶部健康徽章；深色响应式，
  注册/追加/删除/识别/长音频/Ask/TTS 打断/追问/交接单/访客认领/
  token 全部保留。验证：api_smoke 全 PASS、注入 mock 数据的 jsdom
  渲染检查（双段拆轨卡+污染拦截+Ask 卡+队列面板）零 JS 错误；
  真录音波形与真 TTS 朗读仍需本机浏览器实测。

- **异步写入队列 + 本地缓存**：`write_memory=true` 默认走本地
  SQLite 队列（毫秒落盘返回，后台 worker 按 session 批量
  add+flush、指数退避重试、超限标 dead、重启恢复、10 分钟去重），
  解决自托管 EverOS 抽取分钟级延迟（100 条实测 930–1455s）
  卡语音请求；`GET /api/write_queue` 查 pending/done/dead，
  `write_mode=sync` / `SHERPA_VOICE_WRITE_ASYNC=0` 保留同步模式。
  Ask 合并本地最近原文缓存（`source="local_cache"`），刚说的话
  未抽取完也能答。真实小测（自托管 + deepseek-flash 抽取）：
  3 条事实 enqueue 0.41ms 返回、未消化时 Ask 1.51s 靠本地缓存
  答对、后台 94s 消化后 EverOS 可查。门控线文档补充自托管
  deepseek 抽取建议 `ASK_MIN_EVIDENCE_SCORE=0.17~0.18`
  （Cloud 默认 0.15 不变）。

### 修复

- **分窗门误拦长单人 + 无 EverOS 时 Ask 答不出**：真机实测
  20.2s 单人录音认人 0.902 正确，却被单个瞬时低分窗
  （4.0s 窗 0.2818，停顿/弱声/杂声）触发污染拦截、不入记忆，
  随后 Ask 也答不出。修法：原始低分窗单独拦截需持久性证据
  （≥2 个连续低分响窗，或低分窗占响窗 ≥20%），且窗须有声
  （有声帧占比 ≥0.3、谱平坦度 ≤0.6，人声 0.15–0.30/远场
  ≤0.47/白噪声爆发 0.84）；身份规则与隔离轨规则不变。
  构造验证：长单人停顿/弱声/噪声爆发均 eligible，3s/6s
  未注册插话仍拦（4/8 个连续低分窗）；AliMeeting 复测
  eligible 2、含未注册 0 不变；complex 44 用例认出与
  eligible 逐项不变；api_smoke 污染断言仍过。
  同时 eligible 轨在 EverOS 未配置时也入本地队列缓存
  （`everos_configured=false`，worker 空等不标失败），Ask
  立刻靠本地原文答，长期记忆待配置 EverOS 后后台消化；
  演示页写入记忆默认勾选并注明本地缓存语义。
- **未注册者污染个人记忆**：eligible 前加分窗门——2s 窗声纹
  证据（窗口说话人不在已认出集合 / 隔离轨窗自分数过低 /
  窗最高分低且隔离轨窗自分数低）疑似未注册人声时
  `memory_eligible=false`、`degraded_reason="unregistered_voice"`，
  文本仍返回但不写个人记忆；响应带 `eligible_gate` 证据明细，
  配置 `eligible_gate_*` 可调可关。AliMeeting 真实会议复测：
  eligible 含未注册人声 4/7 → 0/2；原回归双人 6/6、
  complex 44 用例认出与 eligible 逐项不变。

### 新增

- **访客认领 Claim**：未知说话人暂存为访客记录（声纹+参考音+
  转写文本，不写不查长期记忆，同一未知人按声纹合并）；
  `GET /api/guests`、`POST /api/guests/{id}/claim`（绑定新建或
  已有 speaker_id，可把暂存文本写入 EverOS）、
  `DELETE /api/guests/{id}`；前端演示页访客列表与认领/删除按钮。
- **Ask 证据硬门控**：依据相关度 top 低于 0.15
  （`ASK_MIN_EVIDENCE_SCORE` 可调；校准：命中 top 0.318–0.933、
  无命中 top 0.063）直接拒答、不调 LLM，
  `answer_source="gated"` 并返回 `evidence_gate` 明细。

### 测评

- **真实会议验证**（AliMeeting 远场 60s、注册其中 2 人）：
  单人段认对、未注册单人判访客、重叠段降级不入记忆；
  发现 eligible 段 4/7 含未注册参会者人声、其话可污染已注册人
  记忆轨。注册与评测同录音，分数偏乐观。

## [0.3.0] - 2026-12-26

首个正式发布版本。汇总 2026-12-26 当日全部里程碑：从双人叠音拆轨
核心链路，到对齐官方应用层、真实全链路实测、复杂测试与 10 人
注册表修复。

### 新增

- **核心链路**：VoxLock v2 目标说话人隔离 → CAM++ 声纹验证 →
  SenseVoice 转写 → `memory_eligible` 门控 → EverOS 按人写入/召回；
  全部语音推理本地 CPU 运行（sherpa-onnx / ONNX Runtime）。
- **编排**：残差主判据 + 多候选探针隔离——先隔离占优者看残差能量
  判断人数，残差高再按残差 embedding 序逐个隔离验证第二人；
  认不准、访客、降级、短指令一律不写长期记忆。
- **注册质量门**：时长、有效语音、估计信噪比、削波、音量、静音比例
  全查，带噪/过短注册音拦截并给出重录建议。
- **多参考音注册**：每人多条参考音声纹向量平均，隔离用质量最好一条。
- **VAD 分段**：Silero VAD（缺失时能量 VAD 兜底），错峰插话逐段处理。
- **服务层 API**：零依赖标准库 HTTP 服务（默认 `127.0.0.1:8766`），
  注册/识别/长音频/质量检查接口，Bearer token 鉴权、推理队列限流。
- **前端演示页**：原生 HTML/JS，录音注册、识别、Remember/Ask 模式切换。
- **Ask 问答**：`POST /api/ask` 录音认人后按人检索 EverOS，访客拒答
  不检索，答案带依据；90 秒内短追问自动带上下文。
- **语音回复**：浏览器 `speechSynthesis` 朗读答案，Stop/Esc/开口打断。
- **LLM 综合回复**（可选）：OpenAI 兼容端点综合多条记忆生成回复，
  失败回退摘要拼接。
- **交接单 handoff**：`POST /api/handoff` 按人汇总记忆生成 Markdown。
- **ASR 去重**：隔离轨结巴重复词自动去除，正常叠词保留。
- **EverOS 适配层**：零依赖，key 只读环境变量；per-user / shared
  两种 session 策略；API 可选 `write_memory=true` 直接写入。
- **并行优化**：双人整轨并行，RTF 约 1.10 → 0.77–0.79。
- **仓库规范**：docs/tests/scripts 分层、MIT License、CI
  （编译检查 + EverOS dry-run + reply mock）、CHANGELOG、贡献与
  安全文档、Issue/PR 模板。

### 修复

- **10 人注册表召回崩塌**：复杂全流程测试（10 人注册 / 44 音频用例 /
  100 条记忆事实 / 31 问）发现音频编排初测单人仅 7/10、异性双人
  8/16（多认 0、陌生人 6/6，安全守住）。根因是第二名撞脸分升到
  0.42–0.50 误触发探针 + 候选截断整段降级、真第二人原始排名可到
  第 10 名。残差升主判据、门控随注册规模自适应、隔离器缓存扩容后，
  同套 44 用例复测：单人 10/10、异性双人 16/16、±6dB 8/8、
  噪声 SNR10 双人 4/4、长音频 5/5 人，多认 0、陌生人拒识 6/6。
- **静默漏人**：音量悬殊时弱者原始分跌破门控被静默漏掉且写入记忆，
  残差排序扩探后修复（含原始分负数的弱者）。
- **单人延迟**：残差预筛使多候选单人 9.3–13.2s → 2.6–3.3s（7 人表）。

### 测评要点（2026-12-26 同机实测，样本小不可外推）

- 双人异性叠音加权 CER 0.66%（含 ASR 去重），6/6 认出；
  与官方 EverOS-VoicePrint 同机同音频对比：峰值内存约 579MB 对
  3.9GB，自动拆轨 3/3 段对 1/3（官方快判静默漏人）。
- 陌生人拒识扩样 24 条/13–14 人零误认。
- 记忆层 100 条事实 / 31 问全对（召回、更新、拒答、零串话）；
  真实全链路（叠音拆轨写入 → Ask → LLM 综合 → 交接单）实测通过。
- 已知硬伤：男男同性叠音 CER 约 60%、3 人以上同时说话失效、
  强噪声、2 秒短指令；双人处理均约 7.5s，仍非实时。
