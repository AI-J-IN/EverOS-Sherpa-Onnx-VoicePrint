# 更新日志

本项目所有重要变更记录于此文件，格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 新增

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
