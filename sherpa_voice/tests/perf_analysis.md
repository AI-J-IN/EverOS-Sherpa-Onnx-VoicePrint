## 分析与取舍（2026-12-26 实测）

### 依赖分析与方案选择
隔离占每轨耗时大头（约 2.5–3s，embedding+ASR 合计约 0.6s），轨内
embedding‖ASR 实测 0.60s→0.57s 无收益，不做。收益在整轨并行：
- **probe 路径推测并行**（默认开）：探针轨与第一名轨同时隔离+分析，
  探针被拒时丢弃第一名轨。语义与串行完全一致（一致性表已验），
  真双人省约 2.2s/段；探针被拒（男男同性）多花约 1.7s/段
  （4.11s→5.82s，日志记 `timings.speculative_wasted_s`）。
  盈亏平衡：探针拒绝率约 56% 以上才不划算，可用
  `speculative_probe=False` 关闭（关后 probe 回到串行，multi 仍并行）。
- **multi 路径候选并行**：候选互相独立，无浪费，drive_mix RTF
  1.101→0.774。
- **process_long 段间不并行**：段内轨并行已吃满 1.5 核配额，段级
  并行只会同池竞争/嵌套；staggered 长音频 RTF 0.627→0.461 已来自
  段内并行。

### 线程配置
- 默认 `parallel_workers=2, num_threads=1`（每模型 1 线程）最优：
  双人 RTF 1.10→0.77–0.79（约 1.42×），CPU 利用 1.02→1.46 核，
  贴近 1.5 配额上限。
- `workers=3` 无额外收益（配额已满）。
- 串行 `num_threads=2` RTF 0.955，不如轨并行，且 ORT 归约顺序变化
  使 drive_mix/staggered 转写各翻 1 字（认出/路径不变，drive CER
  3.92%→5.88%）——又一个保持 1 线程的理由。
- `workers=2 + num_threads=2` 过订阅最差（RTF 约 1.05）。
- 峰值 RSS 并行约 1297MB vs 串行 1194MB（+约 100MB，来自第二条轨
  的中间缓冲；denoiser 缓存上限仍为 4）。

### 线程安全
共享 Engine 实例并发调用已实测：recognizer/extractor 各 4 线程×10 轮、
同一 denoiser 并发、不同 denoiser 并行，输出与串行逐比特一致
（每次调用独立 stream）。只有 denoiser LRU 缓存加锁；创建串行化
（约 0.56s/人，冷启动时第二条轨等创建完成，热缓存无影响）；
淘汰正在使用的 denoiser 安全（调用方引用保活）。无需每线程独立
实例，省去重复模型内存。

### 配置建议
- 本 VM（1.5 核）：默认即可。探针拒绝率高的场景（同性/多人降级
  频繁）关 `speculative_probe`。
- 京东云 4 核：`parallel_workers=3~4, num_threads=1`，multi 候选与
  probe 双轨可真并行，预计双人 RTF 约 0.55–0.65（未实测，属推算）；
  段间并行届时值得加（多段单人长音频），注意与轨并行共用同一
  CPU 预算、避免嵌套池死锁。denoiser 缓存可放大到注册人数，
  每人约 +150–250MB RSS 量级，先测再放。
- 冷启动：denoiser 创建 0.56s/人串行化，服务启动时预热注册人可
  避免首请求延迟。
