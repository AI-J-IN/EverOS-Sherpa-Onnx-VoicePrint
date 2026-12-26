# sherpa_voice 并行优化基准（P1）

VM 1.5 共享 CPU / 6GB。热缓存（denoiser 已创建），每用例 3 轮取中位墙钟；每配置独立进程测峰值 RSS。

## 墙钟 / RTF

| 用例(时长/路径) | serial_w1_nt1 | parallel_w2_nt1 | parallel_w2_nt1_nospec | parallel_w3_nt1 | serial_w1_nt2 | parallel_w2_nt2 |
|---|---|---|---|---|---|---|
| solo_A (5.049s/single) | 0.444s / RTF 0.088 | 0.45s / RTF 0.089 | 0.445s / RTF 0.088 | 0.447s / RTF 0.089 | 0.495s / RTF 0.098 | 0.434s / RTF 0.086 |
| aishell_mix (5.256s/probe) | 5.773s / RTF 1.098 | 4.14s / RTF 0.788 | 5.814s / RTF 1.106 | 4.285s / RTF 0.815 | 5.017s / RTF 0.955 | 5.539s / RTF 1.054 |
| room_mix (6.77s/probe) | 7.486s / RTF 1.106 | 5.266s / RTF 0.778 | 7.544s / RTF 1.114 | 5.309s / RTF 0.784 | 6.463s / RTF 0.955 | 7.131s / RTF 1.053 |
| drive_mix (6.02s/multi) | 6.625s / RTF 1.101 | 4.657s / RTF 0.774 | 4.758s / RTF 0.79 | 4.755s / RTF 0.79 | 5.986s / RTF 0.994 | 6.377s / RTF 1.059 |
| male_male (6.77s/probe_degraded) | 4.112s / RTF 0.607 | 5.822s / RTF 0.86 | 4.24s / RTF 0.626 | 5.736s / RTF 0.847 | 3.65s / RTF 0.539 | 6.894s / RTF 1.018 |
| staggered_long (11.27s/probe+single) | 7.069s / RTF 0.627 | 5.198s / RTF 0.461 | 7.149s / RTF 0.634 | 5.285s / RTF 0.469 | 6.364s / RTF 0.565 | 6.683s / RTF 0.593 |

## CPU 利用与内存

| 配置 | 双人混音 CPU 利用(核) | 峰值 RSS | 模型加载 |
|---|---:|---:|---|
| serial_w1_nt1 | 1.02–1.02 | 1193.8MB | {'campplus_s': 0.651, 'sensevoice_s': 1.445} |
| parallel_w2_nt1 | 1.46–1.47 | 1297.0MB | {'campplus_s': 0.497, 'sensevoice_s': 1.521} |
| parallel_w2_nt1_nospec | 1.01–1.46 | 1217.7MB | {'campplus_s': 0.507, 'sensevoice_s': 1.698} |
| parallel_w3_nt1 | 1.45–1.47 | 1301.7MB | {'campplus_s': 0.476, 'sensevoice_s': 1.457} |
| serial_w1_nt2 | 1.47–1.48 | 1196.4MB | {'campplus_s': 0.5, 'sensevoice_s': 1.668} |
| parallel_w2_nt2 | 1.47–1.48 | 1301.4MB | {'campplus_s': 0.529, 'sensevoice_s': 1.596} |

## 输出一致性（vs 串行基线：认出/转写/路径）

- serial_w1_nt1: 完全一致
- parallel_w2_nt1: 完全一致
- parallel_w2_nt1_nospec: 完全一致
- parallel_w3_nt1: 完全一致
- serial_w1_nt2: 差异用例 ['drive_mix', 'staggered_long']
- parallel_w2_nt2: 差异用例 ['drive_mix', 'staggered_long']
- 串行基线双人 CER 合计 3/152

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
- 4 核服务器：`parallel_workers=3~4, num_threads=1`，multi 候选与
  probe 双轨可真并行，预计双人 RTF 约 0.55–0.65（未实测，属推算）；
  段间并行届时值得加（多段单人长音频），注意与轨并行共用同一
  CPU 预算、避免嵌套池死锁。denoiser 缓存可放大到注册人数，
  每人约 +150–250MB RSS 量级，先测再放。
- 冷启动：denoiser 创建 0.56s/人串行化，服务启动时预热注册人可
  避免首请求延迟。

## 单人延迟优化（2026-12-26，P0-1）

问题：多候选探针后 7 人注册表干净单人要逐个隔离 3–4 个假候选，
耗时 9.3–13.2s。

方法：残差预筛。单人接受线达标（≥0.55/0.20）且探针候选 ≥2 时，
先对最响 3s 窗口隔离占优者，残差能量比 ≤0.08 判无第二人、直接
单人返回。实测分离：干净单人残差 0.0003–0.063，混音 ≥0.09
（−9dB 弱第二人 0.090/0.112，等音量 ≥0.16）；−12dB 弱第二人
（0.044/0.068）会漏，属已知边界；噪声单人（MUSAN SNR10，0.13）
预筛失败回落全探针，只多花时间不误判。

结果（audio_v2 回归同批，19 断言全过）：

| 用例 | 优化前 | 优化后 |
|---|---:|---:|
| 单人 S0736（3 候选） | 10.36s | 3.34s |
| 单人 S0738（3 候选） | 9.51s | 3.08s |
| 单人 A（4 候选） | 13.23s | 2.56s |
| 单人 B（3 候选） | 9.32s | 3.13s |
| 单人 S0735/Jules（1 候选） | 4.50/6.13s | 4.68/6.32s（不变） |
| 双人 hetero/aishell_mix | 8.58/8.60s | 10.76/10.95s（预筛 +~2s） |
| 双人 female_female/male_male | 4.83/7.48s | 5.30/7.46s |

代价：单人接受线达标的双人混音多付一次窗口隔离（约 1.5–2s）。
1 候选单人（S0735/Jules）未优化，仍 4.5–6.3s。

## 10 人注册表残差主判据（2026-12-26）

残差预筛升为人数判定主证据后，10 人表 44 用例总耗时
479→351s：单人均 8.1→5.8s（隔离差单人仍 14–16s）、异性双人
13.7→7.5s、长音频 43.7→14.9s；陌生人约 9.6s（探针全失败才
拒识）。denoiser 缓存 4→8：实测每个约 +140MB RSS（456MB 基线
→10 个缓存 1872MB），8 个约多 560MB，换 10 人注册表下少重建
（约 0.56s/个）。仍非实时。
