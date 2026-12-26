# sherpa_voice 回归报告（P0 + P1 并行默认）

默认配置 parallel_workers=2 / num_threads=1 / speculative_probe=True（见 PERF.md）。

双人 3 段叠音合计：认出 6/6，加权 CER 3/152 = 1.97%（历史策略 c 3/152 = 1.97%）。

模型加载 {'campplus_s': 0.554, 'sensevoice_s': 1.801}；总墙钟 93.89s；峰值 RSS 1346.4MB。

## 注册质量门

| 样例 | 通过 | SNR估计 | 有效语音 | 拒绝码 | 警告码 |
|---|---|---:|---:|---|---|
| clean_A_enroll | ✓ | 33.46dB | 4.628s | - | - |
| noisy_enroll_SNR10 | ✗ | 14.49dB | 2.184s | noisy | - |
| quiet_enroll_-12dB | ✓ | 33.48dB | 4.588s | - | - |
| first3s_enroll | ✓ | 33.16dB | 2.5s | - | short |
| clipped_x3 | ✗ | 33.4dB | 4.628s | clipping | - |
| too_short_2s | ✗ | 34.95dB | 1.5s | too_short | - |
| too_quiet_-40dB | ✗ | 33.45dB | 0.0s | little_speech,too_quiet,mostly_silence | - |

## 编排回归（历史数字：factor_tests 策略 c / four_person）

| 用例 | 路径 | 认出 | CER(认出) | 耗时 | 历史 |
|---|---|---|---:|---|---|
| 单人 A | single | A | 0.00% | 8.671s / RTF 1.717 | 0% |
| 单人 B | single | B | 0.00% | 4.591s / RTF 0.873 | 0% |
| 单人 Maya | single | Maya | 0.00% | 0.754s / RTF 0.111 | 0% |
| 单人 Jules | single | Jules | 0.00% | 5.642s / RTF 0.833 | 0% |
| 双人 aishell_mix | probe | A,B | 2.70% | 4.075s / RTF 0.775 | 策略c 6轨合计1.97% |
| 双人 room_mix | probe | Jules,Maya | 0.00% | 5.521s / RTF 0.816 | 同上 |
| 双人 drive_mix | multi | Jules,Maya | 3.92% | 7.887s / RTF 1.31 | 同上 |
| 男男同性混音 | probe_degraded | - | - | 5.933s | CER64.7% 判错1人 |
| 4人 aligned | probe | Jules,Maya | 43.75% | 5.319s / RTF 0.786 | 2/4 CER35.94% |
| 4人 staggered 整段 | probe | Jules,Maya | 79.69% | 17.103s / RTF 1.518 | 1/4 CER54.84% |

- 访客（Maya 对 A/B 注册表）：path=visitor，memory_eligible=False，原始分 {'A': 0.0515, 'B': 0.1539}
- 短指令 A 2s：path=single，short=True，memory_eligible=False
- 男男降级：degraded=True，原因 ["探针 ['A'] 有未解释内容，疑似多人重叠未分离", '残差能量比 0.3055 过高，疑似还有未拆出说话人']

## VAD 长音频

- staggered 分段处理：后端 silero，认出 ['A', 'B', 'Jules']，分段 [(0.218, 6.218, 'probe', ['A', 'B']), (6.218, 11.27, 'single', ['Jules'])]
- 拼接长音频（A单人+静音+B单人+静音+room双人，19.075s）：认出 ['A', 'B', 'Jules', 'Maya']
  - 0.218–4.856s single [('A', '通过收缩产品线来应对利润率不断滑坡的困境。')]
  - 6.138–11.16s single [('B', '由于中国城镇化率提升，将拉动住房需求。')]
  - 12.122–19.075s probe [('Jules', '我负责责跟进安卓14的闪退，明早9点前对比全新安装和覆盖升级的结果。'), ('Maya', '我负责跟进安卓的崩溃率，连续24小时低于0.5%，再考虑扩大灰度。')]
