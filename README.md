# sherpa_voice — 双人叠音拆轨 + 声纹识别 + 转写 + 按人长期记忆

两个人同时说话的录音，进来后拆成每人一条轨，认出是谁、转成文字，
再按人写入 EverOS 长期记忆，之后可按人检索。全部语音推理本地 CPU
运行（sherpa-onnx / ONNX Runtime），不依赖 GPU。

链路：VoxLock v2 目标说话人隔离 → CAM++ 声纹验证 → SenseVoice 转写
→ `memory_eligible` 门控 → EverOS 按人写入/召回。编排核心是
「多候选探针隔离」：先快判占优者，再对所有可疑的第二人逐个隔离验证，
避免官方式快判在叠音时静默漏掉一个人；认不准、访客、降级、短指令
一律不写长期记忆。

## 能力边界（如实写，不超卖）

- **可用**：双人异性叠音拆轨（实测加权 CER 约 2%）、单人识别、
  错峰插话（VAD 分段后逐段处理）、陌生人拒识。
- **硬伤**：男男同性叠音（隔离模型串扰，CER 约 60%）、3 人以上
  同时说话、强噪声、注册音带噪、2 秒短指令。这些场景只做降级标注、
  不写个人记忆，救不回模型上限。
- 声纹分数只做记忆路由，**不是身份认证**。
- 阈值为小样本定标（陌生人样本有限），换场景/扩注册人数后须复核，
  见 `docs/CALIBRATION.md`。
- EverOS 共享 session 等于共享记忆；个人内容请走 per-user session。

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
scripts/download_models.sh   # 下载模型到 models/（约340MB）
scripts/run_service.sh          # HTTP API，默认 127.0.0.1:8766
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

注意：VoxLock 必须用上表 sherpa 专用导出文件；Hugging Face 上的原始
`onnx/v2` 文件缺 sherpa 元数据，加载会失败。Silero VAD 缺失时自动
降级为能量 VAD，其余模型必需。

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
`tests/everos_e2e.py`（`--dry-run` 不发请求）。

## 目录结构

```
sherpa_voice/   核心代码（编排/引擎/质量门/VAD/注册表/API/EverOS适配）
docs/           API、阈值校准、性能、回归报告
tests/          回归与 EverOS 验证脚本（--dry-run 无需 key）
scripts/        run_service.sh、download_models.sh
models/         模型（不入库，脚本下载）
```

## License

MIT，见 `LICENSE`。
