#!/usr/bin/env bash
# Download models into models/ (not tracked in git, ~340MB total).
set -euo pipefail
cd "$(dirname "$0")/.."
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
curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 \
  | tar -xj -C models/
echo "models ready in models/"
