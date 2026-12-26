#!/usr/bin/env bash
# Start the sherpa_voice HTTP service. Extra args pass through, e.g.
#   sherpa_voice/run_service.sh --port 9000
# Env config: see sherpa_voice/.env.example (token, host, registry, ...).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -x .venv/bin/python ]; then
  exec .venv/bin/python -m sherpa_voice.service "$@"
else
  echo ".venv not found; sherpa-onnx must be installed" >&2
  exec python3 -m sherpa_voice.service "$@"
fi
