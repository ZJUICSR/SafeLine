#!/usr/bin/env bash
# Deploy a safeline checkpoint as a System One inference server.
#
#   GPUS=0 BASE=/hub/models/google/gemma-4-12B-it \
#     CKPT=output/models/gemma-4-12b-sft/best \
#     NAME=gemma-4-12b-jev bash scripts/serve.sh
#
# The server listens on HOST:PORT (default 0.0.0.0:20190) and exposes
# POST /v1/systemone and GET /health.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-.venv/bin/python}
BASE=${BASE:-/hub/models/google/gemma-4-12B-it}
CKPT=${CKPT:-output/models/gemma-4-12b-sft/best}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-20190}
GPU=${GPU:-0}
NAME=${NAME:-gemma-4-12b-jev}
IMAGE_TOKENS=${IMAGE_TOKENS:-70}
MAX_PIXELS=${MAX_PIXELS:-262144}
MAX_LEN=${MAX_LEN:-4096}
MAX_IMAGES=${MAX_IMAGES:-4}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LOG_DIR=${LOG_DIR:-output/logs}

if [[ ! -f "$CKPT/head.pt" ]]; then
    echo "Checkpoint $CKPT is missing head.pt" >&2
    exit 2
fi
mkdir -p "$LOG_DIR"
CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} \
"$PYTHON" -m safeline.serve \
    --base "$BASE" \
    --ckpt "$CKPT" \
    --host "$HOST" \
    --port "$PORT" \
    --name "$NAME" \
    --image_tokens "$IMAGE_TOKENS" \
    --max_pixels "$MAX_PIXELS" \
    --max_len "$MAX_LEN" \
    --max_images "$MAX_IMAGES" \
    --lora_r "$LORA_R" \
    --lora_alpha "$LORA_ALPHA" \
    --lora_dropout "$LORA_DROPOUT" \
    "$@" 2>&1 | tee -a "$LOG_DIR/serve-$PORT.log"
