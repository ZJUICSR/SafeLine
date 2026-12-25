#!/usr/bin/env bash
# Stage 1: warmup training of the JEV decision head with a frozen multimodal backbone.
# Single-stage launcher primitive (see scripts/README.md); workflows/analysis live beside it.
#
#   BASE=/hub/models/Qwen/Qwen3.5-4B bash scripts/run_warmup.sh
#   BASE=/hub/models/google/gemma-4-E2B-it OUT=output/models/warmup-gemma4-e2b bash scripts/run_warmup.sh
#
# The warmup checkpoint (head.pt + safeline_meta.json) is used as --init for SFT
# and RL when only the head should be carried forward.
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS=${GPUS:-0,1}
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
PYTHON=${PYTHON:-.venv/bin/python}
BASE=${BASE:-/hub/models/Qwen/Qwen3.5-4B}
DATA=${DATA:-/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet}
NAME=${NAME:-warmup}
OUT=${OUT:-output/models/$NAME}
LOG_DIR=${LOG_DIR:-output/logs}
STEPS=${STEPS:-0}
EPOCHS=${EPOCHS:-0}
MAX_STEPS=${MAX_STEPS:-0}
BATCH=${BATCH:-64}
MICRO_TOKENS=${MICRO_TOKENS:-4096}
MAX_LEN=${MAX_LEN:-4096}
MAX_PIXELS=${MAX_PIXELS:-262144}
IMAGE_TOKENS=${IMAGE_TOKENS:-0}
HEAD_LR=${HEAD_LR:-2e-3}
PERM=${PERM:-0.5}
CLIP_GRAD=${CLIP_GRAD:-5}
EVAL_EVERY=${EVAL_EVERY:-100}
VAL_IMAGES=${VAL_IMAGES:-100}
VAL_N=${VAL_N:-300}
SAVE_STATE_EVERY=${SAVE_STATE_EVERY:-100}
MASTER_PORT=${MASTER_PORT:-29810}
SEED=${SEED:-0}
WORKERS=${WORKERS:-2}
RANDOM_ORDER=${RANDOM_ORDER:-1}
CPU_OFFLOAD=${CPU_OFFLOAD:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-0}

resume_args=()
if [[ "${RESUME:-0}" == "1" ]]; then
    if [[ ! -f "$OUT/state/meta.json" ]]; then
        echo "No resumable training state in $OUT/state" >&2
        exit 2
    fi
    resume_args=(--resume)
fi
extra_args=()
[[ "${RANDOM_ORDER}" == "1" ]] && extra_args+=(--random_order)
[[ "${NO_GC:-0}" == "1" ]] && extra_args+=(--no_gc)
[[ "$CPU_OFFLOAD" == "1" ]] && extra_args+=(--cpu_offload)
[[ "${SAVE_STEPS:-0}" == "1" ]] && extra_args+=(--save_steps)

mkdir -p "$OUT" "$LOG_DIR"
CUDA_VISIBLE_DEVICES=$GPUS PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$PYTHON" -m torch.distributed.run --nproc_per_node "$NPROC" --master_port "$MASTER_PORT" \
    -m safeline.train \
    --base "$BASE" --data "$DATA" --out "$OUT" --stage warmup --mode full \
    --head_lr "$HEAD_LR" --rps_w 0.5 --perm "$PERM" --clip_grad "$CLIP_GRAD" \
    --batch "$BATCH" --micro_tokens "$MICRO_TOKENS" --max_len "$MAX_LEN" \
    --max_pixels "$MAX_PIXELS" --image_tokens "$IMAGE_TOKENS" \
    --eval_every "$EVAL_EVERY" --val_images "$VAL_IMAGES" --val_n "$VAL_N" \
    --steps "$STEPS" --epochs "$EPOCHS" --max_steps "$MAX_STEPS" --seed "$SEED" --workers "$WORKERS" \
    --save_state_every "$SAVE_STATE_EVERY" \
    "${extra_args[@]}" "${resume_args[@]}" "$@" 2>&1 | tee -a "$LOG_DIR/$NAME.log"
