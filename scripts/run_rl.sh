#!/usr/bin/env bash
# Stage 3: RLCD reinforcement learning of backbone + decision head.
# Single-stage launcher primitive (see scripts/README.md); workflows/analysis live beside it.
#
#   MODE=lora INIT=output/models/sft/best BASE=/hub/models/Qwen/Qwen3.5-4B bash scripts/run_rl.sh
#   MODE=full ALGO=grpo GROUP_SIZE=4 KL_W=0.2 SFT_W=0.5 INIT=output/models/sft/best bash scripts/run_rl.sh
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS=${GPUS:-0,1}
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
PYTHON=${PYTHON:-.venv/bin/python}
BASE=${BASE:-/hub/models/Qwen/Qwen3.5-4B}
DATA=${DATA:-/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet}
INIT=${INIT:-output/models/sft/best}
MODE=${MODE:-lora}
NAME=${NAME:-rl}
OUT=${OUT:-output/models/$NAME}
LOG_DIR=${LOG_DIR:-output/logs}
REWARD=${REWARD:-brier}
ALGO=${ALGO:-grpo}
GROUP_SIZE=${GROUP_SIZE:-4}
KL_W=${KL_W:-0.2}
SFT_W=${SFT_W:-0.5}
STEPS=${STEPS:-0}
EPOCHS=${EPOCHS:-0}
MAX_STEPS=${MAX_STEPS:-0}
BATCH=${BATCH:-64}
MICRO_TOKENS=${MICRO_TOKENS:-4096}
MAX_LEN=${MAX_LEN:-4096}
MAX_PIXELS=${MAX_PIXELS:-262144}
IMAGE_TOKENS=${IMAGE_TOKENS:-0}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LR=${LR:-0}
HEAD_LR=${HEAD_LR:-0}
PERM=${PERM:-0.5}
CLIP_GRAD=${CLIP_GRAD:-5}
EVAL_EVERY=${EVAL_EVERY:-100}
VAL_IMAGES=${VAL_IMAGES:-100}
VAL_N=${VAL_N:-300}
SAVE_STATE_EVERY=${SAVE_STATE_EVERY:-100}
MASTER_PORT=${MASTER_PORT:-29830}
SEED=${SEED:-0}
WORKERS=${WORKERS:-2}
RANDOM_ORDER=${RANDOM_ORDER:-1}
CPU_OFFLOAD=${CPU_OFFLOAD:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export USE_HUB_KERNELS=${USE_HUB_KERNELS:-0}

if [[ -z "$INIT" || ! -f "$INIT/head.pt" ]]; then
    echo "Init checkpoint not found: $INIT (run scripts/run_sft.sh first or set INIT)" >&2
    exit 2
fi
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
    --base "$BASE" --data "$DATA" --init "$INIT" --out "$OUT" --stage rl --mode "$MODE" \
    --reward "$REWARD" --algo "$ALGO" --group_size "$GROUP_SIZE" \
    --kl_w "$KL_W" --sft_w "$SFT_W" --perm "$PERM" \
    --clip_grad "$CLIP_GRAD" --lora_r "$LORA_R" --lora_alpha "$LORA_ALPHA" --lora_dropout "$LORA_DROPOUT" \
    --lr "$LR" --head_lr "$HEAD_LR" \
    --batch "$BATCH" --micro_tokens "$MICRO_TOKENS" --max_len "$MAX_LEN" \
    --max_pixels "$MAX_PIXELS" --image_tokens "$IMAGE_TOKENS" \
    --eval_every "$EVAL_EVERY" --val_images "$VAL_IMAGES" --val_n "$VAL_N" \
    --steps "$STEPS" --epochs "$EPOCHS" --max_steps "$MAX_STEPS" --seed "$SEED" --workers "$WORKERS" \
    --save_state_every "$SAVE_STATE_EVERY" \
    "${extra_args[@]}" "${resume_args[@]}" "$@" 2>&1 | tee -a "$LOG_DIR/$NAME.log"
