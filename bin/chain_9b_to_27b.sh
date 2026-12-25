#!/usr/bin/env bash
# Legacy chained recipe: Qwen3.5-9B (warmup -> SFT -> RL) followed by
# Qwen3.8-27B (warmup -> SFT -> RL) on the same GPUs.
#
# Task-level orchestration lives under bin/ (see bin/README.md); single-stage
# launchers stay in scripts/. For the current data protocol (8:2 split, seed
# 2030, random epoch order) prefer bin/run_pipeline_27b.sh; this script predates
# that protocol and is kept only to reproduce the original 9B->27B runs.
#
# CPU-offload analysis (measured on 2x96GB GPUs):
#   - Qwen3.8-27B LoRA r=32 has 249.5M trainable parameters; FSDP2-sharded bf16 base
#     is ~25.8 GB/GPU for 2 ranks.
#   - Smoke runs peak at ~34 GB/GPU for SFT and ~64 GB/GPU for RL (with frozen
#     reference model), below the 95 GB per-GPU capacity, so --cpu_offload is NOT
#     required. The script still checks free GPU memory before starting 27B and
#     skips it if the available memory is insufficient.
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS=${GPUS:-0,1}
BASE_27B=${BASE_27B:-/hub/models/Qwen/Qwen3.8-27B}
DATA=${DATA:-/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet}
LOG_DIR=${LOG_DIR:-output/logs}
PYTHON=${PYTHON:-.venv/bin/python}
NEED_FREE_MB=${NEED_FREE_MB:-72000}

mkdir -p "$LOG_DIR"

run_stage() {
    local name=$1; shift
    echo "[chain] $(date '+%F %T') starting $name -> $LOG_DIR/$name.log"
    "$@" 2>&1 | tee -a "$LOG_DIR/$name.log"
}

wait_for_file() {
    local path=$1; local pattern=$2
    echo "[chain] $(date '+%F %T') waiting for $path (no running $pattern)"
    while true; do
        if [[ -f "$path" ]] && ! pgrep -f "$pattern" >/dev/null 2>&1; then
            return 0
        fi
        sleep 60
    done
}

# 1) Qwen3.5-9B warmup (1 epoch) -> SFT (2 epochs, LoRA r=32).
if [[ ! -f output/models/qwen3.5-9b-warmup/last/head.pt ]]; then
    run_stage qwen3.5-9b-warmup env GPUS="$GPUS" BASE=/hub/models/Qwen/Qwen3.5-9B DATA="$DATA" \
        NAME=qwen3.5-9b-warmup OUT=output/models/qwen3.5-9b-warmup \
        BATCH=128 MICRO_TOKENS=8192 MAX_LEN=4096 MAX_PIXELS=131072 IMAGE_TOKENS=128 EPOCHS=1 \
        EVAL_EVERY=500 VAL_IMAGES=100 VAL_N=300 HEAD_LR=2e-3 SAVE_STATE_EVERY=500 WORKERS=16 \
        bash scripts/run_warmup.sh
fi
if [[ ! -f output/models/qwen3.5-9b-sft/last/head.pt ]]; then
    run_stage qwen3.5-9b-sft env GPUS="$GPUS" BASE=/hub/models/Qwen/Qwen3.5-9B DATA="$DATA" MODE=lora \
        INIT=output/models/qwen3.5-9b-warmup/best NAME=qwen3.5-9b-sft OUT=output/models/qwen3.5-9b-sft \
        BATCH=128 MICRO_TOKENS=4096 MAX_LEN=4096 MAX_PIXELS=131072 IMAGE_TOKENS=128 EPOCHS=2 \
        LR=1e-4 HEAD_LR=2e-4 EVAL_EVERY=500 VAL_IMAGES=100 VAL_N=300 SAVE_STATE_EVERY=500 WORKERS=16 \
        bash scripts/run_sft.sh
fi

# 2) Qwen3.5-9B RLCD (3 epochs by default, LoRA r=32)
if [[ ! -f output/models/qwen3.5-9b-rl/last/head.pt ]]; then
    run_stage qwen3.5-9b-rl env GPUS="$GPUS" BASE=/hub/models/Qwen/Qwen3.5-9B DATA="$DATA" \
        MODE=lora INIT=output/models/qwen3.5-9b-sft/best \
        NAME=qwen3.5-9b-rl OUT=output/models/qwen3.5-9b-rl \
        BATCH=128 MICRO_TOKENS=4096 MAX_LEN=4096 MAX_PIXELS=131072 IMAGE_TOKENS=128 EPOCHS=3 \
        LR=1e-5 HEAD_LR=2e-5 ALGO=grpo GROUP_SIZE=4 REWARD=brier KL_W=0.2 SFT_W=0.5 \
        EVAL_EVERY=500 VAL_IMAGES=100 VAL_N=300 SAVE_STATE_EVERY=500 WORKERS=16 \
        bash scripts/run_rl.sh
fi

# 3) Wait for any remaining 9B trainer to exit, then check free GPU memory.
while pgrep -f "safeline.train.*Qwen3.5-9B" >/dev/null 2>&1; do sleep 15; done
free_mb=$("$PYTHON" - <<'PY'
import torch
free, total = torch.cuda.mem_get_info(0)
print(int(free / 1024 / 1024))
PY
)
if (( free_mb < NEED_FREE_MB )); then
    echo "[chain] only ${free_mb}MB free on GPU0 (< ${NEED_FREE_MB}MB); skipping Qwen3.8-27B (CPU offload required)" >&2
    exit 3
fi

# 4) Qwen3.8-27B warmup (1 epoch) -> SFT (2 epochs, LoRA r=32) -> RL (3 epochs, LoRA r=32)
run_stage qwen3.8-27b-warmup env GPUS="$GPUS" BASE="$BASE_27B" DATA="$DATA" \
    NAME=qwen3.8-27b-warmup OUT=output/models/qwen3.8-27b-warmup \
    BATCH=64 MICRO_TOKENS=4096 MAX_LEN=4096 MAX_PIXELS=131072 IMAGE_TOKENS=128 EPOCHS=1 \
    EVAL_EVERY=250 VAL_IMAGES=100 VAL_N=300 HEAD_LR=2e-3 SAVE_STATE_EVERY=250 WORKERS=16 \
    bash scripts/run_warmup.sh

run_stage qwen3.8-27b-sft env GPUS="$GPUS" BASE="$BASE_27B" DATA="$DATA" MODE=lora \
    INIT=output/models/qwen3.8-27b-warmup/best NAME=qwen3.8-27b-sft OUT=output/models/qwen3.8-27b-sft \
    BATCH=64 MICRO_TOKENS=4096 MAX_LEN=4096 MAX_PIXELS=131072 IMAGE_TOKENS=128 EPOCHS=2 \
    LR=1e-4 HEAD_LR=2e-4 EVAL_EVERY=500 VAL_IMAGES=100 VAL_N=300 SAVE_STATE_EVERY=500 WORKERS=16 \
    bash scripts/run_sft.sh

run_stage qwen3.8-27b-rl env GPUS="$GPUS" BASE="$BASE_27B" DATA="$DATA" MODE=lora \
    INIT=output/models/qwen3.8-27b-sft/best NAME=qwen3.8-27b-rl OUT=output/models/qwen3.8-27b-rl \
    BATCH=64 MICRO_TOKENS=4096 MAX_LEN=4096 MAX_PIXELS=131072 IMAGE_TOKENS=128 EPOCHS=3 \
    LR=1e-5 HEAD_LR=2e-5 ALGO=grpo GROUP_SIZE=4 REWARD=brier KL_W=0.2 SFT_W=0.5 \
    EVAL_EVERY=500 VAL_IMAGES=100 VAL_N=300 SAVE_STATE_EVERY=500 WORKERS=16 \
    bash scripts/run_rl.sh
