#!/usr/bin/env bash
# Qwen3.8-27B LoRA three-stage pipeline on GPUs 0,1 (headless, auto-chained):
#
#   0. prepare              strong random 8:2 train/test split of the parquet (seed 2030)
#   1. warmup  (1 epoch)  frozen backbone, train only the 43-slot decision head
#   2. sft     (2 epochs) LoRA r=32 on the backbone + decision-head distillation
#   3. analyze            small held-out validation report: warmup vs SFT
#   4. rl      (2 epochs) RLCD/GRPO LoRA continued from the SFT best checkpoint
#   5. report             base/warmup/SFT/RL comparison on the held-out test split
#
# Task-level orchestration (this file and bin/README.md) composes the
# single-stage primitives in scripts/; recipe values live here, torchrun wiring
# lives there. Every stage is skipped when its final checkpoint already exists,
# so a re-run resumes where the pipeline stopped. Checkpoints live under
# output/models, logs under output/logs. RL starts automatically after the SFT
# analysis (no manual confirmation).
#
# Usage:
#   bash bin/run_pipeline_27b.sh                 # full pipeline (NAME=27b)
#   SMOKE=1 NAME=27b-smoke bash bin/run_pipeline_27b.sh   # 3-step smoke run
#   BATCH_SFT=128 MICRO_SFT=6144 bash bin/run_pipeline_27b.sh  # tune via env
set -euo pipefail
cd "$(dirname "$0")/.."

# ----------------------------------------------------------------- configuration
GPUS=${GPUS:-0,1}
PYTHON=${PYTHON:-.venv/bin/python}
BASE=${BASE:-/hub/models/Qwen/Qwen3.8-27B}
LOG_DIR=${LOG_DIR:-output/logs}
MODEL_DIR=${MODEL_DIR:-output/models}
NAME=${NAME:-27b}

# Sequence budgets: 128 visual tokens/image keeps prompts short so a large
# global batch fits comfortably in the 2x96GB FSDP2 shards (smoke-measured).
MAX_LEN=${MAX_LEN:-4096}
MAX_PIXELS=${MAX_PIXELS:-131072}
IMAGE_TOKENS=${IMAGE_TOKENS:-128}
PERM=${PERM:-0.5}
CLIP_GRAD=${CLIP_GRAD:-5}
WORKERS=${WORKERS:-16}
# Keep the other user's serving process in mind: fail fast instead of OOM-ing.
CPU_OFFLOAD=${CPU_OFFLOAD:-0}

# Epochs per stage (task spec: warmup 1, sft 2, rl 2).
EPOCHS_WARMUP=${EPOCHS_WARMUP:-1}
EPOCHS_SFT=${EPOCHS_SFT:-2}
EPOCHS_RL=${EPOCHS_RL:-2}

# Data preparation: strong random 8:2 train/test split (default seed 2030),
# consumed by all three stages in fully random order.
SEED=${SEED:-2030}
SRC_DATA=${SRC_DATA:-/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet}
DATA_DIR=${DATA_DIR:-output/data}
TRAIN_RATIO=${TRAIN_RATIO:-0.8}
SPLIT_BY=${SPLIT_BY:-image}
DATA=${DATA:-$DATA_DIR/train.parquet}
TEST_DATA=${TEST_DATA:-$DATA_DIR/test.parquet}
RANDOM_ORDER=${RANDOM_ORDER:-1}   # 1 = fully random epoch order in every stage

# Per-stage batch / token budgets (calibrated by the SMOKE=1 run).
BATCH_WARMUP=${BATCH_WARMUP:-128}   # rows per optimizer step (2-GPU global)
MICRO_WARMUP=${MICRO_WARMUP:-8192}  # real-token budget per micro-batch per GPU
BATCH_SFT=${BATCH_SFT:-128}
MICRO_SFT=${MICRO_SFT:-6144}
BATCH_RL=${BATCH_RL:-128}           # GRPO: must be divisible by world*group_size
MICRO_RL=${MICRO_RL:-4096}

# LoRA + optimisation (sft/rl).
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LR=${LR:-1e-4}                      # backbone LoRA lr (SFT)
HEAD_LR=${HEAD_LR:-2e-4}            # decision-head lr (SFT/warmup uses 2e-3)
WARMUP_HEAD_LR=${WARMUP_HEAD_LR:-2e-3}
RL_LR=${RL_LR:-1e-5}                # backbone LoRA lr (RL)
RL_HEAD_LR=${RL_HEAD_LR:-2e-5}      # decision-head lr (RL)

# RL (RLCD) hyper-parameters.
ALGO=${ALGO:-grpo}
GROUP_SIZE=${GROUP_SIZE:-4}
REWARD=${REWARD:-brier}
KL_W=${KL_W:-0.2}
SFT_W=${SFT_W:-0.5}

# Validation set (image-disjoint; identical across stages because SEED is shared).
VAL_IMAGES=${VAL_IMAGES:-100}
VAL_N=${VAL_N:-300}
EVAL_EVERY=${EVAL_EVERY:-250}
SAVE_STATE_EVERY=${SAVE_STATE_EVERY:-250}
TEST_VAL_N=${TEST_VAL_N:-1000}   # rows sampled from the 8:2 test split for the final report

# Smoke mode: MAX_STEPS_SMOKE optimizer steps per stage, small validation, no skips.
MAX_STEPS=${MAX_STEPS:-0}
if [[ "${SMOKE:-0}" == "1" ]]; then
    MAX_STEPS=${MAX_STEPS_SMOKE:-3}
    EVAL_EVERY=${EVAL_EVERY_FORCE:-3}
    SAVE_STATE_EVERY=${SAVE_STATE_EVERY_FORCE:-3}
    VAL_N=${VAL_N_FORCE:-24}
fi

OUT_WARMUP="$MODEL_DIR/$NAME-warmup"
OUT_SFT="$MODEL_DIR/$NAME-sft"
OUT_RL="$MODEL_DIR/$NAME-rl"
mkdir -p "$OUT_WARMUP" "$OUT_SFT" "$OUT_RL" "$LOG_DIR"
PIPE_LOG="$LOG_DIR/$NAME-pipeline.log"

log() { echo "[pipeline] $(date '+%F %T') $*" | tee -a "$PIPE_LOG"; }

# Environment shared by every stage script.
common_env=(
    "GPUS=$GPUS" "PYTHON=$PYTHON" "BASE=$BASE" "DATA=$DATA" "LOG_DIR=$LOG_DIR"
    "MAX_LEN=$MAX_LEN" "MAX_PIXELS=$MAX_PIXELS" "IMAGE_TOKENS=$IMAGE_TOKENS"
    "PERM=$PERM" "CLIP_GRAD=$CLIP_GRAD" "SEED=$SEED" "WORKERS=$WORKERS"
    "RANDOM_ORDER=$RANDOM_ORDER"
    "MAX_STEPS=$MAX_STEPS" "EVAL_EVERY=$EVAL_EVERY" "VAL_IMAGES=$VAL_IMAGES"
    "VAL_N=$VAL_N" "SAVE_STATE_EVERY=$SAVE_STATE_EVERY" "RESUME=${RESUME:-0}"
    "LORA_R=$LORA_R" "LORA_ALPHA=$LORA_ALPHA" "LORA_DROPOUT=$LORA_DROPOUT"
    "CPU_OFFLOAD=$CPU_OFFLOAD"
)

# stage <name> <script> [EXTRA=VAR ...] — run one stage script with the common
# environment plus per-stage overrides; its output is mirrored into the
# pipeline log. Any stage failure aborts the pipeline.
stage() {
    local name=$1 script=$2
    shift 2
    log "=== stage '$name' starting (log: $LOG_DIR/$name.log) ==="
    if env "${common_env[@]}" "$@" NAME="$name" OUT="$MODEL_DIR/$name" \
        bash "scripts/$script" 2>&1 | tee -a "$PIPE_LOG"; then
        log "=== stage '$name' finished ==="
    else
        log "!!! stage '$name' FAILED (see $LOG_DIR/$name.log); pipeline stops"
        exit 1
    fi
}

# True when a stage's final checkpoint exists and we are not in smoke mode.
have() { [[ "${SMOKE:-0}" != "1" && -s "$1" ]]; }

log "base=$BASE"
log "src_data=$SRC_DATA split_by=$SPLIT_BY seed=$SEED ratio=$TRAIN_RATIO"
log "data=$DATA gpus=$GPUS epochs=warmup:$EPOCHS_WARMUP,sft:$EPOCHS_SFT,rl:$EPOCHS_RL max_steps=$MAX_STEPS random_order=$RANDOM_ORDER"

# ------------------------------------------------------------- 0) prepare data
# Strong random 8:2 train/test split (seed 2030). Idempotent unless FORCE_SPLIT=1.
mkdir -p "$DATA_DIR"
if [[ "${FORCE_SPLIT:-0}" == "1" || ! -s "$DATA" || ! -s "$TEST_DATA" ]]; then
    log "=== preparing train/test split ratio=$TRAIN_RATIO (by=$SPLIT_BY, seed=$SEED) ==="
    if ! "$PYTHON" bin/prepare_data.py --data "$SRC_DATA" --outdir "$DATA_DIR" \
            --seed "$SEED" --train_ratio "$TRAIN_RATIO" --by "$SPLIT_BY" 2>&1 | tee -a "$PIPE_LOG"; then
        log "!!! prepare_data FAILED; pipeline stops"
        exit 1
    fi
else
    log "skip prepare: split already present in $DATA_DIR (FORCE_SPLIT=1 to redo)"
fi

# --------------------------------------------------------------------- 1) warmup
if have "$OUT_WARMUP/last/head.pt"; then
    log "skip warmup: checkpoint exists in $OUT_WARMUP/last"
else
    stage "$NAME-warmup" run_warmup.sh \
        EPOCHS="$EPOCHS_WARMUP" BATCH="$BATCH_WARMUP" MICRO_TOKENS="$MICRO_WARMUP" \
        HEAD_LR="$WARMUP_HEAD_LR"
fi

# ------------------------------------------------------------------------ 2) sft
if have "$OUT_SFT/last/adapter_model.safetensors"; then
    log "skip sft: checkpoint exists in $OUT_SFT/last"
else
    stage "$NAME-sft" run_sft.sh \
        MODE=lora INIT="$OUT_WARMUP/best" EPOCHS="$EPOCHS_SFT" BATCH="$BATCH_SFT" \
        MICRO_TOKENS="$MICRO_SFT" LR="$LR" HEAD_LR="$HEAD_LR"
fi

# --------------------------------------------------------------------- 3) analyse
# Small held-out validation comparison (base / warmup head / SFT LoRA). Informational:
# the RL stage always proceeds automatically afterwards. Set ANALYZE=0 to skip.
if [[ "${ANALYZE:-1}" == "1" ]]; then
log "=== SFT validation analysis (auto, then RL continues) ==="
if CUDA_VISIBLE_DEVICES="${ANALYZE_GPU:-1}" "$PYTHON" bin/analyze_sft.py \
        --base "$BASE" --data "$DATA" \
        --warmup "$OUT_WARMUP/best" --sft "$OUT_SFT/best" \
        --val_images "$VAL_IMAGES" --val_n "$VAL_N" --seed "$SEED" \
        --lora_r "$LORA_R" --lora_alpha "$LORA_ALPHA" --lora_dropout "$LORA_DROPOUT" \
        --report "$LOG_DIR/$NAME-sft-analysis.md" 2>&1 | tee -a "$PIPE_LOG"; then
    log "=== SFT validation analysis done ==="
else
    log "warning: SFT analysis failed (pipeline continues into RL)"
fi
else
    log "=== SFT validation analysis skipped (ANALYZE=0) ==="
fi

# ------------------------------------------------------------------------- 4) rl
if have "$OUT_RL/last/adapter_model.safetensors"; then
    log "skip rl: checkpoint exists in $OUT_RL/last"
else
    stage "$NAME-rl" run_rl.sh \
        MODE=lora INIT="$OUT_SFT/best" EPOCHS="$EPOCHS_RL" BATCH="$BATCH_RL" \
        MICRO_TOKENS="$MICRO_RL" LR="$RL_LR" HEAD_LR="$RL_HEAD_LR" \
        ALGO="$ALGO" GROUP_SIZE="$GROUP_SIZE" REWARD="$REWARD" \
        KL_W="$KL_W" SFT_W="$SFT_W"
fi

# ----------------------------------------------------------------- 5) test report
# Final held-out test-set comparison (base/warmup/sft/rl) on the 8:2 test split.
if [[ "${EVAL_TEST:-1}" == "1" ]]; then
    log "=== final test-split report ($TEST_DATA, $TEST_VAL_N rows) ==="
    if CUDA_VISIBLE_DEVICES="${ANALYZE_GPU:-1}" "$PYTHON" bin/analyze_sft.py \
            --base "$BASE" --data "$DATA" --test_data "$TEST_DATA" \
            --warmup "$OUT_WARMUP/best" --sft "$OUT_SFT/best" --rl "$OUT_RL/best" \
            --val_n "$TEST_VAL_N" --seed "$SEED" \
            --lora_r "$LORA_R" --lora_alpha "$LORA_ALPHA" --lora_dropout "$LORA_DROPOUT" \
            --report "$LOG_DIR/$NAME-test-report.md" 2>&1 | tee -a "$PIPE_LOG"; then
        log "=== test report written to $LOG_DIR/$NAME-test-report.md ==="
    else
        log "warning: test-set report failed (checkpoints remain in $MODEL_DIR)"
    fi
fi

log "pipeline complete: warmup=$OUT_WARMUP sft=$OUT_SFT rl=$OUT_RL"
echo "DONE" >> "$PIPE_LOG"
