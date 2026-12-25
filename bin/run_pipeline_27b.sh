#!/usr/bin/env bash
# Three-stage LoRA training pipeline: prepare data -> warmup -> sft ->
# (validation analysis) -> rl -> (held-out test report).
#
# Design rules (see bin/README.md):
#   * the backbone model is NEVER hard-coded: pass it with --base (or BASE=...);
#   * stages can be selected individually: --stages warmup | sft | rl | all or a
#     comma-separated subset (default: all three, fully chained);
#   * bin/prepare_data.py runs unconditionally before any training stage
#     (deterministic for a fixed seed, so re-running is safe and self-healing);
#   * stage execution is delegated to the single-stage primitives in scripts/.
#
# Usage:
#   bash bin/run_pipeline_27b.sh --base /hub/models/Qwen/Qwen3.8-27B
#   bash bin/run_pipeline_27b.sh --base $BASE --stages warmup
#   bash bin/run_pipeline_27b.sh --base $BASE --stages sft,rl --name 27b
#   SMOKE=1 bash bin/run_pipeline_27b.sh --base /hub/models/Qwen/Qwen3.5-4B \
#       --stages warmup --name smoke4b
#
# CLI options: --base PATH (required) | --data SRC_PARQUET | --stages LIST |
#              --name NAME | --seed N | --train-ratio R | --split-by image|row | -h
# All tuning knobs remain environment variables (configuration block below).
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

# ----------------------------------------------------------------- configuration
GPUS=${GPUS:-0,1}
PYTHON=${PYTHON:-.venv/bin/python}
BASE=${BASE:-}                                # REQUIRED: no default on purpose
STAGES=${STAGES:-warmup,sft,rl}
SEED=${SEED:-2030}
SRC_DATA=${SRC_DATA:-/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet}
DATA_DIR=${DATA_DIR:-output/data}
TRAIN_RATIO=${TRAIN_RATIO:-0.8}
SPLIT_BY=${SPLIT_BY:-image}
TEST_DATA=${TEST_DATA:-$DATA_DIR/test.parquet}
DATA=${DATA:-$DATA_DIR/train.parquet}   # stage scripts always consume the prepared split
RANDOM_ORDER=${RANDOM_ORDER:-1}               # 1 = fully random epoch order in every stage
LOG_DIR=${LOG_DIR:-output/logs}
MODEL_DIR=${MODEL_DIR:-output/models}
NAME=${NAME:-}                                # default: lowercase basename of --base
MASTER_PORT_BASE=${MASTER_PORT_BASE:-29840}   # +0 warmup, +1 sft, +2 rl

# Sequence budgets: 128 visual tokens/image keeps prompts short so a large
# global batch fits comfortably in 2x96GB FSDP2 shards (calibration-measured;
# larger batches do not raise row throughput on this box — see CHANGE.md).
MAX_LEN=${MAX_LEN:-4096}
MAX_PIXELS=${MAX_PIXELS:-131072}
IMAGE_TOKENS=${IMAGE_TOKENS:-128}
PERM=${PERM:-0.5}
CLIP_GRAD=${CLIP_GRAD:-5}
WORKERS=${WORKERS:-16}
CPU_OFFLOAD=${CPU_OFFLOAD:-0}

# Epochs per stage (task spec: warmup 1, sft 2, rl 2).
EPOCHS_WARMUP=${EPOCHS_WARMUP:-1}
EPOCHS_SFT=${EPOCHS_SFT:-2}
EPOCHS_RL=${EPOCHS_RL:-2}

# Per-stage batch / token budgets.
BATCH_WARMUP=${BATCH_WARMUP:-128}             # rows per optimizer step (2-GPU global)
MICRO_WARMUP=${MICRO_WARMUP:-8192}            # real-token budget per micro-batch per GPU
BATCH_SFT=${BATCH_SFT:-128}
MICRO_SFT=${MICRO_SFT:-6144}
BATCH_RL=${BATCH_RL:-128}                     # GRPO: divisible by world*group_size
MICRO_RL=${MICRO_RL:-4096}

# LoRA + optimisation (sft/rl).
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
LR=${LR:-1e-4}                                # backbone LoRA lr (SFT)
HEAD_LR=${HEAD_LR:-2e-4}                      # decision-head lr (SFT)
WARMUP_HEAD_LR=${WARMUP_HEAD_LR:-2e-3}
RL_LR=${RL_LR:-1e-5}                          # backbone LoRA lr (RL)
RL_HEAD_LR=${RL_HEAD_LR:-2e-5}                # decision-head lr (RL)

# RL (RLCD) hyper-parameters.
ALGO=${ALGO:-grpo}
GROUP_SIZE=${GROUP_SIZE:-4}
REWARD=${REWARD:-brier}
KL_W=${KL_W:-0.2}
SFT_W=${SFT_W:-0.5}

# Validation (in-loop, image-disjoint) and final test-report sizes.
VAL_IMAGES=${VAL_IMAGES:-100}
VAL_N=${VAL_N:-300}
EVAL_EVERY=${EVAL_EVERY:-250}
SAVE_STATE_EVERY=${SAVE_STATE_EVERY:-250}
TEST_VAL_N=${TEST_VAL_N:-1000}

# Smoke mode: few steps per stage, small validation, no checkpoint skips.
MAX_STEPS=${MAX_STEPS:-0}
if [[ "${SMOKE:-0}" == "1" ]]; then
    MAX_STEPS=${MAX_STEPS_SMOKE:-3}
    EVAL_EVERY=${EVAL_EVERY_FORCE:-3}
    SAVE_STATE_EVERY=${SAVE_STATE_EVERY_FORCE:-3}
    VAL_N=${VAL_N_FORCE:-24}
fi

# --------------------------------------------------------------- CLI overrides
while [[ $# -gt 0 ]]; do
    case "$1" in
        --base)         BASE=${2:?--base needs a value}; shift 2;;
        --data)         SRC_DATA=${2:?--data needs a value}; shift 2;;
        --stages)       STAGES=${2:?--stages needs a value}; shift 2;;
        --name)         NAME=${2:?--name needs a value}; shift 2;;
        --seed)         SEED=${2:?--seed needs a value}; shift 2;;
        --train-ratio)  TRAIN_RATIO=${2:?--train-ratio needs a value}; shift 2;;
        --split-by)     SPLIT_BY=${2:?--split-by needs a value}; shift 2;;
        -h|--help)      usage 0;;
        *) echo "unknown argument: $1" >&2; usage 2;;
    esac
done
if [[ -z "$BASE" ]]; then
    echo "error: --base (backbone model directory) is required; nothing is hard-coded" >&2
    usage 2
fi
STAGES=${STAGES// /}
[[ "$STAGES" == "all" ]] && STAGES=warmup,sft,rl
IFS=',' read -ra STAGE_LIST <<< "$STAGES"
for s in "${STAGE_LIST[@]}"; do
    case "$s" in
        warmup|sft|rl) ;;
        *) echo "error: --stages accepts warmup|sft|rl|all (got '$s')" >&2; exit 2;;
    esac
done
want() { [[ ",$STAGES," == *",$1,"* ]]; }

[[ -n "$NAME" ]] || NAME=$(basename "$BASE" | tr '[:upper:]' '[:lower:]')
OUT_WARMUP="$MODEL_DIR/$NAME-warmup"
OUT_SFT="$MODEL_DIR/$NAME-sft"
OUT_RL="$MODEL_DIR/$NAME-rl"
PIPE_LOG="$LOG_DIR/$NAME-pipeline.log"
mkdir -p "$MODEL_DIR" "$LOG_DIR" "$DATA_DIR"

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

# stage <name> <script> <port_offset> [EXTRA=VAR ...] — run one primitive with
# the common environment plus per-stage overrides; output is mirrored into the
# pipeline log. Any stage failure aborts the pipeline.
stage() {
    local name=$1 script=$2 port_offset=$3
    shift 3
    log "=== stage '$name' starting (log: $LOG_DIR/$name.log) ==="
    if env "${common_env[@]}" "MASTER_PORT=$((MASTER_PORT_BASE + port_offset))" \
        "$@" NAME="$name" OUT="$MODEL_DIR/$name" bash "scripts/$script" 2>&1 | tee -a "$PIPE_LOG"; then
        log "=== stage '$name' finished ==="
    else
        log "!!! stage '$name' FAILED (see $LOG_DIR/$name.log); pipeline stops"
        exit 1
    fi
}

# True when a stage's final checkpoint exists and we are not in smoke mode.
have() { [[ "${SMOKE:-0}" != "1" && -s "$1" ]]; }

log "base=$BASE name=$NAME stages=$STAGES"
log "src_data=$SRC_DATA split_by=$SPLIT_BY seed=$SEED ratio=$TRAIN_RATIO"
log "gpus=$GPUS epochs=warmup:$EPOCHS_WARMUP,sft:$EPOCHS_SFT,rl:$EPOCHS_RL max_steps=$MAX_STEPS random_order=$RANDOM_ORDER"

# ------------------------------------------------- 0) prepare data (always run)
# bin/prepare_data.py is deterministic for a given (source, seed, ratio, mode),
# so unconditional execution both enforces the protocol and self-heals a
# missing/corrupted split. It writes atomically (tmp + rename).
log "=== preparing train/test split (by=$SPLIT_BY, seed=$SEED, ratio=$TRAIN_RATIO) ==="
if ! "$PYTHON" bin/prepare_data.py --data "$SRC_DATA" --outdir "$DATA_DIR" \
        --seed "$SEED" --train_ratio "$TRAIN_RATIO" --by "$SPLIT_BY" 2>&1 | tee -a "$PIPE_LOG"; then
    log "!!! prepare_data FAILED; pipeline stops"
    exit 1
fi
log "=== data ready: $DATA (+ $TEST_DATA) ==="

# --------------------------------------------------------------------- 1) warmup
if want warmup; then
    if have "$OUT_WARMUP/last/head.pt"; then
        log "skip warmup: checkpoint exists in $OUT_WARMUP/last"
    else
        stage "$NAME-warmup" run_warmup.sh 0 \
            EPOCHS="$EPOCHS_WARMUP" BATCH="$BATCH_WARMUP" MICRO_TOKENS="$MICRO_WARMUP" \
            HEAD_LR="$WARMUP_HEAD_LR"
    fi
else
    log "skip warmup: not selected in --stages"
fi

# ------------------------------------------------------------------------ 2) sft
if want sft; then
    if have "$OUT_SFT/last/adapter_model.safetensors"; then
        log "skip sft: checkpoint exists in $OUT_SFT/last"
    else
        stage "$NAME-sft" run_sft.sh 1 \
            MODE=lora INIT="$OUT_WARMUP/best" EPOCHS="$EPOCHS_SFT" BATCH="$BATCH_SFT" \
            MICRO_TOKENS="$MICRO_SFT" LR="$LR" HEAD_LR="$HEAD_LR"
    fi
else
    log "skip sft: not selected in --stages"
fi

# --------------------------------------------------------------------- 3) analyse
# Base/warmup/SFT comparison on the shared held-out split. Informational: RL
# proceeds automatically. Runs only when the sft->rl hand-off is in scope.
if want sft && want rl && [[ "${ANALYZE:-1}" == "1" ]]; then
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
elif want rl; then
    log "=== SFT validation analysis skipped (sft stage not selected) ==="
fi

# ------------------------------------------------------------------------- 4) rl
if want rl; then
    if have "$OUT_RL/last/adapter_model.safetensors"; then
        log "skip rl: checkpoint exists in $OUT_RL/last"
    else
        stage "$NAME-rl" run_rl.sh 2 \
            MODE=lora INIT="$OUT_SFT/best" EPOCHS="$EPOCHS_RL" BATCH="$BATCH_RL" \
            MICRO_TOKENS="$MICRO_RL" LR="$RL_LR" HEAD_LR="$RL_HEAD_LR" \
            ALGO="$ALGO" GROUP_SIZE="$GROUP_SIZE" REWARD="$REWARD" \
            KL_W="$KL_W" SFT_W="$SFT_W"
    fi
else
    log "skip rl: not selected in --stages"
fi

# ----------------------------------------------------------------- 5) test report
# Final held-out test-split comparison (base/warmup/sft/rl).
if want rl && [[ "${EVAL_TEST:-1}" == "1" ]]; then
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

log "pipeline complete (stages=$STAGES): warmup=$OUT_WARMUP sft=$OUT_SFT rl=$OUT_RL"
echo "DONE" >> "$PIPE_LOG"
