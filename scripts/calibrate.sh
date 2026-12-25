#!/usr/bin/env bash
# Generic throughput/memory calibration for scripts/run_pipeline.sh (2 steps per
# config). The backbone is passed with --base (no model is hard-coded); INIT
# checkpoints default to the <name>-warmup/-sft pipeline outputs.
#
#   bash scripts/calibrate.sh --base /path/to/model --name myrun
#   INIT_SFT=/path/to/other/sft/best bash scripts/calibrate.sh --base $BASE
#
# Baseline being compared against (measured on 2x96GB with the LoRA recipe):
# warmup 128/8192 = 6.1 s/step, sft 128/6144 = 19.5 s/step, rl 128/4096 =
# 83 s/step; enlarged batches did NOT improve row throughput (cross-GPU FSDP
# all-gather bound).
set -uo pipefail
cd "$(dirname "$0")/.."

BASE=${BASE:-}
NAME=${NAME:-cal}
DATA=${DATA:-/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --base) BASE=${2:?--base needs a value}; shift 2;;
        --name) NAME=${2:?--name needs a value}; shift 2;;
        --data) DATA=${2:?--data needs a value}; shift 2;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
        *) echo "unknown argument: $1" >&2; exit 2;;
    esac
done
[[ -n "$BASE" ]] || { echo "error: --base (backbone model directory) is required" >&2; exit 2; }

OUTBASE=output/models/$NAME
INIT_WARMUP=${INIT_WARMUP:-output/models/$NAME-warmup/best}
INIT_SFT=${INIT_SFT:-output/models/$NAME-sft/best}

time_stage() {  # time_stage <stage> <batch> <micro> [extra env...]
    local stage=$1 batch=$2 micro=$3
    shift 3
    local out="$OUTBASE/$stage-b$batch-m$micro"
    mkdir -p "$out"
    echo "### $stage batch=$batch micro=$micro $*"
    env GPUS="${GPUS:-0,1}" BASE="$BASE" DATA="$DATA" OUT="$out" NAME="$NAME-$stage" \
        LOG_DIR="${LOG_DIR:-output/logs}" BATCH="$batch" MICRO_TOKENS="$micro" \
        MAX_STEPS=2 STEPS=2 EPOCHS=0 EVAL_EVERY=2 VAL_N=24 WORKERS="${WORKERS:-16}" \
        SAVE_STATE_EVERY=0 RESUME=0 MASTER_PORT="${MP:-29847}" RANDOM_ORDER=0 "$@" \
        bash "scripts/run_${stage}.sh" 2>&1 | grep -E "^step|done;|mem [0-9]" | tail -4
}

# Warmup (frozen backbone): larger global batch + bigger token budget.
time_stage warmup 256 12288 HEAD_LR="${WARMUP_HEAD_LR:-2e-3}"
# SFT LoRA: larger batch, more tokens per micro-batch.
time_stage sft 256 8192 MODE=lora INIT="$INIT_WARMUP" LR="${LR:-1e-4}" HEAD_LR="${HEAD_LR:-2e-4}"
# RL GRPO: bigger token budget keeps group units in fewer micro-batches.
time_stage rl 256 8192 MODE=lora INIT="$INIT_SFT" ALGO=grpo GROUP_SIZE=4 KL_W=0.2 SFT_W=0.5
