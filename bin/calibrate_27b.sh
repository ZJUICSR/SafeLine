#!/usr/bin/env bash
# Throughput/memory calibration for the 27B pipeline (2 steps per config).
# Compares larger batches / micro-token budgets against the smoke baseline
# (warmup 128/8192: 6.1 s/step, sft 128/6144: 19.5 s/step, rl 128/4096: 83 s/step).
set -uo pipefail
cd "$(dirname "$0")/.."

DATA=/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet
BASE=/hub/models/Qwen/Qwen3.8-27B
OUTBASE=output/models/cal

time_stage() {  # time_stage <stage> <batch> <micro> [extra env...]
    local stage=$1 batch=$2 micro=$3
    shift 3
    local out="$OUTBASE/$stage-b$batch-m$micro"
    mkdir -p "$out"
    echo "### $stage batch=$batch micro=$micro $*"
    env GPUS=0,1 BASE="$BASE" DATA="$DATA" OUT="$out" NAME=cal-$stage \
        LOG_DIR=output/logs BATCH="$batch" MICRO_TOKENS="$micro" \
        MAX_STEPS=2 STEPS=2 EPOCHS=0 EVAL_EVERY=2 VAL_N=24 WORKERS="${WORKERS:-16}" \
        SAVE_STATE_EVERY=0 RESUME=0 MASTER_PORT="${MP:-29847}" "$@" \
        bash "scripts/run_${stage}.sh" 2>&1 | grep -E "^step|done;|mem [0-9]" | tail -4
}

# Warmup (frozen backbone): larger global batch + bigger token budget.
time_stage warmup 256 12288 HEAD_LR=2e-3
# SFT LoRA: larger batch, more tokens per micro-batch (fewer, fuller micro-batches).
time_stage sft 256 8192 MODE=lora INIT=output/models/27b-smoke-warmup/best LR=1e-4 HEAD_LR=2e-4
# RL GRPO: bigger token budget keeps group units in fewer micro-batches; batch stays 8-divisible.
time_stage rl 256 8192 MODE=lora INIT=output/models/27b-smoke-sft/best ALGO=grpo GROUP_SIZE=4 KL_W=0.2 SFT_W=0.5
