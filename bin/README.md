# `bin/` — task-level runnable entry points and orchestration

Concrete experiment workflows for this deployment: dataset preparation,
multi-stage pipelines, validation/analysis and calibration. Scripts here own
recipe decisions (epoch counts, batch sizes, hyper-parameters, stage hand-off)
and **compose the primitives from [`scripts/`](../scripts/)** rather than
re-implementing them.

| Entry | Kind | What it does |
|---|---|---|
| `run_pipeline_27b.sh` | orchestrator | full LoRA recipe: prepare split → warmup(1) → SFT(2, LoRA) → analysis → RL(2) → test report, GPUs 0,1, unattended. **`--base` is mandatory (no model is hard-coded)**; `--stages warmup\|sft\|rl\|all` runs subsets; `bin/prepare_data.py` always executes before training |
| `chain_9b_to_27b.sh` | orchestrator | legacy 9B→27B chained recipe (kept for reference; superseded by `run_pipeline_27b.sh` for the current data protocol) |
| `prepare_data.py` | data tool | strong random 8:2 train/test split (seed 2030) with manifest; atomic tmp+rename writes so re-runs are safe |
| `analyze_sft.py` | analysis tool | subprocess-per-checkpoint base/warmup/SFT/RL comparison report |
| `calibrate_27b.sh` | calibration tool | two-step throughput/memory sweep that picked the pipeline defaults |

`run_pipeline_27b.sh` CLI: `--base PATH` (required), `--data SRC_PARQUET`,
`--stages LIST`, `--name NAME`, `--seed N`, `--train-ratio R`, `--split-by image|row`,
`-h`. Example: `bash bin/run_pipeline_27b.sh --base /hub/models/Qwen/Qwen3.8-27B --stages sft,rl`.

Conventions for scripts in this directory:

- one entry = one user-facing task, runnable headless from the repo root;
- recipes may hard-code calibrated values but must stay overridable through
  environment variables;
- outputs follow the project layout: checkpoints `output/models/`, logs
  `output/logs/`, prepared data `output/data/`;
- stage execution is delegated to `scripts/run_*.sh`; do not duplicate their
  torchrun wiring here.
