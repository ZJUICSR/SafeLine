# `bin/` — task-level runnable entry points and orchestration

Concrete experiment workflows for this deployment: dataset preparation,
multi-stage pipelines, validation/analysis and calibration. Scripts here own
recipe decisions (epoch counts, batch sizes, hyper-parameters, stage hand-off)
and **compose the primitives from [`scripts/`](../scripts/)** rather than
re-implementing them.

| Entry | Kind | What it does |
|---|---|---|
| `run_pipeline_27b.sh` | orchestrator | full Qwen3.8-27B recipe: prepare split → warmup(1) → SFT(2, LoRA) → analysis → RL(2) → test report, GPUs 0,1, unattended |
| `chain_9b_to_27b.sh` | orchestrator | legacy 9B→27B chained recipe (kept for reference; superseded by `run_pipeline_27b.sh` for the current data protocol) |
| `prepare_data.py` | data tool | strong random 8:2 train/test split (seed 2030) with manifest |
| `analyze_sft.py` | analysis tool | subprocess-per-checkpoint base/warmup/SFT/RL comparison report |
| `calibrate_27b.sh` | calibration tool | two-step throughput/memory sweep that picked the pipeline defaults |

Conventions for scripts in this directory:

- one entry = one user-facing task, runnable headless from the repo root;
- recipes may hard-code calibrated values but must stay overridable through
  environment variables;
- outputs follow the project layout: checkpoints `output/models/`, logs
  `output/logs/`, prepared data `output/data/`;
- stage execution is delegated to `scripts/run_*.sh`; do not duplicate their
  torchrun wiring here.
