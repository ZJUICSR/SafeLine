# `scripts/` — all runnable shell/python entry points

Everything user-invocable lives in this single directory. Two categories:

## 1. Single-stage launcher primitives (thin wrappers, one operation each)

| Script | Wraps | Purpose |
|---|---|---|
| `run_warmup.sh` | `safeline.train --stage warmup` | frozen backbone, decision-head only |
| `run_sft.sh` | `safeline.train --stage sft` | LoRA / full supervised distillation |
| `run_rl.sh` | `safeline.train --stage rl` | RLCD (GRPO / REINFORCE) |
| `serve.sh` | `safeline.serve` | System One inference server |
| `query.sh` | `curl` | example client for the server |

Conventions for primitives:

- pure parameter forwarding: sensible standalone defaults, every knob
  overridable via environment variables (`GPUS`, `BASE`, `DATA`, `OUT`, `MODE`, …);
- no orchestration (no stage sequencing, no dataset construction, no
  cross-checkpoint hand-off beyond a single `INIT` variable);
- always `tee` their own log into `$LOG_DIR/$NAME.log`.

## 2. Task-level workflows and tools (orchestration / analysis)

| Entry | Kind | What it does |
|---|---|---|
| `run_pipeline.sh` | orchestrator | full LoRA recipe: prepare split → warmup(1) → SFT(2) → analysis → RL(2) → test report. **`--base` is mandatory (no model hard-coded)**; `--stages warmup\|sft\|rl\|all` runs subsets; `prepare_data.py` always executes before training |
| `prepare_data.py` | data tool | strong random 8:2 train/test split (seed 2030) with manifest; atomic tmp+rename writes so re-runs are safe |
| `analyze_sft.py` | analysis tool | subprocess-per-checkpoint base/warmup/SFT/RL comparison report |
| `calibrate.sh` | calibration tool | two-step throughput/memory sweep that picked the pipeline defaults (also takes `--base`) |

Conventions for workflows:

- one entry = one user-facing task, runnable headless from the repo root;
- **model paths, data paths and run names come from arguments, never literals**;
  only dataset defaults are permitted;
- recipes may hard-code calibrated values but stay overridable through
  environment variables;
- outputs follow the project layout: checkpoints `output/models/`, logs
  `output/logs/`, prepared data `output/data/`;
- stage execution is delegated to the primitives above; workflow scripts do not
  duplicate their torchrun wiring.

`run_pipeline.sh` CLI: `--base PATH` (required), `--data SRC_PARQUET`,
`--stages LIST`, `--name NAME` (outputs tagged `<name>-{warmup,sft,rl}`; default
is the lowercased base directory name), `--seed N`, `--train-ratio R`,
`--split-by image|row`, `-h`. Example:

```bash
bash scripts/run_pipeline.sh --base /hub/models/Qwen/Qwen3.8-27B --stages sft,rl
```

If you add a new trainer flag, expose it in the stage primitives as an
environment variable and let `run_pipeline.sh` decide the recipe values.
