# `scripts/` — single-purpose launcher primitives

Every script here wraps **exactly one** operation (one trainer stage, one
server, one client example) behind environment-variable parameters. Nothing in
this directory chains stages, prepares data or embeds experiment recipes —
those belong in [`bin/`](../bin/).

| Script | Wraps | Purpose |
|---|---|---|
| `run_warmup.sh` | `safeline.train --stage warmup` | frozen backbone, decision-head only |
| `run_sft.sh` | `safeline.train --stage sft` | LoRA / full supervised distillation |
| `run_rl.sh` | `safeline.train --stage rl` | RLCD (GRPO / REINFORCE) |
| `serve.sh` | `safeline.serve` | System One inference server |
| `query.sh` | `curl` | example client for the server |

Conventions for scripts in this directory:

- pure parameter forwarding: sensible defaults for standalone use, every knob
  overridable via environment variables (`GPUS`, `BASE`, `DATA`, `OUT`, `MODE`, …);
- no orchestration logic (no stage sequencing, no dataset construction, no
  cross-checkpoint hand-off beyond a single `INIT` variable);
- always `tee` their own log into `$LOG_DIR/$NAME.log`;
- callable both directly by users and programmatically by `bin/` pipelines.

Multi-stage recipes (`bin/run_pipeline_27b.sh`, `bin/chain_9b_to_27b.sh`)
invoke these primitives; if you add a new trainer flag, expose it here as an
environment variable and let `bin/` decide the recipe values.
