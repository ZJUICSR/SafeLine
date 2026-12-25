# safeline

English | [简体中文](README_zh.md)

> **Work in Progress**: this repository is under active development. Interfaces, scripts and training configurations may change as experiments evolve; verify against the current source and [CHANGE.md](CHANGE.md) before production use.

`safeline` is a training and inference framework for **multimodal decision tasks**, built around the JEV System-1 decision paradigm. It provides:

- Multiple model families (Qwen3.5 / Qwen3.8 / Qwen4 / Gemma4 / Gemma4-Unified / Muse-Glimmer);
- A three-stage training pipeline (warmup → SFT → RLCD reinforcement learning);
- Image + text multimodal inputs;
- A 43-slot decision-head protocol (up to 32 choice options);
- LoRA and full fine-tuning, FSDP2 distributed training and resumable state;
- A TypeSafe System One compatible inference server.

---

## Table of Contents

- [Features](#features)
- [System Modules](#system-modules)
- [Setup](#setup)
- [Data](#data)
- [Quick Start](#quick-start)
- [Training Stages](#training-stages)
- [Command-line Arguments](#command-line-arguments)
- [Decision Head Protocol](#decision-head-protocol)
- [Supported Model Families](#supported-model-families)
- [Inference Service](#inference-service)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Project Status & Roadmap](#project-status--roadmap)
- [License](#license)

---

## Features

### 1. Three-stage training

| Stage | Description | Trainable parameters | Modes |
|---|---|---|---|
| `warmup` | Freeze the multimodal backbone and train only the decision head (a replacement for `lm_head`) to fit the teacher distribution on pretrained features | head | full (head only) |
| `sft` | Supervised distillation `KL(teacher‖model) + rps_w·RPS(score)` on backbone + head | backbone + head | LoRA / full |
| `rl` | RLCD (Reinforcement Learning for Calibrated Decisions): proper-scoring rewards + GRPO/REINFORCE + SFT anchor + optional reference KL, on backbone + head | backbone + head | LoRA / full |

### 2. Multimodal input

- Each sample combines an image path, question, options/levels and target distribution;
- Family-specific image placeholders and processor budgets are selected automatically:
  - Qwen: `<|vision_start|><|image_pad|><|vision_end|>`, resized by pixel budget;
  - Gemma4: `<|image|>`, bounded by `max_soft_tokens`;
  - Muse: `<|patch|>`, bounded by `max_image_tokens`;
- Prompts are never truncated: exceeding `--max_len` raises an error instead of silently dropping visual tokens.

### 3. Multi-family support

The framework detects the Hugging Face `model_type` and wraps each family in a dedicated class that hides differences in processors, vision towers, logit transforms and checkpoint key layouts.

### 4. 32 choice options / 43-slot head

- Fixed 43-slot layout: `noul` 0–1, `score` 2–10 (9 levels), `choice` 11–42 (labels `A..Z` + `AA..AF`);
- Verbalizer token ids are resolved dynamically per tokenizer instead of hard-coding a vocabulary;
- The head is initialised from the backbone `lm_head` rows of the verbalizer tokens, so step 0 reproduces the restricted pretrained distribution;
- Gemma4/Muse `final_logit_softcapping` and Muse `output_multiplier` are mirrored by the head.

### 5. Distributed training efficiency

- FSDP2 per-layer and root sharding with optional `--cpu_offload` (parameters, gradients and optimizer states on host memory);
- Gradient checkpointing and token-budgeted multimodal micro-batches;
- Thread-pool parallel image encoding (`--workers`) overlapped with the current step;
- Huge leaf modules (e.g. Qwen4's 20B-parameter n-gram embedding) are sharded separately and kept on GPU;
- Streaming safetensors loading (rank 0 reads tensor/row-chunk/shard at a time and broadcasts), avoiding materialising a full large CausalLM;
- Resumable training state (DCP model/optimizer + RNG + meta) via `--save_state_every` / `--resume`.

### 6. Inference service

- TypeSafe System One compatible `POST /v1/systemone` and `GET /health`;
- Supports JSON (`data_base64` embedded images) and `multipart/form-data` uploads;
- Supports noul (P(true)), choice (2–32 options) and score (2–9 levels);
- Loads safeline checkpoints directly (LoRA adapter or full weights + `head.pt`).

---

## System Modules

```text
safeline/
├── __init__.py            # package entry and version
├── data.py                # Vision-Decision loading, prompt template, 43-slot protocol constants
├── losses.py              # supervised losses: KL + ordinal RPS (+ optional Brier)
├── rlcd.py                # RLCD: proper-scoring rewards, advantages, policy losses, KL/anchor
├── metrics.py             # KL, top-1, ECE, AUROC, score MAE
├── resume.py              # resumable state: DCP model/optimizer, RNG, metadata
├── train.py               # unified three-stage trainer (warmup/sft/rl × lora/full)
├── eval.py                # standalone evaluation entry point
├── serve.py               # System One inference server
├── assets.py              # bounded request image asset parsing (base64 / multipart)
└── modeling/              # multi-family modeling package
    ├── __init__.py        # public exports
    ├── protocol.py        # verbalizer resolution, 43-slot DecisionHead, last_hidden
    ├── encoder_mixin.py   # MultimodalEncodingMixin: processor, row encoding, collation
    ├── fsdp_mixin.py      # FSDPShardingMixin: per-layer sharding, non-persistent buffers
    ├── weight_mixin.py    # WeightLoadingMixin: streaming safetensors loading
    ├── base.py            # SafelineFamily composing the mixins
    ├── families.py        # Qwen3_5/Qwen4/Gemma4/Gemma4Unified/Muse families + FAMILIES registry
    ├── checkpoint.py      # sharded body loader, LoRA/full/head save & load, inference loader
    └── utils.py           # resolve_base_dir, checkpoint key normalisation
scripts/                 # single-stage launcher primitives (see scripts/README.md)
├── run_warmup.sh          # stage 1: warmup
├── run_sft.sh             # stage 2: SFT (LoRA / full)
├── run_rl.sh              # stage 3: RLCD (LoRA / full)
├── serve.sh               # deploy the inference server
└── query.sh               # curl client example (url / file / model / transport)
bin/                     # task-level entry points & orchestration (see bin/README.md)
├── run_pipeline_27b.sh    # one-shot prepare→warmup(1)→sft(2)→analyse→rl(2)→test-report, GPUs 0,1
├── chain_9b_to_27b.sh     # legacy 9B→27B chained recipe (superseded by run_pipeline_27b.sh)
├── prepare_data.py        # strong-random 8:2 train/test split (seed 2030) of the parquet
├── analyze_sft.py         # held-out validation/test report comparing base/warmup/SFT/RL
└── calibrate_27b.sh       # throughput/memory calibration sweep for the pipeline defaults
tests/
├── test_core.py           # protocol, loss, metric and RLCD math tests
├── test_modeling.py       # family detection and package structure tests
├── test_scripts.py        # script default and argument forwarding tests
└── test_integration.py    # real-model smoke tests (skipped without local models)
output/
├── models/                # trained checkpoints (best/last/stepNNNNN)
└── logs/                  # training and serving logs
```

### `scripts/` vs `bin/`

The two shell/python directories have distinct, non-overlapping roles:

- **`scripts/` — launcher primitives.** Each script wraps exactly one operation
  (one `safeline.train` stage, or the server/client) behind environment-variable
  parameters. No orchestration, no dataset construction, no experiment recipes —
  pure parameter forwarding. Directly runnable and reused by `bin/`.
- **`bin/` — task-level entry points and orchestration.** Concrete workflows:
  data preparation (`prepare_data.py`), multi-stage pipelines that compose the
  `scripts/` primitives (`run_pipeline_27b.sh`, legacy `chain_9b_to_27b.sh`),
  analysis (`analyze_sft.py`) and calibration (`calibrate_27b.sh`). Recipes and
  hyper-parameter choices live here; the torchrun wiring stays in `scripts/`.

Each directory carries a local `README.md` with its full conventions.

### Responsibilities and inheritance

- `SafelineFamily(MultimodalEncodingMixin, FSDPShardingMixin, WeightLoadingMixin)` is the shared base class providing processor/encoding/collation, FSDP2 sharding with non-persistent buffer reconstruction, streaming weight loading and head initialisation rows.
- `Qwen3_5Family`: Qwen3.5 / Qwen3.8 (`model.visual + model.language_model`).
- `Qwen4Family`: Qwen4-A3B MoE; the offline processor uses the bundled `tokenizer-compat` tokenizer with the built-in `Qwen3VLProcessor` (no `xgrammar/tvm_ffi` dependency).
- `Gemma4Family`: Gemma4 with a vision tower; unused audio towers are pruned.
- `Gemma4UnifiedFamily(Gemma4Family)`: Gemma4-12B encoder-free vision embedder with remapped checkpoint keys.
- `MuseFamily`: Muse-Glimmer-1.5 (vision tower + adapter + projector; logit softcap + output multiplier).
- `get_family(base)`: reads `model_type` from `config.json` and instantiates the matching wrapper; nested weight directories are resolved automatically.

---

## Setup

### Requirements

- Linux, Python 3.10+ (Python 3.12 is used by the bundled `.venv`);
- NVIDIA GPU (CUDA) recommended for training/inference; CPU is fine for unit tests;
- Large models (27B/30B/35B) need `--cpu_offload` and smaller `--micro_tokens` on a single machine;
- Offline environments default to `USE_HUB_KERNELS=0` so no Hugging Face Hub kernel downloads occur.

### Install

```bash
# Clone the repository and enter it
cd safeline

# Option A: use the bundled virtual environment
source .venv/bin/activate

# Option B: create a fresh environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Editable installation (exposes the `safeline` package and optional extras)
pip install -e .
```

Main dependencies (see `requirements.txt` for the full list):

| Dependency | Purpose |
|---|---|
| `torch>=2.6` | training/inference core (FSDP2 / DTensor) |
| `transformers>=5.17,<6` | multimodal models and processors |
| `peft>=0.21` | LoRA adapters |
| `accelerate>=1.0` | device and distributed helpers |
| `safetensors>=0.4` | streaming weight loading/saving |
| `pyarrow` / `pandas` | Vision-Decision parquet data |
| `pillow>=10` | image decoding and preprocessing |
| `scikit-learn` | AUROC and other metrics |
| `flash-linear-attention>=0.5.2` | Qwen3.5 Gated DeltaNet Triton kernels (recommended on CUDA) |
| `fastapi` / `uvicorn` / `python-multipart` / `httpx` | System One inference server and client |
| `tiktoken` | optional original Qwen4 tokenizer dependency (compat tokenizer used by default) |

Optional dependency groups (`pip install -e ".[serve]"`, `".[dev]"`):

| Extra | Packages |
|---|---|
| `serve` | `fastapi`, `uvicorn`, `python-multipart`, `httpx` |
| `dev` | `pytest`, `ruff` |
| `qwen` | `tiktoken`, `flash-linear-attention` |

### Verify installation

```bash
.venv/bin/python -m pytest tests/test_core.py tests/test_modeling.py tests/test_scripts.py -q
```

---

## Data

### Download

The dataset is hosted on Hugging Face: <https://huggingface.co/datasets/ZJUICSR/JEV-Vision>.

```bash
# Option 1: huggingface-cli (recommended)
huggingface-cli download ZJUICSR/JEV-Vision --repo-type dataset --local-dir data/Vision-Decision

# Option 2: git clone (requires git-lfs)
git lfs install
git clone https://huggingface.co/datasets/ZJUICSR/JEV-Vision data/Vision-Decision
```

The downloaded directory contains `train.parquet` and the `images/` folder; point `--data` (or the script variable `DATA`) to `train.parquet`.

The default local dataset used below is `/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet` (override with `--data`).

| Field | Type | Description |
|---|---|---|
| `id` | scalar | sample id |
| `kind` | string | `noul` / `score` / `choice` |
| `file` / `modality` / `state` | string | image path (`file`, with `modality` e.g. `image`; older exports use `state`) |
| `question` | string | question text |
| `criteria` | list/dict/JSON string | option or level texts |
| `target` | list/float/JSON string | target distribution; `noul` uses a single P(yes) |
| `source` / `lang` / `version` | string | optional metadata (`version` identifies corpus revision v1..v5) |

Question constraints:

- `noul`: 2 criteria + 1 target (P(yes)); normalised to `options=["false","true"]`, `target=[1-p, p]`;
- `score`: 2–9 ordered levels, order preserved, ordinal RPS term in the loss;
- `choice`: 2–32 free-text options rendered as `A) ...` … `AF) ...`.

Splits and augmentation:

- Image-disjoint train/val split (`--val_images`, capped by `--val_n`) to avoid leakage;
- Epoch-level kind-stratified shuffling without replacement (round-robin interleaving of kinds) seeded by the epoch for reproducible multi-rank batches;
- Choice options are permuted with probability `--perm` (50% by default) with the target reordered accordingly.

---

## Quick Start

Examples assume GPUs 0,1 and the default dataset path; adjust model paths as needed.

### 1. warmup (1 epoch, head only)

```bash
GPUS=0,1 \
BASE=/hub/models/Qwen/Qwen3.5-9B \
BATCH=128 MICRO_TOKENS=8192 MAX_LEN=4096 \
MAX_PIXELS=131072 IMAGE_TOKENS=128 \
EPOCHS=1 EVAL_EVERY=250 VAL_IMAGES=40 VAL_N=120 \
SAVE_STATE_EVERY=250 WORKERS=16 \
bash scripts/run_warmup.sh
```

Output: `output/models/warmup/best` (`head.pt` + `safeline_meta.json`); log: `output/logs/warmup.log`.

### 2. SFT (LoRA, 2 epochs)

```bash
GPUS=0,1 \
BASE=/hub/models/Qwen/Qwen3.5-9B \
MODE=lora INIT=output/models/warmup/best \
BATCH=128 MICRO_TOKENS=4096 MAX_LEN=4096 \
MAX_PIXELS=131072 IMAGE_TOKENS=128 \
EPOCHS=2 LR=1e-4 HEAD_LR=2e-4 \
EVAL_EVERY=500 VAL_IMAGES=40 VAL_N=120 \
SAVE_STATE_EVERY=500 WORKERS=16 \
bash scripts/run_sft.sh
```

Full fine-tuning example:

```bash
GPUS=0,1 MODE=full BASE=/hub/models/Qwen/Qwen3.8-27B/Qwen/Qwen3___8-27B \
  CPU_OFFLOAD=1 BATCH=64 MICRO_TOKENS=2048 MAX_PIXELS=65536 IMAGE_TOKENS=64 \
  bash scripts/run_sft.sh
```

### 3. RLCD (LoRA, 2 epochs)

```bash
GPUS=0,1 \
BASE=/hub/models/Qwen/Qwen3.5-9B \
MODE=lora INIT=output/models/sft/best \
ALGO=grpo GROUP_SIZE=4 REWARD=brier KL_W=0.2 SFT_W=0.5 \
EPOCHS=2 LR=1e-5 HEAD_LR=2e-5 \
BATCH=128 MICRO_TOKENS=4096 MAX_LEN=4096 \
MAX_PIXELS=131072 IMAGE_TOKENS=128 \
EVAL_EVERY=500 WORKERS=16 \
bash scripts/run_rl.sh
```

Common script environment variables:

| Variable | Default | Description |
|---|---|---|
| `GPUS` | `0,1` | GPU list (also sets `nproc_per_node`) |
| `BASE` | `/hub/models/Qwen/Qwen3.5-4B` | backbone model directory |
| `DATA` | Vision-Decision `train.parquet` | training data |
| `INIT` | empty / `output/models/sft/best` (RL) | initialisation checkpoint |
| `MODE` | `lora` (warmup: full) | `lora` or `full` |
| `NAME` / `OUT` | stage name / `output/models/$NAME` | output model directory |
| `LOG_DIR` | `output/logs` | log directory |
| `BATCH` | `64` | global rows per optimizer step |
| `MICRO_TOKENS` | `4096` | real token budget per micro-batch per GPU |
| `EPOCHS` / `STEPS` | `0` / `0` | epochs / explicit steps (`--steps` takes precedence; default epochs: 1 for warmup/SFT, 3 for RL) |
| `LORA_R` / `LORA_ALPHA` / `LORA_DROPOUT` | `32` / `32` / `0.05` | LoRA configuration |
| `LR` / `HEAD_LR` | `0` (stage default) | backbone / head learning rate |
| `CPU_OFFLOAD` | `0` | set to `1` to enable FSDP2 CPU offload |
| `NO_GC` | `0` | set to `1` to disable gradient checkpointing |
| `RESUME` | `0` | set to `1` to resume from `<out>/state` (exit 2 if absent) |
| `WORKERS` | `2` | image encoding threads |

### One-shot pipeline: `bin/run_pipeline_27b.sh`

The LoRA recipe (prepare data → warmup 1 epoch → SFT 2 epochs → validation
analysis → RL 2 epochs → test report) is chained in a single headless script on
GPUs 0,1. The backbone model is **never hard-coded** (`--base` is required) and
stages can be selected individually:

```bash
bash bin/run_pipeline_27b.sh --base /hub/models/Qwen/Qwen3.8-27B           # all stages
bash bin/run_pipeline_27b.sh --base $BASE --stages sft,rl                  # resume from SFT
bash bin/run_pipeline_27b.sh --base /hub/models/Qwen/Qwen3.5-4B --name smoke4b \
     --stages warmup                                                        # single stage, other model
SMOKE=1 bash bin/run_pipeline_27b.sh --base $BASE                           # 3-step-per-stage smoke run
```

CLI: `--base PATH` (required), `--data SRC_PARQUET` (default
`/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet`), `--stages warmup|sft|rl|all`,
`--name NAME` (default: lowercased base directory name), `--seed` (2030),
`--train-ratio` (0.8), `--split-by image|row`.

* **Stage 0 — `bin/prepare_data.py` always runs** (seeded, deterministic and
  atomically written, so re-running is safe): a strong random **8:2 train/test
  split** is (re)built in `output/data/{train,test}.parquet` plus `manifest.json`.
  Default `--by image` keeps all rows of one image on the same side so the test
  set is never visually leaked; `--by row` is the literal row-level split.
* All three stages train on the **randomly ordered** 80% train set
  (`RANDOM_ORDER=1` → `--random_order`, uniform epoch shuffle across kinds).
* Selected stages with an existing `last/` checkpoint are skipped; `RESUME=1`
  resumes each stage from its saved optimizer state.
* After SFT (when both SFT and RL are selected), `bin/analyze_sft.py` writes
  `output/logs/<name>-sft-analysis.md` (KL / top-1 / ECE for base vs warmup vs
  SFT on the shared held-out split) and the pipeline automatically proceeds
  into RL without manual confirmation.
* After RL, a second `analyze_sft.py` run scores base/warmup/SFT/RL on the
  **held-out test split** (`output/logs/<name>-test-report.md`, `TEST_VAL_N=1000` rows).
* All knobs remain environment variables (`BATCH_SFT`, `MICRO_SFT`, `EPOCHS_RL`, …);
  see the header comment of the script.

### Preparing the data split standalone

```bash
.venv/bin/python bin/prepare_data.py \
    --data /hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet \
    --outdir output/data --seed 2030 --train_ratio 0.8 --by image
```

Then train any stage on `output/data/train.parquet` (pass `--random_order` or set
`RANDOM_ORDER=1`, which the `scripts/run_*.sh` wrappers now enable by default).

### Calling the trainer directly

```bash
torchrun --nproc_per_node 2 -m safeline.train \
  --base /hub/models/Qwen/Qwen3.5-9B \
  --data /hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet \
  --out output/models/sft-qwen35-9b \
  --stage sft --mode lora --epochs 2 \
  --batch 128 --micro_tokens 4096 --image_tokens 128 --max_pixels 131072
```

---

## Training Stages

### warmup

- All backbone parameters are frozen and the forward pass runs under `torch.no_grad()`;
- Only the 43-slot fp32 decision head is trained (default head lr `2e-3`);
- Loss: `KL(teacher‖model) + rps_w·RPS(score)`;
- The checkpoint contains only `head.pt` and `safeline_meta.json`.

### sft

- Backbone (LoRA adapters or all parameters) and decision head are trained jointly;
- Default learning rates: LoRA backbone `1e-4`, head `2e-4`; full backbone `2e-5`, head `2e-4`; RL LoRA backbone `1e-5`, head `2e-5`;
- 3% linear warm-up then cosine decay to 0.02×;
- Default `rps_w=0.5`; optional `brier_w` (full mode only).

### rl (RLCD)

- Decisions are sampled `a ~ π` from the head and scored with a strictly proper scoring rule (Brier default; `log` / `spherical` also available);
- Advantages: `grpo` (per-group centred `g − mean(g)`, no std rescaling so reward-difference magnitudes are preserved, `--group_size` samples per question) or `reinforce` (batch-mean baseline);
- Loss: policy gradient `-E[A·log π(a)]` + `sft_w·(KL(teacher‖π) + rps_w·RPS(score))` + `kl_w·KL(π‖ref)`;
- `--kl_w > 0` builds a frozen reference model (base + frozen adapter in LoRA mode);
- GRPO requires `--batch % (world * group_size) == 0`.

### Resuming training

```bash
# Write <out>/state during the first run
SAVE_STATE_EVERY=500 bash scripts/run_sft.sh
# Resume (same world size and model configuration required)
RESUME=1 bash scripts/run_sft.sh
```

---

## Command-line Arguments

Main `safeline/train.py` arguments:

| Argument | Default | Description |
|---|---|---|
| `--base` | required | backbone model directory |
| `--data` | Vision-Decision parquet | training data path |
| `--init` | empty | previous safeline checkpoint directory |
| `--out` | required | output directory (models, history, state) |
| `--stage` | `sft` | `warmup` / `sft` / `rl` |
| `--mode` | stage-dependent | `lora` / `full` (warmup is always head-only) |
| `--steps` / `--epochs` | `0` / `0` | explicit steps / epochs (priority: `steps` > `epochs` > default epochs: 1 for warmup/SFT, 3 for RL) |
| `--max_steps` | `0` | early stop (smoke tests) |
| `--batch` | `64` | global rows per optimizer step |
| `--micro_tokens` | `4096` | real token budget per micro-batch per GPU |
| `--max_len` | `4096` | maximum prompt length (raises on overflow) |
| `--max_pixels` | `262144` | Qwen pixel budget (ignored by other families) |
| `--image_tokens` | `0` | visual token budget (0 = family default) |
| `--lora_r` / `--lora_alpha` / `--lora_dropout` | `32` / `32` / `0.05` | LoRA config (`target_modules="all-linear"`) |
| `--lr` / `--head_lr` | `0` | backbone / head learning rate (0 = stage default) |
| `--rps_w` / `--brier_w` | `0.5` / `0.0` | ordinal RPS weight / Brier auxiliary weight |
| `--perm` | `0.5` | choice permutation augmentation probability |
| `--clip_grad` | `5.0` | global gradient-norm clip threshold (`<=0` disables clipping) |
| `--reward` | `brier` | RL proper score: `brier` / `log` / `spherical` |
| `--algo` | `grpo` | `grpo` / `reinforce` |
| `--group_size` | `4` | GRPO samples per question |
| `--kl_w` / `--sft_w` | `0.0` / `0.5` | reference KL weight / SFT anchor weight (script default `KL_W=0.2`) |
| `--eval_every` | `100` | evaluation frequency (steps) |
| `--val_images` / `--val_n` | `100` / `300` | validation image count / row cap |
| `--seed` | `0` | global random seed |
| `--no_gc` | off | disable gradient checkpointing |
| `--cpu_offload` | off | FSDP2 CPU offload |
| `--save_steps` | off | also save stepNNNNN checkpoints |
| `--save_state_every` | `0` | write resumable state every N steps |
| `--resume` | off | resume from `<out>/state` |
| `--workers` | `2` | row encoding threads |

---

## Decision Head Protocol

| Kind | Slot range | Slots | Description |
|---|---:|---:|---|
| `noul` | 0–1 | 2 | `false` / `true` |
| `score` | 2–10 | 9 | levels `0..8` |
| `choice` | 11–42 | 32 | labels `A..Z`, `AA..AF` |

- Total slots: **43**;
- Initialisation: copied from the backbone `lm_head` (or input embeddings when `lm_head` is absent) rows of the verbalizer tokens;
- Gemma4/Muse `final_logit_softcapping` and Muse `output_multiplier` are mirrored by `DecisionHead`'s logit transform;
- Checkpoint layout:
  - shared: `head.pt`, `safeline_meta.json`;
  - LoRA: `adapter_model.safetensors`, `adapter_config.json`;
  - full: `model.safetensors`;
  - warmup: `head.pt` + `safeline_meta.json` only.

---

## Supported Model Families

| Family | Example local models | HF `model_type` | Image placeholder | Notes |
|---|---|---|---|---|
| Qwen3.5 / Qwen3.8 | `Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen3.8-27B/Qwen/Qwen3___8-27B` | `qwen3_5` | `<\|vision_start\|><\|image_pad\|><\|vision_end\|>` | vision tower + language model |
| Qwen4 | `Qwen4-35B-A3B` | `qwen4_moe` | same as above | MoE; offline processor via `tokenizer-compat` |
| Gemma4 | `gemma-4-E2B-it`, `E4B-it`, `26B-A4B-it` | `gemma4` | `<\|image\|>` | vision tower + `embed_vision` |
| Gemma4-Unified | `gemma-4-12B-it` | `gemma4_unified` | `<\|image\|>` | encoder-free vision embedder |
| Muse | `Muse-Glimmer-1.5-30B` | `muse_glimmer` | `<\|patch\|>` | vision tower + adapter + projector |

Notes:

- Gemma4 models prune unused `audio_tower` / `embed_audio` modules;
- Qwen4's 20B-class n-gram embedding is sharded separately under FSDP2 and kept on GPU;
- Family-specific processor image budgets are unified behind `--max_pixels` / `--image_tokens`.

---

## Inference Service

### Start the server

```bash
GPUS=0 \
BASE=/hub/models/google/gemma-4-12B-it \
CKPT=output/models/gemma-4-12b-sft/best \
NAME=gemma-4-12b-jev \
HOST=0.0.0.0 PORT=20190 IMAGE_TOKENS=70 MAX_LEN=4096 \
bash scripts/serve.sh
```

### Send requests

```bash
# multipart upload by default (--url server, --file image, --model model name)
bash scripts/query.sh --url http://127.0.0.1:20190 \
  --file /path/to/photo.jpg --model gemma-4-12b-jev

# base64 JSON transport
bash scripts/query.sh --url http://127.0.0.1:20190 \
  --file /path/to/photo.jpg --model gemma-4-12b-jev --transport base64

# positional form
bash scripts/query.sh http://host:20190 /path/to/photo.jpg
```

Example request (`POST /v1/systemone`):

```json
{
  "model": "gemma-4-12b-jev",
  "state": "photo",
  "assets": {"photo": {"type": "image", "part": "photo-file"}},
  "questions": {
    "has_animal": {"type": "noul", "instructions": "Is there an animal in the image?"},
    "main_object": {
      "type": "choice",
      "instructions": "What is the main object in the image?",
      "criteria": {"dog": "", "cat": "", "bird": "", "other": ""}
    },
    "clarity": {
      "type": "score",
      "instructions": "Rate the sharpness of the image.",
      "criteria": ["very blurry", "blurry", "medium", "sharp", "very sharp"]
    }
  }
}
```

- `assets` accepts either `part` (multipart field name) or `data_base64` (inline JSON, optional data URL prefix);
- The response contains `answers` (probabilities, confidence and discrete answer per question), `usage.input_tokens` and `latency_ms`;
- Limits: choice 2–32 options, score 2–9 levels, up to `--max_images` images per request, request body ≤ 32 MiB.

---

## Evaluation

```bash
.venv/bin/python -m safeline.eval \
  --base /hub/models/Qwen/Qwen3.5-9B \
  --ckpt output/models/qwen3.5-9b-sft/best \
  --val_images 100 --val_n 300 \
  --image_tokens 128 --max_pixels 131072 \
  --out output/eval.json
```

Per-stage validation also runs automatically (`--eval_every`) and reports per-kind KL, top-1 accuracy, ECE, noul AUROC, score MAE and a global ECE.

---

## Testing

```bash
.venv/bin/python -m pytest tests/test_core.py tests/test_modeling.py tests/test_scripts.py -q
# integration smoke tests (local models and data required; select GPU via SAFELINE_TEST_GPUS)
SAFELINE_TEST_GPUS=1 .venv/bin/python -m pytest tests/test_integration.py -q
```

- CPU unit tests cover: 43-slot/32-choice protocol, prompt template, head and softcap, KL/RPS, metrics, RLCD, family detection and script defaults;
- Integration tests cover: Qwen3.5-4B warmup / SFT LoRA / SFT full / warmup→SFT→RL chain and Gemma4-E2B SFT LoRA.

---

## Project Status & Roadmap

**Status: work in progress.** All nine target models have passed one-step real-model smoke checks, but the following areas are still under active development:

- Hyper-parameter tuning and stability for full-epoch runs (especially RLCD KL/lr/step settings);
- Throughput optimisation of large models (27B/30B/35B) with single-node multi-GPU and CPU offload;
- Request batching, concurrency and performance of the inference service;
- More complete metrics and data-quality tooling.

See [CHANGE.md](CHANGE.md) for the change log and validation records.

---

## License

Released under the Apache License 2.0; see [LICENSE](LICENSE).
