# Changelog

All notable changes to safeline are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/). This project is currently in active development; entries under `[Unreleased]` may still change.

## [Unreleased]

### Added

- **Multi-family modeling package** (`safeline/modeling/`):
  - `protocol.py`: 43-slot `DecisionHead`, dynamic verbalizer resolution, `last_hidden`;
  - `encoder_mixin.py`: `MultimodalEncodingMixin` (processor loading, row encoding, right-padded collation);
  - `fsdp_mixin.py`: `FSDPShardingMixin` (per-layer FSDP2 sharding, CPU offload, huge-module isolation, non-persistent RoPE/`embed_scale` reconstruction);
  - `weight_mixin.py`: `WeightLoadingMixin` (streaming safetensors loader with row-chunked broadcast and Qwen4 n-gram shard assembly);
  - `base.py`: `SafelineFamily` composing the mixins;
  - `families.py`: `Qwen3_5Family`, `Qwen4Family`, `Gemma4Family`, `Gemma4UnifiedFamily`, `MuseFamily` and the `FAMILIES` registry / `get_family`;
  - `checkpoint.py`: `load_sharded_body`, `load_lora_adapter`, `load_full_checkpoint_into_sharded`, `load_inference_model`, `load_inference_head`, `save_checkpoint`;
  - `utils.py`: `resolve_base_dir` (nested model directories), `_canonical_key`.
- **Three-stage trainer** (`safeline/train.py`):
  - `--stage warmup|sft|rl` and `--mode lora|full`;
  - `warmup`: frozen backbone (`no_grad`) + decision head only;
  - `sft`: `KL(teacher‖model) + rps_w·RPS(score)` on backbone + head;
  - `rl`: RLCD with proper-scoring rewards (`brier` / `log` / `spherical`), GRPO/REINFORCE advantages, SFT anchor and optional reference-model KL;
  - `--epochs` and `--steps` controls; kind-stratified sampling; choice option permutation augmentation; token-budgeted micro-batches;
  - thread-pool parallel image encoding (`--workers`);
  - FSDP2 + gradient checkpointing + `--cpu_offload`; resumable state via `--save_state_every` / `--resume`.
- **Data pipeline** (`safeline/data.py`): VQA-Decision parquet loader, prompt rendering, image-disjoint train/val split, 43-slot protocol (`noul` 2 + `score` 9 + `choice` 32).
- **Supervised losses** (`safeline/losses.py`): masked per-kind KL with ordinal RPS and optional Brier terms.
- **RLCD utilities** (`safeline/rlcd.py`): masked slot softmax, proper rewards, group/batch advantages, policy loss, KL/reference anchor, ECE.
- **Metrics** (`safeline/metrics.py`): per-kind KL, top-1, ECE, AUROC, score MAE and global KL.
- **Resumable state** (`safeline/resume.py`): DCP model/optimizer state, RNG state and metadata with world-size validation.
- **Standalone evaluation** (`safeline/eval.py`).
- **Inference service** (`safeline/serve.py`, `safeline/assets.py`): TypeSafe System One compatible `POST /v1/systemone` and `GET /health`; JSON `data_base64` and multipart image assets with bounded validation; noul/choice/score questions.
- **Shell tooling** (`scripts/`):
  - `run_warmup.sh`, `run_sft.sh`, `run_rl.sh` (model checkpoint and log output defaults under `output/models`, `output/logs`);
  - `serve.sh` (default `0.0.0.0:20190`);
  - `query.sh` (curl client supporting `--url`, `--file/--image`, `--model`, `--transport`, positional arguments and environment variables).
- **Documentation and metadata**: bilingual `README.md` / `README_zh.md`, standard Apache-2.0 `LICENSE`, complete `pyproject.toml` (metadata, optional dependency groups, ruff/pytest config), `CHANGE.md`, `requirements.txt`, `.gitignore`, GitHub Actions CI.
- **Tests**: `tests/test_core.py` (protocol, losses, metrics, RLCD), `tests/test_modeling.py` (family registry and package structure), `tests/test_scripts.py` (script defaults and argument forwarding), `tests/test_integration.py` (real-model smoke tests).
- **Default parameters**: LoRA `r=32`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules="all-linear"`; 32 choice labels (`A..Z`, `AA..AF`); 43-slot decision head.
- **One-shot run directory** (`bin/`):
  - `run_pipeline_27b.sh`: chained Qwen3.8-27B LoRA recipe on GPUs 0,1 — warmup (1 epoch) → SFT (2 epochs, LoRA r=32) → automatic held-out validation analysis → RLCD/GRPO (2 epochs) continuing from the SFT best checkpoint; completed stages are skipped when their `last/` checkpoint exists, every stage failure aborts the pipeline, and RL starts without manual confirmation; all knobs (epochs, batches, LoRA, RL hyper-parameters, validation size) are environment variables with smoke mode via `SMOKE=1`;
  - `analyze_sft.py`: evaluates the image-disjoint validation split shared with the trainer (`base` lm_head-init head vs `warmup` head vs `SFT` LoRA vs a per-kind marginal baseline), reporting per-kind KL / top-1 / ECE / AUROC / score-MAE as a Markdown report (`output/logs/<name>-sft-analysis.md`) plus JSON; each GPU checkpoint is scored in an isolated subprocess because FSDP2 module state keeps reference cycles that `del` + `empty_cache` cannot reliably reclaim (single-process sequential loads previously OOM-ed at ~94 GB);
  - `calibrate_27b.sh`: two-step throughput/memory calibration sweep (warmup/sft/rl at enlarged batch and micro-token budgets) used to pick the pipeline defaults;
  - calibration result (2×96GB, `train.en.parquet`): enlarged batches do **not** raise row throughput (sft 256/8192 ≈ 5.2 vs 128/6144 ≈ 6.6 rows/s; rl 256/8192 ≈ 1.13 and 128/8192 ≈ 1.06 vs 128/4096 ≈ 1.54 rows/s), so the pipeline keeps `BATCH=128` with `MICRO_TOKENS` 8192/6144/4096 (peak 32/43/68 GB per GPU, no CPU offload needed);
  - pipeline defaults for `train.en.parquet`: `BATCH=128`, `IMAGE_TOKENS=128`, `MAX_PIXELS=131072`, SFT `LR=1e-4`/`HEAD_LR=2e-4`, RL `LR=1e-5`/`HEAD_LR=2e-5`, GRPO `GROUP_SIZE=4`, `REWARD=brier`, `KL_W=0.2`, `SFT_W=0.5`.

### Changed

- **Epoch defaults updated**: SFT now defaults to **3 epochs** and RLCD to **2 epochs** (warmup stays 1). `safeline.train` default-epochs map is `{warmup: 1, sft: 3, rl: 2}` (explicit `--epochs`/`--steps` still win), and `scripts/run_pipeline.sh` `EPOCHS_SFT` default moved 2 → 3; README / README_zh recipe texts and argument tables updated. The previously running 2-epoch SFT was restarted from the warmup checkpoint under the new recipe (only 21 steps in, no state loss).
- **`bin/` removed; all entry points consolidated into `scripts/`** with model-specific names stripped:
  - `bin/run_pipeline_27b.sh` → `scripts/run_pipeline.sh`, `bin/prepare_data.py` → `scripts/prepare_data.py`, `bin/analyze_sft.py` → `scripts/analyze_sft.py`, `bin/calibrate_27b.sh` → `scripts/calibrate.sh`; the `bin/` directory itself is deleted and earlier bin/-path references in scripts, docs and usage strings updated;
  - no hard-coded model names remain in the workflow scripts: `run_pipeline.sh` and `calibrate.sh` require `--base`, example strings use `/path/to/...` placeholders, and output tags derive from `--name` (default: lowercased base directory name);
  - `scripts/README.md` rewritten to describe both layers in the unified directory — single-stage launcher primitives (`run_warmup/sft/rl.sh`, `serve.sh`, `query.sh`) and task-level workflows/tools (`run_pipeline.sh`, `prepare_data.py`, `analyze_sft.py`, `calibrate.sh`);
  - legacy `bin/chain_9b_to_27b.sh` deleted (old 9B→27B protocol recipe kept only in git history; the generalised `run_pipeline.sh` covers current use);
  - README / README_zh module trees and pipeline sections updated accordingly.
- **`bin/run_pipeline_27b.sh` CLI redesign** (now `scripts/run_pipeline.sh`):
  - the backbone model is no longer hard-coded: `--base PATH` is now mandatory (env `BASE` still works); `--data/--stages/--name/--seed/--train-ratio/--split-by` added, `-h` prints usage; unknown args and invalid stage tokens exit 2;
  - staged execution: `--stages warmup|sft|rl|all` (comma-separated subsets allowed) runs only the selected stages; the SFT-analysis step runs only when both SFT and RL are selected, the final test report only when RL runs; per-stage `MASTER_PORT` derived from `MASTER_PORT_BASE` (29840/41/42) so pipelines can coexist;
  - `bin/prepare_data.py` now runs **unconditionally** before every training invocation (deterministic for fixed seed + ratio, replacing the `FORCE_SPLIT` opt-out), which both enforces the 8:2 protocol and self-heals a missing/corrupted split; `prepare_data.py` writes atomically via tmp+rename so a running trainer's mmap-ed parquet stays valid across re-runs;
  - checkpoint skip is now `have()`-gated per selected stage; stage output directories default to the lowercased `--base` name (override with `--name`).
- **`scripts/` vs `bin/` directory split clarified** (resolves overlap between the two): `scripts/` now holds only single-stage launcher primitives (one `safeline.train --stage` / server / client per file, pure env-var parameter forwarding, no orchestration); `bin/` holds task-level entry points and orchestration (data preparation, multi-stage pipelines, analysis, calibration). `scripts/chain_9b_to_27b.sh` — a chained multi-stage recipe that overlapped with `bin/run_pipeline_27b.sh` — was moved to `bin/chain_9b_to_27b.sh` and marked as the legacy 9B→27B protocol recipe. Added `scripts/README.md` and `bin/README.md` stating each directory's conventions, header notes in the stage scripts and pipeline, and a "`scripts/` vs `bin/`" section in both READMEs.
- **Dataset path migrated**: the corpus now lives at `/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet` (206,695 English rows: 89,957 choice / 57,992 score / 58,746 noul over 78,811 images; the `VQA-Decision` directory and `train.en.parquet` name are no longer used). Defaults updated across `safeline.train` / `safeline.eval` / `scripts/run_*.sh` / `bin/chain_9b_to_27b.sh` / `scripts/query.sh` (sample image moved to `images/00/0000001.jpg`) / `bin/*` and both READMEs; `bin/prepare_data.py` rebuilt the seed-2030 image-level 8:2 split from the new table (train 165,357 / test 41,338 rows, zero image overlap).
- **Data protocol (default seed 2030)**:
  - `bin/prepare_data.py` added: strongly randomised 8:2 train/test split of the VQA-Decision parquet (seeded PCG64 permutation; default `--by image` keeps every image's noul/score/choice rows on one side so the test set is never visually leaked; `--by row` gives the literal row-level split). Writes `train.parquet`, `test.parquet` and an auditable `manifest.json` (sizes, per-kind counts, index hash) under `output/data`, plus an `images` symlink so relative file references keep resolving.
  - `safeline.train` gained `--random_order`: fully shuffle each epoch's rows (uniform across kinds) instead of the default kind-stratified round-robin interleaving; `RANDOM_ORDER=1` is now the default of `scripts/run_warmup.sh` / `run_sft.sh` / `run_rl.sh`, so warmup, SFT and RL all train on randomly ordered data.
  - `bin/run_pipeline_27b.sh` now runs stage 0 `prepare_data` (skipped when the split exists, `FORCE_SPLIT=1` to redo) and trains on `output/data/train.parquet` with `SEED=2030`; after RL it scores base/warmup/SFT/RL on the held-out test split (`bin/analyze_sft.py --test_data`, `TEST_VAL_N=1000` rows) into `output/logs/27b-test-report.md`.
  - `bin/analyze_sft.py` accepts `--rl` checkpoints and `--test_data` (evaluation on the prepared test split instead of the in-loop validation split).
- RLCD tuning (P1/P2/P3):
  - GRPO advantage now uses raw group-centred rewards `g - mean(g)` (no per-group std rescaling; `normalize=True` retains the old behaviour), preserving reward-difference magnitudes; GRPO default `--group_size` raised from 2 to 4;
  - RL defaults regularised: LoRA lr `1e-5` / head lr `2e-5`, `--sft_w` default `0.5`, script default `KL_W=0.2`; `sft_anchor` now includes `rps_w * RPS(score)` on score rows;
  - `scripts/chain_9b_to_27b.sh` RL stages updated to `GROUP_SIZE=4 REWARD=brier KL_W=0.2 SFT_W=0.5 LR=1e-5 HEAD_LR=2e-5`;

- Project renamed from `train-jev` to `safeline`; all imports, commands and documentation updated.
- Removed unrelated historical files (`docs/`, `data/`, `examples/`, `reports/`, `CHANGELOG.md`, `CONTRIBUTING.md`, `README_EN.md`, legacy serve/evaluate/assets modules, old scripts and tests).
- `safeline/modeling.py` was split into the `safeline/modeling/` package (protocol, encoder mixin, FSDP mixin, weight mixin, base, families, checkpoint, utils) with inheritance `SafelineFamily(MultimodalEncodingMixin, FSDPShardingMixin, WeightLoadingMixin)` and `Gemma4UnifiedFamily(Gemma4Family)`.
- Output conventions: model checkpoints under `./output/models`, logs under `./output/logs`, training scripts under `./scripts`.
- Base-weight loading switched to streaming safetensors reads (rank 0 reads per tensor/row chunk/shard and broadcasts), avoiding materialising full 30B+ CausalLMs.
- Gemma4-Unified checkpoint keys are mapped back to legacy vision-embedder names during loading.
- LoRA adapters in existing checkpoints are loaded using the rank/alpha/dropout stored in `adapter_config.json` when resuming or initialising from a checkpoint.
- Hugging Face Hub kernels are disabled by default (`USE_HUB_KERNELS=0`) for offline operation.

### Fixed

- LoRA adapters initialised on meta-device models are now materialised (kaiming-uniform A, zero B) after `to_empty`.
- Scalar persistent buffers (e.g. Gemma4 clipped-linear statistics) are broadcast correctly on load.
- Qwen4's 20B-parameter n-gram embedding is sharded as an isolated FSDP2 unit and kept on GPU even with `--cpu_offload`, since its forward reads `weight.device` directly.
- GRPO groups are kept within a rank; `--batch % (world * group_size) == 0` is validated.
- Warmup checkpoints save only the decision head (`head.pt` + metadata); SFT/RL restore the head from any `--init` checkpoint.
- Serving inference applies the decision head's per-kind slot selection once (no duplicate slicing).
- RL with an active frozen reference model now also runs the reference forward in the zero-weight padding branch, preventing FSDP collective mismatch when ranks have different micro-batch counts (e.g. 2-GPU GRPO).
- Multipart asset uploads accept explicit `part` references and validate bounded sizes.
- `safeline/data.py` loader updated for the refreshed corpus: new `version` field carried through, absolute image paths supported, null/JSON/python-literal/numpy-repr option/target cells parsed, and choice/score targets that deviate from unit sum by rounding (observed 0.95–1.05) are renormalised with negative values rejected.
- `safeline/data.py` accepts the renamed option column (`options`; legacy `criteria` still supported) and the new pre-normalised `noul` representation (`options=["false","true"]`, two-element `target=[1-p, p]`); legacy `noul` rows with a single P(yes) target are still expanded.
- `safeline/data.py` loader updated for the newest schema: image paths are read from the `file` column (with `modality` validation, e.g. `"image"`) while legacy `state` is still accepted; empty `state` values fall back to `file`; normalised rows carry both `state`/`file` and `image`.
- RLCD default epoch count is now **3** (`--epochs`/`EPOCHS` still override; warmup/SFT remain 1 epoch by default).

### Chained Qwen3.5-9B → Qwen3.8-27B training (`scripts/chain_9b_to_27b.sh`)

- Added `scripts/chain_9b_to_27b.sh`: waits for Qwen3.5-9B SFT to finish, runs Qwen3.5-9B RLCD (3 epochs), then trains Qwen3.8-27B (warmup 1 epoch → SFT 2 epochs → RL 3 epochs, LoRA r=32) with a free-memory guard.
- CPU-offload analysis for Qwen3.8-27B LoRA (r=32) on 2×96 GB GPUs:
  - model size 26.09B parameters, 55.6 GB checkpoint; 249.5M LoRA trainable parameters (1.0 GB fp32) + 0.22M decision head;
  - FSDP2-sharded bf16 base ≈ 25.8 GB/GPU; measured smoke peaks ≈ 34 GB/GPU for SFT and ≈ 64 GB/GPU for RL (with frozen reference model), well under the 95 GB capacity;
  - therefore `--cpu_offload` is **not required** for Qwen3.8-27B LoRA on 2 GPUs; the chain script still skips 27B training if GPU0 has < 72 GB free (`NEED_FREE_MB`).

### Known limitations

- The original Qwen4 tokenizer depends on `xgrammar/tvm_ffi`; offline environments use the bundled `tokenizer-compat` fast tokenizer, which does not affect prompt rendering or the verbalizer protocol.
- Full fine-tuning of 27B/30B/35B models on dual 96 GB GPUs requires `--cpu_offload` and a suitable `--micro_tokens`; measure per-script memory and step time for each model.
- RLCD hyper-parameters (reference KL, learning rate, step budget) still require tuning per model family; the RL stage did not yet outperform the SFT best checkpoint in the initial Gemma4-12B runs.

## Validation record

- **CPU unit tests**: 23 passed (`tests/test_core.py`, `tests/test_modeling.py`, `tests/test_scripts.py`).
- **Integration smoke tests**: Qwen3.5-4B warmup / SFT LoRA / SFT full / warmup→SFT→RL chain, Gemma4-E2B SFT LoRA (run when local models and data are available).
- **Real-model smoke validation (1 step + eval)** on all nine target models:
  - Qwen3.5-4B: warmup, SFT (LoRA / full / 2-GPU / cpu_offload + save_state + resume), RL LoRA (GRPO + KL reference, REINFORCE);
  - Qwen3.5-9B: SFT LoRA;
  - Qwen3.8-27B: SFT LoRA;
  - Qwen4-35B-A3B: SFT LoRA (`cpu_offload`, isolated huge n-gram sharding);
  - Gemma4-E2B-it: warmup, SFT (LoRA / full), warmup→SFT→RL chain, RL full;
  - Gemma4-E4B-it, Gemma4-12B-it (Gemma4-Unified), Gemma4-26B-A4B-it: SFT LoRA;
  - Muse-Glimmer-1.5-30B: SFT LoRA.
- **Deployment validation**: Gemma4-12B SFT best checkpoint served on `0.0.0.0:20190`; verified noul/choice (up to 32 options)/score, multipart and base64 assets, multi-image and text-only requests.
