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

### Changed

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
