"""End-to-end smoke tests on real model families (skipped when models/datasets are absent)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = "/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet"
QWEN = "/hub/models/Qwen/Qwen3.5-4B"
GEMMA = "/hub/models/google/gemma-4-E2B-it"


def _run(args, out, timeout=900):
    """Launch a one-rank training smoke test and return the completed process."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = env.get("SAFELINE_TEST_GPUS", "1")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "1",
           "--master_port", "29910", "-m", "safeline.train"] + args + ["--out", str(out)]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


@pytest.fixture
def ready():
    """Skip the test when the local Qwen/Gemma models or the dataset are unavailable."""
    if not (os.path.isdir(QWEN) and os.path.isdir(GEMMA) and os.path.exists(DATA)):
        pytest.skip("local models/dataset not available")


def _check(res, expect):
    """Assert the smoke run succeeded and printed the expected completion message."""
    assert res.returncode == 0, res.stderr[-2000:]
    assert expect in (res.stdout + res.stderr)


@pytest.mark.parametrize("stage,mode,extra", [
    ("warmup", "full", ["--head_lr", "2e-3"]),
    ("sft", "lora", ["--lora_r", "4", "--lora_alpha", "8"]),
    ("sft", "full", []),
])
def test_qwen35_4b_smoke(tmp_path, ready, stage, mode, extra):
    """Smoke-test warmup/SFT LoRA/SFT full stages on Qwen3.5-4B and check outputs."""
    out = tmp_path / f"qwen-{stage}-{mode}"
    args = ["--base", QWEN, "--data", DATA, "--stage", stage, "--mode", mode,
            "--steps", "2", "--max_steps", "1", "--batch", "2", "--micro_tokens", "2048",
            "--max_len", "2048", "--max_pixels", "65536", "--image_tokens", "128",
            "--eval_every", "1", "--val_images", "1", "--val_n", "2", "--no_gc"] + extra
    res = _run(args, out)
    _check(res, "done; best val KL")
    assert (out / "best" / "head.pt").exists() or (out / "best").is_dir()


def test_qwen35_4b_warmup_to_sft_to_rl_chain(tmp_path, ready):
    """Run warmup -> SFT LoRA -> RL GRPO end to end and check each checkpoint hand-off."""
    w = tmp_path / "warmup"
    res = _run(["--base", QWEN, "--data", DATA, "--stage", "warmup",
                "--steps", "2", "--max_steps", "1", "--batch", "2", "--micro_tokens", "2048",
                "--max_len", "2048", "--max_pixels", "65536", "--image_tokens", "128",
                "--eval_every", "1", "--val_images", "1", "--val_n", "2", "--no_gc"], w)
    _check(res, "done; best val KL")
    s = tmp_path / "sft"
    res = _run(["--base", QWEN, "--data", DATA, "--stage", "sft", "--mode", "lora",
                "--init", str(w / "best"), "--lora_r", "4", "--lora_alpha", "8",
                "--steps", "2", "--max_steps", "1", "--batch", "2", "--micro_tokens", "2048",
                "--max_len", "2048", "--max_pixels", "65536", "--image_tokens", "128",
                "--eval_every", "1", "--val_images", "1", "--val_n", "2", "--no_gc"], s)
    _check(res, "done; best val KL")
    r = tmp_path / "rl"
    res = _run(["--base", QWEN, "--data", DATA, "--stage", "rl", "--mode", "lora",
                "--init", str(s / "best"), "--algo", "grpo", "--group_size", "2", "--kl_w", "0.05",
                "--sft_w", "0.1", "--lora_r", "4", "--lora_alpha", "8",
                "--steps", "2", "--max_steps", "1", "--batch", "2", "--micro_tokens", "2048",
                "--max_len", "2048", "--max_pixels", "65536", "--image_tokens", "128",
                "--eval_every", "1", "--val_images", "1", "--val_n", "2", "--no_gc"], r)
    _check(res, "done; best val ECE")


def test_gemma4_e2b_smoke(tmp_path, ready):
    """Smoke-test Gemma4-E2B SFT LoRA training on multimodal batches."""
    out = tmp_path / "gemma-sft"
    res = _run(["--base", GEMMA, "--data", DATA, "--stage", "sft", "--mode", "lora",
                "--lora_r", "4", "--lora_alpha", "8", "--steps", "2", "--max_steps", "1",
                "--batch", "2", "--micro_tokens", "2048", "--max_len", "2048",
                "--image_tokens", "70", "--eval_every", "1", "--val_images", "1",
                "--val_n", "2", "--no_gc"], out)
    _check(res, "done; best val KL")
