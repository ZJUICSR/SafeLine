"""Check shell script defaults without loading models or touching GPUs."""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner(tmp_path):
    """Return a helper that runs a shell script against stub python/torchrun binaries."""
    bin_dir = tmp_path / "venv"
    bin_dir.mkdir()
    capture = tmp_path / "calls.jsonl"
    program = """#!/usr/bin/env python3
import json, os, sys
with open(os.environ['SCRIPT_CALLS'], 'a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
"""
    for name in ("python", "torchrun"):
        path = bin_dir / name
        path.write_text(program)
        path.chmod(0o755)

    def run(script, **settings):
        """Run a shell script with stub ``python``/``torchrun`` and capture its argv list."""
        env = os.environ.copy()
        for key in ("BASE", "OUT", "LOG_DIR", "NAME", "GPUS", "DATA", "INIT", "MODE", "STEPS", "MAX_STEPS",
                    "RESUME", "CPU_OFFLOAD", "NO_GC", "SAVE_STEPS", "LR", "HEAD_LR"):
            env.pop(key, None)
        env.update(PATH=str(bin_dir) + os.pathsep + env["PATH"], SCRIPT_CALLS=str(capture),
                   PYTHON=str(bin_dir / "python"), OUT=str(tmp_path / "output"),
                   LOG_DIR=str(tmp_path / "logs"), **settings)
        result = subprocess.run(["bash", str(ROOT / "scripts" / script)], env=env, capture_output=True, text=True)
        calls = [json.loads(line) for line in capture.read_text().splitlines()] if capture.exists() else []
        return result, calls

    return run


def value(args, flag):
    """Return the argument value immediately following ``flag``."""
    return args[args.index(flag) + 1]


def test_warmup_defaults(runner):
    """Verify run_warmup.sh default stage, base and data paths."""
    result, calls = runner("run_warmup.sh")
    assert result.returncode == 0, result.stderr
    args = calls[0]
    assert value(args, "--stage") == "warmup"
    assert value(args, "--base") == "/hub/models/Qwen/Qwen3.5-4B"
    assert value(args, "--data").endswith("Vision-Decision/train.parquet")
    assert value(args, "--out").startswith("/") and value(args, "--out").endswith("output")


def test_sft_modes_and_init(runner):
    """Verify run_sft.sh forwards --mode, --init and --base overrides."""
    result, calls = runner("run_sft.sh", MODE="full", INIT="output/models/warmup/best",
                           BASE="/hub/models/google/gemma-4-E2B-it")
    assert result.returncode == 0, result.stderr
    args = calls[0]
    assert value(args, "--stage") == "sft"
    assert value(args, "--mode") == "full"
    assert value(args, "--init") == "output/models/warmup/best"
    assert value(args, "--base") == "/hub/models/google/gemma-4-E2B-it"


def test_rl_requires_init_and_supports_lora_full(runner):
    """Verify run_rl.sh rejects a missing --init and forwards full-mode RL options."""
    result, calls = runner("run_rl.sh")
    assert result.returncode == 2 and calls == []
    # Provide a fake head.pt to pass the init check.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "head.pt").write_bytes(b"x")
        result, calls = runner("run_rl.sh", MODE="full", INIT=d, ALGO="reinforce", KL_W="0.05")
        assert result.returncode == 0, result.stderr
        args = calls[0]
        assert value(args, "--stage") == "rl"
        assert value(args, "--mode") == "full"
        assert value(args, "--algo") == "reinforce"
        assert value(args, "--kl_w") == "0.05"


def test_missing_resume_state_fails_before_training(runner):
    """Verify scripts exit with code 2 before training when RESUME=1 has no state."""
    for script in ("run_warmup.sh", "run_sft.sh"):
        result, calls = runner(script, RESUME="1")
        assert result.returncode == 2
        assert "No resumable training state" in result.stderr
        assert calls == []
