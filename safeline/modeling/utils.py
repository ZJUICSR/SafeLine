# -*- coding: utf-8 -*-
"""Path and registry utilities shared by the modeling package."""
import os
from pathlib import Path

import torch
import torch.nn as nn

from safeline.data import IMAGE_TOKENS


def _canonical_key(key):
    """Strip PEFT ``.base_layer`` wrappers from a model state-dict key."""
    return key.replace(".base_layer.", ".")


def resolve_base_dir(base):
    """Resolve a model directory, descending into a single subdirectory when needed.

    Some local checkpoints (e.g. Qwen3.8-27B) keep config/weights in a nested
    ``Qwen/Qwen3___8-27B`` directory; calling ``from_pretrained`` on the outer
    directory would miss the weights.
    """
    path = Path(base).expanduser()
    if not path.is_dir():
        return str(path)
    has_config = (path / "config.json").exists()
    has_weights = (path / "model.safetensors.index.json").exists() or any(path.glob("*.safetensors"))
    if has_config and has_weights:
        return str(path)
    candidates = []
    for cfg in path.rglob("config.json"):
        d = cfg.parent
        if d == path:
            continue
        if (d / "model.safetensors.index.json").exists() or any(d.glob("*.safetensors")):
            candidates.append(d)
    if len(candidates) == 1:
        return str(candidates[0])
    return str(path)

