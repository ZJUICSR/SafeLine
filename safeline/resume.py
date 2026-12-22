# -*- coding: utf-8 -*-
"""Resumable training state shared by warmup, SFT and RL stages.

``<dir>/`` holds trainable model weights and optimizer state written with
``torch.distributed.checkpoint`` (FSDP2 shards for backbone parameters, one
replica for the replicated decision head; frozen parameters are skipped),
``meta.json`` (next step, best metric, history) and ``rng_<rank>.pt``. Data
order needs no state because sampling and augmentation are seeded by the step.
A new state is written to ``<dir>.tmp`` and swapped in only when complete.
"""
import json
import os
import random
import shutil

import torch
import torch.distributed as dist
import torch.nn as nn


def _options(strict=True):
    """Build :class:`StateDictOptions` that skip frozen parameters."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions

    # Frozen (LoRA base or warmup backbone) weights are not saved, so loading
    # must not require them.
    return StateDictOptions(ignore_frozen_params=True, strict=strict)


def _rng_state():
    """Capture Python, CPU and CUDA random-number generator states as a dict."""
    return {
        "py": random.getstate(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def _set_rng_state(state):
    """Restore Python, CPU and CUDA random-number generator states from a dict."""
    random.setstate(state["py"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def _find(path):
    """Return the last complete state directory (``path`` or ``path.old``), or None."""
    for candidate in (path, path + ".old"):
        if os.path.exists(os.path.join(candidate, "meta.json")):
            return candidate
    return None


def require_state(path):
    """Fail early when ``--resume`` is requested without a completed state."""
    found = _find(path)
    if found is None:
        raise FileNotFoundError(
            f"No completed training state at {path} or {path}.old; "
            "an inference checkpoint cannot resume optimizer/RNG state"
        )
    return found


def save_state(path, body, head, opt, meta):
    """Collectively save trainable weights, optimizer state, RNG and metadata."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    rank, tmp = dist.get_rank(), path + ".tmp"
    if rank == 0 and os.path.exists(tmp):
        shutil.rmtree(tmp)
    dist.barrier()
    model_state, optim_state = get_state_dict(
        nn.ModuleDict({"body": body, "head": head}), opt, options=_options()
    )
    dcp.save({"model": model_state, "optim": optim_state}, checkpoint_id=tmp)
    torch.save(_rng_state(), os.path.join(tmp, f"rng_{rank}.pt"))
    dist.barrier()
    if rank == 0:
        with open(os.path.join(tmp, "meta.json"), "w") as f:
            json.dump(dict(meta, world=dist.get_world_size()), f)
        if os.path.exists(path):
            os.replace(path, path + ".old")
        os.replace(tmp, path)
        shutil.rmtree(path + ".old", ignore_errors=True)
    dist.barrier()


def load_state(path, body, head, opt):
    """Collectively restore weights, optimizer and RNG in place. -> saved meta dict or None."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    found = _find(path)
    if found is None:
        return None
    with open(os.path.join(found, "meta.json")) as f:
        meta = json.load(f)
    if meta["world"] != dist.get_world_size():
        raise ValueError(
            f"{found} was written by {meta['world']} ranks, now {dist.get_world_size()}; "
            "restart from a matching world size"
        )
    mods = nn.ModuleDict({"body": body, "head": head})
    model_state, optim_state = get_state_dict(mods, opt, options=_options())
    dcp.load({"model": model_state, "optim": optim_state}, checkpoint_id=found)
    res = set_state_dict(
        mods,
        opt,
        model_state_dict=model_state,
        optim_state_dict=optim_state,
        options=_options(strict=False),
    )
    frozen = {n for n, p in mods.named_parameters() if not p.requires_grad}
    missing = [k for k in res.missing_keys if k not in frozen]
    if missing or res.unexpected_keys:
        raise ValueError(
            f"{found} does not match the model: missing {missing[:5]} unexpected {res.unexpected_keys[:5]}"
        )
    _set_rng_state(torch.load(os.path.join(found, f"rng_{dist.get_rank()}.pt"), weights_only=False))
    return meta
