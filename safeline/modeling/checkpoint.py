# -*- coding: utf-8 -*-
"""FSDP2 sharded-body construction and checkpoint save/load helpers."""
import json
import math
import os

import torch

from safeline.data import RANGES
from safeline.modeling.utils import _canonical_key


def load_sharded_body(family, base, init_checkpoint, mode, rank, world, dev, cpu_offload,
                      verbalizer_ids, lora_r=32, lora_alpha=32, lora_dropout=0.05):
    """Build the FSDP2-sharded body and load weights.

    ``mode`` is ``"full"`` (fp32 master weights, all parameters trainable),
    ``"lora"`` (bf16 base weights with fp32 PEFT adapters on all linear
    projections) or ``"frozen"`` (bf16 weights with every parameter frozen;
    used for warmup and reference models). ``init_checkpoint`` may be empty
    (base model) or point to a safeline checkpoint directory (full model, LoRA
    adapter or head-only head.pt).

    Returns ``(body, peft_config, init_rows)`` where ``init_rows`` are the 43
    fp32 lm_head rows used to initialise the decision head, or ``None`` when
    the caller should restore the head from the checkpoint's ``head.pt``.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy

    family.verbalizer_ids = verbalizer_ids
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    # Full mode keeps fp32 master weights; LoRA and frozen modes keep bf16 base weights
    # (PEFT adapters are cast to fp32 below).
    base_dtype = torch.float32 if mode == "full" else torch.bfloat16
    body = family.build_meta_body(dtype=base_dtype)
    peft_config = None
    wrap_lora = mode in ("lora", "lora_ref")
    if wrap_lora:
        from peft import LoraConfig, get_peft_model

        # When resuming/initialising from a saved LoRA adapter, honour its rank and
        # scaling so that existing checkpoints remain loadable regardless of defaults.
        if init_checkpoint and os.path.exists(os.path.join(init_checkpoint, "adapter_config.json")):
            saved = LoraConfig.from_pretrained(init_checkpoint)
            lora_r, lora_alpha, lora_dropout = saved.r, saved.lora_alpha, saved.lora_dropout
        wrapped = get_peft_model(
            body,
            LoraConfig(
                r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                target_modules="all-linear", bias="none",
            ),
        )
        body = wrapped.base_model.model
        peft_config = wrapped.peft_config["default"]
        # Keep adapter weights in fp32 while the frozen base stays bf16.
        with torch.no_grad():
            for name, param in body.named_parameters():
                if "lora_" in name:
                    param.data = param.data.to(torch.float32)

    body = family.shard(body, mp, cpu_offload=cpu_offload)

    if cpu_offload:
        body.to_empty(device="cpu")
        for module in body.modules():
            for name, buf in module._buffers.items():
                if buf is not None:
                    module._buffers[name] = buf.to(dev)
    else:
        body.to_empty(device=dev)
    # Huge units stay resident on GPU even with cpu_offload: their forward reads
    # ``weight.device`` directly (e.g. Qwen4 n-gram embedding).
    if cpu_offload:
        for module in getattr(body, "_safeline_huge_modules", []):
            module.to(dev)
    with torch.no_grad():
        family.init_nonpersistent(body, dev)
        if wrap_lora:
            # Materialise PEFT adapter weights on the meta-built model (PEFT initialisation:
            # kaiming-uniform A, zero B so the adapter starts as an identity).
            for name, param in body.named_parameters():
                if "lora_A" in name:
                    gan = param.shape[1]
                    bound = 1.0 / math.sqrt(gan)
                    param.uniform_(-bound, bound)
                elif "lora_B" in name:
                    param.zero_()

    init_is_adapter = bool(init_checkpoint) and os.path.exists(
        os.path.join(init_checkpoint, "adapter_config.json"))
    init_is_full = bool(init_checkpoint) and os.path.exists(
        os.path.join(init_checkpoint, "model.safetensors"))

    init_rows = None
    if not init_checkpoint:
        init_rows = family.load_base_state(body, rank, world, dev)
    elif init_is_adapter:
        if not wrap_lora:
            raise ValueError("a LoRA adapter checkpoint can only initialise --mode lora")
        init_rows = family.load_base_state(body, rank, world, dev)
        load_lora_adapter(body, init_checkpoint, rank, dev)
    elif init_is_full:
        load_full_checkpoint_into_sharded(family, body, init_checkpoint, rank, world, dev)
    else:
        # Head-only checkpoint (warmup output): backbone stays at the base model.
        init_rows = family.load_base_state(body, rank, world, dev)
    if mode in ("frozen", "lora_ref"):
        for param in body.parameters():
            param.requires_grad_(False)
    return body, peft_config, init_rows



def load_lora_adapter(body, ckpt, rank, dev):
    """Copy PEFT adapter tensors from ``ckpt/adapter_model.safetensors`` into the sharded body."""
    from safetensors.torch import load_file

    sd = load_file(os.path.join(ckpt, "adapter_model.safetensors"))
    # PEFT strips the adapter name in saved files; map ``lora_A.weight`` -> ``lora_A.default.weight``.
    mapped = {}
    for key, val in sd.items():
        if ".lora_A." in key and ".default." not in key:
            key = key.replace(".lora_A.", ".lora_A.default.")
        elif ".lora_B." in key and ".default." not in key:
            key = key.replace(".lora_B.", ".lora_B.default.")
        mapped[key] = val
    target = body.state_dict()
    missing = [k for k in mapped if k not in target]
    if missing:
        raise KeyError(f"adapter keys not present in model: {missing[:5]}")
    from torch.distributed import broadcast

    for key, dst in target.items():
        if key not in mapped:
            continue
        local = dst.to_local() if hasattr(dst, "to_local") else dst
        if local.numel() == 0:
            continue
        n = dst.shape[0]
        chunk = math.ceil(n / dist_world())
        start = min(rank * chunk, n)
        rows = min(chunk, n - start)
        val = mapped[key].to(dev) if rank == 0 else torch.empty(
            tuple(mapped[key].shape), dtype=mapped[key].dtype, device=dev)
        if dist_world() > 1:
            broadcast(val, src=0)
        if hasattr(dst, "to_local"):
            local.copy_(val[start: start + rows].to(device=local.device, dtype=local.dtype))
        else:
            local.copy_(val.to(device=local.device, dtype=local.dtype))



def dist_world():
    """Return the current distributed world size (1 when torch.distributed is not initialised)."""
    import torch.distributed as dist

    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1



def load_full_checkpoint_into_sharded(family, body, ckpt, rank, world, dev):
    """Load a safeline full checkpoint (``model.safetensors``) into the sharded body."""
    from safetensors.torch import load_file

    src_state = load_file(os.path.join(ckpt, "model.safetensors")) if rank == 0 else None
    family.copy_source_to_sharded(body, src_state, rank, world, dev)
    if rank == 0:
        del src_state



def load_inference_model(family, ckpt, device, dtype=torch.bfloat16, lora_r=32, lora_alpha=32,
                         lora_dropout=0.05):
    """Load a non-sharded inference body from a safeline checkpoint.

    Supports LoRA adapter checkpoints (PEFT adapters merged in memory over the
    bf16 base) and full-weight safeline checkpoints.  Audio towers are pruned
    before adapter injection so the module layout matches training.
    Returns ``(body, peft_config_or_None)``.
    """
    from transformers import AutoModelForImageTextToText

    full = AutoModelForImageTextToText.from_pretrained(
        family.base, dtype=dtype, use_kernels=False
    )
    body = family.prune_body(full.model)
    adapter_path = os.path.join(ckpt, "adapter_config.json")
    full_path = os.path.join(ckpt, "model.safetensors")
    peft_config = None
    if os.path.exists(adapter_path):
        from peft import LoraConfig, get_peft_model
        from peft.utils.save_and_load import set_peft_model_state_dict
        from safetensors.torch import load_file

        config = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules="all-linear", bias="none",
        )
        try:
            saved = LoraConfig.from_pretrained(ckpt)
            config.r = saved.r
            config.lora_alpha = saved.lora_alpha
            config.lora_dropout = saved.lora_dropout
        except Exception:
            pass
        wrapped = get_peft_model(body, config)
        body = wrapped.base_model.model
        peft_config = wrapped.peft_config["default"]
        state = load_file(os.path.join(ckpt, "adapter_model.safetensors"))
        set_peft_model_state_dict(body, state)
    elif os.path.exists(full_path):
        from safetensors.torch import load_file

        state = load_file(full_path)
        body.load_state_dict(state, strict=False)
    body = body.to(device)
    body.eval()
    return body, peft_config


def load_inference_head(family, body, ckpt, device, verbalizer_ids=None):
    """Build the fp32 decision head at ``device`` from ``ckpt/head.pt`` or the base ``lm_head``."""
    from safeline.modeling.protocol import DecisionHead

    dim = family.hidden_size(body)
    softcap, multiplier = family.logit_transform()
    head_path = os.path.join(ckpt, "head.pt") if ckpt else ""
    if head_path and os.path.exists(head_path):
        state = torch.load(head_path, map_location="cpu", weights_only=True)
        weight = state["weight"].float()
        head = DecisionHead(
            torch.zeros(weight.shape[0], weight.shape[1]),
            ranges=state.get("ranges") or RANGES,
            softcap=state.get("softcap", softcap),
            multiplier=state.get("multiplier", multiplier),
        )
        head.weight.data.copy_(weight)
        head.bias.data.copy_(state["bias"].float())
    else:
        if verbalizer_ids is None:
            raise ValueError("verbalizer_ids are required when the checkpoint has no head.pt")
        lm_head = body.get_output_embeddings() if hasattr(body, "get_output_embeddings") else None
        weight = lm_head.weight if lm_head is not None else body.get_input_embeddings().weight
        head = DecisionHead(weight[verbalizer_ids].detach().float(), softcap=softcap, multiplier=multiplier)
    head = head.to(device)
    head.eval()
    return head


def save_checkpoint(body, peft_config, head, out_dir, meta, rank, save_body=True):
    """Collectively gather trainable weights and save them on rank 0.

    Full mode writes ``model.safetensors`` (body weights, bf16) plus
    ``head.pt``. LoRA mode writes ``adapter_model.safetensors`` /
    ``adapter_config.json`` plus ``head.pt``. ``meta`` records the family,
    base path, stage and slot protocol. The state-dict collection is a
    collective operation and therefore runs on every rank.
    """
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    raw_sd = None
    if save_body:
        if peft_config is not None:
            from peft.utils.save_and_load import get_peft_model_state_dict

            raw_sd = get_peft_model_state_dict(body)
        else:
            raw_sd = get_model_state_dict(body, options=StateDictOptions(full_state_dict=True, cpu_offload=True))

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        from safetensors.torch import save_file

        if save_body and peft_config is not None:
            save_file(
                {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in raw_sd.items()},
                os.path.join(out_dir, "adapter_model.safetensors"),
                metadata={"format": "pt"},
            )
            cfg = peft_config.to_dict()
            cfg["target_modules"] = "all-linear"
            with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
                json.dump(cfg, f, indent=1)
        elif save_body:
            save_file(
                {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in raw_sd.items()},
                os.path.join(out_dir, "model.safetensors"),
                metadata={"format": "pt", "safeline": "full"},
            )
        torch.save({
            "weight": head.weight.detach().cpu(),
            "bias": head.bias.detach().cpu(),
            "verbalizer_ids": meta.get("verbalizer_ids"),
            "ranges": head.ranges,
            "softcap": head.softcap,
            "multiplier": head.multiplier,
            "base": meta.get("base"),
            "family": meta.get("family"),
            "stage": meta.get("stage"),
            "full": peft_config is None,
            "head_only": not save_body,
        }, os.path.join(out_dir, "head.pt"))
        with open(os.path.join(out_dir, "safeline_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
    del raw_sd
