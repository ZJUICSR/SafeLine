# -*- coding: utf-8 -*-
"""FSDP2 sharding mixin shared by all model families.

Provides per-layer sharding, CPU-offload support, isolated sharding of huge
leaf units (e.g. Qwen4's 20B-parameter n-gram embedding) and reconstruction of
non-persistent buffers (RoPE frequencies, scaled-embedding scales).
"""
import torch
import torch.nn as nn


class FSDPShardingMixin:
    """FSDP2 sharding and non-persistent buffer reconstruction helpers."""

    def layer_lists(self, body):
        """Return the lists of transformer blocks that FSDP2 should shard individually."""
        lists = []
        for name, module in body.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 0:
                leaf = name.split(".")[-1]
                if leaf in ("layers", "blocks"):
                    lists.append((name, list(module)))
        return lists

    def shard(self, body, mp_policy, cpu_offload=False, shard=True):
        """Apply FSDP2 ``fully_shard`` per layer list and at the root."""
        from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

        if not shard:
            return body
        kw = {"mp_policy": mp_policy}
        if cpu_offload:
            kw["offload_policy"] = CPUOffloadPolicy(pin_memory=True)
        # Wrap very large leaf submodules separately so that FSDP2 never has to
        # all-gather a multi-billion-parameter unit at once (e.g. Qwen4's 20B
        # parameter n-gram embedding in layer 1). The huge module stays resident
        # on the GPU (sharded) and its layer block is not wrapped again.
        huge = []
        for name, module in body.named_modules():
            if not isinstance(module, nn.Module) or isinstance(module, nn.ModuleList):
                continue
            own = sum(p.numel() for p in module.parameters(recurse=False))
            if own >= 2_000_000_000 and not any(name.startswith(h + ".") for h in huge):
                huge.append(name)
        huge_ids = set()
        for name in huge:
            module = body.get_submodule(name)
            huge_ids.add(id(module))
            # Keep huge tensors on GPU (sharded): some model code reads
            # ``weight.device`` during forward (e.g. Qwen4's n-gram embedding),
            # which must stay consistent with GPU activations.
            huge_kw = {"mp_policy": mp_policy}
            fully_shard(module, **huge_kw)
        # Mark the layer block(s) containing a huge unit so they are not re-wrapped.
        skip_blocks = set()
        for _, blocks in self.layer_lists(body):
            for block in blocks:
                if any(id(sub) in huge_ids for sub in block.modules()):
                    skip_blocks.add(id(block))
        for _, blocks in self.layer_lists(body):
            for block in blocks:
                if id(block) in skip_blocks:
                    continue
                fully_shard(block, **kw)
        fully_shard(body, **kw)
        body._safeline_huge_modules = [body.get_submodule(name) for name in huge]
        return body

    # --------------------------------------------------------- non-persistent
    def init_nonpersistent(self, body, dev):
        """Recompute non-persistent buffers (rotary frequencies, embedding scales) after meta init."""
        for module in body.modules():
            if hasattr(module, "rope_type"):
                self._init_rotary_module(module, dev)
            if hasattr(module, "scalar_embed_scale"):
                module.embed_scale = torch.tensor(
                    module.scalar_embed_scale, device=dev, dtype=torch.float32
                )

    @staticmethod
    def _call_rope_fn(fn, config, layer_type=None):
        """Call a transformers RoPE parameter function across API versions.

        Tries ``fn(config, layer_type=...)``, ``fn(config)`` and the legacy
        ``fn(config, device)`` signature, returning ``(inv_freq, scaling)``.
        """
        attempts = []
        if layer_type is not None:
            attempts.append(lambda: fn(config, layer_type=layer_type))
        attempts += [lambda: fn(config), lambda: fn(config, torch.device("cpu"))]
        last = None
        for attempt in attempts:
            try:
                out = attempt()
                if isinstance(out, tuple):
                    return out[0], out[1]
                return out, getattr(fn, "attention_scaling", 1.0)
            except TypeError as exc:
                last = exc
        raise last

    def _init_rotary_module(self, module, dev):
        """Recompute non-persistent RoPE buffers (``inv_freq`` / scaling) for one rotary module.

        Handles both single-type RoPE (text/vision) and Gemma4-style per-layer-type
        RoPE dicts that store ``<layer_type>_inv_freq`` buffers.
        """
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        rope_type = getattr(module, "rope_type", None)
        config = getattr(module, "config", None)
        if config is None:
            return
        with torch.no_grad():
            if isinstance(rope_type, dict) and hasattr(module, "rope_init_fns"):
                for layer_type, fn in module.rope_init_fns.items():
                    rope_config = config.per_layer_config[layer_type] if hasattr(
                        config, "per_layer_config") else config
                    inv, scaling = self._call_rope_fn(fn, rope_config, layer_type)
                    for prefix in ("inv_freq", "original_inv_freq"):
                        name = f"{layer_type}_{prefix}"
                        if hasattr(module, name):
                            buf = getattr(module, name)
                            buf.copy_(inv.to(device=buf.device, dtype=buf.dtype))
                    setattr(module, f"{layer_type}_attention_scaling", scaling)
                return
            fn = None
            if isinstance(rope_type, str):
                fn = getattr(module, f"compute_{rope_type}_rope_parameters", None)
                if fn is None and hasattr(module, "compute_default_rope_parameters"):
                    fn = module.compute_default_rope_parameters
                if fn is None:
                    fn = ROPE_INIT_FUNCTIONS.get(rope_type)
            if fn is None:
                return
            inv, scaling = self._call_rope_fn(fn, config)
            for prefix in ("inv_freq", "original_inv_freq"):
                if hasattr(module, prefix):
                    buf = getattr(module, prefix)
                    buf.copy_(inv.to(device=buf.device, dtype=buf.dtype))
            if hasattr(module, "attention_scaling"):
                module.attention_scaling = scaling

