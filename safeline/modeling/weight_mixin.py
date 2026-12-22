# -*- coding: utf-8 -*-
"""Base-weight loading mixin shared by all model families.

Streams weights directly from safetensors shards on rank 0 (one tensor, row
chunk or sharded n-gram table at a time) and broadcasts them into the
FSDP2-sharded body, avoiding materialising a full CausalLM in host memory.
"""
import json
import math
import os

import torch

from safeline.data import NUM_SLOTS
from safeline.modeling.utils import _canonical_key


class WeightLoadingMixin:
    """Streaming safetensors loader and shard broadcasting helpers."""

    def copy_source_to_sharded(self, body, src_state, rank, world, dev):
        """Broadcast tensors from rank 0's ``src_state`` into the FSDP-sharded ``body``.

        Parameters are DTensors sharded on dim 0 with ``torch.chunk`` semantics;
        persistent buffers are replicated. ``src_state`` may be ``None`` on
        non-zero ranks.
        """
        import torch.distributed as dist

        sd = body.state_dict()
        for key, dst in sd.items():
            if "lora_" in key:
                continue  # PEFT adapter weights are loaded separately
            src_key = _canonical_key(key)
            if rank == 0 and src_key not in src_state:
                raise KeyError(f"source checkpoint is missing parameter {src_key}")
            shape = tuple(dst.shape)
            if len(shape) == 0:
                # Scalar persistent buffers (e.g. Gemma4 clipped-linear min/max statistics).
                buf = (src_state[src_key].detach().to(device=dev, dtype=dst.dtype).contiguous()
                       if rank == 0 else torch.empty((), dtype=dst.dtype, device=dev))
                if world > 1:
                    dist.broadcast(buf, src=0)
                if dst.numel() != 0:
                    dst.copy_(buf.to(device=dst.device, dtype=dst.dtype))
                continue
            # Broadcast very large tensors (e.g. Qwen4's 20B n-gram embedding) in row chunks
            # to keep the temporary device buffer bounded.
            row_chunk = max(1, (64_000_000 // max(1, math.prod(shape[1:]))) if len(shape) > 0 else shape[0])
            for r0 in range(0, shape[0], row_chunk):
                r1 = min(shape[0], r0 + row_chunk)
                sub_shape = (r1 - r0,) + shape[1:]
                if rank == 0:
                    buf = src_state[src_key][r0:r1].detach().to(device=dev, dtype=torch.bfloat16).contiguous()
                else:
                    buf = torch.empty(sub_shape, dtype=torch.bfloat16, device=dev)
                if world > 1:
                    dist.broadcast(buf, src=0)
                self._copy_rows(dst, buf, rank, world, r0, r1, shape[0])
                del buf

    @staticmethod
    def _copy_into_dst(dst, buf, rank, world):
        """Copy a full bf16 tensor into a local shard (DTensor) or a replicated buffer."""
        if isinstance(dst, torch.Tensor) and hasattr(dst, "to_local"):
            local = dst.to_local()
            if local.numel() == 0:
                return
            n = dst.shape[0]
            chunk = math.ceil(n / world)
            start = min(rank * chunk, n)
            size = min(chunk, n - start)
            local.copy_(buf[start: start + size].to(device=local.device, dtype=local.dtype))
            return
        if isinstance(dst, torch.Tensor):
            if dst.numel() == 0:
                return
            dst.copy_(buf.to(device=dst.device, dtype=dst.dtype))
            return
        # state_dict may contain non-tensor entries in exotic models; ignore them
        return

    @staticmethod
    def _copy_rows(dst, buf, rank, world, r0, r1, total_rows):
        """Copy rows ``r0:r1`` of a full tensor into the local shard / replica."""
        if isinstance(dst, torch.Tensor) and hasattr(dst, "to_local"):
            local = dst.to_local()
            if local.numel() == 0:
                return
            chunk = math.ceil(total_rows / world)
            start, stop = rank * chunk, min((rank + 1) * chunk, total_rows)
            lo, hi = max(r0, start), min(r1, stop)
            if lo >= hi:
                return
            local[lo - start: hi - start].copy_(
                buf[lo - r0: hi - r0].to(device=local.device, dtype=local.dtype))
            return
        if isinstance(dst, torch.Tensor):
            if dst.numel() == 0:
                return
            dst[r0:r1].copy_(buf.to(device=dst.device, dtype=dst.dtype))

    def load_base_state(self, body, rank, world, dev):
        """Stream base weights from safetensors into the sharded body; return 43 verbalizer lm_head rows.

        Only rank 0 reads the checkpoint, one tensor (or one row chunk, or one
        Qwen4 n-gram embedding shard) at a time, and broadcasts to the other
        ranks. This keeps host memory independent of model size and avoids
        materialising a full CausalLM (which matters for 30B+ models).
        """
        import json

        import torch.distributed as dist
        from safetensors import safe_open

        base = self.base
        index_path = os.path.join(base, "model.safetensors.index.json")
        if os.path.exists(index_path):
            weight_map = json.load(open(index_path))["weight_map"]
        else:
            weight_map = {}
        single_path = os.path.join(base, "model.safetensors")
        text_cfg = getattr(self.config, "text_config", self.config)
        rows = torch.empty(NUM_SLOTS, int(text_cfg.hidden_size), dtype=torch.float32, device=dev)
        handles = {}
        try:
            single_keys = None

            def open_key(key):
                """Return the safetensors handle containing ``key`` (or None if absent)."""
                nonlocal single_keys
                if not os.path.exists(index_path):
                    if "single" not in handles:
                        handles["single"] = safe_open(single_path, framework="pt", device="cpu")
                        single_keys = set(handles["single"].keys())
                    return handles["single"] if key in single_keys else None
                shard = weight_map.get(key)
                if shard is None:
                    return None
                if shard not in handles:
                    handles[shard] = safe_open(os.path.join(base, shard), framework="pt", device="cpu")
                return handles[shard]

            # Gemma4-Unified checkpoints store the encoder-free vision embedder under
            # legacy names; map model keys back to the checkpoint layout.
            gemma4u_rename = (
                ("embed_vision.patch_ln1", "vision_embedder.patch_ln1"),
                ("embed_vision.patch_dense", "vision_embedder.patch_dense"),
                ("embed_vision.patch_ln2", "vision_embedder.patch_ln2"),
                ("embed_vision.pos_embedding", "vision_embedder.pos_embedding"),
                ("embed_vision.pos_norm", "vision_embedder.pos_norm"),
                ("embed_vision.multimodal_embedder.embedding_projection", "embed_vision.embedding_projection"),
            )

            def checkpoint_key(model_key):
                """Map a body-model state-dict key to its checkpoint key (``model.`` prefix)."""
                if self.family == "gemma4_unified":
                    for src, dst in gemma4u_rename:
                        if model_key == src or model_key.startswith(src + "."):
                            return "model." + dst + model_key[len(src):]
                return "model." + model_key

            def read_rows(key, r0, r1, ndim):
                """Read rows ``[r0:r1)`` of checkpoint tensor ``key`` in bf16 (or None if missing)."""
                h = open_key(key)
                if h is None:
                    return None
                sl = h.get_slice(key)
                part = sl[r0:r1, :] if ndim > 1 else sl[r0:r1]
                return part.to(dtype=torch.bfloat16)

            # Verbalizer rows for the decision head come from lm_head, or from the
            # tied input embedding when the checkpoint does not store lm_head.
            if rank == 0:
                lm_key = None
                try:
                    h = open_key("lm_head.weight")
                    if h is not None and "lm_head.weight" in h.keys():
                        lm_key = "lm_head.weight"
                except Exception:
                    lm_key = None
                if lm_key is None:
                    lm_key = "model.language_model.embed_tokens.weight"
                h = open_key(lm_key)
                sl = h.get_slice(lm_key)
                ids = list(self.verbalizer_ids)
                rows.copy_(sl[ids, :].to(dtype=torch.float32))
            if world > 1:
                dist.broadcast(rows, src=0)

            for key, dst in body.state_dict().items():
                if "lora_" in key:
                    continue
                ck_key = checkpoint_key(_canonical_key(key))
                shape = tuple(dst.shape)
                if len(shape) == 0:
                    if rank == 0:
                        h = open_key(ck_key)
                        if h is None:
                            raise KeyError(f"source checkpoint is missing buffer {ck_key}")
                        buf = h.get_tensor(ck_key).to(dtype=dst.dtype).to(dev).contiguous()
                    else:
                        buf = torch.empty((), dtype=dst.dtype, device=dev)
                    if world > 1:
                        dist.broadcast(buf, src=0)
                    if dst.numel() != 0:
                        dst.copy_(buf.to(device=dst.device, dtype=dst.dtype))
                    continue

                # Qwen4 shards the n-gram embedding into split_ngram_parts files; gather its
                # rows in order. Other keys are streamed in row chunks to bound memory.
                if "ngram_embedding.weight" in key:
                    self._load_qwen4_ngram(dst, key, ck_key, weight_map, open_key, rank, world, dev, dist)
                    continue

                row_chunk = max(1, 64_000_000 // max(1, math.prod(shape[1:])))
                for r0 in range(0, shape[0], row_chunk):
                    r1 = min(shape[0], r0 + row_chunk)
                    sub_shape = (r1 - r0,) + shape[1:]
                    if rank == 0:
                        buf = read_rows(ck_key, r0, r1, len(shape))
                        if buf is None:
                            raise KeyError(f"source checkpoint is missing parameter {ck_key}")
                        buf = buf.to(device=dev, dtype=torch.bfloat16).contiguous()
                    else:
                        buf = torch.empty(sub_shape, dtype=torch.bfloat16, device=dev)
                    if world > 1:
                        dist.broadcast(buf, src=0)
                    self._copy_rows(dst, buf, rank, world, r0, r1, shape[0])
                    del buf
        finally:
            for h in handles.values():
                try:
                    h.close()
                except Exception:
                    pass
        return rows

    def _load_qwen4_ngram(self, dst, key, ck_key, weight_map, open_key, rank, world, dev, dist):
        """Load a sharded Qwen4 n-gram embedding (``...shard_K.weight``) into ``dst``.

        The shards are concatenated on dim 0 in numeric shard order to recover
        the full ``[vocab, dim]`` table; rows are then broadcast in chunks.
        """
        prefix = "model." + _canonical_key(key).rsplit(".weight", 1)[0]
        shard_names = [k for k in weight_map if k.startswith("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_")]
        if not shard_names:
            shard_names = [k for k in weight_map if ".ngram_embedding.shard_" in k]
        if not shard_names:
            # Single unsharded tensor.
            shape = tuple(dst.shape)
            row_chunk = max(1, 64_000_000 // max(1, math.prod(shape[1:])))
            for r0 in range(0, shape[0], row_chunk):
                r1 = min(shape[0], r0 + row_chunk)
                if rank == 0:
                    raw = open_key(ck_key)
                    buf = raw.get_slice(ck_key)[r0:r1, :].to(dtype=torch.bfloat16).to(dev).contiguous()
                else:
                    buf = torch.empty((r1 - r0,) + shape[1:], dtype=torch.bfloat16, device=dev)
                if world > 1:
                    dist.broadcast(buf, src=0)
                self._copy_rows(dst, buf, rank, world, r0, r1, shape[0])
            return
        shard_names.sort(key=lambda s: int(s.rsplit("shard_", 1)[1].split(".", 1)[0]))
        shape = tuple(dst.shape)
        row_chunk = max(1, 64_000_000 // max(1, math.prod(shape[1:])))
        total_rows = 0
        shard_sizes = []
        for name in shard_names:
            h = open_key(name)
            shard_sizes.append(h.get_slice(name).get_shape()[0])
        starts = []
        acc = 0
        for size in shard_sizes:
            starts.append(acc)
            acc += size
        if acc != shape[0]:
            raise ValueError(f"ngram shards sum to {acc} rows but model expects {shape[0]}")
        for r0 in range(0, shape[0], row_chunk):
            r1 = min(shape[0], r0 + row_chunk)
            n = r1 - r0
            if rank == 0:
                buf = torch.empty((n,) + shape[1:], dtype=torch.bfloat16, device=dev)
                for si, (name, start, size) in enumerate(zip(shard_names, starts, shard_sizes)):
                    lo, hi = max(r0, start), min(r1, start + size)
                    if lo >= hi:
                        continue
                    h = open_key(name)
                    part = h.get_slice(name)[lo - start: hi - start, :].to(dtype=torch.bfloat16)
                    buf[lo - r0: hi - r0].copy_(part.to(dev))
            else:
                buf = torch.empty((n,) + shape[1:], dtype=torch.bfloat16, device=dev)
            if world > 1:
                dist.broadcast(buf, src=0)
            self._copy_rows(dst, buf, rank, world, r0, r1, shape[0])
            del buf

