# -*- coding: utf-8 -*-
"""Concrete model-family wrappers and the family registry.

Each wrapper only overrides the family-specific hooks: processor construction,
image-budget keyword arguments, image-tensor collation, audio-tower pruning and
``lm_head`` logit post-processing.
"""
import os

import torch

from safeline.modeling.base import SafelineFamily
from safeline.modeling.utils import resolve_base_dir


class Qwen3_5Family(SafelineFamily):
    """Qwen3.5 / Qwen3.8 multimodal family (``Qwen3_5ForConditionalGeneration``)."""

    family = "qwen3_5"
    model_types = ("qwen3_5",)

    def image_kwargs(self, max_pixels, image_tokens):
        """Translate the visual-token budget into Qwen processor resize arguments."""
        # Qwen image processors resize by total pixel budget; each visual token covers
        # 2x2 patches of 16x16 pixels (1024 pixels).
        if image_tokens:
            max_pixels = int(image_tokens) * 1024
        return {"images_kwargs": {"size": {"shortest_edge": 32 * 32 * 4, "longest_edge": int(max_pixels)}}}

    def _collate_images(self, encs, device):
        """Stack Qwen pixel values and image grids along the batch dimension."""
        return {
            "pixel_values": torch.cat([e["pixel_values"] for e in encs], dim=0).to(device),
            "image_grid_thw": torch.cat([e["image_grid_thw"] for e in encs], dim=0).to(device),
        }


class Qwen4Family(SafelineFamily):
    """Qwen4-A3B MoE multimodal family (``Qwen4MoeForConditionalGeneration``)."""

    family = "qwen4_moe"
    model_types = ("qwen4_moe",)

    def load_processor(self):
        """Build a Qwen3-VL processor over the local ``tokenizer-compat`` tokenizer (no remote code)."""
        # The model repository ships custom Qwen4 tokenizer code requiring xgrammar/tvm_ffi;
        # ``tokenizer-compat`` provides a drop-in fast tokenizer without remote code.
        from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

        compat = os.path.join(self.base, "tokenizer-compat")
        tok_dir = compat if os.path.isdir(compat) else self.base
        tok = AutoTokenizer.from_pretrained(tok_dir)
        image_processor = AutoImageProcessor.from_pretrained(self.base)
        video_processor = AutoVideoProcessor.from_pretrained(self.base)
        return Qwen3VLProcessor(image_processor=image_processor, tokenizer=tok, video_processor=video_processor)

    def image_kwargs(self, max_pixels, image_tokens):
        """Translate the visual-token budget into Qwen4 processor resize arguments."""
        if image_tokens:
            max_pixels = int(image_tokens) * 1024
        return {"images_kwargs": {"size": {"shortest_edge": 32 * 32 * 4, "longest_edge": int(max_pixels)}}}

    def _collate_images(self, encs, device):
        """Stack Qwen4 pixel values and image grids along the batch dimension."""
        return {
            "pixel_values": torch.cat([e["pixel_values"] for e in encs], dim=0).to(device),
            "image_grid_thw": torch.cat([e["image_grid_thw"] for e in encs], dim=0).to(device),
        }


class Gemma4Family(SafelineFamily):
    """Gemma4 family with a SigLIP-style vision tower (``Gemma4ForConditionalGeneration``)."""

    family = "gemma4"
    model_types = ("gemma4",)

    def prune_body(self, body):
        """Remove unused audio towers from ``body`` to save memory and sharding work."""
        # Audio inputs are never used; dropping the audio towers saves memory and sharding work.
        for name in ("audio_tower", "embed_audio"):
            if hasattr(body, name):
                delattr(body, name)
        return body

    def image_kwargs(self, max_pixels, image_tokens):
        """Map the visual-token budget to Gemma's discrete ``max_soft_tokens`` setting."""
        del max_pixels
        if not image_tokens:
            image_tokens = 280  # processor default soft-token budget
        supported = (70, 140, 280, 560, 1120)
        count = min(supported, key=lambda x: abs(x - int(image_tokens)))
        return {"images_kwargs": {"max_soft_tokens": count}}

    def _collate_images(self, encs, device):
        """Pad Gemma image patches and 2-D position ids to a common patch count and stack them."""
        import torch.nn.functional as F

        max_patches = max(e["pixel_values"].shape[1] for e in encs)
        pixels = []
        positions = []
        for e in encs:
            p = e["pixel_values"][0]  # [P, D]
            pos = e["image_position_ids"][0]  # [P, 2]
            pad_n = max_patches - p.shape[0]
            pixels.append(F.pad(p, (0, 0, 0, pad_n), value=0.0))
            positions.append(F.pad(pos, (0, 0, 0, pad_n), value=-1))
        return {
            "pixel_values": torch.stack(pixels).to(device),
            "image_position_ids": torch.stack(positions).to(device),
        }

    def logit_transform(self):
        """Return ``(softcap, multiplier)`` matching Gemma4's ``lm_head`` soft-capping."""
        text_cfg = self.config.get_text_config()
        return getattr(text_cfg, "final_logit_softcapping", None), 1.0


class Gemma4UnifiedFamily(Gemma4Family):
    """Gemma4-12B encoder-free multimodal family (``Gemma4UnifiedForConditionalGeneration``)."""

    family = "gemma4_unified"
    model_types = ("gemma4_unified",)

    def prune_body(self, body):
        """Remove audio modules from the unified Gemma4 model (not used for image decisions)."""
        for name in ("audio_tower", "embed_audio"):
            if hasattr(body, name):
                delattr(body, name)
        return body


class MuseFamily(SafelineFamily):
    """Muse-Glimmer-1.5 family (``MuseGlimmerForConditionalGeneration``)."""

    family = "muse_glimmer"
    model_types = ("muse_glimmer",)

    def image_kwargs(self, max_pixels, image_tokens):
        """Map the visual-token budget to Muse's ``max_image_tokens`` resize cap."""
        del max_pixels
        if not image_tokens:
            image_tokens = 256  # keep image context compact for training
        return {"images_kwargs": {"max_image_tokens": int(image_tokens)}}

    def _collate_images(self, encs, device):
        """Stack Muse pixel values and image grids along the batch dimension."""
        return {
            "pixel_values": torch.cat([e["pixel_values"] for e in encs], dim=0).to(device),
            "image_grid_thw": torch.cat([e["image_grid_thw"] for e in encs], dim=0).to(device),
        }

    def logit_transform(self):
        """Return ``(softcap, multiplier)`` matching Muse's scaled and soft-capped ``lm_head``."""
        text_cfg = self.config.get_text_config()
        return getattr(text_cfg, "final_logit_softcapping", None), getattr(text_cfg, "output_multiplier", 1.0)


FAMILIES = {
    "qwen3_5": Qwen3_5Family,
    "qwen4_moe": Qwen4Family,
    "gemma4": Gemma4Family,
    "gemma4_unified": Gemma4UnifiedFamily,
    "muse_glimmer": MuseFamily,
}


def get_family(base):
    """Instantiate the family wrapper matching the model configuration at ``base``."""
    probe = SafelineFamily(base)
    model_type = probe.model_type
    if model_type not in FAMILIES:
        raise ValueError(f"unsupported model_type {model_type!r}; supported: {sorted(FAMILIES)}")
    return FAMILIES[model_type](base)

