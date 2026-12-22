# -*- coding: utf-8 -*-
"""Multimodal encoding mixin shared by all model families.

Provides processor loading, per-row image+prompt encoding, right-padded batch
collation and family hooks for image token budgets.
"""
import torch


class MultimodalEncodingMixin:
    """Shared multimodal preprocessing and collation for safeline families."""

    def load_processor(self):
        """Load the family's multimodal processor (tokenizer + image processor)."""
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(self.base)

    def image_kwargs(self, max_pixels, image_tokens):
        """Keyword arguments passed to the processor for image resizing/token budgets."""
        del max_pixels, image_tokens
        return {}

    def encode_row(self, processor, row, prompt_text, max_pixels, image_tokens, max_len):
        """Encode one image+prompt row into CPU tensors ready for batching."""
        from PIL import Image

        kw = self.image_kwargs(max_pixels, image_tokens)
        with Image.open(row["image"]) as im:
            image = im.convert("RGB")
        enc = processor(text=[prompt_text], images=[image], return_tensors="pt", truncation=False, **kw)
        length = int(enc["input_ids"].shape[-1])
        if length > max_len:
            raise ValueError(
                f"row {row.get('id')}: multimodal prompt of {length} tokens exceeds max_len={max_len}; "
                "lower --max_pixels/--image_tokens or raise --max_len"
            )
        out = {"input_ids": enc["input_ids"][0].clone(), "attention_mask": enc["attention_mask"][0].clone(),
               "len": length}
        for key in ("mm_token_type_ids",):
            if key in enc:
                out[key] = enc[key][0].clone()
        for key in ("pixel_values", "image_grid_thw", "image_position_ids"):
            if key in enc:
                val = enc[key]
                # Per-family tensor layouts are normalised in ``_tensor_shape``.
                out[key] = val.clone()
        out["image"] = row["image"]
        out["id"] = row.get("id")
        return out

    def collate(self, encs, pad_id, device):
        """Collate per-row encodings into a right-padded multimodal batch on ``device``."""
        import torch.nn.functional as F

        max_len = max(e["len"] for e in encs)
        ids = torch.stack([F.pad(e["input_ids"], (0, max_len - e["len"]), value=pad_id) for e in encs])
        mask = torch.stack([F.pad(e["attention_mask"], (0, max_len - e["len"]), value=0) for e in encs])
        batch = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
        if "mm_token_type_ids" in encs[0]:
            mm = torch.stack([F.pad(e["mm_token_type_ids"], (0, max_len - e["len"]), value=0) for e in encs])
            batch["mm_token_type_ids"] = mm.to(device)
        batch.update(self._collate_images(encs, device))
        last_idx = torch.tensor([e["len"] - 1 for e in encs], device=device, dtype=torch.long)
        return batch, last_idx

    def _collate_images(self, encs, device):
        """Family-specific image feature batching (overridden by subclasses)."""
        if "pixel_values" not in encs[0]:
            return {}
        return {"pixel_values": torch.cat([e["pixel_values"].to(device) for e in encs], dim=0)}

    def logit_transform(self):
        """Return ``(softcap, multiplier)`` matching the backbone's ``lm_head``."""
        return None, 1.0

