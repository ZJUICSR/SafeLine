# -*- coding: utf-8 -*-
"""Evaluate a safeline checkpoint on validation rows and report metrics as JSON."""
import argparse
import json
import os

import torch

from safeline.data import RANGES, load_vqa_rows, prompt, split_by_image
from safeline.metrics import metrics
from safeline.modeling import DecisionHead, get_family, load_sharded_body, resolve_verbalizer_ids


def main(argv=None):
    """Load a safeline checkpoint, run validation inference and report metrics.

    The checkpoint may be a LoRA adapter or a full-weight safeline directory
    produced by :mod:`safeline.train`; ``head.pt`` supplies the decision head.
    """
    ap = argparse.ArgumentParser(description="Evaluate a safeline checkpoint")
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt", required=True, help="safeline checkpoint directory")
    ap.add_argument("--data", default="/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet")
    ap.add_argument("--max_pixels", type=int, default=262144)
    ap.add_argument("--image_tokens", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--val_images", type=int, default=100)
    ap.add_argument("--val_n", type=int, default=300)
    ap.add_argument("--out", default="")
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    a = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    import torch.distributed as dist
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29890")
        dist.init_process_group("gloo", rank=0, world_size=1)
    family = get_family(a.base)
    processor = family.load_processor()
    tok = processor.tokenizer
    verbalizer_ids = resolve_verbalizer_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    meta_path = os.path.join(a.ckpt, "safeline_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    mode = meta.get("mode", "lora")
    has_adapter = os.path.exists(os.path.join(a.ckpt, "adapter_config.json"))
    load_mode = "lora_ref" if has_adapter else "frozen"
    body, _, _ = load_sharded_body(
        family, a.base, a.ckpt, load_mode, 0, 1, device, False, verbalizer_ids,
        lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout)
    softcap, multiplier = family.logit_transform()
    head = DecisionHead(torch.zeros(43, family.hidden_size(body)), ranges=RANGES,
                        softcap=softcap, multiplier=multiplier).to(device)
    hsd = torch.load(os.path.join(a.ckpt, "head.pt"), map_location="cpu", weights_only=True)
    head.weight.data.copy_(hsd["weight"])
    head.bias.data.copy_(hsd["bias"])
    body.eval()
    head.eval()

    rows = load_vqa_rows(a.data)
    _, val = split_by_image(rows, a.val_images, seed=1)
    if a.val_n and len(val) > a.val_n:
        val = val[: a.val_n]

    probs = []
    with torch.no_grad():
        for i in range(0, len(val), 4):
            chunk = val[i:i + 4]
            encs = [family.encode_row(processor, r, prompt(r["kind"], family.placeholder, r["question"], r["options"]),
                                      a.max_pixels, a.image_tokens, a.max_len) for r in chunk]
            batch, idx = family.collate(encs, pad, device)
            out = body(**batch)
            h = out.last_hidden_state[torch.arange(len(chunk), device=device), idx]
            z = head.slot_logits(h).cpu()
            for zz, r in zip(z, chunk):
                lo, _ = RANGES[r["kind"]]
                probs.append(torch.softmax(zz[lo: lo + len(r["options"])], -1).tolist())
    m = metrics(val, probs)
    print(json.dumps(m, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(m, f, indent=2)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
