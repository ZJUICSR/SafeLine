# -*- coding: utf-8 -*-
"""SFT effectiveness analysis on a small held-out validation set.

Runs the same image-disjoint validation split that the trainer evaluates on
(``split_by_image(..., seed=1)`` + ``random.Random(2).sample``) and compares:

* **marginal** — trivial baseline predicting the per-kind validation marginal;
* **base**     — frozen backbone + lm_head-initialised decision head (no training);
* **warmup**   — frozen backbone + trained head (``--warmup`` checkpoint);
* **sft**      — LoRA backbone + trained head (``--sft`` checkpoint).

Model-heavy checkpoints are scored in isolated subprocesses (one body per
process) because FSDP2 module state keeps reference cycles that ``del`` +
``empty_cache`` cannot reliably reclaim; process exit guarantees the GPU is
clean before the next load. The report (Markdown + JSON) is informational: the
pipeline continues into the RL stage automatically regardless of the outcome.

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/analyze_sft.py \
        --base /path/to/backbone-model \
        --warmup output/models/<name>-warmup/best --sft output/models/<name>-sft/best \
        --report output/logs/<name>-sft-analysis.md
"""
import argparse
import json
import os
import subprocess
import sys

# Allow running as a plain script from any cwd (repo root on sys.path).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args(argv=None):
    """Parse command-line arguments for the validation analysis."""
    ap = argparse.ArgumentParser(description="Compare warmup/SFT checkpoints on a small validation set")
    ap.add_argument("--base", required=True, help="backbone model directory")
    ap.add_argument("--data", default="/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet")
    ap.add_argument("--test_data", default="",
                    help="evaluate on this held-out parquet (scripts/prepare_data.py test split) "
                         "instead of the trainer's in-loop validation split")
    ap.add_argument("--warmup", default="", help="warmup checkpoint dir (frozen body + head.pt)")
    ap.add_argument("--sft", default="", help="SFT checkpoint dir (LoRA adapter + head.pt)")
    ap.add_argument("--rl", default="", help="RL checkpoint dir (LoRA adapter + head.pt)")
    ap.add_argument("--val_images", type=int, default=100, help="validation images (same as training)")
    ap.add_argument("--val_n", type=int, default=300, help="maximum validation rows (same as training)")
    ap.add_argument("--seed", type=int, default=0, help="split seed offset, mirrors safeline.train")
    ap.add_argument("--max_pixels", type=int, default=131072)
    ap.add_argument("--image_tokens", type=int, default=128)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--micro_tokens", type=int, default=8192, help="token budget per forward micro-batch")
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--report", default="", help="write a Markdown report to this path")
    ap.add_argument("--only", default="", choices=["", "base", "warmup", "sft", "rl"],
                    help="internal: score one checkpoint in this process and write --frag JSON")
    ap.add_argument("--frag", default="", help="internal: fragment metrics JSON output path")
    return ap.parse_args(argv)


def get_eval_rows(a):
    """Return the evaluation rows: the held-out test parquet when set, else the
    trainer's image-disjoint in-loop validation split (identical seed offsets)."""
    import random

    from safeline.data import load_vqa_rows, split_by_image

    if a.test_data:
        rows = load_vqa_rows(a.test_data)
        if a.val_n and len(rows) > a.val_n:
            rows = random.Random(a.seed + 2).sample(rows, a.val_n)
        return rows
    rows = load_vqa_rows(a.data)
    _, val = split_by_image(rows, a.val_images, seed=a.seed + 1)
    if a.val_n and len(val) > a.val_n:
        val = random.Random(a.seed + 2).sample(val, a.val_n)
    return val


def score_checkpoint(a, label, ckpt):
    """Load one checkpoint in this process and score the validation set (child mode).

    ``ckpt`` empty means the untrained lm_head-initialised head (the ``base`` model).
    Returns the metrics dict; the caller exits so the OS releases the GPU.
    """
    import torch
    import torch.distributed as dist

    from safeline.data import RANGES, prompt
    from safeline.metrics import metrics
    from safeline.modeling import (
        DecisionHead,
        get_family,
        last_hidden,
        load_sharded_body,
        resolve_verbalizer_ids,
    )
    from safeline.rlcd import expected_calibration_error
    from safeline.train import micro_batches

    # FSDP2 requires an initialised process group even for one rank (as in safeline.eval).
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29891")
        dist.init_process_group("gloo", rank=0, world_size=1)
    torch.cuda.set_device(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    family = get_family(a.base)
    processor = family.load_processor()
    tok = processor.tokenizer
    verbalizer_ids = resolve_verbalizer_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    val = get_eval_rows(a)
    print(f"[analyze:{label}] {len(val)} evaluation rows "
          f"({'test split' if a.test_data else 'in-loop validation'})", flush=True)

    has_adapter = bool(ckpt) and os.path.exists(os.path.join(ckpt, "adapter_config.json"))
    mode = "lora_ref" if has_adapter else "frozen"
    body, _, init_rows = load_sharded_body(
        family, a.base, ckpt, mode, 0, 1, device, False, verbalizer_ids,
        lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout)
    body.config.use_cache = False
    softcap, multiplier = family.logit_transform()
    head = DecisionHead(init_rows, ranges=RANGES, softcap=softcap, multiplier=multiplier).to(device)
    if ckpt:
        hsd = torch.load(os.path.join(ckpt, "head.pt"), map_location="cpu", weights_only=True)
        head.weight.data.copy_(hsd["weight"])
        head.bias.data.copy_(hsd["bias"])
    body.eval()
    head.eval()

    # Encode once (CPU) then stream token-budgeted forward micro-batches.
    encs = [family.encode_row(processor, r,
                              prompt(r["kind"], family.placeholder, r["question"], r["options"]),
                              a.max_pixels, a.image_tokens, a.max_len) for r in val]
    probs = [None] * len(val)
    with torch.no_grad():
        for mb in micro_batches(encs, list(range(len(val))), a.micro_tokens):
            batch, idx = family.collate([encs[i] for _, i in mb], pad, device)
            h = last_hidden(body, batch, idx)
            z = head.slot_logits(h).cpu()
            for (enc, vi), zz in zip(mb, z):
                r = val[vi]
                lo, _ = RANGES[r["kind"]]
                probs[vi] = torch.softmax(zz[lo: lo + len(r["options"])], -1).tolist()

    m = metrics(val, probs)
    conf, corr = [], []
    for r, p in zip(val, probs):
        t = r["target"]
        if len(t) >= 2 and max(t) - sorted(t)[-2] > 1e-9:
            conf.append(max(p))
            corr.append(int(p.index(max(p)) == t.index(max(t))))
    m["ece_global"] = float(expected_calibration_error(torch.tensor(conf), torch.tensor(corr))) if conf else 0.0
    m["label"] = label
    m["n"] = len(val)
    return m


def marginal_baseline(val):
    """KL of a trivial predictor: the per-kind target marginal fitted on the validation set."""
    from collections import defaultdict

    import numpy as np

    from safeline.metrics import metrics

    stats = defaultdict(lambda: [np.zeros(32), 0])
    for r in val:
        n = len(r["target"])
        stats[r["kind"]][0][:n] += np.asarray(r["target"])
        stats[r["kind"]][1] += 1
    marg = {k: (v[0] / max(v[1], 1)) for k, v in stats.items()}
    probs = []
    for r in val:
        n = len(r["target"])
        q = marg[r["kind"]][:n]
        q = q / q.sum() if q.sum() > 0 else np.full(n, 1.0 / n)
        probs.append(q.tolist())
    m = metrics(val, probs)
    m["ece_global"] = 0.0
    m["label"] = "marginal"
    m["n"] = len(val)
    return m


def write_report(path, results, a):
    """Write the Markdown comparison report."""
    n = results[0].get("n", 0)
    dataset = f"held-out test split ({a.test_data})" if a.test_data else "trainer in-loop validation split"
    lines = [
        "# Stage comparison report",
        "",
        f"Evaluated on **{n}** rows: {dataset}.",
        "",
        "| model | all KL ↓ | noul | score | choice | ECE ↓ |",
        "|---|---|---|---|---|---|",
    ]

    def kind_line(m, kind):
        d = m.get(kind) or {}
        top1 = "—" if d.get("top1") is None else f"{d['top1']:.3f}"
        extra = ""
        if kind == "score" and "score_mae" in d:
            extra = f" / mae {d['score_mae']:.2f}"
        if kind == "noul" and "auroc" in d:
            extra = f" / auroc {d['auroc']:.3f}"
        return f"{d.get('kl', float('nan')):.4f} / top1 {top1}{extra}"

    for m in results:
        lines.append(
            f"| **{m['label']}** | {m['all']['kl']:.4f} | {kind_line(m, 'noul')} | "
            f"{kind_line(m, 'score')} | {kind_line(m, 'choice')} | {m['ece_global']:.4f} |")
    by = {m["label"]: m for m in results}
    lines += ["", "## Verdict", ""]
    if "sft" in by and "warmup" in by:
        dk = by["warmup"]["all"]["kl"] - by["sft"]["all"]["kl"]
        de = by["warmup"]["ece_global"] - by["sft"]["ece_global"]
        lines += [
            f"- SFT vs warmup: KL {by['sft']['all']['kl']:.4f} vs {by['warmup']['all']['kl']:.4f} "
            f"(improvement {dk:+.4f}); ECE {by['sft']['ece_global']:.4f} vs {by['warmup']['ece_global']:.4f} "
            f"(improvement {de:+.4f}).",
            f"- SFT top-1: noul {by['sft'].get('noul', {}).get('top1')}, "
            f"choice {by['sft'].get('choice', {}).get('top1')}.",
        ]
    if "rl" in by and "sft" in by:
        dk = by["sft"]["all"]["kl"] - by["rl"]["all"]["kl"]
        de = by["sft"]["ece_global"] - by["rl"]["ece_global"]
        lines += [
            f"- RL vs SFT: KL {by['rl']['all']['kl']:.4f} vs {by['sft']['all']['kl']:.4f} "
            f"(improvement {dk:+.4f}); ECE {by['rl']['ece_global']:.4f} vs {by['sft']['ece_global']:.4f} "
            f"(improvement {de:+.4f}).",
        ]
    if "base" in by and "sft" in by:
        lines.append(f"- SFT vs untrained head: KL {by['base']['all']['kl']:.4f} → {by['sft']['all']['kl']:.4f}.")
    if "rl" in by:
        lines.append(f"- Final model (RL) KL: {by['rl']['all']['kl']:.4f}; see the --rl checkpoint.")
    else:
        lines.append("- The pipeline proceeds to the RL stage automatically (no confirmation required).")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def run_parent(a):
    """Parent mode: run one child per GPU checkpoint, then assemble marginal/report."""
    targets = [("", "")]  # the untrained lm_head-initialised head ("base")
    for label in ("warmup", "sft", "rl"):
        attr = getattr(a, label)
        if attr and os.path.exists(os.path.join(attr, "head.pt")):
            targets.append((label, attr))
        elif attr:
            print(f"[analyze] checkpoint missing for {label}: {attr} (skipped)", flush=True)

    fragments = []
    for label, ckpt in targets:
        frag_path = f"/tmp/safeline_analyze_{label}_{os.getpid()}.json"
        cmd = [sys.executable, os.path.abspath(__file__), "--base", a.base, "--data", a.data,
               "--val_images", str(a.val_images), "--val_n", str(a.val_n), "--seed", str(a.seed),
               "--max_pixels", str(a.max_pixels), "--image_tokens", str(a.image_tokens),
               "--max_len", str(a.max_len), "--micro_tokens", str(a.micro_tokens),
               "--lora_r", str(a.lora_r), "--lora_alpha", str(a.lora_alpha),
               "--lora_dropout", str(a.lora_dropout), "--only", label or "base", "--frag", frag_path]
        if a.test_data:
            cmd += ["--test_data", a.test_data]
        if ckpt:
            cmd += [f"--{label}", ckpt]
        print(f"[analyze] scoring {label or 'base'} in subprocess: {ckpt or a.base}", flush=True)
        res = subprocess.run(cmd)
        if res.returncode != 0 or not os.path.exists(frag_path):
            print(f"[analyze] {label or 'base'} scoring FAILED (rc={res.returncode})", flush=True)
            continue
        with open(frag_path) as f:
            fragments.append(json.load(f))
        os.remove(frag_path)

    if not fragments:
        print("[analyze] no checkpoint could be scored", flush=True)
        return 1

    order = {"marginal": 0, "base": 1, "warmup": 2, "sft": 3, "rl": 4}
    results = sorted(fragments + [marginal_baseline(get_eval_rows(a))],
                     key=lambda m: order.get(m["label"], 9))

    for m in results:
        print(json.dumps(m, indent=1, default=float), flush=True)
    if a.report:
        write_report(a.report, results, a)
        with open(os.path.splitext(a.report)[0] + ".json", "w") as f:
            json.dump(results, f, indent=1, default=float)
        print(f"[analyze] report written to {a.report}", flush=True)
    return 0


def main(argv=None):
    """Dispatch between the parent orchestrator and single-checkpoint child mode."""
    a = parse_args(argv)
    if a.only:
        if not torch_ready():
            print("[analyze] CUDA unavailable", file=sys.stderr, flush=True)
            return 2
        return 0 if score_checkpoint_json(a) else 1
    return run_parent(a)


def torch_ready():
    """Return True when torch and a CUDA device are importable/available."""
    import torch

    return torch.cuda.is_available()


def score_checkpoint_json(a):
    """Child-mode wrapper: score, persist the fragment, return success."""
    m = score_checkpoint(a, a.only, getattr(a, a.only, "") if a.only != "base" else "")
    with open(a.frag, "w") as f:
        json.dump(m, f, default=float)
    print(f"[analyze:{a.only}] KL {m['all']['kl']:.4f} ECE {m['ece_global']:.4f}", flush=True)
    return True


if __name__ == "__main__":
    sys.exit(main())
