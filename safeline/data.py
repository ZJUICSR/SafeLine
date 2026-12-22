# -*- coding: utf-8 -*-
"""VQA-Decision multimodal data pipeline for safeline.

The corpus is a parquet table (``/hub/datasets/image/ZJUICSR/VQA-Decision/train.parquet``)
whose rows describe an image-based decision problem:

* ``kind == "noul"``: a yes/no question; ``criteria`` is a localized (yes, no) pair and
  ``target`` is a single P(yes). Rows are canonicalised to options ``["false", "true"]``
  with target ``[1 - p, p]``.
* ``kind == "score"``: 2-9 ordered levels (free text); ``target`` is a distribution over
  the levels. Order is kept (no option permutation); ordinal RPS applies.
* ``kind == "choice"``: 2-32 free-text options (``criteria``); ``target`` is a
  distribution over the options. 32 options use labels ``A..Z`` + ``AA..AF``.

``state`` is an image path relative to the parquet directory. Every row is rendered as a
JEV bare-v1 prompt where the state slot holds the family-specific image placeholder
(``<|vision_start|><|image_pad|><|vision_end|>`` for Qwen, ``<|image|>`` for Gemma and
``<|patch|>`` for Muse). The prompt is never truncated: an over-long prompt raises an
error so that visual tokens are never silently dropped.
"""
import json
import random
import string

# 32 choice labels: A..Z, AA..AF (all single tokens for every supported tokenizer).
CHOICE_LABELS = list(string.ascii_uppercase) + ["A" + c for c in string.ascii_uppercase[:6]]
assert len(CHOICE_LABELS) == 32

MAX_SCORE_LEVELS = 9
MAX_CHOICE_OPTIONS = 32

# Family-specific image placeholder tokens.
IMAGE_TOKENS = {
    "qwen3_5": "<|vision_start|><|image_pad|><|vision_end|>",
    "qwen4_moe": "<|vision_start|><|image_pad|><|vision_end|>",
    "gemma4": "<|image|>",
    "gemma4_unified": "<|image|>",
    "muse_glimmer": "<|patch|>",
}

# 43-slot decision head layout:
#   slot  0-1   noul    false, true
#   slot  2-10  score   0 .. 8        (9 ordered levels)
#   slot 11-42  choice  A .. AF       (32 options)
RANGES = {"noul": (0, 2), "score": (2, 11), "choice": (11, 43)}
NUM_SLOTS = 43


def verbalizer_tokens():
    """Human readable verbalizer tokens in slot order (43 entries)."""
    return ["false", "true"] + [str(i) for i in range(MAX_SCORE_LEVELS)] + CHOICE_LABELS


def prompt(kind, state, question, options, labels=CHOICE_LABELS):
    """Render a JEV bare-v1 prompt (identical to the training/serving protocol)."""
    if not isinstance(state, str):
        state = json.dumps(state, ensure_ascii=False)
    if kind == "choice":
        if len(options) > len(labels):
            raise ValueError(f"{len(options)} options but only {len(labels)} labels")
        lines = [f"{labels[i]}) {o}" for i, o in enumerate(options)]
    else:
        lines = list(options)
    return f"[kind] {kind}\n[state] {state}\n[question] {question}\n[options]\n" + "\n".join(lines) + "\n[decision]:"


def _as_list(value, cast, rid, field):
    """Normalise a criteria/target cell (list / dict / JSON string) into a Python list."""
    import numpy as np

    if isinstance(value, dict):
        value = list(value.values())
    elif isinstance(value, str):
        try:
            obj = json.loads(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"row {rid}: {field} is not valid JSON: {value[:80]!r}") from exc
        if isinstance(obj, dict):
            obj = list(obj.values())
        value = obj
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"row {rid}: {field} must be list/dict/JSON, got {type(value).__name__}")
    return [cast(x) for x in value]


def load_vqa_rows(parquet_path, root=None, limit=None, seed=None):
    """Load the VQA-Decision parquet into normalised JEV training rows.

    Returns a list of dicts with keys
    ``id/kind/state/question/options/target/weight/lang/source/domain/image``.
    """
    import os

    import pyarrow.parquet as pq

    root = root or os.path.dirname(os.path.abspath(parquet_path))
    rows = pq.read_table(parquet_path).to_pylist()
    if limit and limit < len(rows):
        rows = random.Random(seed or 0).sample(rows, limit)
    out = []
    for row in rows:
        kind = row["kind"]
        criteria = _as_list(row["criteria"], str, row["id"], "criteria")
        target = _as_list(row["target"], float, row["id"], "target")
        if kind == "noul":
            if len(criteria) != 2 or len(target) != 1:
                raise ValueError(f"noul row {row['id']}: expect 2 criteria and 1 target value")
            p = min(max(target[0], 0.0), 1.0)
            options, target = ["false", "true"], [1.0 - p, p]
        elif kind in ("score", "choice"):
            max_n = MAX_SCORE_LEVELS if kind == "score" else MAX_CHOICE_OPTIONS
            if not 2 <= len(criteria) <= max_n:
                raise ValueError(f"{kind} row {row['id']}: {len(criteria)} options out of range (2..{max_n})")
            if len(target) != len(criteria):
                raise ValueError(f"{kind} row {row['id']}: target/criteria length mismatch")
            options = criteria
        else:
            raise ValueError(f"unknown kind {kind!r} in row {row['id']}")
        image = os.path.join(root, row["state"])
        if not os.path.exists(image):
            raise FileNotFoundError(f"row {row['id']}: image not found: {image}")
        out.append({
            "id": row["id"], "kind": kind, "state": row["state"], "image": image,
            "question": row["question"], "options": options, "target": target,
            "weight": float(row.get("weight", 1.0)), "lang": row.get("lang", ""),
            "source": row.get("source", ""), "domain": row.get("source", ""),
        })
    return out


def split_by_image(rows, val_images=400, seed=1):
    """Image-disjoint train/val split (all three kinds of an image stay on one side)."""
    images = sorted({r["image"] for r in rows})
    val_set = set(random.Random(seed).sample(images, min(val_images, len(images))))
    train = [r for r in rows if r["image"] not in val_set]
    val = [r for r in rows if r["image"] in val_set]
    return train, val


def save_jsonl(rows, path):
    """Write normalised rows to ``path`` as UTF-8 JSON Lines (audit/reproducibility)."""
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
