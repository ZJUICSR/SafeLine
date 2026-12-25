# -*- coding: utf-8 -*-
"""Vision-Decision multimodal data pipeline for safeline.

The corpus is a parquet table (``/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet``)
whose rows describe an image-based decision problem:

* ``kind == "noul"``: a yes/no question. Rows are normalised to options
  ``["false", "true"]`` with a two-element target ``[1 - p, p]``. Both the new
  schema (``options=["false","true"]``, ``target=[1-p, p]``) and the legacy
  schema (localized yes/no pair, single P(yes) in ``target``) are accepted.
* ``kind == "score"``: 2-9 ordered levels (free text); ``target`` is a distribution over
  the levels. Order is kept (no option permutation); ordinal RPS applies.
* ``kind == "choice"``: 2-32 free-text options; ``target`` is a distribution over
  the options. 32 options use labels ``A..Z`` + ``AA..AF``.

The option text column is named ``options`` in the refreshed corpus (``criteria``
in older exports); both are accepted. Image paths live in the ``file`` column with
a ``modality`` tag (e.g. ``"image"``); legacy exports store the same path in
``state``. Every row is normalised to ``state`` (prompt state text) and ``image``
(absolute image path), accepting either layout.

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
    """Normalise a criteria/target cell (list / dict / JSON string) into a Python list.

    The parquet may store ``criteria``/``target`` as list columns, python-literal or
    JSON strings (numpy reprs without commas are tokenised as a fallback).
    """
    import ast
    import re

    import numpy as np

    if value is None:
        raise ValueError(f"row {rid}: {field} is null")
    if isinstance(value, dict):
        value = list(value.values())
    elif isinstance(value, str):
        text = value.strip()
        obj = None
        try:
            obj = json.loads(text)
        except (ValueError, TypeError):
            if "," in text or text.strip("[] \t\n") == "":
                try:
                    obj = ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    obj = None
            if obj is None:
                inner = text[1:-1] if text.startswith("[") and text.endswith("]") else text
                inner = re.sub(r"np\.float64\(([^)]*)\)", r"\1", inner)
                inner = re.sub(r"dtype=object", "", inner).strip()
                inner = inner.replace(",", " ")
                obj = [tok.strip().strip("'\"") for tok in inner.split() if tok.strip()]
        if isinstance(obj, dict):
            obj = list(obj.values())
        value = obj
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"row {rid}: {field} must be list/dict/JSON, got {type(value).__name__}")
    return [cast(x) for x in value]


def _normalise_target(target, rid, kind):
    """Validate and normalise a target distribution.

    The updated corpus stores distributions whose sum may deviate from 1 by
    rounding (observed sums in [0.95, 1.05]); they are rejected if negative and
    renormalised. Legacy ``noul`` rows with a single P(yes) are expanded to
    ``[1 - p, p]`` by the caller before this function is used.
    """
    target = [float(x) for x in target]
    if any(x < 0 for x in target):
        raise ValueError(f"{kind} row {rid}: negative target values {target}")
    total = sum(target)
    if total <= 0:
        raise ValueError(f"{kind} row {rid}: target distribution sums to {total}")
    return [x / total for x in target]


def load_vqa_rows(parquet_path, root=None, limit=None, seed=None):
    """Load the Vision-Decision parquet into normalised JEV training rows.

    Returns a list of dicts with keys
    ``id/kind/state/image/question/options/target/weight/lang/source/domain/version``.
    The loader validates all rows (option counts, target shapes, image existence)
    and normalises targets for choice/score rows and noul P(yes) to ``[1-p, p]``.
    """
    import os

    import pyarrow.parquet as pq

    root = root or os.path.dirname(os.path.abspath(parquet_path))
    rows = pq.read_table(parquet_path).to_pylist()
    if limit and limit < len(rows):
        rows = random.Random(seed or 0).sample(rows, limit)
    out = []
    for row in rows:
        rid = row["id"]
        kind = row["kind"]
        raw_options = row["options"] if "options" in row and row["options"] is not None else row.get("criteria")
        raw_options = _as_list(raw_options, str, rid, "options")
        target = _as_list(row["target"], float, rid, "target")
        if kind == "noul":
            if len(raw_options) != 2:
                raise ValueError(f"noul row {rid}: expect 2 options, got {len(raw_options)}")
            if len(target) == 1:
                # Legacy schema: single P(yes) value.
                p = min(max(float(target[0]), 0.0), 1.0)
                target = [1.0 - p, p]
            elif len(target) == 2:
                target = _normalise_target(target, rid, kind)
            else:
                raise ValueError(f"noul row {rid}: expect 1 or 2 target values, got {len(target)}")
            options = ["false", "true"]
        elif kind in ("score", "choice"):
            max_n = MAX_SCORE_LEVELS if kind == "score" else MAX_CHOICE_OPTIONS
            if not 2 <= len(raw_options) <= max_n:
                raise ValueError(f"{kind} row {rid}: {len(raw_options)} options out of range (2..{max_n})")
            if len(target) != len(raw_options):
                raise ValueError(f"{kind} row {rid}: target/options length mismatch")
            options, target = raw_options, _normalise_target(target, rid, kind)
        else:
            raise ValueError(f"unknown kind {kind!r} in row {rid}")
        modality = row.get("modality", "image")
        if modality and modality != "image":
            raise ValueError(f"row {rid}: unsupported modality {modality!r}; only 'image' is handled")
        # New schema: ``file`` holds the image path (``state`` is empty/absent);
        # legacy schema: the path lives in ``state``.
        image_ref = row.get("file") or row.get("state") or ""
        if not isinstance(image_ref, str) or not image_ref:
            raise ValueError(f"row {rid}: missing image path (both 'file' and 'state' are empty)")
        image = image_ref if os.path.isabs(image_ref) else os.path.join(root, image_ref)
        if not os.path.exists(image):
            raise FileNotFoundError(f"row {rid}: image not found: {image}")
        out.append({
            "id": rid, "kind": kind, "state": image_ref, "file": image_ref, "image": image,
            "modality": modality, "question": row["question"], "options": options, "target": target,
            "weight": float(row.get("weight", 1.0) or 1.0), "lang": row.get("lang", ""),
            "source": row.get("source", ""), "domain": row.get("source", ""),
            "version": row.get("version", ""),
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
