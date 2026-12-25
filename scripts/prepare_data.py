# -*- coding: utf-8 -*-
"""Split the Vision-Decision parquet into strongly randomised train/test sets.

Rows (or image groups) are globally shuffled with a seeded numpy PCG64
permutation (default ``--seed 2030``), then cut at ``--train_ratio`` (default
0.8): the first 80% becomes ``train.parquet`` and the remaining 20%
``test.parquet``. Both halves are already in random order, so the trainer can
consume them directly (pair with ``--random_order`` / ``RANDOM_ORDER=1``). A
``manifest.json`` records sizes, per-kind counts and a hash of the permutation
so a split is reproducible and auditable.

``--by image`` (default) keeps all rows of one image on the same side of the
split: every image carries one noul + one score + one choice row, and a row-level
cut would leak ~99% of test images into training (visual memorisation would
inflate test scores). ``--by row`` performs the literal row-level 8:2 shuffle.

Image references in the parquet are relative to the *source* directory
(``images/xx/....jpg``), so a relative ``images`` symlink is created inside
``--outdir``; otherwise ``safeline.data.load_vqa_rows`` (which resolves against
the parquet's own directory) would not find the images.

    .venv/bin/python scripts/prepare_data.py \
        --data /hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet \
        --outdir output/data --seed 2030 --train_ratio 0.8
"""
import argparse
import hashlib
import json
import os
from collections import Counter

import numpy as np
import pyarrow.parquet as pq


def parse_args(argv=None):
    """Parse command-line arguments for the split."""
    ap = argparse.ArgumentParser(description="random 8:2 train/test split of the Vision-Decision parquet")
    ap.add_argument("--data", default="/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet",
                    help="source parquet file")
    ap.add_argument("--outdir", default="output/data", help="destination directory")
    ap.add_argument("--seed", type=int, default=2030, help="shuffle seed (default 2030)")
    ap.add_argument("--train_ratio", type=float, default=0.8, help="fraction of rows for training")
    ap.add_argument("--by", default="image", choices=["image", "row"],
                    help="shuffle unit: keep all rows of an image together (default) or split rows")
    ap.add_argument("--train_name", default="train.parquet", help="train output file name")
    ap.add_argument("--test_name", default="test.parquet", help="test output file name")
    return ap.parse_args(argv)


def kind_counts(table):
    """Per-kind row counts of a loaded table (``kind`` column)."""
    if "kind" not in table.column_names:
        return {}
    return dict(Counter(table.column("kind").to_pylist()))


def unit_ids(files, by):
    """Map each row to its shuffle-unit id (the image path for ``image``, else the row index)."""
    if by == "row":
        return np.arange(len(files))
    _, codes = np.unique(np.asarray(files), return_inverse=True)
    return codes


def main(argv=None):
    """Shuffle, split, write both halves and the manifest."""
    a = parse_args(argv)
    if not 0.0 < a.train_ratio < 1.0:
        raise ValueError(f"--train_ratio must be in (0, 1), got {a.train_ratio}")
    table = pq.read_table(a.data)
    n = table.num_rows
    if n < 2:
        raise ValueError(f"{a.data} has {n} rows; nothing to split")
    files = table.column("file").to_pylist()
    n_images_src = len(set(files))

    # Strong global randomisation of the shuffle units (images or rows).
    rng = np.random.default_rng(a.seed)
    ids = unit_ids(files, a.by)
    n_units = int(ids.max()) + 1
    unit_order = rng.permutation(n_units)
    # Cut units at the ratio; row counts land near the target (±1 image's rows).
    counts = np.bincount(ids, minlength=n_units)
    cum = np.cumsum(counts[unit_order])
    k_units = int(np.searchsorted(cum, a.train_ratio * n, side="left")) + 1
    take_units = set(int(u) for u in unit_order[:k_units])
    mask = np.fromiter((u in take_units for u in ids), dtype=bool, count=n)
    # Within each half, re-shuffle rows so both parquet files are randomly ordered.
    train_idx = np.flatnonzero(mask)[rng.permutation(int(mask.sum()))]
    test_idx = np.flatnonzero(~mask)[rng.permutation(int((~mask).sum()))]
    train, test = table.take(train_idx), table.take(test_idx)

    os.makedirs(a.outdir, exist_ok=True)
    train_path = os.path.join(a.outdir, a.train_name)
    test_path = os.path.join(a.outdir, a.test_name)
    # Atomic writes (tmp + rename): re-running the deterministic split is always
    # safe, and a concurrent reader never observes a half-written parquet.
    for table_, path_ in ((train, train_path), (test, test_path)):
        tmp = path_ + ".tmp"
        pq.write_table(table_, tmp)
        os.replace(tmp, path_)

    # Rows reference ``images/...`` relative to the source parquet; make that
    # base visible from --outdir so load_vqa_rows resolves the paths unchanged.
    src_images = os.path.join(os.path.dirname(os.path.abspath(a.data)), "images")
    dst_images = os.path.join(os.path.abspath(a.outdir), "images")
    if os.path.isdir(src_images) and not os.path.exists(dst_images):
        os.symlink(src_images, dst_images)
    elif not os.path.exists(dst_images):
        raise FileNotFoundError(f"image directory {src_images} not found; splits would not load")

    manifest = {
        "source": os.path.abspath(a.data),
        "seed": a.seed,
        "train_ratio": a.train_ratio,
        "by": a.by,
        "rows_total": n,
        "rows_train": int(len(train_idx)),
        "rows_test": int(len(test_idx)),
        "images_total": n_images_src,
        "images_train": int(len(set(files[i] for i in train_idx))) if a.by == "image" else None,
        "images_test": int(len(set(files[i] for i in test_idx))) if a.by == "image" else None,
        "train_idx_sha256": hashlib.sha256(train_idx.astype(np.int64).tobytes()).hexdigest(),
        "kind_counts_train": kind_counts(train),
        "kind_counts_test": kind_counts(test),
    }
    with open(os.path.join(a.outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest, indent=1))
    print(f"prepared {a.train_ratio:.0%} train / {1 - a.train_ratio:.0%} test split "
          f"(by {a.by}, seed {a.seed}) in {a.outdir}")


if __name__ == "__main__":
    main()
