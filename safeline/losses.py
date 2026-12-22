# -*- coding: utf-8 -*-
"""Supervised decision losses: KL(teacher || model) plus ordinal RPS on score rows.

All functions operate on the 43-slot decision head layout defined in
:mod:`safeline.data` (noul 0-1, score 2-10, choice 11-42). Rows carry a target
distribution over their own option slots; ``pack_targets`` scatters each target
into its kind's slot range and ``kl_rps_batch`` masks the softmax to those slots.
"""
import torch
import torch.nn.functional as F

from safeline.data import NUM_SLOTS, RANGES


def kl_rps(z, target, kind, rps_w, brier_w=0.0):
    """KL(target || softmax(z)) (+ ``rps_w`` * ranked probability score for score rows).

    ``z`` and ``target`` are 1-D tensors over one row's options.
    """
    logp = F.log_softmax(z, -1)
    t = target.clamp_min(0)
    kl = (t * (torch.log(t.clamp_min(1e-12)) - logp)).sum()
    if kind == "score" and rps_w:
        cp, ct = torch.cumsum(logp.exp(), 0), torch.cumsum(t, 0)
        kl = kl + rps_w * ((cp - ct) ** 2)[:-1].sum() / (len(t) - 1)
    if brier_w:
        kl = kl + brier_w * ((logp.exp() - t) ** 2).sum()
    return kl


def pack_targets(rows, ranges=None, num_slots=None):
    """Pack a list of rows into CPU tensors consumed by :func:`kl_rps_batch`.

    Returns ``(slot_lo [B], n [B], target [B, S], is_score [B], weight [B])``.
    Each row's target is normalised to sum to one and written into its kind's
    slot range; every other slot stays zero.
    """
    ranges = RANGES if ranges is None else ranges
    S = NUM_SLOTS if num_slots is None else num_slots
    B = len(rows)
    lo = torch.zeros(B, dtype=torch.long)
    n = torch.zeros(B, dtype=torch.long)
    score = torch.zeros(B)
    weight = torch.zeros(B)
    tgt = torch.zeros(B, S)
    for i, r in enumerate(rows):
        a, b = ranges[r["kind"]]
        k = len(r["options"])
        if k > b - a:
            raise ValueError(f"{r['kind']} row with {k} options does not fit the {b - a} head slots")
        t = torch.tensor(r["target"], dtype=torch.float32)
        tgt[i, a: a + k] = t / t.sum()
        lo[i], n[i], score[i], weight[i] = a, k, float(r["kind"] == "score"), float(r.get("weight", 1.0))
    return lo, n, tgt, score, weight


def kl_rps_batch(z, lo, n, target, is_score, rps_w, brier_w=0.0, score_range=None):
    """Per-row masked KL (+ RPS) for a micro-batch of head logits.

    ``z`` has shape ``[B, S]``; only slots ``lo[i] .. lo[i] + n[i]`` of row ``i``
    take part in the masked softmax. The ordinal RPS term accumulates cumulative
    gaps over the first ``n - 1`` score levels and averages over those gaps.
    """
    a, b = RANGES["score"] if score_range is None else score_range
    slot = torch.arange(z.shape[1], device=z.device)
    valid = (slot >= lo[:, None]) & (slot < (lo + n)[:, None])
    logp = F.log_softmax(z.float().masked_fill(~valid, float("-inf")), -1)
    t = target.clamp_min(0)
    logp0 = logp.masked_fill(~valid, 0.0)  # avoid -inf * 0 producing NaN
    kl = (t * (torch.log(t.clamp_min(1e-12)) - logp0)).sum(-1)
    if rps_w:
        p, ts = logp0[:, a:b].exp(), t[:, a:b]
        cp, ct = torch.cumsum(p, -1), torch.cumsum(ts, -1)
        k = (torch.arange(b - a, device=z.device) < (n - 1)[:, None]).float()
        rps = (((cp - ct) ** 2) * k).sum(-1) / (n - 1).clamp_min(1)
        kl = kl + rps_w * rps * is_score
    if brier_w:
        kl = kl + brier_w * ((logp.exp() - t) ** 2).sum(-1)
    return kl
