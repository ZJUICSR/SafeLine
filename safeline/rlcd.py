# -*- coding: utf-8 -*-
"""RLCD core: proper-scoring rewards, decision sampling, group-relative advantages and policy losses.

RLCD (Reinforcement Learning for Calibrated Decisions) treats calibrated
probability output as the reinforcement-learning objective:

1. The policy ``pi`` is the softmax of the decision head over a row's own slots.
2. A decision index ``a`` is sampled from ``pi`` and scored against the teacher
   soft target ``t`` with a strictly proper scoring rule. The expected reward is
   uniquely maximised at ``pi == t``.
3. REINFORCE or GRPO (group-relative advantage, no value network) turns rewards
   into a policy gradient, optionally regularised by a KL term to a frozen
   reference policy and/or an SFT anchor KL(teacher || pi).

This module contains only pure tensor functions; the distributed training loop
lives in :mod:`safeline.train`.

Reward variants (``--reward``):
  log        r = log pi(a)
  brier      r = 2 * pi(a) - ||pi||^2      (bounded in [-1, 1], default)
  spherical  r = pi(a) / ||pi||
"""
import torch
import torch.nn.functional as F

from safeline.data import RANGES

REWARDS = ("log", "brier", "spherical")


def slot_probs(z, lo, n):
    """Masked softmax over each row's slots ``lo .. lo + n`` in ``z [B, S]``.

    Invalid slots are set to -inf before softmax and zeroed afterwards so that
    whole-tensor operations (rewards, KL) only see valid probabilities.
    """
    S = z.shape[1]
    slot = torch.arange(S, device=z.device)
    valid = (slot >= lo[:, None]) & (slot < (lo + n)[:, None])
    p = F.softmax(z.float().masked_fill(~valid, float("-inf")), -1)
    return p * valid


def proper_reward(p, a, t, kind="brier"):
    """Strictly proper scoring reward. ``p``/``t`` are ``[B, S]``; ``a`` is ``[B]``. -> ``[B]``."""
    del t  # the sampled action and the policy probabilities define all proper scores
    pa = p.gather(1, a[:, None]).squeeze(1)
    if kind == "log":
        return pa.clamp_min(1e-12).log()
    if kind == "brier":
        return 2 * pa - p.pow(2).sum(-1)
    if kind == "spherical":
        return pa / p.pow(2).sum(-1).clamp_min(1e-12).sqrt()
    raise ValueError(f"unknown reward {kind!r}; choose from {REWARDS}")


def sample_decisions(p, generator=None):
    """Sample one decision index per row from ``p [B, S]``. -> ``a [B]`` (long)."""
    return torch.multinomial(p.clamp_min(1e-12), 1, generator=generator).squeeze(1)


def group_advantage(reward, group_size, normalize=False):
    """GRPO group-relative advantage: centre rewards inside each group of ``group_size`` rows.

    Rows must be laid out with the repeated samples of one question contiguous.
    Raw centred advantages ``g - mean(g)`` preserve reward-difference magnitudes;
    ``normalize=True`` optionally rescales each group by its standard deviation
    (which turns tiny group differences into +/-1 when ``group_size == 2``).
    A group with identical rewards gets zero advantage and contributes no gradient.
    """
    B = reward.shape[0]
    if B % group_size:
        raise ValueError(f"batch {B} not divisible by group_size {group_size}")
    g = reward.view(-1, group_size)
    mean = g.mean(-1, keepdim=True)
    adv = g - mean
    if normalize:
        std = g.std(-1, keepdim=True, unbiased=False)
        adv = adv / (std + 1e-6)
    return adv.reshape(B)


def reinforce_advantage(reward, baseline=None):
    """REINFORCE advantage: reward minus a baseline (batch mean by default). -> ``[B]``."""
    base = reward.mean() if baseline is None else baseline
    return reward - base


def policy_loss(logp_a, adv, weight=None):
    """Policy-gradient loss ``-E[adv * log pi(a)]`` with ``adv`` detached. -> scalar."""
    loss = -(adv.detach() * logp_a)
    if weight is not None:
        loss = loss * weight
    return loss.mean()


def kl_to_ref(p, ref_p, lo, n):
    """Per-row ``KL(pi || ref)`` over valid slots (optionally used as an RL regulariser). -> ``[B]``."""
    S = p.shape[1]
    slot = torch.arange(S, device=p.device)
    valid = (slot >= lo[:, None]) & (slot < (lo + n)[:, None])
    lp = p.clamp_min(1e-12).log()
    lref = ref_p.clamp_min(1e-12).log()
    return ((p * (lp - lref)) * valid).sum(-1)


def sft_anchor(p, t, lo, n, rps_w=0.0, score_range=None):
    """SFT anchor ``KL(teacher || pi) + rps_w * RPS(score)`` over valid slots. -> ``[B]``.

    The ordinal ranked probability score is added only on ``score`` rows (slots
    starting at the score range lower bound), matching the supervised SFT loss.
    """
    S = p.shape[1]
    slot = torch.arange(S, device=p.device)
    valid = (slot >= lo[:, None]) & (slot < (lo + n)[:, None])
    lp = p.clamp_min(1e-12).log()
    lt = t.clamp_min(1e-12).log()
    anchor = ((t * (lt - lp)) * valid).sum(-1)
    if rps_w:
        a, b = RANGES["score"] if score_range is None else score_range
        p_s, t_s = p[:, a:b], t[:, a:b]
        cp, ct = torch.cumsum(p_s, -1), torch.cumsum(t_s, -1)
        level = (torch.arange(b - a, device=p.device) < (n - 1)[:, None]).float()
        rps = (((cp - ct) ** 2) * level).sum(-1) / (n - 1).clamp_min(1)
        is_score = (lo == a).float()
        anchor = anchor + rps_w * rps * is_score
    return anchor


def expected_calibration_error(conf, correct, bins=10):
    """Equal-width bin ECE as a float scalar (same definition as :func:`safeline.metrics.ece`)."""
    conf = conf.float()
    correct = correct.float()
    e = torch.zeros((), device=conf.device)
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins) if b else (conf <= 1 / bins)
        if m.any():
            e += m.float().mean() * (conf[m].mean() - correct[m].mean()).abs()
    return float(e)
