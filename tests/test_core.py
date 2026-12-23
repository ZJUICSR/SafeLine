"""CPU unit tests for data, head, losses, metrics and RLCD math."""
import math

import pytest
import torch

from safeline.data import (
    CHOICE_LABELS,
    MAX_CHOICE_OPTIONS,
    NUM_SLOTS,
    RANGES,
    prompt,
    verbalizer_tokens,
)
from safeline.losses import kl_rps, kl_rps_batch, pack_targets
from safeline.metrics import ece, metrics
from safeline.modeling import DecisionHead
from safeline.rlcd import (
    expected_calibration_error,
    group_advantage,
    kl_to_ref,
    policy_loss,
    proper_reward,
    reinforce_advantage,
    sample_decisions,
    sft_anchor,
    slot_probs,
)


def test_head_protocol_43_slots_and_32_choice_labels():
    """Verify the 43-slot layout and the 32 single-token choice labels."""
    assert NUM_SLOTS == 43
    assert len(CHOICE_LABELS) == 32 and MAX_CHOICE_OPTIONS == 32
    assert CHOICE_LABELS[:26] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert CHOICE_LABELS[26:] == ["AA", "AB", "AC", "AD", "AE", "AF"]
    assert RANGES == {"noul": (0, 2), "score": (2, 11), "choice": (11, 43)}
    assert len(verbalizer_tokens()) == 43


def test_prompt_template_and_32_options():
    """Verify the bare-v1 prompt template, 32 option labels and the 33-option guard."""
    p = prompt("choice", "img", "q?", [f"o{i}" for i in range(32)])
    assert "[kind] choice\n[state] img\n[question] q?\n[options]\n" in p
    assert "\nA) o0\n" in p and "\nZ) o25\n" in p and "\nAA) o26\n" in p and "\nAF) o31\n" in p
    assert p.endswith("[decision]:")
    with pytest.raises(ValueError):
        prompt("choice", "img", "q?", [f"o{i}" for i in range(33)])
    assert prompt("score", "img", "q", ["low", "high"]).endswith("[options]\nlow\nhigh\n[decision]:")
    assert "<|image_pad|>" in prompt("noul", "<|vision_start|><|image_pad|><|vision_end|>", "q", ["false", "true"])


def test_untrained_head_matches_lm_head_readout_and_supports_32_options():
    """Verify an uninitialised head reproduces the restricted lm_head softmax for every kind."""
    torch.manual_seed(0)
    lm_head = torch.randn(64, 16)
    ids = list(range(43))
    head = DecisionHead(lm_head[ids])
    h = torch.randn(16)
    for kind, n in (("noul", 2), ("score", 9), ("choice", 32)):
        lo, _ = RANGES[kind]
        ref = torch.softmax(lm_head[ids[lo: lo + n]] @ h, -1)
        got = torch.softmax(head.logits(h, kind, n), -1)
        assert torch.allclose(ref, got, atol=1e-6)


def test_head_softcap_and_multiplier_match_backbone_logits():
    """Verify DecisionHead softcap and multiplier match Gemma/Muse lm_head post-processing."""
    torch.manual_seed(1)
    rows = torch.randn(43, 8)
    h = torch.randn(8)
    head = DecisionHead(rows, softcap=30.0, multiplier=0.2)
    raw = rows[:2] @ h
    expect = torch.tanh(raw * 0.2 / 30.0) * 30.0
    assert torch.allclose(head.slot_logits(h)[:2], expect, atol=1e-6)


def test_pack_targets_fits_32_choice_and_9_score():
    """Verify pack_targets scatters 32-choice and 9-score targets into the 43-slot layout."""
    rows = [
        {"kind": "noul", "options": ["false", "true"], "target": [0.2, 0.8], "weight": 1.0},
        {"kind": "score", "options": [str(i) for i in range(9)], "target": [1] + [0] * 8, "weight": 1.0},
        {"kind": "choice", "options": [f"o{i}" for i in range(32)], "target": [1 / 32] * 32, "weight": 1.0},
    ]
    lo, n, tgt, sc, w = pack_targets(rows)
    assert lo.tolist() == [0, 2, 11]
    assert n.tolist() == [2, 9, 32]
    assert tgt.shape == (3, 43)
    assert torch.allclose(tgt[2, 11:43], torch.full((32,), 1 / 32))
    assert sc.tolist() == [0.0, 1.0, 0.0]


def test_kl_and_rps_values():
    """Verify KL is zero at the target and the RPS term applies only to score rows."""
    t = torch.tensor([0.2, 0.5, 0.3])
    assert kl_rps(torch.log(t), t, "choice", 0.5).item() == pytest.approx(0.0, abs=1e-6)
    assert kl_rps(torch.zeros(3), t, "choice", 0.5).item() > 0
    # RPS only applies to score rows
    t6 = torch.tensor([1.0, 0, 0, 0, 0, 0])
    assert kl_rps(torch.zeros(6), t6, "score", 0.5).item() > kl_rps(torch.zeros(6), t6, "choice", 0.5).item()


def test_kl_rps_batch_matches_reference():
    """Verify the batched masked loss equals the per-row kl_rps reference."""
    rows = [
        {"kind": "choice", "options": ["a", "b", "c"], "target": [0.2, 0.5, 0.3], "weight": 1.0},
        {"kind": "score", "options": ["0", "1", "2"], "target": [0.1, 0.2, 0.7], "weight": 2.0},
        {"kind": "noul", "options": ["false", "true"], "target": [0.4, 0.6], "weight": 1.0},
    ]
    lo, n, tgt, sc, w = pack_targets(rows)
    torch.manual_seed(0)
    z = torch.randn(3, 43)
    out = kl_rps_batch(z, lo, n, tgt, sc, 0.5)
    for i, r in enumerate(rows):
        a, b = RANGES[r["kind"]]
        ref = kl_rps(z[i, a: a + n[i]], tgt[i, a: a + n[i]], r["kind"], 0.5)
        assert out[i].item() == pytest.approx(ref.item(), rel=1e-5)


def test_metrics_and_ece():
    """Verify metrics (KL/top1/MAE) and ECE against hand-computed values."""
    rows = [
        {"kind": "noul", "options": ["false", "true"], "target": [0.2, 0.8]},
        {"kind": "choice", "options": ["a", "b"], "target": [0.1, 0.9]},
        {"kind": "score", "options": ["0", "1", "2"], "target": [0.0, 0.1, 0.9]},
    ]
    probs = [[0.2, 0.8], [0.1, 0.9], [0.0, 0.1, 0.9]]
    m = metrics(rows, probs)
    assert m["all"]["kl"] == pytest.approx(0.0, abs=1e-6)
    assert m["noul"]["top1"] == 1.0
    # Both confidences fall in bin (0.9, 1.0]: avg conf 0.9, accuracy 0.5 -> ECE 0.4.
    assert ece([0.9, 0.9], [1, 0]) == pytest.approx(0.4)


def test_rlcd_rewards_are_strictly_proper_and_bounded():
    """Verify proper-scoring rewards are maximised at the teacher distribution and bounded."""
    torch.manual_seed(0)
    target = torch.tensor([[0.0, 0.2, 0.5, 0.3]])
    p = target.clone()
    for kind in ("brier", "spherical", "log"):
        vals = []
        for a in range(4):
            vals.append(proper_reward(p, torch.tensor([a]), target, kind).item())
        # expected reward under pi equals target is >= under any other distribution
        e_t = sum(target[0, a].item() * vals[a] for a in range(4))
        other = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        vals_o = [proper_reward(other, torch.tensor([a]), target, kind).item() for a in range(4)]
        e_o = sum(other[0, a].item() * vals_o[a] for a in range(4))
        assert e_t >= e_o - 1e-6
    r = proper_reward(torch.tensor([[0.1, 0.9]]), torch.tensor([1]), torch.tensor([[0.1, 0.9]]), "brier")
    assert -1.0 <= r.item() <= 1.0


def test_rlcd_advantages_losses_and_sampling():
    """Verify GRPO/REINFORCE advantages, policy loss gradients, masked sampling and KL anchors."""
    torch.manual_seed(0)
    reward = torch.tensor([1.0, 2.0, 3.0, 5.0])
    adv = group_advantage(reward, 2)
    assert adv[:2].mean().abs() < 1e-6 and adv[2:].mean().abs() < 1e-6
    # Raw centred advantages keep reward-difference magnitudes ([-0.5, 0.5] and [-1, 1]).
    assert adv[2:].sum() == pytest.approx(0.0, abs=1e-6)
    assert adv[0].item() == pytest.approx(-0.5, abs=1e-4)
    assert adv[2].item() == pytest.approx(-1.0, abs=1e-4)
    # Optional normalisation still standardises each group to +/-1 for size-2 groups.
    adv_n = group_advantage(reward, 2, normalize=True)
    assert adv_n[0].item() == pytest.approx(-1.0, abs=1e-4)
    assert adv_n[2].item() == pytest.approx(-1.0, abs=1e-4)
    assert torch.allclose(reinforce_advantage(reward).mean(), torch.tensor(0.0), atol=1e-6)
    logp = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss = policy_loss(logp, torch.tensor([1.0, -1.0]))
    # loss = -mean(adv * logp) = -(1*(-1) + (-1)*(-2))/2 = -0.5
    assert loss.item() == pytest.approx(-0.5)
    loss.backward()
    # d loss / d logp = -adv / B = [-0.5, 0.5]
    assert torch.allclose(logp.grad, torch.tensor([-0.5, 0.5]))
    p = slot_probs(torch.randn(1, 43), torch.tensor([11]), torch.tensor([32]))
    assert p.sum().item() == pytest.approx(1.0, abs=1e-5)
    a = sample_decisions(p, torch.Generator().manual_seed(0))
    assert 11 <= a.item() < 43
    lo, n = torch.tensor([0]), torch.tensor([2])
    p2 = torch.tensor([[0.3, 0.7] + [0.0] * 41])
    ref = torch.tensor([[0.5, 0.5] + [0.0] * 41])
    assert kl_to_ref(p2, ref, lo, n).item() > 0
    assert sft_anchor(p2, ref, lo, n).item() > 0
    # Score rows add ordinal RPS on the score slot range; other kinds are unchanged.
    lo_s, n_s = torch.tensor([2]), torch.tensor([3])
    p_score = torch.tensor([[0.0, 0.0, 0.7, 0.2, 0.1] + [0.0] * 38])
    t_score = torch.tensor([[0.0, 0.0, 0.1, 0.2, 0.7] + [0.0] * 38])
    base_anchor = sft_anchor(p_score, t_score, lo_s, n_s).item()
    rps_anchor = sft_anchor(p_score, t_score, lo_s, n_s, rps_w=0.5).item()
    assert rps_anchor > base_anchor
    assert sft_anchor(p2, ref, lo, n, rps_w=0.5).item() == sft_anchor(p2, ref, lo, n).item()
    assert expected_calibration_error(torch.tensor([0.9, 0.9]), torch.tensor([1, 0])) == pytest.approx(0.4)
