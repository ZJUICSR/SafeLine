# -*- coding: utf-8 -*-
"""Decision-head protocol: 43-slot verbalizer layout and the fp32 decision head.

The decision head replaces ``lm_head`` on the decision path. It has 43 slots:
noul (0-1), score (2-10) and choice (11-42, up to 32 options), initialised from
the backbone's ``lm_head`` rows of the verbalizer tokens.
"""
import string

import torch
import torch.nn as nn

from safeline.data import CHOICE_LABELS, RANGES, verbalizer_tokens

def resolve_verbalizer_ids(tok):
    """Resolve the 43 verbalizer token ids from any supported tokenizer.

    Every verbalizer must be exactly one token on its own, and every choice
    label must remain one token inside an option line (``x\\nA) y``). Raises
    ``AssertionError``/``ValueError`` when the tokenizer violates the protocol.
    """
    tokens = verbalizer_tokens()
    ids = []
    for token in tokens:
        enc = tok.encode(token, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"verbalizer {token!r} is not a single token: {enc}")
        ids.append(enc[0])
    if len(set(ids)) != len(ids):
        raise ValueError("verbalizer token ids are not unique for this tokenizer")
    for label, tid in zip(CHOICE_LABELS, ids[11:11 + len(CHOICE_LABELS)]):
        line_ids = tok.encode(f"x\n{label}) y", add_special_tokens=False)
        if tid not in line_ids:
            raise ValueError(f"choice label {label!r} is not one token inside an option line")
    return ids

def check_verbalizers(tok):
    """Validate and return ``(verbalizer_ids, tokens)`` for ``tok``."""
    return resolve_verbalizer_ids(tok), verbalizer_tokens()

def choice_labels(tok, n=32):
    """Return single-token option labels (``A..Z``, ``AA..``) and their ids.

    Used by serving/evaluation paths; the trained head always covers the first
    32 labels (``CHOICE_LABELS``).
    """
    labs, ids = [], []
    alphabet = string.ascii_uppercase
    candidates = list(alphabet) + [a + b for a in alphabet for b in alphabet]
    for lab in candidates:
        enc = tok.encode(lab, add_special_tokens=False)
        if len(enc) == 1 and enc[0] in tok.encode(f"x\n{lab}) y", add_special_tokens=False):
            labs.append(lab)
            ids.append(enc[0])
        if len(labs) == n:
            break
    return labs, ids


class DecisionHead(nn.Module):
    """N-slot fp32 decision head: ``slot_logits = W @ h + b``, sliced per kind.

    ``softcap`` and ``multiplier`` reproduce the backbone's ``lm_head`` logit
    post-processing (Gemma4/Muse tanh soft-capping and Muse output scaling) so
    that the initialised head matches the pretrained restricted distribution.
    ``ranges`` maps ``noul/score/choice`` to slot ranges in the head.
    """

    def __init__(self, init_rows, ranges=None, softcap=None, multiplier=1.0):
        """Create the head from verbalizer rows ``[N, d]``, optionally mirroring backbone logit post-processing."""
        super().__init__()
        self.weight = nn.Parameter(init_rows.detach().float().clone())
        self.bias = nn.Parameter(torch.zeros(init_rows.shape[0]))
        self.ranges = dict(RANGES if ranges is None else ranges)
        self.softcap = softcap
        self.multiplier = float(multiplier)
        self.register_buffer("wide", torch.zeros(0, init_rows.shape[1]), persistent=False)

    def _transform(self, logits):
        """Apply the backbone's output scaling and tanh soft-capping to raw slot logits."""
        if self.multiplier != 1.0:
            logits = logits * self.multiplier
        if self.softcap:
            return torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def logits(self, h, kind, n):
        """Per-row logits over the first ``n`` slots of ``kind``. ``h`` is ``[..., d]``."""
        lo, hi = self.ranges[kind]
        trained = hi - lo
        if kind != "choice" or n <= trained:
            raw = h.float() @ self.weight[lo: lo + n].T + self.bias[lo: lo + n]
            return self._transform(raw)
        if n - trained > self.wide.shape[0]:
            raise ValueError(f"{n} options need wide label rows (set head.wide, as load_model does)")
        w = torch.cat([self.weight[lo:hi], self.wide[: n - trained]])
        b = torch.cat([self.bias[lo:hi], self.bias.new_zeros(n - trained)])
        return self._transform(h.float() @ w.T + b)

    def slot_logits(self, h):
        """``[..., d]`` -> ``[..., N]`` logits over every slot (training path)."""
        return self._transform(h.float() @ self.weight.T + self.bias)


def last_hidden(body, batch, last_idx):
    """Run the multimodal body and read the final-norm hidden state at ``last_idx``."""
    out = body(**batch)
    h = out.last_hidden_state
    idx = torch.arange(h.shape[0], device=h.device)
    return h[idx, last_idx]

