# -*- coding: utf-8 -*-
"""Three-stage multimodal trainer for safeline decision models.

Stages (``--stage``):

* ``warmup`` trains only the JEV decision head while the multimodal backbone is
  frozen and evaluated under ``torch.no_grad``; the head learns to reproduce the
  teacher distribution from the pretrained backbone's hidden states.
* ``sft`` trains backbone + head by supervised distribution distillation:
  ``KL(teacher || model) + rps_w * RPS(score)`` with ``--mode lora`` (PEFT
  adapters on all linear projections) or ``--mode full`` (all backbone
  parameters, fp32 master weights).
* ``rl`` trains backbone + head with RLCD (Reinforcement Learning for
  Calibrated Decisions): decisions are sampled from the head policy and scored
  with a strictly proper scoring rule against the teacher target; GRPO or
  REINFORCE policy gradients are combined with an SFT anchor and an optional KL
  term to a frozen reference policy, using ``--mode lora`` or ``--mode full``.

All stages share the Vision-Decision multimodal data pipeline, image-disjoint
validation split, kind-stratified sampling, choice option augmentation, FSDP2
sharding, gradient checkpointing and resumable training state.
"""
import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist

from safeline.data import (
    NUM_SLOTS,
    RANGES,
    load_vqa_rows,
    prompt,
    save_jsonl,
    split_by_image,
)
from safeline.losses import kl_rps_batch, pack_targets
from safeline.metrics import metrics
from safeline.modeling import (
    DecisionHead,
    get_family,
    load_sharded_body,
    save_checkpoint,
    resolve_verbalizer_ids,
)
from safeline.modeling import last_hidden
from safeline.resume import load_state, require_state, save_state
from safeline.rlcd import (
    REWARDS,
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

STAGES = ("warmup", "sft", "rl")
MODES = ("lora", "full")


def parse_args(argv=None):
    """Parse command-line arguments for the three-stage trainer."""
    ap = argparse.ArgumentParser(description="safeline three-stage multimodal trainer")
    ap.add_argument("--base", required=True, help="local model directory of the backbone family")
    ap.add_argument("--data", default="/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet")
    ap.add_argument("--init", default="", help="previous safeline checkpoint directory (SFT/RL initialization)")
    ap.add_argument("--out", required=True, help="output directory (checkpoints, history, state)")
    ap.add_argument("--stage", default="sft", choices=STAGES)
    ap.add_argument("--mode", default="", choices=["", "lora", "full"],
                    help="lora: PEFT adapters on all linear layers; full: full fine-tuning "
                         "(default: lora for sft/rl, full for warmup)")
    ap.add_argument("--steps", type=int, default=0, help="explicit optimizer steps; 0 uses --epochs or the stage default epochs")
    ap.add_argument("--epochs", type=float, default=0.0,
                    help="number of training epochs (default when unset: warmup 1, sft 3, rl 2; ignored when --steps > 0)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--batch", type=int, default=64, help="global rows per optimizer step")
    ap.add_argument("--micro_tokens", type=int, default=4096, help="real token budget per micro-batch per GPU")
    ap.add_argument("--max_len", type=int, default=4096, help="max prompt length (text + visual tokens)")
    ap.add_argument("--max_pixels", type=int, default=262144, help="Qwen image pixel budget (ignored elsewhere)")
    ap.add_argument("--image_tokens", type=int, default=0,
                    help="visual token budget per image (0 = family default)")
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=0.0, help="backbone learning rate (0 = stage default)")
    ap.add_argument("--head_lr", type=float, default=0.0, help="decision head learning rate (0 = stage default)")
    ap.add_argument("--rps_w", type=float, default=0.5, help="ordinal RPS weight for score rows")
    ap.add_argument("--brier_w", type=float, default=0.0, help="optional Brier supervised loss weight")
    ap.add_argument("--perm", type=float, default=0.5, help="probability of permuting choice options")
    ap.add_argument("--random_order", action="store_true",
                    help="fully shuffle each epoch's row order (uniform across kinds) instead of "
                         "the default kind-stratified round-robin interleaving")
    ap.add_argument("--clip_grad", type=float, default=5.0,
                    help="global gradient-norm clip threshold (<=0 disables clipping)")
    ap.add_argument("--reward", default="brier", choices=REWARDS, help="RL proper-scoring reward")
    ap.add_argument("--algo", default="grpo", choices=["grpo", "reinforce"])
    ap.add_argument("--group_size", type=int, default=4, help="GRPO samples per question")
    ap.add_argument("--kl_w", type=float, default=0.0,
                    help="KL-to-frozen-reference weight in RL (0 disables the reference model)")
    ap.add_argument("--sft_w", type=float, default=0.5,
                    help="SFT anchor weight in RL: KL(teacher||pi) + rps_w*RPS(score)")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--val_images", type=int, default=100, help="number of validation images")
    ap.add_argument("--val_n", type=int, default=300, help="maximum validation rows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_gc", action="store_true", help="disable gradient checkpointing")
    ap.add_argument("--cpu_offload", action="store_true",
                    help="FSDP2: keep sharded parameters, gradients and optimizer states on CPU")
    ap.add_argument("--save_steps", action="store_true", help="also save stepNNNNN checkpoints")
    ap.add_argument("--save_state_every", type=int, default=0, help="write resumable state every N steps")
    ap.add_argument("--resume", action="store_true", help="resume from <out>/state")
    ap.add_argument("--workers", type=int, default=2, help="image preprocessing threads per rank")
    return ap.parse_args(argv)


def setup_data(a, log):
    """Load parquet rows, split train/val by image and return deterministic samplers."""
    rows = load_vqa_rows(a.data)
    train, val = split_by_image(rows, a.val_images, seed=a.seed + 1)
    if a.val_n and len(val) > a.val_n:
        val = random.Random(a.seed + 2).sample(val, a.val_n)
    repeat = a.group_size if (a.stage == "rl" and a.algo == "grpo") else 1
    steps_per_epoch = max(1, len(train) // max(1, a.batch))
    # Default epoch count: 1 for warmup, 3 for SFT and 2 for RLCD (overridden by --epochs/--steps).
    default_epochs = {"warmup": 1.0, "sft": 3.0, "rl": 2.0}[a.stage]
    epochs = a.epochs if a.epochs > 0 else default_epochs
    steps = a.steps or max(1, int(round(steps_per_epoch * epochs)))
    log(f"vision rows: train {len(train)}  val {len(val)}  epochs {epochs:g}  "
        f"steps/epoch {steps_per_epoch}  steps {steps}  batch {a.batch}")
    os.makedirs(a.out, exist_ok=True)
    save_jsonl(val, os.path.join(a.out, "validation.jsonl"))

    by_kind = {}
    for i, r in enumerate(train):
        by_kind.setdefault(r["kind"], []).append(i)
    orders = {}

    def epoch_order(epoch):
        """Return the deterministic epoch permutation (stratified or fully random).

        Default: each epoch shuffles every kind's rows once without replacement
        and interleaves them round-robin, so every batch keeps the same kind
        balance. With ``--random_order``: one uniform shuffle over all rows, so
        kind composition varies batch to batch (a per-batch kind mix follows the
        dataset's own ratios).
        """
        if epoch not in orders:
            rng = random.Random(a.seed * 1_000_003 + epoch)
            if a.random_order:
                order = list(range(len(train)))
                rng.shuffle(order)
                orders[epoch] = order
                return order
            queues = []
            for k in sorted(by_kind):
                idx = list(by_kind[k])
                rng.shuffle(idx)
                queues.append(idx)
            order, pos = [], [0] * len(queues)
            total = sum(len(q) for q in queues)
            while len(order) < total:
                for qi, q in enumerate(queues):
                    if pos[qi] < len(q):
                        order.append(q[pos[qi]])
                        pos[qi] += 1
            orders[epoch] = order
        return orders[epoch]

    def step_rows(step):
        """Return the deterministic, kind-stratified global row batch for ``step``."""
        epoch, offset = divmod(step, steps_per_epoch)
        order = epoch_order(epoch)
        start = offset * a.batch
        return [train[i] for i in order[start: start + a.batch]]

    def augment(r, rng):
        """Randomly permute choice options and targets with probability ``--perm``."""
        if r["kind"] != "choice" or rng.random() >= a.perm:
            return r
        perm = list(range(len(r["options"])))
        rng.shuffle(perm)
        return dict(r, options=[r["options"][j] for j in perm], target=[r["target"][j] for j in perm])

    return train, val, steps, step_rows, augment


def lr_schedule(steps):
    """Linear warm-up over 3% of the steps, then cosine decay to 0.02x."""
    warm = max(1, int(0.03 * max(1, steps)))

    def lr_mult(s):
        """Return the learning-rate multiplier for optimizer step ``s``."""
        if s < warm:
            return (s + 1) / warm
        p = (s - warm) / max(1, steps - warm)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    return lr_mult


def encode_rows(family, processor, rows, a):
    """Encode rows with the family processor in parallel (never truncating visual tokens).

    Image decoding/resizing is CPU-bound, so rows are encoded by a small thread
    pool (``--workers``); ``map`` preserves the input row order.
    """
    def one(r):
        """Encode one row into CPU tensors ready for batching."""
        return family.encode_row(processor, r, prompt(r["kind"], family.placeholder, r["question"], r["options"]),
                                 a.max_pixels, a.image_tokens, a.max_len)
    workers = max(1, min(getattr(a, "workers", 1), len(rows)))
    if workers <= 1 or len(rows) <= 1:
        return [one(r) for r in rows]
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, rows))


def micro_batches(encs, rows, max_tokens):
    """Greedy pack of encodings into micro-batches bounded by real token count."""
    items = sorted(zip(encs, rows), key=lambda pair: pair[0]["len"])
    out, cur, total = [], [], 0
    for enc, row in items:
        n = enc["len"]
        if cur and total + n > max_tokens:
            out.append(cur)
            cur, total = [], 0
        cur.append((enc, row))
        total += n
    if cur:
        out.append(cur)
    return out


def supervised_loss(head, h, rows, rps_w, brier_w):
    """Weighted sum of per-row KL(+RPS) over a micro-batch."""
    lo, n, tgt, sc, w = (x.to(h.device, non_blocking=True) for x in pack_targets(rows))
    return (kl_rps_batch(head.slot_logits(h), lo, n, tgt, sc, rps_w, brier_w) * w).sum()


@torch.no_grad()
def head_probs(head, h, rows):
    """Per-row softmax over each row's own slots."""
    z = head.slot_logits(h).cpu()
    out = []
    for zz, r in zip(z, rows):
        lo, _ = RANGES[r["kind"]]
        out.append(torch.softmax(zz[lo: lo + len(r["options"])], -1).tolist())
    return out


def main(argv=None):
    """Run one training stage (warmup, sft or rl) across the launched processes."""
    a = parse_args(argv)
    if not a.mode:
        a.mode = "full" if a.stage == "warmup" else "lora"
    if a.resume:
        require_state(os.path.join(a.out, "state"))
    if a.stage == "warmup" and a.mode == "lora":
        raise ValueError("--stage warmup trains only the decision head; use --mode full (or omit --mode)")
    if a.stage == "sft" and a.mode == "lora" and a.brier_w:
        raise ValueError("--brier_w is supported for --mode full only")
    if a.stage == "rl" and a.algo == "grpo" and a.group_size < 2:
        raise ValueError("--group_size must be >= 2 for GRPO")
    if a.kl_w and a.stage != "rl":
        raise ValueError("--kl_w is only used by --stage rl")

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = "cuda"
    log = (lambda *s: print(*s, flush=True)) if rank == 0 else (lambda *s: None)
    if a.stage == "rl" and a.algo == "grpo":
        if a.batch % (world * a.group_size) != 0:
            raise ValueError(
                f"--batch ({a.batch}) must be divisible by world * group_size ({world} * {a.group_size}) for GRPO")
    if a.batch < world:
        raise ValueError(f"--batch ({a.batch}) must be >= world size ({world})")
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    # ------------------------------------------------------------------ family / tokenizer
    family = get_family(a.base)
    processor = family.load_processor()
    tok = processor.tokenizer
    verbalizer_ids = resolve_verbalizer_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    log(f"base {family.base}  family {family.family}  placeholder {family.placeholder!r}  "
        f"slots {NUM_SLOTS}")

    # ------------------------------------------------------------------ data
    train, val, steps, step_rows, augment = setup_data(a, log)
    val_enc = encode_rows(family, processor, val, a)
    val_token_to_index = {}
    for i, enc in enumerate(val_enc):
        val_token_to_index[(enc["id"], enc["len"], tuple(enc["input_ids"][:8].tolist()))] = i

    # ------------------------------------------------------------------ backbone + head
    t_load = time.time()
    body_mode = "frozen" if a.stage == "warmup" else a.mode
    body, peft_config, init_rows = load_sharded_body(
        family, a.base, a.init, body_mode, rank, world, dev, a.cpu_offload, verbalizer_ids,
        lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
    )
    body.config.use_cache = False
    if hasattr(body, "language_model") and hasattr(body.language_model, "config"):
        body.language_model.config.use_cache = False
    if body_mode != "frozen" and not a.no_gc:
        body.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        try:
            body.enable_input_require_grads()
        except Exception:
            pass

    softcap, multiplier = family.logit_transform()
    init_dim = family.hidden_size(body)
    head = DecisionHead(
        init_rows if init_rows is not None else torch.zeros(NUM_SLOTS, init_dim),
        ranges=RANGES, softcap=softcap, multiplier=multiplier,
    ).to(dev)
    # A previous safeline checkpoint always carries head.pt (including head-only warmup output).
    if a.init and os.path.exists(os.path.join(a.init, "head.pt")):
        hsd = torch.load(os.path.join(a.init, "head.pt"), map_location="cpu", weights_only=True)
        if tuple(hsd["weight"].shape) != tuple(head.weight.shape):
            raise ValueError(f"decision head in {a.init} does not match the {family.family} backbone")
        head.weight.data.copy_(hsd["weight"])
        head.bias.data.copy_(hsd["bias"])
    head_params = list(head.parameters())
    body_params = [p for p in body.parameters() if p.requires_grad] if body_mode != "frozen" else []
    trainable_params = body_params + head_params
    log(f"stage {a.stage}  mode {body_mode}  family {family.family}  "
        f"trainable backbone {sum(p.numel() for p in body_params) / 1e6:.1f}M  "
        f"head {sum(p.numel() for p in head_params) / 1e3:.0f}k  "
        f"load+shard {time.time() - t_load:.0f}s  mem {torch.cuda.memory_allocated() / 1e9:.1f}GB")

    # Optional frozen reference for RL KL regularisation (same architecture as the policy).
    ref_body = ref_head = None
    if a.stage == "rl" and a.kl_w:
        ref_mode = "lora_ref" if body_mode == "lora" else "frozen"
        ref_body, _, ref_rows = load_sharded_body(
            family, a.base, a.init, ref_mode, rank, world, dev, a.cpu_offload, verbalizer_ids,
            lora_r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout)
        ref_head = DecisionHead(torch.zeros(NUM_SLOTS, family.hidden_size(body)), ranges=RANGES,
                                softcap=softcap, multiplier=multiplier).to(dev)
        rsd = torch.load(os.path.join(a.init, "head.pt"), map_location="cpu", weights_only=True)
        ref_head.weight.data.copy_(rsd["weight"])
        ref_head.bias.data.copy_(rsd["bias"])
        for p in ref_body.parameters():
            p.requires_grad_(False)
        ref_head.requires_grad_(False)

    # ------------------------------------------------------------------ optimizer / schedule
    if a.stage == "warmup":
        default_lr, default_head_lr = 0.0, 2e-3
    elif a.stage == "sft":
        default_lr = 2e-5 if a.mode == "full" else 1e-4
        default_head_lr = 2e-4
    else:
        default_lr = 5e-6 if a.mode == "full" else 1e-5
        default_head_lr = 2e-5
    lr = a.lr or default_lr
    head_lr = a.head_lr or default_head_lr
    groups = []
    if body_params:
        groups.append({"params": body_params, "lr": lr})
    groups.append({"params": head_params, "lr": head_lr})
    base_lrs = [g["lr"] for g in groups]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), weight_decay=0.0, fused=True)
    lr_mult = lr_schedule(steps)

    def global_max(n):
        """Return the maximum of ``n`` across all ranks (aligns micro-batch counts)."""
        t = torch.tensor([n], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())

    def reduce_head_grads():
        """Average replicated decision-head gradients across ranks."""
        for p in head_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        flat = torch.cat([p.grad.flatten() for p in head_params])
        dist.all_reduce(flat)
        flat /= world
        o = 0
        for p in head_params:
            n = p.numel()
            p.grad.copy_(flat[o:o + n].view_as(p))
            o += n

    def clip_grads(max_norm):
        """Clip the global gradient norm over FSDP-sharded body grads and replicated head grads."""
        sq = torch.zeros((), device=dev)
        for p in body_params:
            if p.grad is not None:
                g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                sq += g.float().pow(2).sum().to(dev)
        dist.all_reduce(sq)
        sq += sum(p.grad.float().pow(2).sum() for p in head_params)
        total = sq.sqrt()
        if max_norm <= 0:
            return total
        coef = float(torch.clamp(max_norm / (total + 1e-6), max=1.0))
        for p in trainable_params:
            if p.grad is not None:
                p.grad.mul_(coef)
        return total

    @torch.no_grad()
    def evaluate():
        """Compute validation metrics (KL, per-kind metrics, global ECE) on all ranks."""
        body.eval()
        mine = list(range(rank, len(val), world))
        mbs = micro_batches([val_enc[i] for i in mine], [val[i] for i in mine], a.micro_tokens * 2)
        res = {}
        for j in range(global_max(len(mbs))):
            if j < len(mbs):
                mb = mbs[j]
                batch, idx = family.collate([e for e, _ in mb], pad, dev)
                h = last_hidden(body, batch, idx)
                rows_mb = [r for _, r in mb]
                keys = [(r["id"], e["len"], tuple(e["input_ids"][:8].tolist())) for e, r in mb]
                probs = head_probs(head, h, rows_mb)
                for k, row, p in zip(keys, rows_mb, probs):
                    res[val_token_to_index[k]] = p
            else:
                # Zero-weight pass keeps FSDP collectives aligned across ranks.
                batch, idx = family.collate([val_enc[0]], pad, dev)
                last_hidden(body, batch, idx)
        gathered = [None] * world
        dist.all_gather_object(gathered, res)
        probs = [None] * len(val)
        for g in gathered:
            for i, p in g.items():
                probs[i] = p
        body.train()
        m = metrics(val, probs)
        conf, corr = [], []
        for r, p in zip(val, probs):
            t = r["target"]
            if len(t) >= 2 and max(t) - sorted(t)[-2] > 1e-9:
                conf.append(max(p))
                corr.append(int(p.index(max(p)) == t.index(max(t))))
        m["ece_global"] = float(
            expected_calibration_error(torch.tensor(conf), torch.tensor(corr))) if conf else 0.0
        return m

    def save(tag, save_body=True):
        """Save the model/head checkpoint under ``<out>/<tag>`` (head-only for warmup)."""
        d = os.path.join(a.out, tag)
        meta = {
            "base": family.base, "family": family.family, "stage": a.stage, "mode": body_mode,
            "verbalizer_ids": verbalizer_ids, "ranges": RANGES, "num_slots": NUM_SLOTS,
            "placeholder": family.placeholder, "args": vars(a),
        }
        save_checkpoint(body, peft_config if body_mode == "lora" else None, head, d, meta, rank,
                        save_body=save_body and a.stage != "warmup")

    # ------------------------------------------------------------------ training loop
    hist = []
    if rank == 0:
        with open(os.path.join(a.out, "args.json"), "w") as f:
            json.dump(vars(a), f, indent=1)
    best = (1e9, None)
    start = 0
    state_dir = os.path.join(a.out, "state")
    if a.resume:
        meta_state = load_state(state_dir, body, head, opt)
        if meta_state is None:
            raise FileNotFoundError("training state disappeared during loading; refusing a fresh run")
        if meta_state:
            start, best, hist = meta_state["step"], tuple(meta_state["best"]), meta_state["hist"]
            log(f"resumed from {state_dir} at step {start}")
    t0 = time.time()
    tok_seen = 0
    body.train()
    last = a.max_steps or steps

    def build_rows(step):
        """Sample, augment and (for GRPO) repeat this rank's rows for ``step``."""
        rng = random.Random(a.seed * 7919 + step * 131 + rank)
        rows_rank = [augment(r, rng) for r in step_rows(step)[rank::world]]
        gs = a.group_size if (a.stage == "rl" and a.algo == "grpo") else 1
        if gs > 1:
            # GRPO keeps the repeats of one question contiguous within the rank.
            rows_rank = [r for r in rows_rank for _ in range(gs)]
        return rows_rank

    def iter_rows(start_step, stop_step):
        """Overlap the next step's sampling/encoding with the current training step."""
        with ThreadPoolExecutor(a.workers) as ex:
            def build(s):
                """Build and encode rows for step ``s`` in a worker thread."""
                rows = build_rows(s)
                return rows, encode_rows(family, processor, rows, a)
            fut = ex.submit(build, start_step) if start_step < stop_step else None
            for s in range(start_step, stop_step):
                rows, encs = fut.result()
                if s + 1 < stop_step:
                    fut = ex.submit(build, s + 1)
                yield s, rows, encs

    for s, rows, encs in iter_rows(start, last):
        for i, g in enumerate(opt.param_groups):
            g["lr"] = base_lrs[i] * lr_mult(s)
        if a.stage == "warmup":
            mbs = micro_batches(encs, rows, a.micro_tokens)
            tot_loss, tot_w = torch.zeros((), device=dev), 0.0
            for mb in mbs:
                batch, idx = family.collate([e for e, _ in mb], pad, dev)
                with torch.no_grad():
                    h = last_hidden(body, batch, idx)
                mb_rows = [r for _, r in mb]
                loss = supervised_loss(head, h, mb_rows, a.rps_w, 0.0)
                tot_loss += loss.detach()
                tot_w += sum(r["weight"] for r in mb_rows)
                tok_seen += sum(e["len"] for e, _ in mb)
                (loss / a.batch * world).backward()
            reduce_head_grads()
            gn = clip_grads(a.clip_grad)
            opt.step()
            opt.zero_grad(set_to_none=True)
        elif a.stage == "sft":
            mbs = micro_batches(encs, rows, a.micro_tokens)
            tot_loss, tot_w = torch.zeros((), device=dev), 0.0
            for j in range(global_max(len(mbs))):
                if j < len(mbs):
                    mb = mbs[j]
                    batch, idx = family.collate([e for e, _ in mb], pad, dev)
                    h = last_hidden(body, batch, idx)
                    mb_rows = [r for _, r in mb]
                    loss = supervised_loss(head, h, mb_rows, a.rps_w, a.brier_w)
                    tot_loss += loss.detach()
                    tot_w += sum(r["weight"] for r in mb_rows)
                    tok_seen += sum(e["len"] for e, _ in mb)
                else:
                    # Zero-weight pass keeps FSDP collectives aligned across ranks.
                    batch, idx = family.collate([val_enc[0]], pad, dev)
                    h = last_hidden(body, batch, idx)
                    loss = head.slot_logits(h).sum() * 0.0
                (loss / a.batch * world).backward()
            reduce_head_grads()
            gn = clip_grads(a.clip_grad)
            opt.step()
            opt.zero_grad(set_to_none=True)
        else:
            gen = torch.Generator(device=dev)
            gen.manual_seed(a.seed * 1_000_003 + s * 17 + rank)
            tot_pg, tot_kl, tot_sft, tot_r = (torch.zeros((), device=dev) for _ in range(4))
            nrow = 0
            if a.algo == "grpo":
                gs = a.group_size
                units = [list(zip(encs[i:i + gs], rows[i:i + gs])) for i in range(0, len(rows), gs)]
                units.sort(key=lambda u: max(e["len"] for e, _ in u))
                mbs, cur, tot = [], [], 0
                for unit in units:
                    ut = sum(e["len"] for e, _ in unit)
                    if cur and tot + ut > a.micro_tokens:
                        mbs.append(cur)
                        cur, tot = [], 0
                    cur.extend(unit)
                    tot += ut
                if cur:
                    mbs.append(cur)
            else:
                mbs = micro_batches(encs, rows, a.micro_tokens)
            for j in range(global_max(len(mbs))):
                if j < len(mbs):
                    mb = mbs[j]
                    batch, idx = family.collate([e for e, _ in mb], pad, dev)
                    rws = [r for _, r in mb]
                    lo, n, tgt, _, w = (x.to(dev) for x in pack_targets(rws))
                    h = last_hidden(body, batch, idx)
                    p = slot_probs(head.slot_logits(h), lo, n)
                    with torch.no_grad():
                        a_idx = sample_decisions(p, gen)
                        reward = proper_reward(p, a_idx, tgt, a.reward)
                        rp = None
                        if ref_body is not None:
                            rh = last_hidden(ref_body, batch, idx)
                            rp = slot_probs(ref_head.slot_logits(rh), lo, n)
                    logp_a = p.clamp_min(1e-12).log().gather(1, a_idx[:, None]).squeeze(1)
                    adv = group_advantage(reward, a.group_size) if a.algo == "grpo" else reinforce_advantage(reward)
                    pg = policy_loss(logp_a, adv, w)
                    kl = (kl_to_ref(p, rp, lo, n) * w).mean() if rp is not None else torch.zeros((), device=dev)
                    anchor = ((sft_anchor(p, tgt, lo, n, a.rps_w) * w).mean()
                              if a.sft_w else torch.zeros((), device=dev))
                    loss = pg + a.kl_w * kl + a.sft_w * anchor
                    tot_pg += pg.detach() * len(mb)
                    tot_kl += kl.detach() * len(mb)
                    tot_sft += anchor.detach() * len(mb)
                    tot_r += reward.sum()
                    nrow += len(mb)
                    tok_seen += sum(e["len"] for e, _ in mb)
                else:
                    # Zero-weight pass keeps FSDP collectives aligned across ranks. When a
                    # frozen reference model is active, it must also run a forward pass here
                    # (FSDP all-gather collectives on ref_body must match across ranks).
                    batch, idx = family.collate([val_enc[0]], pad, dev)
                    h = last_hidden(body, batch, idx)
                    if ref_body is not None:
                        last_hidden(ref_body, batch, idx)
                    loss = head.slot_logits(h).sum() * 0.0
                (loss / a.batch * world).backward()
            reduce_head_grads()
            gn = clip_grads(a.clip_grad)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if s % 10 == 0 or s == last - 1:
            el, done = time.time() - t0, s + 1 - start
            mem = torch.cuda.max_memory_allocated() / 1e9
            if a.stage == "rl":
                d = max(nrow, 1)
                log(f"step {s + 1}/{steps} pg {tot_pg.item() / d:.4f} kl {tot_kl.item() / d:.4f} "
                    f"anchor {tot_sft.item() / d:.4f} reward {tot_r.item() / d:.4f} gnorm {gn.item():.3f} "
                    f"lr {opt.param_groups[0]['lr']:.2e} {el / done:.2f}s/step  "
                    f"eta {(steps - s - 1) * el / done / 3600:.2f}h  mem {mem:.1f}GB")
            else:
                log(f"step {s + 1}/{steps} loss {tot_loss.item() / max(tot_w, 1e-9):.4f} gnorm {gn.item():.3f} "
                    f"lr {opt.param_groups[0]['lr']:.2e} {el / done:.2f}s/step  "
                    f"~{tok_seen * world / max(el, 1e-9):.0f} tok/s  eta {(steps - s - 1) * el / done / 3600:.2f}h  "
                    f"mem {mem:.1f}GB")

        if (s + 1) % a.eval_every == 0 or s == last - 1:
            m = evaluate()
            hist.append({"step": s + 1, "val": m, "elapsed_h": (time.time() - t0) / 3600})
            log(f"[eval] step {s + 1} ECE {m['ece_global']:.4f} val KL {m['all']['kl']:.4f} | " + " | ".join(
                f"{k} kl {v['kl']:.3f} top1 {v.get('top1') or 0:.3f}" for k, v in m.items()
                if k not in ("all", "ece_global")))
            if rank == 0:
                with open(os.path.join(a.out, "history.json"), "w") as f:
                    json.dump(hist, f, indent=1)
            if a.save_steps:
                save(f"step{s + 1:05d}")
            metric = m["ece_global"] if a.stage == "rl" else m["all"]["kl"]
            if metric < best[0]:
                best = (metric, s + 1)
                save("best")
        if a.save_state_every and (s + 1) % a.save_state_every == 0:
            save_state(state_dir, body, head, opt, {"step": s + 1, "best": best, "hist": hist})
    save("last")
    metric_name = "ECE" if a.stage == "rl" else "KL"
    log(f"done; best val {metric_name} {best[0]:.4f} at step {best[1]}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
