# -*- coding: utf-8 -*-
"""System One compatible inference server for safeline decision models.

The server exposes ``POST /v1/systemone`` and ``GET /health``.  It loads a
safeline checkpoint (LoRA adapter or full weights plus ``head.pt``) on top of
its multimodal backbone and answers noul (yes/no), choice and score questions
for image assets or plain text state references.

Prompt rendering and the 43-slot decision head are identical to training, so
serving reproduces the training input format exactly.  Images are referenced
through the ``assets`` object in the request and may be supplied as base64 JSON
or multipart uploads; they are expanded to the family-specific image
placeholder (``<|image|>`` for Gemma4, ``<|vision_start|><|image_pad|><|vision_end|>``
for Qwen and ``<|patch|>`` for Muse).
"""
import argparse
import asyncio
import json
import os
import time

import torch

from safeline.assets import AssetBundle, AssetError, prepare_assets, read_request
from safeline.data import CHOICE_LABELS, prompt
from safeline.modeling import (
    get_family,
    load_inference_head,
    load_inference_model,
    resolve_verbalizer_ids,
)

STATE: dict = {}
STRATEGIES = ("single", "tournament", "permute")


def parse_args(argv=None):
    """Parse command-line arguments for the System One inference server."""
    ap = argparse.ArgumentParser(description="System One compatible server for safeline checkpoints")
    ap.add_argument("--base", required=True, help="local backbone model directory")
    ap.add_argument("--ckpt", required=True, help="safeline checkpoint directory (adapter or full weights + head.pt)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=20190)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", default="safeline")
    ap.add_argument("--image_tokens", type=int, default=70,
                    help="visual token budget per image (must match training; 0 = family default)")
    ap.add_argument("--max_pixels", type=int, default=262144, help="Qwen pixel budget (ignored elsewhere)")
    ap.add_argument("--max_len", type=int, default=4096, help="maximum prompt length in tokens")
    ap.add_argument("--max_images", type=int, default=4, help="maximum images per request")
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    return ap.parse_args(argv)


def setup(args):
    """Load processor, inference body and decision head into the global server state."""
    family = get_family(args.base)
    processor = family.load_processor()
    tok = processor.tokenizer
    verbalizer_ids = resolve_verbalizer_ids(tok)
    has_adapter = os.path.exists(os.path.join(args.ckpt, "adapter_config.json"))
    body, _ = load_inference_model(
        family, args.ckpt, args.device,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
    )
    head = load_inference_head(family, body, args.ckpt, args.device, verbalizer_ids)
    STATE.update(
        args=args, family=family, processor=processor, tokenizer=tok, body=body, head=head,
        pad_id=tok.pad_token_id if tok.pad_token_id is not None else 0,
        verbalizer_ids=verbalizer_ids, lock=asyncio.Lock(),
    )
    print(f"safeline server ready: base={family.base} family={family.family} ckpt={args.ckpt} "
          f"adapter={has_adapter} placeholder={family.placeholder!r}", flush=True)


@torch.no_grad()
def _infer_rows(items, assets):
    """Run ``(kind, state, question, options)`` rows and return ``(probs, input_tokens)``.

    Each row is rendered with the training prompt template and encoded with the
    family processor exactly like one training sample (including multi-image
    state slots), then scored by the decision head over the row's own option
    slots.  Rows are evaluated one by one so that arbitrary image counts and
    per-row image patch layouts are handled without padding.
    """
    a, family = STATE["args"], STATE["family"]
    processor, body, head = STATE["processor"], STATE["body"], STATE["head"]
    out, input_tokens = [], 0
    for kind, state, question, options in items:
        rendered_state, images = assets.render(
            state if isinstance(state, str) else json.dumps(state, ensure_ascii=False),
            family.placeholder,
        )
        if len(images) > a.max_images:
            raise AssetError(f"At most {a.max_images} images per request are supported", 413)
        text = prompt(kind, rendered_state, question, options, CHOICE_LABELS)
        kw = family.image_kwargs(a.max_pixels, a.image_tokens)
        if images:
            enc = processor(text=[text], images=[images], return_tensors="pt", truncation=False, **kw)
        else:
            enc = processor(text=[text], return_tensors="pt", truncation=False)
        length = int(enc["input_ids"].shape[-1])
        if length > a.max_len:
            raise AssetError(
                f"Prompt of {length} tokens exceeds max_len={a.max_len}; "
                "lower --image_tokens or raise --max_len", 422)
        enc = {key: value.to(a.device) for key, value in enc.items()}
        hidden = body(**enc).last_hidden_state[0, -1]
        # ``head.logits`` already selects this kind's slots for the first ``len(options)`` options.
        logits = head.logits(hidden, kind, len(options)).float().cpu()
        out.append(torch.softmax(logits, -1).tolist())
        input_tokens += length
    return out, input_tokens


def map_question(q, family):
    """Map one System One question object to ``(kind, question_text, options, answer_keys)``."""
    def render(v):
        """Render a scalar or structured criterion value into display text."""
        if v is None or v == "":
            return ""
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

    instructions = render(q.get("instructions")) or ""
    qtype = q["type"]
    if qtype == "noul":
        criteria = q.get("criteria") or {}
        extra = "; ".join(f"{k}: {render(v)}" for k, v in criteria.items() if render(v))
        text = instructions + (f" ({extra})" if extra else "")
        return "noul", text, ["false", "true"], ["false", "true"]
    if qtype == "choice":
        criteria = q.get("criteria") or {}
        if not isinstance(criteria, dict):
            raise ValueError("choice criteria must be an object")
        keys = list(criteria)
        if not 2 <= len(keys) <= 32:
            raise ValueError("choice needs 2-32 options")
        options = [k if not render(v) or render(v) == k else f"{k}: {render(v)}" for k, v in criteria.items()]
        return "choice", instructions, options, keys
    if qtype == "score":
        criteria = q.get("criteria")
        if not isinstance(criteria, list) or not 2 <= len(criteria) <= 9:
            raise ValueError("score criteria must contain 2-9 levels")
        levels = [render(x) for x in criteria]
        keys = [str(i) for i in range(len(levels))]
        return "score", instructions, levels, keys
    raise ValueError(f"unsupported question type {qtype}")


def build_app():
    """Construct the FastAPI application serving ``/v1/systemone`` and ``/health``."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI(title="safeline System One server")

    @app.post("/v1/systemone")
    async def systemone(req: Request):
        """Answer a System One request containing image assets and typed questions."""
        t0 = time.perf_counter()
        answers: dict = {}
        assets = AssetBundle()
        try:
            original, uploads = await read_request(req)
            body, assets = prepare_assets(original, uploads)
            if "state" not in body or not isinstance(body.get("questions"), dict) or not body["questions"]:
                raise AssetError("state and a nonempty questions object are required", 422)
            questions = body["questions"]
            parsed = {}
            for qid, q in questions.items():
                if not isinstance(q, dict) or q.get("type") not in ("noul", "choice", "score"):
                    raise AssetError("questions must contain noul, choice, or score objects", 422)
                parsed[qid] = map_question(q, STATE["family"])
            state = body["state"]
            async with STATE["lock"]:
                probs, input_tokens = await asyncio.to_thread(
                    _infer_rows,
                    [(kind, state, text, options) for kind, text, options, _ in parsed.values()],
                    assets,
                )
            for (qid, (_, _, _, keys)), q, p in zip(parsed.items(), questions.values(), probs):
                if q["type"] == "noul":
                    answers[qid] = {"type": "noul", "noul": float(p[1])}
                elif q["type"] == "choice":
                    pr = dict(zip(keys, (float(x) for x in p)))
                    best = max(pr, key=pr.__getitem__)
                    answers[qid] = {"type": "choice", "choice": best,
                                    "confidence": pr[best], "probabilities": pr}
                else:
                    pr = dict(zip(keys, (float(x) for x in p)))
                    answers[qid] = {
                        "type": "score",
                        "score": sum(i * v for i, v in enumerate(p)),
                        "confidence": max(pr.values()),
                        "legend": {str(i): c for i, c in enumerate(q["criteria"])},
                        "probabilities": pr,
                    }
        except AssetError as exc:
            return JSONResponse({"error": exc.message}, status_code=exc.status_code)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except torch.OutOfMemoryError:
            return JSONResponse({"error": "Insufficient inference memory; reduce image count or context"},
                                status_code=503)
        finally:
            assets.close()
        return {
            "model": STATE["args"].name,
            "answers": answers,
            "usage": {"input_tokens": input_tokens},
            "latency_ms": 1000 * (time.perf_counter() - t0),
        }

    @app.get("/health")
    async def health():
        """Report basic server readiness and loaded model metadata."""
        return {"ok": True, "model": STATE["args"].name, "family": STATE["family"].family}

    return app


def main(argv=None):
    """Run the inference server with uvicorn."""
    import uvicorn

    args = parse_args(argv)
    setup(args)
    uvicorn.run(build_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
