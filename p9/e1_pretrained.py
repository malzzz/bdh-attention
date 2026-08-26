"""E1 — Track-A task-family gates pointed at pretrained models.

Instrument = greedy generation exact-match, per
results/p9/prereg_e1_pretrained.md (committed alone, add2bf7). This is a
DIFFERENT instrument from Track A's byte-position argmax gate; the
preregistration states the relationship and what a null can/cannot say.

Eval-only, no training. Weights are read from disk by the HF loader
(disk-loaded, meta-safe) — never off an offloaded module.

Usage:
  python -m p9.e1_pretrained --model-path /data/hf-cache/hub/models--Qwen--Qwen3-0.6B \
      --families u,ff,par,rec --n 64 --conditions raw,chat \
      --out results/p9/e1_pretrained.json

CUDA work must run under the repo GPU lock:
  flock -w 7200 /data/alchemical-rabbit/bdh-attention/.gpu.lock -c '<cmd>'
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch

from p7.data_tasks import (V31, ff_eval_episodes, par_eval_episodes,
                           u_eval_episodes)
from p7.data import eval_episodes
from p7.gates import (FF_GATE_R, FF_SEED_OFF, PAR_SEED_OFF, U_GATE_DECOR,
                      U_GATE_K, U_GATE_R, U_SEED_OFF)

MAX_EXTRA = 6
NONCE_SET = set(V31.nonces)


# ------------------------------------------------------------- episodes

def build_episodes(family: str, n: int) -> list[dict]:
    """Frozen episode pools per the preregistration (no regeneration)."""
    if family == "u":
        seed = 777 + U_SEED_OFF + 10 * U_GATE_K + U_GATE_R      # 898
        return u_eval_episodes(seed, U_GATE_K, U_GATE_R, n,
                               decor_frac=U_GATE_DECOR)
    if family == "ff":
        seed = 777 + FF_SEED_OFF + FF_GATE_R                     # 983
        return ff_eval_episodes(seed, FF_GATE_R, n)
    if family == "par":
        eps = []
        for k in (2, 4, 8, 16):
            eps.extend(par_eval_episodes(777 + PAR_SEED_OFF + k, k,
                                         max(1, n // 4)))
        return eps
    if family == "rec":
        K = 4
        return eval_episodes(777 + K, K, n, pool="heldout")
    raise ValueError(f"unknown family {family!r}")


def render(ep: dict) -> str:
    return " ".join(ep["ctx"] + ep["probe"])


# ------------------------------------------------------------- scoring

def score(gen: str, ep: dict) -> tuple[bool, str]:
    """Return (correct, kind). kind is 'value' or 'unset' (FF only)."""
    ans = ep["answer"]
    gen = gen.strip()
    if ans == "<unset>":
        # abstain-correct iff the generation does not begin with a nonce
        first = gen.split()[0] if gen.split() else ""
        return (first not in NONCE_SET), "unset"
    return gen.startswith(ans), "value"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# ------------------------------------------------------------- model

def load_model(path: str, device_map: str, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, device_map=device_map)
    model.eval()
    return model, tok


def input_device(model) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


@torch.no_grad()
def generate_one(model, tok, ep: dict, use_chat: bool) -> str:
    text = render(ep)
    if use_chat and getattr(tok, "chat_template", None):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True)
    else:
        prompt = text
    enc = tok(prompt, return_tensors="pt")
    ids = enc.input_ids.to(input_device(model))
    attn = enc.attention_mask.to(input_device(model)) if "attention_mask" in enc else None
    out = model.generate(
        input_ids=ids,
        attention_mask=attn,
        max_new_tokens=len(ep["answer"]) + MAX_EXTRA,
        do_sample=False,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None
        else tok.eos_token_id,
    )
    gen = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return gen


def run_family(model, tok, family: str, n: int, use_chat: bool):
    eps = build_episodes(family, n)
    hits = {"value": [0, 0], "unset": [0, 0]}   # [correct, total]
    rows = []
    for ep in eps:
        gen = generate_one(model, tok, ep, use_chat)
        ok, kind = score(gen, ep)
        hits[kind][0] += int(ok)
        hits[kind][1] += 1
        rows.append({"answer": ep["answer"], "kind": kind, "correct": ok,
                     "gen": gen[:40]})
    out = {}
    tot_c = sum(v[0] for v in hits.values())
    tot_n = sum(v[1] for v in hits.values())
    out["em"] = tot_c / tot_n if tot_n else None
    out["em_ci"] = list(wilson_ci(tot_c, tot_n))
    out["n"] = tot_n
    for kind in ("value", "unset"):
        c, n_ = hits[kind]
        if n_:
            out[f"em_{kind}"] = c / n_
            out[f"em_{kind}_ci"] = list(wilson_ci(c, n_))
            out[f"n_{kind}"] = n_
    out["sample_rows"] = rows[:5]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--families", default="u,ff,par,rec")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--conditions", default="raw,chat")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--out", default="results/p9/e1_pretrained.json")
    args = ap.parse_args()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    t0 = time.time()
    model, tok = load_model(args.model_path, args.device_map, dtype)
    has_chat = bool(getattr(tok, "chat_template", None))
    # nonce-tokenization instrument check (prereg obligation)
    sample = list(NONCE_SET)[:8]
    tok_ok = all(tok.decode(tok.encode(s, add_special_tokens=False)).strip()
                 .replace(" ", "") == s for s in sample)

    results = {
        "model_path": args.model_path,
        "tokenizer_id": getattr(tok, "name_or_path", None),
        "has_chat_template": has_chat,
        "nonce_tokenization_roundtrip": tok_ok,
        "device_map": args.device_map, "dtype": args.dtype,
        "n": args.n, "load_seconds": round(time.time() - t0, 1),
        "families": {},
    }
    for fam in families:
        results["families"][fam] = {}
        for cond in conditions:
            if cond == "chat" and not has_chat:
                results["families"][fam][cond] = {"skipped": "no chat template"}
                continue
            res = run_family(model, tok, fam, args.n, use_chat=(cond == "chat"))
            results["families"][fam][cond] = res
            em = res.get("em")
            print(f"[e1] {fam}/{cond}: em={em} ci={res.get('em_ci')} "
                  f"n={res.get('n')}", flush=True)

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"[e1] written {args.out}")


if __name__ == "__main__":
    main()
