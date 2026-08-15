"""N2 experiment D: K=1 four-way table at filler distance.

Conditions (user-specified): gpt-full ~1.0, gpt-win(W=128) ~0,
bdh-reset ~0, bdh-nofact ~0, bdh-full = the question.
Exact@1: argmax after the query == bound value.
BDH keeps writing during the query (native semantics).
"""

from __future__ import annotations

import argparse
import random

import torch

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from n2.data import V, KEY_NOUNS, _nonces, fact_tokens, _tok, FILLER
from n1.modeling_gpt import GPT, GPTConfig
from n1.modeling_bdh import BDH, BDHConfig, BDHState

DEVICE = "cuda"


def build_ep(rng, k, filler_n, nonces, nofact=False):
    keys = rng.sample(KEY_NOUNS, k)
    vals = rng.sample(nonces, k)
    facts = []
    for key, val in zip(keys, vals):
        facts.extend(fact_tokens(key, val))
    filler = []
    for _ in range(filler_n):
        filler.extend(_tok(rng.choice(FILLER)))
    probes = [(key, val, _tok(f'the word for {key} is'))
              for key, val in zip(keys, vals)]
    ctx = (facts + filler) if not nofact else filler
    return V.enc(ctx), probes


def clone_state(state):
    st = BDHState(len(state.S))
    st.S = [s.clone() if s is not None else None for s in state.S]
    st.z = [z.clone() if z is not None else None for z in state.z]
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt-ckpt", required=True)
    ap.add_argument("--bdh-ckpt", required=True)
    ap.add_argument("--filler", type=int, default=200)
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()

    nonces = _nonces(400, 1234)[:64]
    rng = random.Random(31337)
    eps = [build_ep(rng, 1, args.filler, nonces) for _ in range(args.n)]
    eps_nf = [build_ep(rng, 1, args.filler, nonces, nofact=True)
              for _ in range(args.n)]

    gsd = torch.load(args.gpt_ckpt, map_location="cpu", weights_only=False)
    ga = gsd["args"]
    gpt = GPT(GPTConfig(n_layer=ga.get("n_layer", 12),
                        n_embd=ga.get("n_embd", 256), n_head=8,
                        block_size=ga["block"] + 1,
                        vocab_size=V.size)).to(DEVICE).eval()
    gpt.load_state_dict(gsd["model"])
    gpt_win = GPT(GPTConfig(n_layer=ga.get("n_layer", 12),
                            n_embd=ga.get("n_embd", 256), n_head=8,
                            block_size=ga["block"] + 1, vocab_size=V.size,
                            window=128)).to(DEVICE).eval()
    gpt_win.load_state_dict(gsd["model"])

    bsd = torch.load(args.bdh_ckpt, map_location="cpu", weights_only=False)
    ba = bsd["args"]
    bdh = BDH(BDHConfig(n_layer=ba.get("n_layer", 6),
                        n_embd=ba.get("n_embd", 256),
                        n_head=ba.get("n_head", 8),
                        mlp_internal_dim_multiplier=ba.get(
                            "mlp_internal_dim_multiplier", 32),
                        vocab_size=V.size)).to(DEVICE).eval()
    bdh.load_state_dict(bsd["model"])

    scores = {c: [] for c in ("gpt-full", "gpt-win", "bdh-full",
                              "bdh-reset", "bdh-nofact")}
    with torch.no_grad():
        for (ctx, probes), (ctx_nf, _) in zip(eps, eps_nf):
            ctx_t = torch.tensor([ctx], device=DEVICE)
            ctx_nf_t = torch.tensor([ctx_nf], device=DEVICE)
            _, state_full0 = bdh(ctx_t)
            _, state_nf0 = bdh(ctx_nf_t)
            for key, val, q in probes:
                vid = V.stoi[val]
                q_t = torch.tensor([V.enc(q)], device=DEVICE)
                full = torch.cat([ctx_t, q_t], 1)
                for name, model in (("gpt-full", gpt),
                                    ("gpt-win", gpt_win)):
                    logits, _ = model(full)
                    scores[name].append(
                        int(logits[0, -1].argmax()) == vid)
                logits, _ = bdh(q_t, clone_state(state_full0))
                scores["bdh-full"].append(
                    int(logits[0, -1].argmax()) == vid)
                logits, _ = bdh(q_t, None)
                scores["bdh-reset"].append(
                    int(logits[0, -1].argmax()) == vid)
                logits, _ = bdh(q_t, clone_state(state_nf0))
                scores["bdh-nofact"].append(
                    int(logits[0, -1].argmax()) == vid)
    for c, v in scores.items():
        print(f"{c:10s} EM: {sum(v)/len(v):.3f}  ({sum(v)}/{len(v)})")


if __name__ == "__main__":
    main()
