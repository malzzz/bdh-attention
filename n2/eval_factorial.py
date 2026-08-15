"""N2 K=2 factorial diagnostic: trainK x evalK x query-target.

Cells (user-specified):
  train1/eval1 only | train1/eval2 first+second | train2/eval1 only |
  train2/eval2 first+second (deranged and in-order).
Distinguishes: K=2 training destroying K=1 (interference) vs
single-binding learned but multi-binding unrepresentable vs
addressing-specific failure. Prints EM per cell + sample top-3 outputs.
"""

from __future__ import annotations

import argparse
import random

import torch

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from n2.data import V, KEY_NOUNS, _nonces, recall_episode
from n1.modeling_gpt import GPT, GPTConfig

DEVICE = "cuda"


def load_gpt(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = sd["args"]
    m = GPT(GPTConfig(n_layer=a.get("n_layer", 12), n_embd=a.get("n_embd", 256),
                      n_head=a.get("n_head", 8), block_size=a["block"] + 1,
                      vocab_size=V.size)).to(DEVICE).eval()
    m.load_state_dict(sd["model"])
    return m


def run_cell(model, train_k, eval_k, derange, n=12, samples=0):
    nonces = _nonces(400, 1234)[:64]
    rng = random.Random(9001 + 100 * eval_k + train_k + derange)
    hits = tot = 0
    per_pos = {0: [0, 0], 1: [0, 0]}   # [hits, tot] by fact position
    outs = []
    for _ in range(n):
        ids, mask, probes = recall_episode(rng, V, KEY_NOUNS, nonces,
                                           eval_k, 0, derange=derange,
                                           reform=False)
        ctx = torch.tensor([ids], device=DEVICE)
        # map probe order to fact positions: probes follow query order;
        # recover fact position by value identity
        for pi, (key, val, q) in enumerate(probes):
            qids = torch.tensor([V.enc(q)], device=DEVICE)
            with torch.no_grad():
                logits, _ = model(torch.cat([ctx, qids], 1))
            nxt = int(logits[0, -1].argmax())
            tot += 1
            ok = nxt == V.stoi[val]
            hits += ok
            if eval_k == 2:
                # fact position of this probe: find val in probe list order
                pos = [v for _, v, _ in probes].index(val)
                per_pos[pos][0] += ok
                per_pos[pos][1] += 1
            if len(outs) < samples:
                top = torch.topk(logits[0, -1], 3).indices.tolist()
                outs.append((q[-2:], val, [V.itos[t] for t in top]))
    em = hits / max(1, tot)
    pos_em = {p: (h / t if t else None) for p, (h, t) in per_pos.items()}
    return em, pos_em, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt1", required=True, help="K=1-trained ckpt (L1b)")
    ap.add_argument("--ckpt2", required=True, help="K=2-trained ckpt (L2b)")
    args = ap.parse_args()

    m1 = load_gpt(args.ckpt1)
    m2 = load_gpt(args.ckpt2)

    print("== trainK=1 (L1b)")
    em, _, outs = run_cell(m1, 1, 1, True, samples=3)
    print(f"  evalK=1 only     : {em:.3f}")
    em, pos, _ = run_cell(m1, 1, 2, True)
    print(f"  evalK=2 deranged : {em:.3f}  by fact pos: {pos}")
    em, pos, _ = run_cell(m1, 1, 2, False)
    print(f"  evalK=2 in-order : {em:.3f}  by fact pos: {pos}")

    print("== trainK=2 (L2b)")
    em, _, outs = run_cell(m2, 2, 1, True, samples=3)
    print(f"  evalK=1 only     : {em:.3f}   samples: {outs}")
    em, pos, outs = run_cell(m2, 2, 2, True, samples=3)
    print(f"  evalK=2 deranged : {em:.3f}  by fact pos: {pos}  samples: {outs}")
    em, pos, _ = run_cell(m2, 2, 2, False)
    print(f"  evalK=2 in-order : {em:.3f}  by fact pos: {pos}")


if __name__ == "__main__":
    main()
