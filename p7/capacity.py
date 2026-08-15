"""P7-B: capacity physics of the store (P7_DESIGN H6).

Write M facts through the real update; read each back two ways:
  behavioral — the model's own probe (argmax over vocab), and
  physical    — r = q_probe @ S_ctx per level/head, scored by cosine against
                each fact's value-stream write; correct = argmax over facts.
Nulls (CPU, matched shapes): (a) sparse-positive random codes at the
measured active count a; (b) dense Gaussian codes. Prediction H6:
knee M* ~ N/a per head; trained codes do not beat null (a) at matched a.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p7.data import V, make_episode, _tok
from p7.modeling import BDH, BDHConfig
from p7.ledger import run_with_ledger, state_from_ledger, ledger_identity_check
from p7.battery import load

DEV = "cuda"
MS = (1, 2, 4, 8, 16, 32)


@torch.no_grad()
def probe_episode(model, M, rng, gap_hi=0):
    ep = make_episode(rng, M, pool="train", gap_hi=gap_hi, long_tail=False,
                      force_gap_k=0)
    ctx_ids = V.enc(ep["ctx"])
    beh_hits, phys = 0, []
    x_ctx = torch.tensor([ctx_ids], device=DEV)
    _, st = model(x_ctx)
    dens = []
    for m in range(M):
        q = _tok(f'the word for {ep["keys"][m]} is')
        q_ids = torch.tensor([V.enc(q)], device=DEV)
        lg, _ = model(q_ids, state=st, write=False, pos0=len(ctx_ids))
        beh_hits += int(lg[0, -1].argmax()) == V.stoi[ep["vals"][m]]
        # physical read: ledger over ctx + this probe
        full = torch.tensor([V.enc(ep["ctx"] + q)], device=DEV)
        _, _, led = run_with_ledger(model, full)
        per_level = []
        for lv in range(model.config.n_layer):
            S_ctx, _ = state_from_ledger(led, lv,
                                         list(range(len(ctx_ids))))
            qk = led["K"][lv][:, -1, :]              # [nh, N] probe code
            dens.append(float((qk > 0).float().mean()))
            r = torch.einsum("hn,hnd->hd", qk, S_ctx)     # [nh, D]
            sims = []
            for j in range(M):
                vj = led["V"][lv][ep["fact_val_pos"][j]]  # [D]
                sims.append(F.cosine_similarity(
                    r, vj.unsqueeze(0).expand_as(r), dim=-1).mean())
            per_level.append(int(torch.stack(sims).argmax()) == m)
        phys.append(per_level)
    phys_by_level = [sum(p[lv] for p in phys) / M
                     for lv in range(model.config.n_layer)]
    return beh_hits / M, phys_by_level, sum(dens) / len(dens)


@torch.no_grad()
def capacity_curve(model, n_ep=12, seed=0, gap_hi=0):
    out = {}
    rng = random.Random(seed)
    for M in MS:
        if M > 32:
            continue
        beh, phys, dens = [], [], []
        for _ in range(n_ep):
            b, p, d = probe_episode(model, M, rng, gap_hi=gap_hi)
            beh.append(b)
            phys.append(p)
            dens.append(d)
        out[M] = {
            "behavioral_em": sum(beh) / n_ep,
            "physical_acc_by_level": [round(sum(p[lv] for p in phys) / n_ep, 3)
                                      for lv in range(model.config.n_layer)],
            "physical_acc_best": max(sum(p[lv] for p in phys) / n_ep
                                     for lv in range(model.config.n_layer)),
            "probe_code_density": sum(dens) / n_ep,
        }
    return out


def gaussian_null(N, D, a, n_trial=200, seed=0):
    """CPU null: M sparse-positive (or dense) random writes, cosine read."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for M in MS:
        hits_sparse = hits_dense = 0
        for _ in range(n_trial):
            idx = [torch.randperm(N, generator=g)[:a] for _ in range(M)]
            ks = torch.zeros(M, N)
            for i, ix in enumerate(idx):
                ks[i, ix] = torch.randn(a, generator=g).abs()
            vs = torch.randn(M, D, generator=g)
            S = ks.T @ vs
            r = ks[0] @ S
            sims = F.cosine_similarity(r.unsqueeze(0), vs, dim=-1)
            hits_sparse += int(sims.argmax()) == 0
            kd = torch.randn(M, N, generator=g)
            Sd = kd.T @ vs
            rd = kd[0] @ Sd
            simsd = F.cosine_similarity(rd.unsqueeze(0), vs, dim=-1)
            hits_dense += int(simsd.argmax()) == 0
        out[M] = {"sparse_pos": hits_sparse / n_trial,
                  "dense_gauss": hits_dense / n_trial}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None,
                    help="trained checkpoint; omit for random init")
    ap.add_argument("--mult", type=int, default=32)
    ap.add_argument("--norm", default="denom")
    ap.add_argument("--gap-hi", type=int, default=0)
    ap.add_argument("--n-ep", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.ckpt:
        model, a, sd = load(args.ckpt)
        assert a["model"] == "bdh"
        tag = a["tag"]
    else:
        torch.manual_seed(0)
        cfg = BDHConfig(n_layer=6, n_embd=256, n_head=8,
                        mlp_internal_dim_multiplier=args.mult,
                        vocab_size=V.size, norm=args.norm)
        model = BDH(cfg).to(DEV).eval()
        tag = f"random_mult{args.mult}"

    ids = torch.randint(2, V.size, (1, 120), device=DEV)
    ident = ledger_identity_check(model, ids)
    print(f"ledger identity rel err: {ident:.2e}")
    assert ident < 1e-3, "ledger reconstruction failed"

    curve = capacity_curve(model, n_ep=args.n_ep, gap_hi=args.gap_hi)
    a_meas = int(round(curve[1]["probe_code_density"] * model.N))
    null = gaussian_null(model.N, model.config.n_embd, max(1, a_meas))
    rep = {"tag": tag, "N_per_head": model.N,
           "measured_probe_density": curve[1]["probe_code_density"],
           "a_measured": a_meas, "curve": curve, "null": null,
           "gap_hi": args.gap_hi}
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
