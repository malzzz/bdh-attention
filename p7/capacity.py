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
def derotate(model, qk: torch.Tensor, from_pos: int, to_pos: int):
    """Rotate a code from its read position into a write position's frame."""
    from p7.modeling import rope as rope_fn
    ph = (float(to_pos - from_pos) * model.freqs.view(1, -1)).to(qk.device)
    return rope_fn(ph, qk)


@torch.no_grad()
def probe_episode(model, M, rng, gap_hi=0):
    try:
        ep = make_episode(rng, M, pool="any", gap_hi=gap_hi,
                          long_tail=False, force_gap_k=0)
    except RuntimeError:      # long-M episodes cannot fit gaps; go dense
        ep = make_episode(rng, M, pool="any", gap_hi=0,
                          long_tail=False, force_gap_k=0)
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
        # physical reads: ledger over ctx + this probe. Four read keys per
        # level decompose the read/write mismatch:
        #   last     — code of the probe's final token (what the model
        #              actually reads with at the answer position)
        #   noun     — code of the probed key noun inside the probe
        #   noun-der — noun code derotated to the write position of the
        #              probed fact's key token (kills the phase mismatch)
        #   write    — the stored key's own write code (q=k ceiling)
        full = torch.tensor([V.enc(ep["ctx"] + q)], device=DEV)
        _, _, led = run_with_ledger(model, full)
        noun_pos = len(ctx_ids) + q.index(ep["keys"][m])
        key_write_pos = ep["fact_val_pos"][m] - 2  # key noun in fact
        per_level = {}
        for lv in range(model.config.n_layer):
            S_ctx, _ = state_from_ledger(led, lv,
                                         list(range(len(ctx_ids))))
            reads = {
                "last": led["K"][lv][:, -1, :],
                "noun": led["K"][lv][:, noun_pos, :],
                "noun_der": derotate(model, led["K"][lv][:, noun_pos, :],
                                     noun_pos, key_write_pos),
                "write": led["K"][lv][:, key_write_pos, :],
            }
            dens.append(float((reads["last"] > 0).float().mean()))
            for name, qk in reads.items():
                r = torch.einsum("hn,hnd->hd", qk, S_ctx)
                sims = []
                for j in range(M):
                    vj = led["V"][lv][ep["fact_val_pos"][j]]
                    sims.append(F.cosine_similarity(
                        r, vj.unsqueeze(0).expand_as(r), dim=-1).mean())
                per_level.setdefault(name, []).append(
                    int(torch.stack(sims).argmax()) == m)
        phys.append(per_level)
    L = model.config.n_layer
    phys_by_read = {name: [sum(p[name][lv] for p in phys) / M
                           for lv in range(L)]
                    for name in phys[0]}
    return beh_hits / M, phys_by_read, sum(dens) / len(dens)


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
        L = model.config.n_layer
        cell = {"behavioral_em": sum(beh) / n_ep,
                "probe_code_density": sum(dens) / n_ep}
        for name in phys[0]:
            by_lv = [round(sum(p[name][lv] for p in phys) / n_ep, 3)
                     for lv in range(L)]
            cell[f"phys_{name}_by_level"] = by_lv
            cell[f"phys_{name}_best"] = max(by_lv)
        out[M] = cell
    return out


@torch.no_grad()
def code_geometry(model, seed=7):
    """How correlated are the writes? Mean pairwise cosine among the key-noun
    write codes (unrotated, level 0..L-1 avg), key/template write-mass ratio,
    and code density at key positions — the crosstalk drivers."""
    rng = random.Random(seed)
    ep = make_episode(rng, 8, pool="any", gap_hi=0, long_tail=False,
                      force_gap_k=0)
    ids = torch.tensor([V.enc(ep["ctx"])], device=DEV)
    _, _, led = run_with_ledger(model, ids)
    L = model.config.n_layer
    out = {"key_cos_by_level": [], "key_density_by_level": [],
           "template_key_norm_ratio": []}
    key_pos = [p - 2 for p in ep["fact_val_pos"]]
    other_pos = [t for t in range(ids.shape[1]) if t not in key_pos]
    for lv in range(L):
        K = led["K"][lv]                       # [nh, T, N] (rotated)
        kk = K[:, key_pos, :]                  # [nh, 8, N]
        kn = F.normalize(kk, dim=-1)
        cos = torch.einsum("hmn,hpn->hmp", kn, kn)
        m = cos.shape[1]
        off = (cos.sum() - cos.diagonal(dim1=1, dim2=2).sum()) / (
            cos.shape[0] * m * (m - 1))
        out["key_cos_by_level"].append(round(float(off), 4))
        out["key_density_by_level"].append(
            round(float((kk > 0).float().mean()), 4))
        tmpl_norm = K[:, other_pos, :].norm(dim=-1).mean()
        key_norm = kk.norm(dim=-1).mean()
        out["template_key_norm_ratio"].append(
            round(float(tmpl_norm / key_norm), 3))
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

    geom = code_geometry(model)
    print("code geometry:", json.dumps(geom))

    curve = capacity_curve(model, n_ep=args.n_ep, gap_hi=args.gap_hi)
    a_meas = int(round(curve[1]["probe_code_density"] * model.N))
    null = gaussian_null(model.N, model.config.n_embd, max(1, a_meas))
    rep = {"tag": tag, "N_per_head": model.N,
           "measured_probe_density": curve[1]["probe_code_density"],
           "a_measured": a_meas, "curve": curve, "null": null,
           "geometry": geom, "gap_hi": args.gap_hi}
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
