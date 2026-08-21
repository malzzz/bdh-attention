"""Is the not-observed-to-cross group a tail or a regime?

Pre-registered at `results/p9/prereg_crossing_population.md` (+ Amendment 1),
committed alone BEFORE this ran. CPU replay of q0x_streams48.pt.

Discrete hazard, from the ACTUAL at-risk set:

    at_risk(h_j) = units not yet crossed immediately before h_j
    events(W)    = units whose FIRST crossing grid point lies in W
    exposure(W)  = sum over intervals in W of at_risk(h_j) * (h_j - h_{j-1})
    lambda(W)    = events(W) / exposure(W)        per token at risk

Reported: lambda([64,256]) / lambda([8,32]), cluster-bootstrapped over the 33
articles. Verdict bands (prereg S3): <0.1 regime, >0.5 tail, else unresolved.
The transition region (32,64) is excluded and does not vote.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

EARLY = (8, 32)
LATE = (64, 256)
REGIME_HI, TAIL_LO = 0.1, 0.5


def rate(first_idx, grid, lo, hi, n_units):
    """Per-token incidence rate in [lo,hi] from first-crossing grid indices."""
    ev = 0.0
    expo = 0.0
    crossed_before = np.zeros(n_units, dtype=bool)
    for j, h in enumerate(grid):
        prev = grid[j - 1] if j else 0
        width = h - prev
        at_risk = int((~crossed_before).sum())
        hits = first_idx == j
        if lo <= h <= hi:
            expo += at_risk * width
            ev += float(hits.sum())
        crossed_before |= hits
    return ev, expo, (ev / expo if expo > 0 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams48.pt")
    ap.add_argument("--article-map", default="results/p9/q0x_article_map.json")
    ap.add_argument("--out", default="results/p9/q0x_crossing_population.json")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=20260821)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9.q0x_geometry import transport, STARTS
    from p9.q0x_protocol import DESIGN as P
    from p9.q0x_crossover import GRID

    d = torch.load(args.streams, weights_only=False)
    docs, D, T, H = d["docs"], d["n_docs"], d["seq_len"], d["n_heads"]
    layers = args.layers if args.layers else d["layers"]
    amap = json.load(open(args.article_map))
    order = [str(m["doc_index"]) for m in d["corpus"]]
    titles = sorted({amap["doc_to_article"][x] for x in order})
    doc_cluster = np.array([titles.index(amap["doc_to_article"][x]) for x in order])

    print(f"hazard: per-token incidence, at-risk set recomputed at every grid "
          f"point\nearly {EARLY}  late {LATE}  transition (32,64) EXCLUDED  "
          f"B={args.boot}\nprereg prereg_crossing_population.md + A1, "
          f"protocol {P.sha()}\n")
    out = {"design": {"early": EARLY, "late": LATE, "boot": args.boot,
                      "seed": args.seed, "n_articles": len(titles),
                      "regime_hi": REGIME_HI, "tail_lo": TAIL_LO,
                      "protocol_sha": P.sha(),
                      "statistic": "per-token incidence rate ratio, "
                                   "late/early; bin-width invariant",
                      "prereg": "results/p9/prereg_crossing_population.md"},
           "layers": {}}
    pooled_first, pooled_cl = [], []

    for li in layers:
        K = torch.stack([docs[i][li]["k"] for i in range(D)])
        Bt = torch.stack([docs[i][li]["beta"] for i in range(D)])
        G = torch.stack([docs[i][li]["g"] for i in range(D)])
        firsts, cl = [], []
        for st in STARTS:
            win = T - 1 - st
            o = transport(K, Bt, G, st, win, decompose=True, horizons=GRID)
            alive, Ah, Bh, hs = o[2], o[5], o[6], o[7]
            A = Ah.numpy(); B = Bh.numpy(); tot = A + B
            with np.errstate(invalid="ignore", divide="ignore"):
                g = np.where(tot != 0, A / tot, np.nan)
            ge = np.nan_to_num(g, nan=-np.inf) >= 0.5
            any_hit = ge.any(axis=-1)
            idx = np.where(any_hit, ge.argmax(axis=-1), -1)     # -1 = censored
            for di in range(D):
                for h_ in range(H):
                    if not bool(alive[di, h_]):
                        continue
                    firsts.append(int(idx[di, h_])); cl.append(doc_cluster[di])
        firsts = np.asarray(firsts); cl = np.asarray(cl)
        grid = hs
        pooled_first.append(firsts); pooled_cl.append(cl)
        out["layers"][str(li)] = layer_stat(firsts, cl, grid, args, li)
        r = out["layers"][str(li)]
        print(f"  L{li:2d}  ratio={r['ratio']:.4f} CI[{r['ci'][0]:.4f},"
              f"{r['ci'][1]:.4f}]  cens={r['frac_censored']:.0%}  "
              f"late_at_risk={r['late_events']:.0f}ev  -> {r['verdict']}")

    F = np.concatenate(pooled_first); C = np.concatenate(pooled_cl)
    out["pooled"] = layer_stat(F, C, grid, args, 9999)
    p = out["pooled"]
    print(f"\nPOOLED  ratio={p['ratio']:.4f}  CI[{p['ci'][0]:.4f},"
          f"{p['ci'][1]:.4f}]  -> {p['verdict']}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")
    return 0


def layer_stat(firsts, cl, grid, args, li):
    n = len(firsts)
    e_e, e_x, e_r = rate(firsts, grid, *EARLY, n)
    l_e, l_x, l_r = rate(firsts, grid, *LATE, n)
    ratio = l_r / e_r if e_r and not np.isnan(e_r) else np.nan
    cmap = [np.nonzero(cl == u)[0] for u in np.unique(cl)]
    rng = np.random.default_rng(args.seed + li)
    bs = []
    for _ in range(args.boot):
        pick = rng.integers(0, len(cmap), len(cmap))
        idx = np.concatenate([cmap[q] for q in pick])
        f = firsts[idx]
        _, _, er = rate(f, grid, *EARLY, len(f))
        _, _, lr = rate(f, grid, *LATE, len(f))
        if er and not np.isnan(er) and not np.isnan(lr):
            bs.append(lr / er)
    lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) \
        if bs else (np.nan, np.nan)
    verdict = ("regime" if hi < REGIME_HI else
               "tail" if lo > TAIL_LO else "unresolved")
    # per-cluster censoring stability (prereg S4)
    per = [float((firsts[c] < 0).mean()) for c in cmap]
    return {"ratio": float(ratio), "ci": [lo, hi], "verdict": verdict,
            "early_events": e_e, "early_exposure": e_x, "early_rate": e_r,
            "late_events": l_e, "late_exposure": l_x, "late_rate": l_r,
            "frac_censored": float((firsts < 0).mean()),
            "cluster_censored_iqr": float(np.percentile(per, 75) -
                                          np.percentile(per, 25)),
            "cluster_censored_range": [float(min(per)), float(max(per))],
            "n_units": int(n)}


if __name__ == "__main__":
    sys.exit(main())
