"""Representation-invariance audit for the crossing-population hazard.

NON-DECISION-BEARING. The pre-registered verdict is and remains the
incidence-rate statistic of `prereg_crossing_population.md` Amendment 1. This
script exists because that statistic requires an implicit choice about WHERE
INSIDE A BIN an interval-censored crossing occurred, and the smoke test had
already been seen when the issue was raised -- so changing the primary now
would be selecting a statistic after seeing results.

Two audits, neither of which can change a verdict:

A. EDGE BRACKET. The primary uses left-edge at-risk, so a unit crossing in
   (64,72] contributes the full 8 tokens of exposure. Right-edge gives it
   none. The truth lies between. If both edges agree on the verdict, the
   within-bin placement is immaterial.

B. ENDPOINT CUMULATIVE HAZARD. Uses survival only at the already-fixed window
   boundaries:
       lambda_[a,b] = -(log S(b) - log S(a)) / (b - a)
       R_H          = lambda_[64,256] / lambda_[8,32]
   Identical whether the grid sampled every token, every eight, or only at
   8/32/64/256. No within-bin event placement is imagined.
   (Proposed in discussion BEFORE the smoke test; deliberately NOT adopted
   into the pre-registration, and recorded here as an audit only.)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

EARLY, LATE = (8, 32), (64, 256)
REGIME_HI, TAIL_LO = 0.1, 0.5


def band(lo, hi):
    return "regime" if hi < REGIME_HI else "tail" if lo > TAIL_LO else "unresolved"


def rate_edge(first_idx, grid, lo, hi, edge):
    """edge='left' -> crossers get full interval exposure (the primary).
       edge='right' -> crossers get none. The two bracket the truth."""
    ev = expo = 0.0
    crossed = np.zeros(len(first_idx), dtype=bool)
    for j, h in enumerate(grid):
        prev = grid[j - 1] if j else 0
        w = h - prev
        hits = first_idx == j
        n_left = int((~crossed).sum())
        n_right = int((~(crossed | hits)).sum())
        if lo <= h <= hi:
            expo += (n_left if edge == "left" else n_right) * w
            ev += float(hits.sum())
        crossed |= hits
    return ev / expo if expo > 0 else np.nan


def surv(first_idx, grid, h):
    """fraction not yet crossed at horizon h (no competing censoring here)."""
    idx = [j for j, g in enumerate(grid) if g <= h]
    if not idx:
        return 1.0
    jmax = max(idx)
    return float(((first_idx < 0) | (first_idx > jmax)).mean())


def endpoint_ratio(first_idx, grid):
    S = {h: surv(first_idx, grid, h) for h in (8, 32, 64, 256)}
    if min(S.values()) <= 0:
        return np.nan, S
    le = -(np.log(S[32]) - np.log(S[8])) / (32 - 8)
    ll = -(np.log(S[256]) - np.log(S[64])) / (256 - 64)
    return (ll / le if le > 0 else np.nan), S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams48.pt")
    ap.add_argument("--article-map", default="results/p9/q0x_article_map.json")
    ap.add_argument("--out", default="results/p9/q0x_crossing_audit.json")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260821)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9.q0x_geometry import transport, STARTS
    from p9.q0x_protocol import DESIGN as P
    from p9.q0x_crossover import GRID

    d = torch.load(args.streams, weights_only=False)
    docs, D, T, H = d["docs"], d["n_docs"], d["seq_len"], d["n_heads"]
    amap = json.load(open(args.article_map))
    order = [str(m["doc_index"]) for m in d["corpus"]]
    titles = sorted({amap["doc_to_article"][x] for x in order})
    doc_cluster = np.array([titles.index(amap["doc_to_article"][x]) for x in order])

    out = {"design": {"protocol_sha": P.sha(), "boot": args.boot,
                      "status": "AUDIT ONLY -- cannot change a verdict",
                      "primary": "prereg_crossing_population.md Amendment 1"},
           "layers": {}}
    allf, allc = [], []
    for li in d["layers"]:
        K = torch.stack([docs[i][li]["k"] for i in range(D)])
        Bt = torch.stack([docs[i][li]["beta"] for i in range(D)])
        G = torch.stack([docs[i][li]["g"] for i in range(D)])
        firsts, cl = [], []
        for st in STARTS:
            win = T - 1 - st
            o = transport(K, Bt, G, st, win, decompose=True, horizons=GRID)
            alive, Ah, Bh, hs = o[2], o[5], o[6], o[7]
            A, B = Ah.numpy(), Bh.numpy()
            tot = A + B
            with np.errstate(invalid="ignore", divide="ignore"):
                g = np.where(tot != 0, A / tot, np.nan)
            ge = np.nan_to_num(g, nan=-np.inf) >= 0.5
            idx = np.where(ge.any(-1), ge.argmax(-1), -1)
            for di in range(D):
                for h_ in range(H):
                    if bool(alive[di, h_]):
                        firsts.append(int(idx[di, h_])); cl.append(doc_cluster[di])
        f, c = np.asarray(firsts), np.asarray(cl)
        allf.append(f); allc.append(c)
        out["layers"][str(li)] = stat(f, c, hs, args, li)
        r = out["layers"][str(li)]
        print(f"  L{li:2d} left={r['ratio_left']:.4f} right={r['ratio_right']:.4f} "
              f"endpoint={r['ratio_endpoint']:.4f} [{r['endpoint_ci'][0]:.4f},"
              f"{r['endpoint_ci'][1]:.4f}] -> {r['endpoint_verdict']}")
    F, C = np.concatenate(allf), np.concatenate(allc)
    out["pooled"] = stat(F, C, hs, args, 9999)
    p = out["pooled"]
    print(f"\nPOOLED  left={p['ratio_left']:.4f}  right={p['ratio_right']:.4f}  "
          f"endpoint={p['ratio_endpoint']:.4f} CI[{p['endpoint_ci'][0]:.4f},"
          f"{p['endpoint_ci'][1]:.4f}] -> {p['endpoint_verdict']}")
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")
    return 0


def stat(f, c, grid, args, li):
    rl = rate_edge(f, grid, *LATE, "left") / rate_edge(f, grid, *EARLY, "left")
    rr = rate_edge(f, grid, *LATE, "right") / rate_edge(f, grid, *EARLY, "right")
    re_, S = endpoint_ratio(f, grid)
    cmap = [np.nonzero(c == u)[0] for u in np.unique(c)]
    rng = np.random.default_rng(args.seed + li)
    bs = []
    for _ in range(args.boot):
        pick = rng.integers(0, len(cmap), len(cmap))
        idx = np.concatenate([cmap[q] for q in pick])
        v, _ = endpoint_ratio(f[idx], grid)
        if not np.isnan(v):
            bs.append(v)
    lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) \
        if bs else (np.nan, np.nan)
    return {"ratio_left": float(rl), "ratio_right": float(rr),
            "edge_spread": float(abs(rr - rl)),
            "ratio_endpoint": float(re_), "endpoint_ci": [lo, hi],
            "endpoint_verdict": band(lo, hi),
            "survival": {str(k): v for k, v in S.items()}}


if __name__ == "__main__":
    sys.exit(main())
