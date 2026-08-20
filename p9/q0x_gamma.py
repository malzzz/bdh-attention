"""gamma(h) — how accumulated log-decay divides between gate and geometry.

Pre-registered at `results/p9/q0x_freeze_and_protocol.md` §12, committed
alone at 8515928 BEFORE this ran.

    log(||u_h|| / ||u_0||) = A(h) + B(h),   A = sum log g,  B = sum log rho
    gamma_i(h) = A_i(h) / (A_i(h) + B_i(h))          the GATE SHARE

Verified on the real streams before pre-registration: A+B equals the log
ratio to 4.1e-12; B is independent of g to 0.00e+00 (exactly -- g cancels
in the direction update); beta, g in (0,1] so both terms are non-positive
and gamma lies in [0,1], which is what makes 0.5 the unique
equal-contribution point rather than a chosen bar.

No counterfactual arm. No threshold. No scalar-multiplier assumption. No
GPU -- the captured streams already contain the decomposition.

Run:
  PYTHONPATH=. python p9/q0x_gamma.py --out results/p9/q0x_gamma.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams.pt")
    ap.add_argument("--article-map", default="results/p9/q0x_article_map.json")
    ap.add_argument("--out", default="results/p9/q0x_gamma.json")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=20260820)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9 import q0x_survival as S
    from p9.q0x_geometry import transport, STARTS
    from p9.q0x_protocol import DESIGN as P

    GAMMA_SMALL = 0.05          # prereg S12, bar 3

    d = torch.load(args.streams, weights_only=False)
    docs, D, T, H = d["docs"], d["n_docs"], d["seq_len"], d["n_heads"]
    layers = args.layers if args.layers else d["layers"]
    amap = json.load(open(args.article_map))
    order = [str(m["doc_index"]) for m in d["corpus"]]
    titles = sorted({amap["doc_to_article"][x] for x in order})
    doc_cluster = np.array([titles.index(amap["doc_to_article"][x]) for x in order])
    HZ = list(P.HORIZONS)

    print(f"gamma(h) = gate share of cumulative log-decay, per layer")
    print(f"{len(titles)} article clusters, horizons {HZ}, B={args.boot}")
    print(f"0.5 is the DERIVED equal-contribution point, not a chosen bar\n")

    out = {"design": {"horizons": HZ, "n_articles": len(titles),
                      "boot": args.boot, "seed": args.seed,
                      "gamma_small": GAMMA_SMALL,
                      "protocol_sha": P.sha(),
                      "prereg": "q0x_freeze_and_protocol.md S12 (commit 8515928)",
                      "estimand": "gamma_i(h) = A_i(h)/(A_i(h)+B_i(h)), "
                                  "A = sum log g (gate), B = sum log rho "
                                  "(geometry); exactly orthogonal in log space"},
           "layers": {}}

    for li in layers:
        K = torch.stack([docs[i][li]["k"] for i in range(D)])
        Bt = torch.stack([docs[i][li]["beta"] for i in range(D)])
        G = torch.stack([docs[i][li]["g"] for i in range(D)])
        gam, cl = {h: [] for h in HZ}, []
        for st in STARTS:
            win = T - 1 - st
            o = transport(K, Bt, G, st, win, decompose=True, horizons=HZ)
            alive, Ah, Bh, hs = o[2], o[5], o[6], o[7]
            for di in range(D):
                for h_ in range(H):
                    if not bool(alive[di, h_]):
                        continue
                    cl.append(doc_cluster[di])
                    for j, hh in enumerate(hs):
                        a, b = float(Ah[di, h_, j]), float(Bh[di, h_, j])
                        gam[hh].append(a / (a + b) if (a + b) != 0 else np.nan)
        cl = np.array(cl)
        cmap = [np.nonzero(cl == u)[0] for u in np.unique(cl)]
        rng = np.random.default_rng(args.seed + li)

        res, cis = {}, {}
        for h in HZ:
            v = np.array(gam[h], dtype=float)
            ok = ~np.isnan(v)
            boots = []
            for _ in range(args.boot):
                pick = rng.integers(0, len(cmap), len(cmap))
                idx = np.concatenate([cmap[p] for p in pick])
                w = v[idx][~np.isnan(v[idx])]
                if w.size:
                    boots.append(w.mean())
            lo, hi = np.percentile(boots, [2.5, 97.5])
            res[str(h)] = {"mean": float(v[ok].mean()),
                           "ci": [float(lo), float(hi)],
                           "n": int(ok.sum()),
                           "frac_missing": float(1 - ok.mean())}
            cis[h] = (lo, hi)

        # tilt Gamma = gamma(256) - gamma(2), paired within the same replicate
        v2, v256 = np.array(gam[HZ[0]], float), np.array(gam[HZ[-1]], float)
        tb = []
        for _ in range(args.boot):
            pick = rng.integers(0, len(cmap), len(cmap))
            idx = np.concatenate([cmap[p] for p in pick])
            a, b = v2[idx], v256[idx]
            m = ~np.isnan(a) & ~np.isnan(b)
            if m.any():
                tb.append(b[m].mean() - a[m].mean())
        tlo, thi = np.percentile(tb, [2.5, 97.5])
        m0 = ~np.isnan(v2) & ~np.isnan(v256)
        tilt = float(v256[m0].mean() - v2[m0].mean())

        # PRE-REGISTERED verdict, in the pre-registered order
        below = lambda h: cis[h][1] < 0.5
        above = lambda h: cis[h][0] > 0.5
        if below(HZ[0]) and above(HZ[-1]):
            verdict = "reconciled (depth-swap)"
        elif all(above(h) for h in HZ):
            verdict = "gate-dominant throughout"
        elif all(below(h) for h in HZ):
            verdict = "geometry-dominant throughout"
        elif not (tlo <= 0 <= thi):
            verdict = "graded, no swap"
        elif -GAMMA_SMALL <= tlo and thi <= GAMMA_SMALL:
            verdict = "uniform"
        else:
            verdict = "unresolved"

        out["layers"][str(li)] = {"gamma": res,
                                  "tilt": {"est": tilt, "ci": [float(tlo), float(thi)]},
                                  "verdict": verdict,
                                  "n_clusters": len(cmap)}
        row = "  ".join(f"h{h}:{res[str(h)]['mean']:.3f}" for h in HZ)
        print(f"  L{li:2d}  {row}   tilt {tilt:+.3f} [{tlo:+.3f},{thi:+.3f}]"
              f"   -> {verdict}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
