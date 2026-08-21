"""h* -- where the gate/geometry crossover sits.

Pre-registered at `results/p9/prereg_crossover.md`, committed ALONE at
f4132e9 BEFORE this ran.

    h*_l = min { h in GRID : mean_units gamma_l(h) >= 0.5 }

gamma = A/(A+B), A = sum log g (gate), B = sum log rho (geometry) -- an
identity, not a model. CPU replay of the committed capture: no GPU, no new
capture, no counterfactual arm, no threshold.

Run:
  PYTHONPATH=. python p9/q0x_crossover.py --out results/p9/q0x_crossover.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

# prereg S2: every integer 1-64, then coarsening
GRID = list(range(1, 65)) + [72, 80, 96, 112, 128, 160, 192, 224, 256]
CENSOR_FRAC = 0.10          # prereg S3
PERM_BAR = 0.01             # prereg S5


def _hstar(mean_by_h, grid):
    """min h with mean gamma >= 0.5; None = no crossing (right-censored)."""
    for h, m in zip(grid, mean_by_h):
        if not np.isnan(m) and m >= 0.5:
            return h
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams48.pt")
    ap.add_argument("--article-map", default="results/p9/q0x_article_map.json")
    ap.add_argument("--out", default="results/p9/q0x_crossover.json")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=20260821)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9.q0x_geometry import transport, STARTS
    from p9.q0x_protocol import DESIGN as P

    d = torch.load(args.streams, weights_only=False)
    docs, D, T, H = d["docs"], d["n_docs"], d["seq_len"], d["n_heads"]
    layers = args.layers if args.layers else d["layers"]
    amap = json.load(open(args.article_map))
    order = [str(m["doc_index"]) for m in d["corpus"]]
    titles = sorted({amap["doc_to_article"][x] for x in order})
    doc_cluster = np.array([titles.index(amap["doc_to_article"][x]) for x in order])

    print(f"h* = min{{h : mean gamma(h) >= 0.5}}  |  {len(GRID)} grid points "
          f"1..256  |  {len(titles)} article clusters  |  B={args.boot}")
    print(f"prereg results/p9/prereg_crossover.md (f4132e9), protocol {P.sha()}\n")

    out = {"design": {"grid": GRID, "n_articles": len(titles), "boot": args.boot,
                      "perm": args.perm, "seed": args.seed,
                      "censor_frac": CENSOR_FRAC, "perm_bar": PERM_BAR,
                      "protocol_sha": P.sha(),
                      "prereg": "results/p9/prereg_crossover.md (f4132e9)"},
           "layers": {}}

    for li in layers:
        K = torch.stack([docs[i][li]["k"] for i in range(D)])
        Bt = torch.stack([docs[i][li]["beta"] for i in range(D)])
        G = torch.stack([docs[i][li]["g"] for i in range(D)])
        rows, cl = [], []
        for st in STARTS:
            win = T - 1 - st
            o = transport(K, Bt, G, st, win, decompose=True, horizons=GRID)
            alive, Ah, Bh, hs = o[2], o[5], o[6], o[7]
            A = Ah.numpy(); B = Bh.numpy()
            tot = A + B
            with np.errstate(invalid="ignore", divide="ignore"):
                g = np.where(tot != 0, A / tot, np.nan)      # [D,H,len(hs)]
            for di in range(D):
                for h_ in range(H):
                    if not bool(alive[di, h_]):
                        continue
                    rows.append(g[di, h_]); cl.append(doc_cluster[di])
        gam = np.asarray(rows)                                # [units, |hs|]
        cl = np.asarray(cl)
        grid = hs                                             # horizons <= window
        cmap = [np.nonzero(cl == u)[0] for u in np.unique(cl)]
        rng = np.random.default_rng(args.seed + li)

        with np.errstate(invalid="ignore"):
            point = np.nanmean(gam, axis=0)
        hs_pt = _hstar(point, grid)

        bl, br_, vals = 0, 0, []
        for _ in range(args.boot):
            pick = rng.integers(0, len(cmap), len(cmap))
            idx = np.concatenate([cmap[p] for p in pick])
            with np.errstate(invalid="ignore"):
                m = np.nanmean(gam[idx], axis=0)
            hb = _hstar(m, grid)
            if hb is None:
                br_ += 1
            else:
                if hb == grid[0]:
                    bl += 1
                vals.append(hb)
        fl, fr = bl / args.boot, br_ / args.boot
        unresolved = max(fl, fr) >= CENSOR_FRAC
        ci = ([float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
              if vals else None)

        # prereg S7 -- per-unit crossing spread
        pu = []
        for r in gam:
            hit = next((h for h, v in zip(grid, r) if not np.isnan(v) and v >= 0.5),
                       None)
            if hit is not None:
                pu.append(hit)
        pu = np.asarray(pu, dtype=float)
        spread = ({"n": int(pu.size), "frac_crossing": float(pu.size / len(gam)),
                   "q25": float(np.percentile(pu, 25)),
                   "median": float(np.median(pu)),
                   "q75": float(np.percentile(pu, 75)),
                   "iqr": float(np.percentile(pu, 75) - np.percentile(pu, 25))}
                  if pu.size else None)

        out["layers"][str(li)] = {
            "hstar": hs_pt, "ci": ci, "frac_left_censored": fl,
            "frac_right_censored": fr, "unresolved": bool(unresolved),
            "gamma_at_grid0": float(point[0]), "unit_spread": spread,
            "n_units": int(len(gam))}
        tag = "UNRESOLVED" if unresolved else ""
        print(f"  L{li:2d}  h*={str(hs_pt):>5}  CI={ci}  "
              f"cens L/R {fl:.0%}/{fr:.0%}  unit IQR "
              f"{spread['iqr'] if spread else float('nan'):.0f}  {tag}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
