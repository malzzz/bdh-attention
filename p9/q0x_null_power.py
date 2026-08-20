"""Is the `small` verdict reachable at 33 article clusters? A REAL null.

WHY THE PREVIOUS ANSWER WAS WORTHLESS
-------------------------------------
`q0x_cluster_power.py` built its null by AFT-scaling arm A with c = 1.0.
`scaled_arm` computes `tb = np.ceil(1.0 * t)`, so **arm B came out
bit-identical to arm A**: every bootstrap replicate returned a ratio of
exactly 1.0, the interval collapsed to [1, 1], and the "small 100 %" it reported was a
tautology -- arithmetic rather than power. Worse, at every other `c` the arm was still a
*deterministic monotone map* of arm A, so the simulation carried **zero
unit-level scatter** — and AFT scaling is precisely the scalar-multiplier
model that `q0x_geometry.md` §6 shows the real intervention does not obey.

THE NULL USED HERE
------------------
Two **independent isotropic realisations**. Each draws its own random key
field, so the pair has:

  * a true ratio of exactly 1.0, by construction — both arms are the same
    intervention on the same writes, differing only in the random draw;
  * realistic unit-level scatter, because the two draws genuinely differ;
  * the real within-article dependence, because both are computed on the
    same 35 captured documents grouped into 33 articles.

That is the honest null. Nothing is simulated except the randomness the
experiment itself contains.

WHAT IS AND IS NOT MEASURED
---------------------------
Measured: **type I error** (how often a true null is wrongly called
`important`) and **equivalence attainment** (how often it is correctly
called `small`). Those answer the open question.

NOT measured: power against a true non-null effect. Deriving that needs an
alternative with a realistic *distribution shape*, and §6 established that
the effect is a shape change, so no scalar-multiplier alternative is
adequate. Stated as open rather than approximated.

Run (CPU, no GPU):
  PYTHONPATH=. python p9/q0x_null_power.py --out results/p9/q0x_null_power.json
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams.pt")
    ap.add_argument("--article-map", default="results/p9/q0x_article_map.json")
    ap.add_argument("--out", default="results/p9/q0x_null_power.json")
    ap.add_argument("--reals", type=int, default=16)
    ap.add_argument("--boot", type=int, default=800)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=20260820)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9 import q0x_survival as S
    from p9.q0x_geometry import transport, make_arm, pooled_stats, STARTS
    from p9.q0x_protocol import DESIGN as P

    d = torch.load(args.streams, weights_only=False)
    docs, D, T, H = d["docs"], d["n_docs"], d["seq_len"], d["n_heads"]
    layers = args.layers if args.layers else d["layers"]

    amap = json.load(open(args.article_map))
    order = [str(m["doc_index"]) for m in d["corpus"]]
    titles = sorted({amap["doc_to_article"][x] for x in order})
    doc_cluster = np.array([titles.index(amap["doc_to_article"][x]) for x in order])
    n_art = len(titles)

    print(f"{D} documents in {n_art} articles; {args.reals} independent "
          f"isotropic realisations per layer")
    print(f"true ratio is EXACTLY 1.0 for every pair, by construction\n")

    out = {"design": {"n_articles": n_art, "n_realisations": args.reals,
                      "boot": args.boot, "tau": P.TAU,
                      "equivalence": [P.EQUIV_LO, P.EQUIV_HI],
                      "important_above": P.IMPORTANT,
                      "protocol_sha": P.sha(),
                      "null": "two independent isotropic draws; true ratio 1.0"},
           "layers": {}}

    for li in layers:
        K = torch.stack([docs[i][li]["k"] for i in range(D)])
        Bt = torch.stack([docs[i][li]["beta"] for i in range(D)])
        G = torch.stack([docs[i][li]["g"] for i in range(D)])
        mu, W = pooled_stats(K)
        gen = torch.Generator().manual_seed(args.seed + 101 * li)

        reals = []
        for r in range(args.reals):
            Ka = make_arm(K, "isotropic", mu, W, gen)
            t_, e_, c_ = [], [], []
            for st in STARTS:
                win = T - 1 - st
                tt, ee, alive = transport(Ka, Bt, G, st, win)
                for di in range(D):
                    for h in range(H):
                        if not bool(alive[di, h]):
                            continue
                        t_.append(float(tt[di, h]))
                        e_.append(int(ee[di, h]))
                        c_.append(doc_cluster[di])
            reals.append((np.array(t_), np.array(e_), np.array(c_)))
        clusters = reals[0][2]
        cmap = S._cluster_map(clusters)
        rng = np.random.default_rng(args.seed + li)

        counts = {"important": 0, "small": 0, "unresolved": 0}
        widths, ratios = [], []
        pairs = list(itertools.combinations(range(args.reals), 2))
        for (i, j) in pairs:
            ta, ea, _ = reals[i]
            tb, eb, _ = reals[j]
            vals = []
            for _ in range(args.boot):
                pick = rng.integers(0, len(cmap), len(cmap))
                idx = np.concatenate([cmap[p] for p in pick])
                va = S.rmst(*S.kaplan_meier(ta[idx], ea[idx])[:2], tau=P.TAU).value
                vb = S.rmst(*S.kaplan_meier(tb[idx], eb[idx])[:2], tau=P.TAU).value
                if va > 0:
                    vals.append(vb / va)
            lo, hi = np.percentile(vals, [2.5, 97.5])
            counts[P.verdict(lo, hi)] += 1
            widths.append((hi - lo) / 2)
            pt = (S.rmst(*S.kaplan_meier(tb, eb)[:2], tau=P.TAU).value
                  / S.rmst(*S.kaplan_meier(ta, ea)[:2], tau=P.TAU).value)
            ratios.append(pt)
        n = len(pairs)
        res = {k: v / n for k, v in counts.items()}
        res["n_pairs"] = n
        res["median_ci_halfwidth"] = float(np.median(widths))
        res["point_ratio_p05_p95"] = [float(np.percentile(ratios, 5)),
                                      float(np.percentile(ratios, 95))]
        out["layers"][str(li)] = res
        print(f"  L{li:2d}  small {res['small']:5.0%}   unresolved "
              f"{res['unresolved']:5.0%}   important {res['important']:5.0%}"
              f"   (type I)   median CI half-width {res['median_ci_halfwidth']:.3f}"
              f"   point ratio p05-p95 "
              f"[{res['point_ratio_p05_p95'][0]:.3f}, "
              f"{res['point_ratio_p05_p95'][1]:.3f}]")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
