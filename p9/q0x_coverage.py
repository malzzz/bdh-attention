"""C1 — coverage of the procedure that ACTUALLY makes the decision.

WHY THIS EXISTS
---------------
Every verdict in `q0x_geometry.json` comes from a **paired cluster
percentile bootstrap on an RMST(384) ratio over 33 article clusters**. The
repository's only coverage evidence (`q0x_survival.py --validate` §2) is
for a **single-arm, iid, non-ratio** bootstrap on simulated lognormal
lifetimes. Those are different procedures in a different dependence
structure on a different statistic. Validating one and reporting the other
is validation by proxy, and obligation C1 forbids it.

That §2 check also reports a real deficit it never carried forward: the
short-horizon RMST covers at **88.2 %** against a nominal 95 %. Layer 57's
observed arm has a median of 1 token, so it lives squarely in that regime.

THE DESIGN
----------
Nonparametric calibration against the empirical population.

  population   the 33 observed articles, taken as the population. The
               population ratio theta is the full-sample RMST(384) ratio.
  a study      33 articles drawn WITH REPLACEMENT from those 33
  the check    run the SHIPPED procedure inside that study and ask whether
               its 95 % interval contains theta

Repeat, and the coverage rate is the answer. Nothing is simulated: the
arms, the within-article dependence, the censoring pattern and the cluster
count are all the real ones.

WHAT THIS CANNOT TELL YOU, stated up front
------------------------------------------
Coverage is measured with respect to the **empirical** population of 33
articles, not the population of English text those articles were drawn
from. A procedure can calibrate perfectly against the sample it was given
and still generalise badly. This measures whether the interval means what
it says at this n and this dependence — not whether 33 articles are enough
to describe wikitext, and certainly not enough to describe Qwen.

Run (CPU, no GPU):
  PYTHONPATH=. python p9/q0x_coverage.py --out results/p9/q0x_coverage.json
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
    ap.add_argument("--out", default="results/p9/q0x_coverage.json")
    ap.add_argument("--studies", type=int, default=300)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--arms", nargs="*", default=["isotropic", "nogeom"])
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=20260820)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9 import q0x_survival as S
    from p9.q0x_boot import resample, Statistic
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

    st = Statistic("rmst", lambda a, b: S.rmst(a, b, tau=P.TAU).value)
    print(f"coverage of the SHIPPED paired cluster ratio bootstrap\n"
          f"{n_art} article clusters, {args.studies} studies x {args.boot} "
          f"inner replicates, nominal 95 %\n")
    out = {"design": {"n_articles": n_art, "studies": args.studies,
                      "boot": args.boot, "nominal": 0.95, "tau": P.TAU,
                      "protocol_sha": P.sha(),
                      "population": "the 33 observed articles; theta is the "
                                    "full-sample ratio",
                      "limitation": "calibration against the EMPIRICAL "
                                    "population, not the text population"},
           "layers": {}}

    def build(Ka, Bt, G, Bops=None):
        t_, e_, c_ = [], [], []
        for s in STARTS:
            win = T - 1 - s
            tt, ee, alive = transport(Ka, Bt, G, s, win, Bops=Bops)
            for di in range(D):
                for h in range(H):
                    if not bool(alive[di, h]):
                        continue
                    t_.append(float(tt[di, h]))
                    e_.append(int(ee[di, h]))
                    c_.append(doc_cluster[di])
        return np.array(t_), np.array(e_), np.array(c_)

    for li in layers:
        K = torch.stack([docs[i][li]["k"] for i in range(D)])
        Bt = torch.stack([docs[i][li]["beta"] for i in range(D)])
        G = torch.stack([docs[i][li]["g"] for i in range(D)])
        mu, W = pooled_stats(K)
        gen = torch.Generator().manual_seed(args.seed + 101 * li)
        base_t, base_e, cl = build(K, Bt, G)
        res = {}
        for arm in args.arms:
            if arm == "nogeom":
                at, ae, _ = build(K, Bt, G, Bops=torch.zeros_like(Bt))
            else:
                at, ae, _ = build(make_arm(K, arm, mu, W, gen), Bt, G)
            theta = (S.rmst(*S.kaplan_meier(at, ae)[:2], tau=P.TAU).value
                     / S.rmst(*S.kaplan_meier(base_t, base_e)[:2], tau=P.TAU).value)
            cmap = [np.nonzero(cl == u)[0] for u in np.unique(cl)]
            rng = np.random.default_rng(args.seed + li)
            cov = miss_lo = miss_hi = ok = 0
            widths = []
            for k in range(args.studies):
                pick = rng.integers(0, len(cmap), len(cmap))
                idx = np.concatenate([cmap[p] for p in pick])
                lab = np.concatenate([np.full(len(cmap[p]), j)
                                      for j, p in enumerate(pick)])
                ci = resample(((base_t[idx], base_e[idx]), (at[idx], ae[idx])),
                              st, clusters=lab, B=args.boot,
                              seed=args.seed + 7919 * k)
                if not ci.get("estimable"):
                    continue
                ok += 1
                widths.append(ci["hi"] - ci["lo"])
                if ci["lo"] <= theta <= ci["hi"]:
                    cov += 1
                elif theta < ci["lo"]:
                    miss_lo += 1
                else:
                    miss_hi += 1
            res[arm] = {"theta": float(theta), "n_studies": ok,
                        "coverage": cov / max(ok, 1),
                        "miss_low": miss_lo / max(ok, 1),
                        "miss_high": miss_hi / max(ok, 1),
                        "median_width": float(np.median(widths)) if widths else None}
            r = res[arm]
            flag = "OK" if 0.925 <= r["coverage"] <= 0.975 else "** OFF NOMINAL **"
            print(f"  L{li:2d} {arm:10s} theta={theta:6.2f}  coverage "
                  f"{r['coverage']:6.1%}  (miss low {r['miss_low']:.1%} / high "
                  f"{r['miss_high']:.1%})  {flag}")
        out["layers"][str(li)] = res
        print()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
