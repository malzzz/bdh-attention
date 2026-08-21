"""O19 -- regenerate the cross-layer comparison table from the capture.

WHY THIS EXISTS. `q0x_geometry.md` S4 published a six-row table of cross-layer
RMST(384) ratios with cluster-bootstrap CIs. No committed artifact or script
produced it -- the [8.04, 10.15] class, a published table shipped code cannot
reproduce. Recorded as O19 in the orphan catalog and fixed here.

Emits BOTH:
  - the six published pairwise rows, regenerated
  - per-layer observed-arm RMST(384) with CI for all 48 GDN layers, which the
    published table never had and which the newly-surfaced 6.8x cross-layer
    hazard spread now makes worth having an artifact for.

Run:  PYTHONPATH=. python p9/q0x_crosslayer.py
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

PUBLISHED = [(0, 1), (0, 28), (0, 57), (1, 28), (1, 57), (28, 57)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams48.pt")
    ap.add_argument("--article-map", default="results/p9/q0x_article_map.json")
    ap.add_argument("--out", default="results/p9/q0x_crosslayer.json")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260821)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9 import q0x_survival as S
    from p9.q0x_boot import resample, Statistic
    from p9.q0x_geometry import transport, STARTS
    from p9.q0x_protocol import DESIGN as P

    d = torch.load(args.streams, weights_only=False)
    docs, D, T, H = d["docs"], d["n_docs"], d["seq_len"], d["n_heads"]
    layers = d["layers"]
    amap = json.load(open(args.article_map))
    order = [str(m["doc_index"]) for m in d["corpus"]]
    titles = sorted({amap["doc_to_article"][x] for x in order})
    doc_cluster = np.array([titles.index(amap["doc_to_article"][x]) for x in order])
    st = Statistic("rmst", lambda t, e: S.rmst(t, e, tau=P.TAU).value)

    def observed(li):
        K = torch.stack([docs[i][li]["k"] for i in range(D)])
        Bt = torch.stack([docs[i][li]["beta"] for i in range(D)])
        G = torch.stack([docs[i][li]["g"] for i in range(D)])
        t_, e_, c_ = [], [], []
        for s in STARTS:
            tt, ee, alive = transport(K, Bt, G, s, T - 1 - s)
            for di in range(D):
                for h in range(H):
                    if bool(alive[di, h]):
                        t_.append(float(tt[di, h])); e_.append(int(ee[di, h]))
                        c_.append(doc_cluster[di])
        return np.array(t_), np.array(e_), np.array(c_)

    print(f"O19: cross-layer observed-arm RMST({P.TAU}) ratios, "
          f"{len(titles)} article clusters, B={args.boot}\n")
    arms, per_layer = {}, {}
    for li in layers:
        t, e, c = observed(li)
        arms[li] = (t, e, c)
        km = S.kaplan_meier(t, e)[:2]
        ci = resample(((t, e),), st, clusters=c, B=args.boot,
                      seed=args.seed + li)
        per_layer[str(li)] = {"rmst": float(S.rmst(*km, tau=P.TAU).value),
                              "ci": [ci.get("lo"), ci.get("hi")],
                              "n_units": int(len(t))}
    r = sorted(per_layer.items(), key=lambda kv: kv[1]["rmst"])
    print(f"per-layer observed RMST({P.TAU}): "
          f"min L{r[0][0]}={r[0][1]['rmst']:.1f}  max L{r[-1][0]}="
          f"{r[-1][1]['rmst']:.1f}  spread {r[-1][1]['rmst']/r[0][1]['rmst']:.1f}x\n")

    pub = {}
    print("the six PUBLISHED rows, regenerated:")
    for a, b in PUBLISHED:
        ta, ea, ca = arms[a]
        tb, eb, _ = arms[b]
        n = min(len(ta), len(tb))
        ci = resample(((tb[:n], eb[:n]), (ta[:n], ea[:n])), st,
                      clusters=ca[:n], B=args.boot, seed=args.seed + 97 * a + b)
        point = (S.rmst(*S.kaplan_meier(ta, ea)[:2], tau=P.TAU).value /
                 S.rmst(*S.kaplan_meier(tb, eb)[:2], tau=P.TAU).value)
        pub[f"L{a} vs L{b}"] = {"ratio": float(point),
                                "ci": [ci.get("lo"), ci.get("hi")],
                                "estimable": bool(ci.get("estimable"))}
        print(f"  L{a:<2} vs L{b:<2}  {point:6.2f}x  "
              f"[{ci.get('lo'):.2f}, {ci.get('hi'):.2f}]")

    out = {"design": {"tau": P.TAU, "boot": args.boot, "seed": args.seed,
                      "n_articles": len(titles), "protocol_sha": P.sha(),
                      "arm": "observed", "note": "regenerates the six-row "
                      "cross-layer table published in q0x_geometry.md S4 "
                      "(orphan catalog O19), plus all 48 layers"},
           "published_pairs": pub, "per_layer": per_layer}
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
