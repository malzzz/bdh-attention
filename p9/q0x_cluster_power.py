"""Q-0x cluster-level power — what 35 documents can and cannot decide.

WHY THIS EXISTS
---------------
`q0x_estimator_rebuild.md` S3 derived "n >= 768 per arm is powered" from a
simulation whose sampling unit is the INDIVIDUAL SURVIVAL OBSERVATION
(`q0x_survival.py::make_sampler` draws iid lifetimes; `n_for_margin` and
validate S6 resample without `clusters`). The real experiment's defensible
independent unit is the DOCUMENT: 35 clusters, each contributing
48 heads x 4 starts = 192 correlated observations.

Those are different experiments, so the n >= 768 calculation licenses
nothing about this design. Independent review (gpt-5.6-sol, ultra) also
noted that validate S6 never encodes a target power level at all — 768 was
one grid point read off a table by eye.

This replaces it with a power analysis under the ACTUAL hierarchical
data-generating process, and it is deliberately NON-PARAMETRIC: rather
than assume a within-document correlation structure, it resamples whole
observed documents, so the real heads x starts dependence is carried along
intact.

DESIGN
------
For a target true ratio c, arm B is generated from arm A by an accelerated
failure-time scaling, T_B = ceil(c * T_A), re-censored at each unit's own
window. This preserves the pairing (same write, same document, same
window) that the real design has, and imposes a known ground truth.

  outer  draw 35 documents WITH REPLACEMENT from the 35 observed
         -> one synthetic study with the real intracluster dependence
  inner  run the ACTUAL decision procedure on it (paired cluster
         bootstrap on the RMST(384) ratio, then the pre-registered rule)

Reported: how often each true ratio is classified important / small /
unresolved. The question is not "can we detect a difference" but
"can this corpus decide", and in particular whether equivalence
(the `small` verdict) is reachable at all with 35 clusters.

Run (CPU):
  PYTHONPATH=. python p9/q0x_cluster_power.py --streams results/p9/q0x_streams.pt \
      --out results/p9/q0x_cluster_power.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from p9.q0x_protocol import DESIGN as PROTO

RATIOS = (1.0, 1.25, 2.0, 3.0, 9.0)
TAU = PROTO.TAU
EQUIV_LO, EQUIV_HI = PROTO.EQUIV_LO, PROTO.EQUIV_HI
IMPORTANT = PROTO.IMPORTANT


def rmst_fast(t, S, tau):
    """Vectorised restricted mean survival time. Equals q0x_survival.rmst.

    Area under the KM step function to tau. S is the value AFTER each
    event time, so the height over the interval ending at t_i is S_{i-1},
    with S_0 = 1 implied.
    """
    if t.size == 0:
        return 0.0
    tc = np.minimum(t, tau)
    prev_t = np.concatenate(([0.0], tc[:-1]))
    prev_S = np.concatenate(([1.0], S[:-1]))
    w = np.maximum(tc - prev_t, 0.0)
    area = float(np.dot(prev_S, w))
    if t[-1] < tau:                       # flat tail beyond last observation
        area += float(S[-1]) * (tau - float(t[-1]))
    return area


def km(times, events):
    order = np.argsort(times, kind="mergesort")
    times, events = times[order], events[order]
    n = times.size
    uniq, first = np.unique(times, return_index=True)
    at_risk = n - first
    d = np.add.reduceat(events, first)
    return uniq, np.cumprod(1.0 - d / at_risk)


def decide(lo, hi):
    """Delegates: one spelling of the rule, repo-wide."""
    return PROTO.verdict(lo, hi)


def observed_arm(streams, li, starts=None):
    """Recompute the observed arm, keeping each unit's window."""
    from p9.q0x_geometry import transport
    starts = starts or PROTO.STARTS
    docs, D, T, H = (streams["docs"], streams["n_docs"],
                     streams["seq_len"], streams["n_heads"])
    K = torch.stack([docs[i][li]["k"] for i in range(D)])
    B = torch.stack([docs[i][li]["beta"] for i in range(D)])
    G = torch.stack([docs[i][li]["g"] for i in range(D)])
    t, e, c, w = [], [], [], []
    for st in starts:
        win = T - 1 - st
        tt, ee, _ = transport(K, B, G, st, win)
        for di in range(D):
            for h in range(H):
                t.append(float(tt[di, h]))
                e.append(int(ee[di, h]))
                c.append(di)
                w.append(float(win))
    return (np.array(t), np.array(e), np.array(c), np.array(w))


def scaled_arm(t, e, w, c):
    """Arm B under an AFT scaling by c, re-censored at each unit's window."""
    tb = np.ceil(c * t)
    eb = e.copy()
    over = tb >= w
    tb[over] = w[over]
    eb[over] = 0                      # pushed past its own window -> censored
    return tb, eb


def ratio_ci(ta, ea, tb, eb, clusters, cmap, B, rng):
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(cmap), len(cmap))
        idx = np.concatenate([cmap[p] for p in pick])
        va = rmst_fast(*km(ta[idx], ea[idx]), TAU)
        vb = rmst_fast(*km(tb[idx], eb[idx]), TAU)
        if va > 0:
            vals.append(vb / va)
    if not vals:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams.pt")
    ap.add_argument("--out", default="results/p9/q0x_cluster_power.json")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=20260820)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9 import q0x_survival as S

    # rmst_fast must equal the audited implementation before it is used.
    rng0 = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng0.integers(5, 400))
        tt = np.ceil(rng0.lognormal(3, 1.5, n))
        ee = (rng0.random(n) > 0.3).astype(int)
        a = S.rmst(*S.kaplan_meier(tt, ee)[:2], tau=TAU).value
        b = rmst_fast(*km(tt, ee), TAU)
        assert abs(a - b) < 1e-9, (a, b)
    print("rmst_fast == q0x_survival.rmst on 200 random datasets\n")

    d = torch.load(args.streams, weights_only=False)
    layers = args.layers if args.layers else d["layers"]
    D = d["n_docs"]
    out = {"design": {"ratios": list(RATIOS), "tau": TAU, "n_docs": D,
                      "protocol_sha": PROTO.sha(),
                      "reps": args.reps, "boot": args.boot,
                      "equivalence": [EQUIV_LO, EQUIV_HI],
                      "important_above": IMPORTANT,
                      "dgp": "nonparametric: resample whole observed documents; "
                             "arm B by AFT scaling, re-censored at own window"},
           "layers": {}}

    for li in layers:
        t, e, c, w = observed_arm(d, li)
        print(f"--- layer {li}: {len(t)} obs in {D} clusters, "
              f"censored {1-e.mean():.1%}")
        res = {}
        for ratio in RATIOS:
            rng = np.random.default_rng(args.seed + int(1000 * ratio) + li)
            counts = {"important": 0, "small": 0, "unresolved": 0}
            for _ in range(args.reps):
                # outer: a fresh study of 35 documents
                pick = rng.integers(0, D, D)
                idx = np.concatenate([np.nonzero(c == p)[0] for p in pick])
                # relabel clusters so repeats are distinct units
                lab = np.concatenate([np.full((c == p).sum(), j)
                                      for j, p in enumerate(pick)])
                ta, ea, wa = t[idx], e[idx], w[idx]
                tb, eb = scaled_arm(ta, ea, wa, ratio)
                cmap = [np.nonzero(lab == u)[0] for u in np.unique(lab)]
                lo, hi = ratio_ci(ta, ea, tb, eb, lab, cmap, args.boot, rng)
                counts[decide(lo, hi)] += 1
            n = args.reps
            res[str(ratio)] = {k: v / n for k, v in counts.items()}
            print(f"    true {ratio:5.2f}x -> important {counts['important']/n:5.0%}  "
                  f"small {counts['small']/n:5.0%}  "
                  f"unresolved {counts['unresolved']/n:5.0%}")
        out["layers"][str(li)] = res
        print()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
