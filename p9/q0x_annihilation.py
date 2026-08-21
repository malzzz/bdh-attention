"""Re-derive the exact rank-1 annihilation count on the CORRECTED capture.

The published claim -- "beta = 1.0 in 33 of 48 layers, 0.895 % of 9,437,184
head-steps" (`e0_provenance.md`) -- was computed on an EIGHT-document sample
(196,608 head-steps/layer = 8 x 512 x 48) from the pre-fix capture, and exists
only in prose: there is no committed JSON artifact regenerating it.

This re-derives it from `q0x_streams48.pt` -- 35 documents, per-document
capture, model-exact keys -- and emits the artifact. A direct count, no
estimator, no interval.

Run:
  PYTHONPATH=. python p9/q0x_annihilation.py --out results/p9/q0x_annihilation.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams48.pt")
    ap.add_argument("--out", default="results/p9/q0x_annihilation.json")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9.q0x_protocol import DESIGN as P

    d = torch.load(args.streams, weights_only=False)
    docs, D, T, H = d["docs"], d["n_docs"], d["seq_len"], d["n_heads"]
    layers = d["layers"]

    per_layer, tot_exact, tot_099, tot_steps = {}, 0, 0, 0
    dtypes = set()
    for li in layers:
        B = torch.stack([docs[i][li]["beta"] for i in range(D)])   # [D,T,H]
        dtypes.add(str(B.dtype))
        Bf = B.double()
        n = Bf.numel()
        ex = int((Bf == 1.0).sum())
        hi = int((Bf > 0.99).sum())
        per_layer[str(li)] = {"head_steps": n, "exact_1": ex, "gt_099": hi,
                              "frac_exact": ex / n, "frac_gt_099": hi / n,
                              "beta_max": float(Bf.max()),
                              "any_exact": bool(ex > 0)}
        tot_exact += ex; tot_099 += hi; tot_steps += n

    n_layers_exact = sum(v["any_exact"] for v in per_layer.values())
    n_layers_099 = sum(v["gt_099"] > 0 for v in per_layer.values())
    out = {"design": {"streams": args.streams, "n_docs": D, "seq_len": T,
                      "n_heads": H, "n_layers": len(layers),
                      "protocol_sha": P.sha(),
                      "beta_dtype": sorted(dtypes),
                      "head_steps_per_layer": tot_steps // len(layers),
                      "head_steps_total": tot_steps,
                      "note": "direct count; supersedes the 8-document "
                              "e0_provenance figure (9,437,184 head-steps)"},
           "summary": {"layers_with_exact_1": n_layers_exact,
                       "layers_with_gt_099": n_layers_099,
                       "frac_exact_1": tot_exact / tot_steps,
                       "frac_gt_099": tot_099 / tot_steps,
                       "count_exact_1": tot_exact, "count_gt_099": tot_099},
           "layers": per_layer}
    json.dump(out, open(args.out, "w"), indent=1)

    s = out["summary"]
    print(f"capture: {D} docs x {T} tok x {H} heads x {len(layers)} layers "
          f"= {tot_steps:,} head-steps  (beta dtype {sorted(dtypes)})")
    print(f"  beta == 1.0 exactly : {n_layers_exact}/48 layers, "
          f"{s['frac_exact_1']:.4%} of head-steps ({tot_exact:,})")
    print(f"  beta  > 0.99        : {n_layers_099}/48 layers, "
          f"{s['frac_gt_099']:.4%} of head-steps ({tot_099:,})")
    print(f"\nPUBLISHED (8 docs, pre-fix capture): 33/48 layers, 0.895 % "
          f"of 9,437,184 head-steps")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
