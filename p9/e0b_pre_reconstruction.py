"""E0b-pre — the reconstruction algebra, on CPU, calibrated to the measured model.

E0b (the full test) needs the 27B and a GPU. This is its numerical core,
which needs neither: a synthetic Gated DeltaNet layer whose beta, g and
KEY GEOMETRY are drawn to match what E0/E0a actually measured, so the
answer transfers. It settles three things before any GPU time is spent.

  Q1  Does the event decomposition reproduce the recurrence exactly?
      S_T = (prod_j A_j) S_0 + sum_i (prod_{j>i} A_j) B_i
      In FP64 this must be exact to rounding. If it is not, the
      Amendment-1 algebra is wrong and E0b should not run at all.

  Q2  At what precision does it stop being exact? The kernel accumulates
      in FP32 with BF16-rounded inputs, so the reconstruction's usable
      precision is an empirical question, not an algebraic one.

  Q3  THE ONE THAT MATTERS. "Delete event i" has two inequivalent
      meanings under a delta rule, and BDH's write-set surgery is only
      the first:

        (a) SUBTRACT THE TRANSPORTED WRITE
              S_T - (prod_{j>i} A_j) B_i
            — remove what this event contributed.

        (b) COUNTERFACTUAL REPLAY, the token wrote nothing
              rerun with beta_i := 0, so A_i becomes g_i * I and B_i = 0
            — remove the event.

      Under pure Hebbian accumulation there is no projector, so (a) and
      (b) are THE SAME OPERATION and P7's transplant/delete result is
      unambiguous. Under a delta rule they differ, because beta_i appears
      in A_i as well as B_i: suppressing the write also un-applies that
      step's projector to everything written BEFORE it. The gap between
      (a) and (b) is the delta rule's signature, and its size is the
      quantitative content of "provenance is a cost".

Calibration (so this is about Qwen, not about a random matrix):
  beta ~ measured per-layer distribution, including the BF16 saturation
       to exactly 1.0 at the measured rate
  g    ~ measured per-layer median decay
  keys ~ drawn in a cone with the measured mean cos^2 (E0a), NOT
       isotropic — isotropic keys would make the projector negligible and
       flatter the delta rule.

Run (CPU, seconds):  PYTHONPATH=. python p9/e0b_pre_reconstruction.py \
    --e0 results/p9/e0_gdn_provenance.json \
    --e0a results/p9/e0a_key_alignment.json \
    --out results/p9/e0b_pre_reconstruction.json
"""
import argparse
import json
import math
import os

import torch


def cone_keys(T, d, target_cos2, gen):
    """Unit keys with E[cos^2] ~= target. Mix an anchor subspace with
    isotropic noise: k = normalize(a*u + b*n), u in a fixed r-dim
    subspace. Solved by bisection on the mixing weight so the realized
    cos^2 matches the measurement rather than a guess."""
    r = 4
    U = torch.linalg.qr(torch.randn(d, r, generator=gen, dtype=torch.float64))[0]

    def draw(w):
        a = U @ torch.randn(r, T, generator=gen, dtype=torch.float64)
        n = torch.randn(d, T, generator=gen, dtype=torch.float64)
        k = (w * a + (1 - w) * n).T
        return torch.nn.functional.normalize(k, dim=-1)

    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        k = draw(mid)
        c = (k[:-1] * k[1:]).sum(-1)
        if float((c * c).mean()) < target_cos2:
            lo = mid
        else:
            hi = mid
    k = draw((lo + hi) / 2)
    c = (k[:-1] * k[1:]).sum(-1)
    return k, float((c * c).mean())


def run_recurrence(K, V, beta, g, dtype):
    """The shipped update, verbatim: S_t = g(I - b k k^T) S_{t-1} + b k v^T."""
    T, d = K.shape
    dv = V.shape[1]
    S = torch.zeros(d, dv, dtype=dtype)
    for t in range(T):
        k = K[t].to(dtype)
        S = S * g[t].to(dtype)
        kv = (S * k.unsqueeze(-1)).sum(dim=-2)
        delta = (V[t].to(dtype) - kv) * beta[t].to(dtype)
        S = S + k.unsqueeze(-1) * delta.unsqueeze(-2)
    return S


def transported(K, V, beta, g, i, dtype):
    """(prod_{j>i} A_j) B_i — event i's surviving contribution."""
    T, d = K.shape
    B = beta[i].to(dtype) * torch.outer(K[i].to(dtype), V[i].to(dtype))
    M = B
    for j in range(i + 1, T):
        k = K[j].to(dtype)
        M = g[j].to(dtype) * (M - beta[j].to(dtype) * torch.outer(k, k @ M))
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0", required=True)
    ap.add_argument("--e0a", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 1, 28, 57])
    ap.add_argument("--lags", type=int, nargs="*",
                    default=[1, 2, 4, 8, 16, 32, 64, 128])
    args = ap.parse_args()

    e0 = json.load(open(args.e0))["per_layer"]
    e0a = json.load(open(args.e0a))["per_layer"]
    d = dv = 128
    gen = torch.Generator().manual_seed(20260820)
    out = {"experiment": "E0b-pre — reconstruction algebra on a calibrated synthetic layer",
           "T": args.T, "d_k": d, "d_v": dv, "layers": {}}

    for li in args.layers:
        s = e0[str(li)]
        sa = e0a[str(li)]
        g_med = s["g"]["p50"]
        b_p50 = s["beta"]["p50"]
        frac1 = s["beta"]["frac_gt_0.99"]
        cos2 = sa["by_lag"]["8"]["mean_cos2"]

        K, realized = cone_keys(args.T, d, cos2, gen)
        V = torch.randn(args.T, dv, generator=gen, dtype=torch.float64)
        # beta: centred on the layer's median, with the measured
        # saturation-to-exactly-1.0 incidence spliced in
        beta = torch.clamp(torch.normal(b_p50, 0.15, (args.T,), generator=gen,
                                        dtype=torch.float64), 0.01, 0.999)
        nsat = int(round(frac1 * args.T))
        sat_idx = torch.randperm(args.T, generator=gen)[:nsat]
        beta[sat_idx] = 1.0
        g = torch.full((args.T,), g_med, dtype=torch.float64)

        S64 = run_recurrence(K, V, beta, g, torch.float64)
        # Q1/Q2: reconstruct by summing transported writes
        rec = {}
        for name, dt in (("fp64", torch.float64), ("fp32", torch.float32)):
            acc = torch.zeros(d, dv, dtype=dt)
            for i in range(args.T):
                acc = acc + transported(K, V, beta, g, i, dt)
            err = float((acc.double() - S64).norm() / S64.norm())
            rec[name] = err

        # Q3: the two deletions, swept over TRANSPORT DISTANCE. A single
        # mid-sequence probe is uninformative on a short-half-life layer
        # (the event has decayed to nothing and the ratio is 0/0), so the
        # object of interest is the gap as a function of how far the
        # event is transported.
        by_lag = {}
        for lag in args.lags:
            i = args.T - 1 - lag
            if i < 1:
                continue
            sub = S64 - transported(K, V, beta, g, i, torch.float64)
            b2 = beta.clone()
            b2[i] = 0.0
            replay = run_recurrence(K, V, b2, g, torch.float64)
            gap = float((sub - replay).norm() / S64.norm())
            rep_moved = float((replay - S64).norm() / S64.norm())
            sub_moved = float((sub - S64).norm() / S64.norm())
            by_lag[lag] = {
                "event_index": i,
                "subtract_moved_state_by": sub_moved,
                "replay_moved_state_by": rep_moved,
                "subtract_vs_replay_gap": gap,
                # only meaningful while the event still has an effect
                "gap_frac_of_effect": (gap / rep_moved) if rep_moved > 1e-12 else None,
                "effect_measurable": rep_moved > 1e-12,
            }
        meas = [v for v in by_lag.values() if v["effect_measurable"]]
        i = args.T // 2
        sub_moved = by_lag.get(args.T - 1 - i, {}).get("subtract_moved_state_by")
        rep_moved = by_lag.get(args.T - 1 - i, {}).get("replay_moved_state_by")
        gap = by_lag.get(args.T - 1 - i, {}).get("subtract_vs_replay_gap")
        sat_gap = None

        out["layers"][li] = {
            "calibration": {"g_med": g_med, "beta_p50": b_p50,
                            "beta_eq_1_count": nsat,
                            "target_cos2": cos2, "realized_cos2": realized},
            "reconstruction_rel_err": rec,
            "deletion_by_transport_distance": by_lag,
        }
        print(f"layer {li:3d}  recon fp64 {rec['fp64']:.2e}  fp32 {rec['fp32']:.2e}"
              f"  (half-life ~{math.log(0.5)/math.log(g_med):.1f} tok, cos2 {realized:.3f})",
              flush=True)
        print(f"    {'lag':>5s} {'replay effect':>14s} {'subtract':>10s} {'gap':>10s} {'gap % of effect':>16s}")
        for lag in sorted(by_lag):
            v = by_lag[lag]
            fr = v["gap_frac_of_effect"]
            frs = f"{100*fr:14.1f}%" if fr is not None else "   (decayed out)"
            print(f"    {lag:5d} {v['replay_moved_state_by']:14.6f} "
                  f"{v['subtract_moved_state_by']:10.6f} "
                  f"{v['subtract_vs_replay_gap']:10.6f} {frs:>16s}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, sort_keys=True)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
