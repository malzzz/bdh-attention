"""[SUPERSEDED 2026-08-20 — read this first.] The findings this module
states in the present tense are withdrawn: E0a's alignment magnitudes and
E0c's synthetic 5.4-10.1x were falsified by Q-02 and then replaced
outright by the gamma(h) decomposition (results/p9/q0x_gamma.md), which
shows geometry and gate exchanging dominance with horizon on 41 of 48 GDN
layers. Retained unedited below as instrument-development history.

E0c — is key alignment the CAUSE of the short provenance horizon?

E0a established a correlation: keys are 28-42x more aligned than random,
and the closed-form per-step shrink that alignment implies collapses the
retention estimate from 45 to 6.5 tokens. That is an inference, not a
demonstration. This turns it into a controlled experiment by sweeping the
ONE variable while holding beta, g and values fixed.

  H1 (alignment causes it)  half-life rises sharply as cos^2 falls toward
                            the isotropic baseline 1/d = 0.0078
  H0 (it does not)          half-life is flat in cos^2, the decay gate is
                            doing all the work, and E0a's MECHANISM story
                            is wrong even though its measurement stands

This is the synthetic arm and it runs on CPU in minutes, so it can be
abandoned cheaply. It exists to decide whether the expensive real-model
arm (capture the true (k, v, beta, g) streams, replay under mean-centred /
whitened / time-shuffled / isotropic-matched-norm key geometries) is
worth the GPU time at all. If half-life is flat here, that experiment is
not worth running.

Two improvements over E0a's estimate, both of which E0a itself flagged as
missing:
  * the half-life is MEASURED by transporting a real write through the
    actual operator chain, not computed from a closed-form average-case
    per-step factor;
  * beta varies per step (drawn from the layer's measured distribution
    with its saturation incidence), so chains contain the exact rank-1
    annihilations the real model performs.

Run:  PYTHONPATH=. python p9/e0c_alignment_causal.py \
        --e0 results/p9/e0_gdn_provenance.json \
        --e0a results/p9/e0a_key_alignment.json \
        --out results/p9/e0c_alignment_causal.json
"""
import argparse
import json
import math
import os

import torch

from p9.e0b_pre_reconstruction import cone_keys

ISO = 1.0 / 128.0


def measured_half_life(K, beta, g, d, dv, gen, T):
    """Transport a unit write through the real chain and find the step at
    which its Frobenius norm first falls below half. Returns None if it
    never does inside T."""
    v = torch.randn(dv, generator=gen, dtype=torch.float64)
    M = torch.outer(K[0], v)
    n0 = M.norm()
    for t in range(1, T):
        k = K[t]
        M = g[t] * (M - beta[t] * torch.outer(k, k @ M))
        if M.norm() / n0 < 0.5:
            return t
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0", required=True)
    ap.add_argument("--e0a", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=400)
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 28, 57])
    ap.add_argument("--reps", type=int, default=8)
    args = ap.parse_args()

    e0 = json.load(open(args.e0))["per_layer"]
    e0a = json.load(open(args.e0a))["per_layer"]
    d = dv = 128
    sweep = [ISO, 0.02, 0.05, 0.10, 0.15, 0.23, 0.33]
    out = {"experiment": "E0c — does key alignment cause the short provenance horizon?",
           "isotropic_baseline_cos2": ISO, "T": args.T, "reps": args.reps,
           "layers": {}}

    for li in args.layers:
        s, sa = e0[str(li)], e0a[str(li)]
        g_med = s["g"]["p50"]
        b_p50 = s["beta"]["p50"]
        frac1 = s["beta"]["frac_gt_0.99"]
        observed_cos2 = sa["by_lag"]["8"]["mean_cos2"]
        hl_decay_only = math.log(0.5) / math.log(g_med)

        rows = {}
        print(f"\nlayer {li}: g={g_med:.4f} beta_p50={b_p50:.3f} "
              f"observed cos2={observed_cos2:.3f}  "
              f"(decay-gate-only half-life {hl_decay_only:.1f} tok)")
        print(f"  {'target cos2':>12s} {'realized':>9s} {'measured HL':>12s} {'x isotropic':>12s}")
        base = None
        for target in sweep:
            hls = []
            for r in range(args.reps):
                gen = torch.Generator().manual_seed(9000 + 137 * li + 17 * r)
                K, realized = cone_keys(args.T, d, target, gen)
                beta = torch.clamp(torch.normal(b_p50, 0.15, (args.T,),
                                                generator=gen, dtype=torch.float64),
                                   0.01, 0.999)
                nsat = int(round(frac1 * args.T))
                if nsat:
                    beta[torch.randperm(args.T, generator=gen)[:nsat]] = 1.0
                g = torch.full((args.T,), g_med, dtype=torch.float64)
                hl = measured_half_life(K, beta, g, d, dv, gen, args.T)
                hls.append(hl if hl is not None else args.T)
            med = sorted(hls)[len(hls) // 2]
            if base is None:
                base = med
            rows[f"{target:.4f}"] = {"target_cos2": target,
                                     "realized_cos2": realized,
                                     "median_half_life": med,
                                     "all": hls,
                                     "censored_at_T": sum(1 for h in hls if h == args.T)}
            mark = "  <- ISOTROPIC" if target == ISO else (
                "  <- OBSERVED" if abs(target - observed_cos2) < 0.06 else "")
            print(f"  {target:12.4f} {realized:9.4f} {med:12d} "
                  f"{med/base:11.2f}x{mark}")
        out["layers"][li] = {"g_med": g_med, "beta_p50": b_p50,
                             "observed_cos2": observed_cos2,
                             "half_life_decay_gate_only": hl_decay_only,
                             "sweep": rows}

    # verdict
    print("\n" + "=" * 72)
    for li, L in out["layers"].items():
        sw = L["sweep"]
        iso = sw[f"{ISO:.4f}"]["median_half_life"]
        obs_key = min(sw, key=lambda k: abs(sw[k]["target_cos2"] - L["observed_cos2"]))
        obs = sw[obs_key]["median_half_life"]
        ratio = iso / max(obs, 1)
        L["isotropic_half_life"] = iso
        L["observed_half_life"] = obs
        L["isotropic_over_observed"] = ratio
        print(f"layer {li}: isotropic HL {iso} vs observed-geometry HL {obs} "
              f"-> {ratio:.1f}x")
    rs = [L["isotropic_over_observed"] for L in out["layers"].values()]
    out["verdict"] = ("alignment_causal" if min(rs) >= 2.0 else
                      "alignment_not_causal" if max(rs) < 1.5 else "mixed")
    print(f"VERDICT: {out['verdict']}  (ratios {[round(r,2) for r in rs]})")
    print("H1 predicts a large ratio; H0 predicts ~1.0 and kills the "
          "mechanism story.")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, sort_keys=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
