"""P10 grok-wave — analyze a grokking-transition sweep for discontinuity.

Consumes a sweep JSON from grok_state_sweep (per-step, per-level state
metrics + gate_k4) and asks whether the address geometry reorganizes
DISCONTINUOUSLY at the competence transition, as predicted by the
"late competence = address geometry becomes organized enough for the
recurrent memory operator to work" hypothesis.

For each level and metric we measure:
  * pre/post means around the transition step and their delta;
  * jump concentration = (metric change inside a +/-w window around the
    transition) / (total metric change across the sweep).  ~1 means the
    reorganization is compressed into the transition (discontinuous);
    ~0 means it is spread out (gradual).
  * the step of the metric's largest single-step move, and its offset
    from the gate transition step.

Usage:
  python -m p10.grok_transition_analysis --sweep <json> [--out <json>] \
      [--bar 0.9] [--win 2]
"""

from __future__ import annotations

import argparse
import json

METRICS = ["participation_ratio", "addr_sparsity", "retrieval_margin",
           "state_norm", "z_norm"]


def series(ckpts, level, metric):
    return [c["levels"][str(level)].get(metric) for c in ckpts]


def first_ge(vals, bar):
    for i, v in enumerate(vals):
        if v is not None and v >= bar:
            return i
    return None


def max_jump_idx(vals):
    best_d, best_i = None, None
    for i in range(1, len(vals)):
        if vals[i] is None or vals[i - 1] is None:
            continue
        d = vals[i] - vals[i - 1]
        if best_d is None or d > best_d:
            best_d, best_i = d, i
    return best_i, best_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bar", type=float, default=0.9,
                    help="gate_k4 competence threshold")
    ap.add_argument("--win", type=int, default=2,
                    help="half-window (in ckpts) for pre/post and "
                         "concentration")
    args = ap.parse_args()

    d = json.load(open(args.sweep))
    ck = d["ckpts"]
    steps = [c["step"] for c in ck]
    gates = [c["gate_k4"] for c in ck]
    levels = sorted(int(k) for k in ck[0]["levels"])

    # locate the gate transition
    ti = first_ge(gates, args.bar)
    censored = ti is None
    if censored:
        ti, _ = max_jump_idx(gates)   # pseudo-transition: biggest gate move
    if ti is None:
        raise SystemExit("no usable gate trajectory in sweep")
    t_step = steps[ti]
    g_at_t = gates[ti]

    lo = max(0, ti - args.win)
    hi = min(len(ck) - 1, ti + args.win)

    out = {
        "sweep": args.sweep,
        "censored": censored,
        "gate_bar": args.bar,
        "transition_idx": ti,
        "transition_step": t_step,
        "gate_at_transition": g_at_t,
        "gate_first": gates[0], "gate_last": gates[-1],
        "step_first": steps[0], "step_last": steps[-1],
        "levels": {},
    }

    print(f"[transition] censored={censored} "
          f"transition@step={t_step} gate={g_at_t}")
    print(f"[transition] gate {gates[0]} -> {gates[-1]} over "
          f"steps {steps[0]}..{steps[-1]}")

    for lev in levels:
        lev_out = {}
        for m in METRICS:
            vals = series(ck, lev, m)
            pre = [v for v in vals[lo:ti] if v is not None]
            post = [v for v in vals[ti:hi + 1] if v is not None]
            pre_m = sum(pre) / len(pre) if pre else None
            post_m = sum(post) / len(post) if post else None
            delta = (post_m - pre_m) if (pre_m is not None and
                                         post_m is not None) else None
            # concentration of total change inside +/-win around transition
            tot = None
            v0 = next((v for v in vals if v is not None), None)
            v1 = next((v for v in reversed(vals) if v is not None), None)
            if v0 is not None and v1 is not None and abs(v1 - v0) > 1e-12:
                win_change = None
                if vals[lo] is not None and vals[hi] is not None:
                    win_change = vals[hi] - vals[lo]
                tot = (win_change / (v1 - v0)) if win_change is not None \
                    else None
            ji, jd = max_jump_idx(vals)
            lev_out[m] = {
                "pre": round(pre_m, 5) if pre_m is not None else None,
                "post": round(post_m, 5) if post_m is not None else None,
                "delta": round(delta, 5) if delta is not None else None,
                "concentration": round(tot, 4) if tot is not None else None,
                "max_jump_step": steps[ji] if ji is not None else None,
                "max_jump_offset_from_gate":
                    (steps[ji] - t_step) if ji is not None else None,
            }
        out["levels"][str(lev)] = lev_out

    # compact human summary: PR + sparsity concentration per level
    print(f"[transition] {'lvl':>3} {'PR.conc':>8} {'PR.delta':>9} "
          f"{'sprs.conc':>9} {'sprs.delta':>10}")
    for lev in levels:
        pr = out["levels"][str(lev)]["participation_ratio"]
        sp = out["levels"][str(lev)]["addr_sparsity"]
        print(f"[transition] {lev:>3} "
              f"{pr['concentration'] if pr['concentration'] is not None else float('nan'):>8} "
              f"{pr['delta'] if pr['delta'] is not None else float('nan'):>9} "
              f"{sp['concentration'] if sp['concentration'] is not None else float('nan'):>9} "
              f"{sp['delta'] if sp['delta'] is not None else float('nan'):>10}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"[transition] wrote {args.out}")


if __name__ == "__main__":
    main()
