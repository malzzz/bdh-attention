"""R2 / R2b load-sweep re-score — the licensing step for ANY U pass.

task_designs.md Amendment 3 §A3.2 consequence 2 is binding beyond this
wave: a U pass on the frozen seed-898 primary cell certifies "keyed
retrieval with recency resolution over a 3-fact window" and NOTHING
about update semantics at load, because that cell holds exactly 3 facts
per episode, so a bounded 3-fact keyed window IS its complete Bayes
solution (keyed-lookback-w3 scores 1.000/1.000/1.000 there). §A3.7 R2
therefore makes a re-score on the plain load-sweep cells mandatory
before a fired row licenses anything — and until this script existed
that obligation had no implementation (the vg3 U verifier's finding 9).

What it does, on ONE retained checkpoint:

  * rebuilds the model from the checkpoint's own cfg (bdh or gptrope),
  * scores the UNCHANGED gate_u conjunction (GateRunner.gate_u already
    parameterizes K, R; cells derive as 777 + 100 + 10K + R) on the
    primary cell and all five plain load-sweep cells 899 K2R2 / 900 K2R3
    / 901 K2R4 / 908 K3R1 / 918 K4R1 — eval-only, no pool byte moves,
  * recomputes each cell's closed-form shortcut envelope from the frozen
    generators and ASSERTS it against the committed table in
    results/p8/bench/u_plateau_readouts.txt (so the bars are derived,
    then pinned — a generator drift fails loudly rather than silently
    re-baselining the licensing step), and
  * prints the PRE-REGISTERED classification L0 / L1 / L2 of §A3C.2
    (Amendment 3 correction), which is mechanical: no post-hoc judgement
    is left for the reader.

The discriminating split is RETAIN. On every load-sweep cell the
query-blind chain-latest readout scores 1.000 on `latest` and on
`decor`, so those two splits cannot separate a keyed circuit from a
shortcut at load; `retain` can (its key-blind envelope is 0.180-0.350
and its w3 ceiling 0.481-0.725). Both are printed; only retain is
classified.

Usage (under the GPU lock, per CLAUDE.md):
  flock -w 7200 .gpu.lock -c 'PYTHONPATH=. python p8diag/u_loadsweep.py \
      --ckpt results/p8/ckpt_u_diag_curr_s0.pt --out results/p8/diag'
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "review"))

from p7.data_tasks import u_eval_episodes                    # noqa: E402
from p7.gates import (GateRunner, U_GATE_DECOR, U_GATE_K,    # noqa: E402
                      U_GATE_R, U_SEED_OFF)
from p7.modeling import BDH, BDHConfig                       # noqa: E402
from gpt_rope import RoPEGPT, RoPEGPTConfig                  # noqa: E402

GATE_N = 256          # the phase-wide --gate-n; the pinned table's n
SEED_BASE = 777       # p7/gates.py, unchanged

PRIMARY = (2, 1)
LOAD_SWEEP = [(2, 2), (2, 3), (2, 4), (3, 1), (4, 1)]

# Pinned from results/p8/bench/u_plateau_readouts.txt PART A (n=256):
#   (latest/retain/decor split counts,
#    key-blind envelope on retain,   = max over the query-blind family
#    keyed-lookback-w3 on retain)    = the bounded-window ceiling
# Both bars are RE-DERIVED below and asserted against these values.
PINNED = {
    (2, 1): ((129, 127, 83), 0.433, 1.000),
    (2, 2): ((136, 120, 86), 0.350, 0.725),
    (2, 3): ((149, 107, 94), 0.308, 0.495),
    (2, 4): ((123, 133, 77), 0.180, 0.504),
    (3, 1): ((131, 125, 102), 0.296, 0.704),
    (4, 1): ((152, 104, 119), 0.279, 0.481),
}

# §A3C.2 margin: 0.10 is >= 2 binomial SE on every load-sweep retain
# split (n 104-133 at p~0.3 -> SE <= 0.045), so neither classification
# boundary is inside sampling noise at GATE_N=256.
MARGIN = 0.10


# ------------------------------------------------- closed-form readouts
# Definitions are the committed ones, copied verbatim in behaviour from
# results/p8/bench/u_plateau_readouts.py::readout_scores (the family is
# the §A3.4 standing rider). Copied rather than imported because a
# licensing instrument may not depend on a path inside results/, and
# asserted against the committed table in cell_envelope().

def _distinct_values(events):
    """Distinct value tokens, most-recent first."""
    seen, out = set(), []
    for i in range(len(events) - 1, -1, -1):
        v = events[i][1]
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def readout_scores(ep) -> dict:
    """Expected EM contribution of each closed-form readout on ONE
    episode (deterministic readouts 0/1; the sampler its exact
    probability, so no sampling noise enters the bars)."""
    ev, ans, pk = ep["events"], ep["answer"], ep["probe_key"]
    vals = _distinct_values(ev)
    out = {"uniform-value": 1.0 / len(vals),
           "emit-latest": float(ev[-1][1] == ans),
           "emit-first": float(ev[0][1] == ans),
           "emit-2nd-latest": float(ev[-2][1] == ans),
           "recency-sampler": sum((1.0 / (r + 1)) * (v == ans)
                                  for r, v in enumerate(vals))
           / sum(1.0 / (r + 1) for r in range(len(vals)))}
    last = {}
    cnt = {}
    for i, (k, v) in enumerate(ev):
        last[k] = (v, i)
        cnt[k] = cnt.get(k, 0) + 1
    top = max(cnt, key=lambda k: (cnt[k], last[k][1]))   # ties: recency
    out["chain-latest"] = float(last[top][0] == ans)
    for w in (1, 2, 3):
        win = ev[-w:]
        hit = [v for k, v in win if k == pk]
        pred = hit[-1] if hit else ev[max(0, len(ev) - w)][1]
        out[f"lookback-w{w}"] = float(pred == ans)
    out["keyed-oracle"] = float(last[pk][0] == ans)
    return out


# the query-blind subset: what a reader that never uses the probe key
# can score. lookback-w1 is emit-latest wearing a key (§A3.2 item 5).
KEY_BLIND = ("uniform-value", "emit-latest", "emit-first",
             "emit-2nd-latest", "chain-latest", "recency-sampler",
             "lookback-w1")


def _splits(items, fn):
    """(latest, retain, decor) means and counts — the gate_u splits
    (p7/gates.py::_u_cell, on realized episode metadata). `items` is an
    iterable whose first element is the episode."""
    acc = {"latest": [], "retain": [], "decor": []}
    for it in items:
        e = it[0] if isinstance(it, tuple) else it
        s = fn(it)
        acc[e["probe_kind"]].append(s)
        if e["probe_kind"] == "latest" and e["post_writes"] >= 1:
            acc["decor"].append(s)
    means = tuple(sum(v) / max(len(v), 1)
                  for v in (acc["latest"], acc["retain"], acc["decor"]))
    counts = tuple(len(acc[k]) for k in ("latest", "retain", "decor"))
    return means, counts


def cell_envelope(K: int, R: int, n: int = GATE_N):
    """(counts, key-blind envelope, w3 ceiling) per split, re-derived
    from the frozen generator and checked against PINNED."""
    eps = u_eval_episodes(SEED_BASE + U_SEED_OFF + 10 * K + R, K, R, n,
                          decor_frac=U_GATE_DECOR)
    sc = [readout_scores(e) for e in eps]
    kb, counts = [], None
    for name in KEY_BLIND:
        m, counts = _splits(zip(eps, sc), lambda p, k=name: p[1][k])
        kb.append(m)
    env = tuple(max(col) for col in zip(*kb))
    w3, _ = _splits(zip(eps, sc), lambda p: p[1]["lookback-w3"])
    facts = sorted({len(e["events"]) for e in eps})
    if n == GATE_N and (K, R) in PINNED:
        pc, pkb, pw3 = PINNED[(K, R)]
        assert counts == pc, f"cell {K},{R} split counts {counts} != {pc}"
        assert abs(env[1] - pkb) < 5e-4, f"cell {K},{R} KB {env[1]}!={pkb}"
        assert abs(w3[1] - pw3) < 5e-4, f"cell {K},{R} w3 {w3[1]}!={pw3}"
    return counts, env, w3, facts


def classify(retain: float, kb: float, w3: float) -> str:
    """§A3C.2, mechanical: L0 floor-flat / L1 window-bounded / L2
    load-general, on the retain split of ONE cell."""
    if retain >= w3 + MARGIN:
        return "L2"
    if retain >= kb + MARGIN:
        return "L1"
    return "L0"


def load_model(path: str, device: str):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    is_bdh = "mlp_internal_dim_multiplier" in cfg
    m = BDH(BDHConfig(**cfg)) if is_bdh else RoPEGPT(RoPEGPTConfig(**cfg))
    m.load_state_dict(sd["model"])
    return m.to(device).eval(), is_bdh, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="retained ckpt_{tag}.pt or full_{tag}.pt")
    ap.add_argument("--n", type=int, default=GATE_N,
                    help="episodes per cell (default 256 = the phase-wide "
                         "--gate-n and the n the pinned bars were taken "
                         "at; other values print but do not classify)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gate-fp32", action="store_true",
                    help="compiled-fp32 gate fallback (gate_dtype.md)")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--out", default=None,
                    help="directory for the json record (default: none)")
    args = ap.parse_args()

    model, is_bdh, sd = load_model(args.ckpt, args.device)
    gate = GateRunner(model, is_bdh, device=args.device,
                      fp32=args.gate_fp32, compile=args.compile)
    tag = (sd.get("args") or {}).get("tag", os.path.basename(args.ckpt))
    step = sd.get("step", sd.get("it"))
    print("# U load-sweep re-score (task_designs.md §A3.7 R2 / §A3C.2)")
    print(f"# ckpt {args.ckpt}  tag={tag} step={step} "
          f"model={'bdh' if is_bdh else 'gptrope'} n={args.n} "
          f"dtype={'fp32' if args.gate_fp32 else 'bf16'}")
    print(f"# classification margin {MARGIN} on the RETAIN split; "
          "latest/decor are printed but never classify (chain-latest "
          "scores 1.000 on both, on every load-sweep cell)")
    print()
    print(f"  {'cell':>12s} {'facts':>5s} | {'latest':>6s} {'retain':>6s} "
          f"{'decor':>6s} | {'KB+m':>6s} {'w3+m':>6s} | verdict")
    rows, verdicts = [], []
    for K, R in [PRIMARY] + LOAD_SWEEP:
        seed = SEED_BASE + U_SEED_OFF + 10 * K + R
        counts, env, w3, facts = cell_envelope(K, R, args.n)
        g = gate.gate_u(n=args.n, batch=args.batch, K=K, R=R,
                        decor_frac=U_GATE_DECOR)
        lat, ret, dec = (g["gate_u_latest"], g["gate_u_retain"],
                         g["gate_u_decor"])
        v = classify(ret, env[1], w3[1])
        if (K, R) == PRIMARY:
            v = "primary"      # the criterion cell; §A3.2 makes it
            #                    w3-degenerate, so it never classifies
        else:
            verdicts.append(v)
        nf = str(facts[0]) if len(facts) == 1 else ",".join(map(str, facts))
        print(f"  {seed:>5d} K{K}R{R} {nf:>5s} "
              f"| {lat:6.3f} {ret:6.3f} {dec:6.3f} | "
              f"{env[1] + MARGIN:6.3f} {w3[1] + MARGIN:6.3f} | {v}")
        rows.append({"seed": seed, "K": K, "R": R, "counts": list(counts),
                     "gate_u_latest": lat, "gate_u_retain": ret,
                     "gate_u_decor": dec, "kb_retain": env[1],
                     "w3_retain": w3[1], "class": v})
    overall = ("L2" if all(v == "L2" for v in verdicts) else
               "L0" if all(v == "L0" for v in verdicts) else "L1")
    print()
    print(f"  LOAD-SWEEP CLASS = {overall}   (L0 floor-flat / "
          "L1 window-bounded / L2 load-general — §A3C.2 binds what each "
          "licenses; this script does not decide, it classifies)")
    if args.n != GATE_N:
        print("  WARNING: n != 256, the pinned bars were taken at 256 — "
              "this read does not discharge the R2 obligation")
    rec = {"tool": "u_loadsweep", "ckpt": os.path.abspath(args.ckpt),
           "tag": tag, "step": step, "n": args.n,
           "gate_dtype": "fp32" if args.gate_fp32 else "bf16",
           "margin": MARGIN, "cells": rows, "class": overall}
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        p = os.path.join(args.out, f"u_loadsweep_{tag}.json")
        with open(p, "w") as f:
            json.dump(rec, f, indent=1)
        print(f"  wrote {p}")
    print(json.dumps({k: rec[k] for k in ("tool", "tag", "step", "class")}))


if __name__ == "__main__":
    main()
