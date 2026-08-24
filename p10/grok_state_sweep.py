"""P10 grok-wave — sweep the state instrumentation across dense checkpoints.

Runs grok_state_instr.instrument_episode over each dense checkpoint and
aggregates per-level metrics vs training step, alongside gate_k4, to test
whether state geometry tracks the competence (gate_k4) trajectory.

Usage:
  python -m p10.grok_state_sweep --ckpt-glob <glob> --n-ep 16 \
      --gate-jsonl <jsonl> --out <json>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from p7.data import make_episode                            # noqa: E402
from p10.grok_state_instr import load_model, instrument_episode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-glob", required=True)
    ap.add_argument("--gate-jsonl", default=None)
    ap.add_argument("--n-ep", type=int, default=16)
    ap.add_argument("--seed", type=int, default=781)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpts = sorted(glob.glob(args.ckpt_glob),
                   key=lambda p: int(re.search(r"_it(\d+)\.pt", p).group(1)))
    if not ckpts:
        raise SystemExit(f"no ckpts match {args.ckpt_glob}")

    # gate_k4 by step (nearest gate record at/below each ckpt step)
    gate_by_step = {}
    if args.gate_jsonl and os.path.exists(args.gate_jsonl):
        for l in open(args.gate_jsonl):
            l = l.strip()
            if not l.startswith("{"):
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            if "gate_k4" in r and "it" in r:
                gate_by_step[r["it"]] = r["gate_k4"]

    # load the architecture once; swap state_dict per checkpoint
    model = load_model(ckpts[0], args.device)
    rng = random.Random(args.seed)
    episodes = [make_episode(rng, 4, pool="heldout", gap_hi=8,
                             long_tail=True) for _ in range(args.n_ep)]

    results = {"ckpts": [], "gate_by_step_sampled": {}}
    for ci, ck in enumerate(ckpts):
        step = int(re.search(r"_it(\d+)\.pt", ck).group(1))
        ck = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        model.eval()
        agg = {}
        for ep in episodes:
            per_level = instrument_episode(model, ep, args.device)
            for pl in per_level:
                lev = pl["level"]
                agg.setdefault(lev, {k: [] for k in pl if k != "level"})
                for k in agg[lev]:
                    agg[lev][k].append(pl[k])
        lvl_out = {}
        for lev in sorted(agg):
            lvl_out[str(lev)] = {k: round(sum(v) / len(v), 5)
                                 for k, v in agg[lev].items()}
        # nearest gate_k4 at/below this step
        gk = None
        if gate_by_step:
            below = [s for s in gate_by_step if s <= step]
            if below:
                gk = gate_by_step[max(below)]
        results["ckpts"].append({"step": step, "gate_k4": gk,
                                 "levels": lvl_out})
        results["gate_by_step_sampled"][str(step)] = gk
        print(f"[sweep] {ci+1}/{len(ckpts)} step={step} gate_k4={gk}",
              flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"[sweep] wrote {args.out} ({len(ckpts)} ckpts)")


if __name__ == "__main__":
    main()
