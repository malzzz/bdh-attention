"""N1 amendment-2 instrument probe: filler-length sweep on seed-0
checkpoints. N-H0's gpt-full bar failed at filler=6 sentences (~800
tokens): a 6.7M GPT cannot copy a novel binding from that distance.
Find the range where gpt-full passes and gpt-win (W=128) fails; the
bdh-full vs bdh-reset comparison is only informative inside that range.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from n1.data import eval_episodes
from n1.eval_battery import (bdh_generate, dict_answer, em_score,
                             gpt_generate, load_bdh, load_gpt)

DEVICE = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdh-ckpt", required=True)
    ap.add_argument("--gpt-full-ckpt", required=True)
    ap.add_argument("--gpt-win-ckpt", required=True)
    ap.add_argument("--out", default="results/n1/filler_sweep_s0.jsonl")
    args = ap.parse_args()

    model, cfg = load_bdh(args.bdh_ckpt)
    gpt_full = load_gpt(args.gpt_full_ckpt)
    gpt_win = load_gpt(args.gpt_win_ckpt)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for filler_n in (0, 1, 3, 6):
        eps = eval_episodes(777, k=8, filler_sentences=filler_n,
                            n_episodes=8)
        agg = {c: [] for c in ("bdh-full", "bdh-reset", "gpt-full",
                               "gpt-win", "dict")}
        for ep in eps:
            ctx = ep["context"]
            for key, qtext, value in ep["probes"]:
                qb = list(qtext.encode("ascii"))
                agg["bdh-full"].append(em_score(
                    bdh_generate(model, cfg, ctx, qb, value), value))
                agg["bdh-reset"].append(em_score(
                    bdh_generate(model, cfg, ctx, qb, value, reset=True),
                    value))
                agg["gpt-full"].append(em_score(
                    gpt_generate(gpt_full, ctx, qb, value), value))
                agg["gpt-win"].append(em_score(
                    gpt_generate(gpt_win, ctx, qb, value), value))
                agg["dict"].append(em_score(
                    dict_answer(ctx, qb, value), value))
        rec = {"filler_sentences": filler_n,
               **{c: round(sum(v) / len(v), 3) for c, v in agg.items()}}
        print(rec, flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    print("sweep done")


if __name__ == "__main__":
    main()
