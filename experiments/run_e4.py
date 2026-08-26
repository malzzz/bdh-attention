"""E4: updates (DESIGN.md §4 E4).

Facts, filler, then an explicit correction block (in-window at query time),
then probes. Measures P(latest) vs P(old) per condition, including BDH
damping arms (recency-weighted reads need normalize_rows=False, DESIGN §6
note) and the plain-accumulator arm.
"""
import argparse
import json
import os
import sys

from common import load, make_trial, deranged_keys, run_condition, write_jsonl

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.tasks import (probe_same, probe_reformulated, filler_block,  # noqa: E402
                          build_vocabulary, resample_values, fact_line,
                          score_generation)

RES = "/data/alchemical-rabbit/bdh-attention/results/e4.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--kv-budget", type=int, default=512)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--beta-bdh", type=float, default=None)
    args = ap.parse_args()

    model, tok = load()
    with open("/data/alchemical-rabbit/bdh-attention/results/e1_beta.json") as f:
        picked = json.load(f)
    beta_bdh = args.beta_bdh if args.beta_bdh is not None \
        else picked["beta_bdh"]

    for trial in range(args.trials):
        trial_seed = 940001 + trial
        # original vocabulary (old values) and fresh values for the same keys
        voc_old, facts_text, _ = make_trial(tok, args.k, trial_seed, 2000)
        keys = list(voc_old.keys())
        voc_new = resample_values(tok, keys, seed=trial_seed + 50000)

        filler1 = filler_block(2000, tok, seed=trial_seed + 100000)
        corrections = "\n".join(
            f'Correction: in Veldran, the word for "{k}" is now '
            f'"{voc_new[k]["value"]}".' for k in keys)
        filler2 = filler_block(200, tok, seed=trial_seed + 200000)
        turn1 = ("I will teach you some words of the Veldran language.\n"
                 + facts_text + "\n\nNow please read this report.\n"
                 + filler1 + "\n\n" + corrections + "\n\n" + filler2)

        d_keys = deranged_keys(voc_old, trial_seed + 7)
        probes_same = [(k, probe_same(k)) for k in d_keys]
        probes_reform = [(k, probe_reformulated(k)) for k in d_keys]
        all_ids = [v["value_id"] for v in voc_old.values()] + \
                  [v["value_id"] for v in voc_new.values()]

        arms = [
            ("fullKV", 0.0, 1.0, True),
            ("winKV", 0.0, 1.0, True),
            ("winKV+bdh", beta_bdh, 1.0, True),
            ("winKV+bdh-d999", beta_bdh, 0.999, False),
            ("winKV+bdh-d99", beta_bdh, 0.99, False),
        ]
        for pform, probes in (("same", probes_same), ("reform", probes_reform)):
            for name, beta, damping, norm in arms:
                cond = "winKV+bdh" if name.startswith("winKV+bdh") else name
                recs, _ = run_condition(
                    model, tok, cond, turn1, facts_text, probes, voc_new,
                    beta=beta, kv_budget=args.kv_budget,
                    trial_seed=trial_seed, damping=damping,
                    normalize_rows=norm)
                p_latest = sum(r["em"] for r in recs) / len(recs)
                p_old = sum(
                    score_generation(r["gen_ids"],
                                     voc_old[r["key"]]["value_id"],
                                     all_ids)["em"] for r in recs) / len(recs)
                print(f"T{trial} {pform:6s} {name:16s} P(latest)={p_latest:.2f} "
                      f"P(old)={p_old:.2f}")
                write_jsonl(RES, {"trial": trial_seed, "probe": pform,
                                  "arm": name, "beta": beta,
                                  "damping": damping,
                                  "p_latest": p_latest, "p_old": p_old,
                                  "recs": recs})
    print("E4 done")


if __name__ == "__main__":
    main()
