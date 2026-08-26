"""E3: interference (DESIGN.md §4 E3).

(a) lure probes: query keys never defined -> measure hallucinated storage;
(b) confusable distractors: filler reusing nonce values with other subjects.
Metric: EM drop vs the plain E1 setup, per condition.
"""
import argparse
import os
import random
import sys

from common import (load, make_trial, deranged_keys, run_condition,
                    write_jsonl)

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.tasks import (probe_same, probe_reformulated,  # noqa: E402
                          KEY_NOUNS, sample_nonce, build_vocabulary)

RES = "/data/alchemical-rabbit/bdh-attention/results/e3.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--filler", type=int, default=4000)
    ap.add_argument("--kv-budget", type=int, default=512)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--beta-bdh", type=float, default=None)
    ap.add_argument("--beta-dict", type=float, default=None)
    args = ap.parse_args()

    model, tok = load()
    import json
    with open("/data/alchemical-rabbit/bdh-attention/results/e1_beta.json") as f:
        picked = json.load(f)
    beta_bdh = args.beta_bdh if args.beta_bdh is not None else picked["beta_bdh"]
    beta_dict = args.beta_dict if args.beta_dict is not None else picked["beta_dict"]

    for trial in range(args.trials):
        trial_seed = 930001 + trial
        voc, facts_text, turn1_plain = make_trial(tok, args.k, trial_seed,
                                                  args.filler)
        rng = random.Random(trial_seed + 3)

        # distractor sentences reusing the nonce values with other subjects
        distractors = []
        vals = [v["value"] for v in voc.values()]
        for i, val in enumerate(vals):
            distractors.append(
                f'According to the notes, "{val}" was also mentioned during '
                f'the review of item {i + 1}.')
        # interleave distractors into the filler part
        head, filler_part = turn1_plain.split("Now please read this report.")
        lines = filler_part.strip().split("\n")
        merged = []
        for i, ln in enumerate(lines):
            merged.append(ln)
            if i % 4 == 3 and distractors:
                merged.append(distractors.pop(0))
        turn1_dist = head + "Now please read this report." + "\n".join(merged)

        keys = deranged_keys(voc, trial_seed + 7)
        probes_same = [(k, probe_same(k)) for k in keys]
        probes_reform = [(k, probe_reformulated(k)) for k in keys]

        for tag, turn1 in (("plain", turn1_plain), ("distract", turn1_dist)):
            for cond, beta in (("fullKV", 0.0), ("winKV", 0.0),
                               ("winKV+bdh", beta_bdh),
                               ("winKV+dict", beta_dict)):
                for pform, probes in (("same", probes_same),
                                      ("reform", probes_reform)):
                    recs, _ = run_condition(
                        model, tok, cond, turn1, facts_text, probes, voc,
                        beta=beta, kv_budget=args.kv_budget,
                        trial_seed=trial_seed)
                    em_all = sum(r["em"] for r in recs) / len(recs)
                    print(f"T{trial} {tag:8s} {pform:6s} {cond:14s} "
                          f"EM(all)={em_all:.2f}")
                    write_jsonl(RES, {"trial": trial_seed, "arm": tag,
                                      "probe": pform, "cond": cond,
                                      "beta": beta, "em_all": em_all,
                                      "recs": recs})

        # lure probes: keys never defined
        unused = [n for n in KEY_NOUNS if n not in voc]
        lure_keys = rng.sample(unused, 4)
        lure_probes = [(k, probe_same(k)) for k in lure_keys]
        # score against the real vocabulary: any nonce emission = hallucination
        for cond, beta in (("winKV", 0.0), ("winKV+bdh", beta_bdh),
                           ("winKV+dict", beta_dict)):
            recs, _ = run_condition(
                model, tok, cond, turn1_dist, facts_text, lure_probes, voc,
                beta=beta, kv_budget=args.kv_budget, trial_seed=trial_seed)
            hall = sum(r["any_value"] for r in recs) / len(recs)
            print(f"T{trial} LURE     {cond:14s} hallucinated={hall:.2f} "
                  f"gens={[r['gen'][:24] for r in recs]}")
            write_jsonl(RES, {"trial": trial_seed, "arm": "lure",
                              "cond": cond, "beta": beta,
                              "hallucination": hall, "recs": recs})
    print("E3 done")


if __name__ == "__main__":
    main()
