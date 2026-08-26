"""E5: forgetting curve (DESIGN.md §4 E5). Accuracy vs filler length."""
import argparse
import json
import os
import sys

from common import load, make_trial, deranged_keys, run_condition, write_jsonl

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.tasks import probe_same  # noqa: E402

RES = "/data/alchemical-rabbit/bdh-attention/results/e5.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--kv-budget", type=int, default=512)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--fillers", type=int, nargs="+",
                    default=[1000, 2000, 4000, 8000, 16000])
    ap.add_argument("--beta-bdh", type=float, default=None)
    args = ap.parse_args()

    model, tok = load()
    with open("/data/alchemical-rabbit/bdh-attention/results/e1_beta.json") as f:
        picked = json.load(f)
    beta_bdh = args.beta_bdh if args.beta_bdh is not None \
        else picked["beta_bdh"]

    for trial in range(args.trials):
        trial_seed = 950001 + trial
        for filler in args.fillers:
            voc, facts_text, turn1 = make_trial(tok, args.k, trial_seed,
                                                filler)
            keys = deranged_keys(voc, trial_seed + 7)
            probes = [(k, probe_same(k)) for k in keys]
            for cond, beta in (("fullKV", 0.0), ("winKV", 0.0),
                               ("winKV+bdh", beta_bdh)):
                recs, storage = run_condition(
                    model, tok, cond, turn1, facts_text, probes, voc,
                    beta=beta, kv_budget=args.kv_budget,
                    trial_seed=trial_seed)
                em_first = float(recs[0]["em"])
                em_all = sum(r["em"] for r in recs) / len(recs)
                print(f"T{trial} filler={filler:>6d} {cond:12s} "
                      f"EM(first)={em_first} EM(all)={em_all:.2f}")
                write_jsonl(RES, {"trial": trial_seed, "filler": filler,
                                  "cond": cond, "beta": beta,
                                  "em_first": em_first, "em_all": em_all,
                                  "storage": storage})
    print("E5 done")


if __name__ == "__main__":
    main()
