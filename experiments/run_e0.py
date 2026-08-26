"""E0: instrument validation (DESIGN.md §4 E0 / H0).

Gates, all pre-registered:
- fullKV EM >= 0.9 on same-format probes (first query, filler 1k);
- winKV EM <= 0.1 (facts outside the 512-token budget);
- injection channel live: mean KL > 0.05 at the test beta;
- eviction machinery sane: winKV vs fullKV agreement >= 0.95 on a NO-FACT
  fluency prompt (16 greedy tokens).

If any gate fails, the harness is broken and no hypothesis is tested.
"""
import argparse
import sys

from common import (CONDITIONS, INSTRUCTION, KV_BYTES_PER_TOKEN, load,
                    make_trial, deranged_keys, run_condition, write_jsonl)

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.tasks import probe_same  # noqa: E402

RESULTS = "/data/alchemical-rabbit/bdh-attention/results/e0.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=24.0)
    ap.add_argument("--kv-budget", type=int, default=512)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--filler", type=int, default=1000)
    args = ap.parse_args()

    model, tok = load()
    trial_seed = 90001
    voc, facts_text, turn1 = make_trial(tok, args.k, trial_seed, args.filler)
    keys = deranged_keys(voc, trial_seed + 7)
    probes_same = [(k, probe_same(k)) for k in keys]

    for cond in ["fullKV", "winKV", "winKV+bdh"]:
        recs, storage = run_condition(
            model, tok, cond, turn1, facts_text, probes_same, voc,
            beta=args.beta, kv_budget=args.kv_budget, trial_seed=trial_seed)
        em_first = recs[0]["em"]
        em_all = sum(r["em"] for r in recs) / len(recs)
        kl = recs[0]["mean_kl"]
        print(f"{cond:14s} EM(first)={em_first} EM(all)={em_all:.2f} "
              f"KL={kl:.4f} storage={storage}")
        write_jsonl(RESULTS, {
            "experiment": "e0", "cond": cond, "trial": trial_seed,
            "beta": args.beta, "kv_budget": args.kv_budget,
            "em_first": em_first, "em_all": em_all, "kl": kl,
            "storage": storage, "recs": recs})

    # fluency agreement on a no-fact prompt (same filler, no facts block)
    from bdh_kv.tasks import filler_block
    filler = filler_block(args.filler, tok, seed=trial_seed + 100000)
    turn1_nf = "Please read this report.\n" + filler
    voc_nf = {"x": {"value": "\x00", "value_id": 0}}
    flu = {}
    for cond in ["fullKV", "winKV", "winKV+bdh"]:
        recs, _ = run_condition(
            model, tok, cond, turn1_nf, "nofacts",
            [("x", "Please continue the report:")], voc_nf,
            beta=args.beta, kv_budget=args.kv_budget, trial_seed=trial_seed)
        flu[cond] = recs[0]["gen_ids"]
        print(cond, "fluency:", repr(recs[0]["gen"]))
    agree = sum(a == b for a, b in zip(flu["winKV"], flu["fullKV"])) / 16
    agree_bdh = sum(a == b for a, b in zip(flu["winKV+bdh"], flu["fullKV"])) / 16
    print(f"agreement winKV/fullKV={agree:.2f}  winKV+bdh/fullKV={agree_bdh:.2f}")
    write_jsonl(RESULTS, {"experiment": "e0-fluency", "beta": args.beta,
                          "agree_winkv": agree, "agree_bdh": agree_bdh})

    print("E0 done")


if __name__ == "__main__":
    main()
