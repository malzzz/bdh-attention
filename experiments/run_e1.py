"""E1 (same-format probes) + E2 (reformulated probes), DESIGN.md §4.

Stage 1 (DEV, disjoint vocabulary): beta sweep for winKV+bdh and
winKV+dict; pick the smallest beta within 0.05 of DEV-best EM(all).
Stage 2 (TEST, 3 independent trials, fixed beta): all conditions, both
probe forms; primary metric EM(first deranged query), secondary EM(all).
Also runs the amended H4 checks (empty-memory identity, degeneration).
"""
import argparse
import json
import os
import sys

from common import (CONDITIONS, load, make_trial, deranged_keys,
                    run_condition, write_jsonl)

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.tasks import (probe_same, probe_same_cap, probe_reformulated,  # noqa: E402
                          probe_reformulated_cap, filler_block)

RES_DIR = "/data/alchemical-rabbit/bdh-attention/results"
BETA_FILE = os.path.join(RES_DIR, "e1_beta.json")


def dev_sweep(model, tok, args):
    trial_seed = 900001
    voc, facts_text, turn1 = make_trial(tok, args.k, trial_seed, args.filler)
    keys = deranged_keys(voc, trial_seed + 7)
    probes = [(k, probe_same(k)) for k in keys]
    sweep = {}
    for beta in args.betas:
        for cond in ("winKV+bdh", "winKV+dict"):
            recs, storage = run_condition(
                model, tok, cond, turn1, facts_text, probes, voc,
                beta=beta, kv_budget=args.kv_budget, trial_seed=trial_seed)
            em_first = float(recs[0]["em"])
            em_all = sum(r["em"] for r in recs) / len(recs)
            sweep[(cond, beta)] = em_all
            write_jsonl(os.path.join(RES_DIR, "e1_dev.jsonl"), {
                "stage": "dev", "cond": cond, "beta": beta,
                "em_first": em_first, "em_all": em_all,
                "mean_kl_first": recs[0]["mean_kl"], "storage": storage})
            print(f"DEV {cond:14s} beta={beta:<5g} EM(first)={em_first} "
                  f"EM(all)={em_all:.3f} KL={recs[0]['mean_kl']:.4f}")

    def pick(cond):
        rows = {b: sweep[(cond, b)] for b in args.betas}
        best = max(rows.values())
        for b in args.betas:
            if rows[b] >= best - 0.05:
                return b, best
        return args.betas[-1], best

    beta_bdh, em_bdh = pick("winKV+bdh")
    beta_dict, em_dict = pick("winKV+dict")
    # RAG has no beta; measure it once on DEV for reference
    recs, _ = run_condition(model, tok, "winKV+rag", turn1, facts_text,
                            probes, voc, beta=0.0, kv_budget=args.kv_budget,
                            trial_seed=trial_seed)
    em_rag = sum(r["em"] for r in recs) / len(recs)
    print(f"DEV winKV+rag        EM(all)={em_rag:.3f}")
    with open(BETA_FILE, "w") as f:
        json.dump({"beta_bdh": beta_bdh, "beta_dict": beta_dict,
                   "dev_em_bdh": em_bdh, "dev_em_dict": em_dict,
                   "dev_em_rag": em_rag,
                   "betas": args.betas, "filler": args.filler, "k": args.k},
                  f, indent=1)
    print(f"picked beta_bdh={beta_bdh} (dev EM {em_bdh:.3f}), "
          f"beta_dict={beta_dict} (dev EM {em_dict:.3f})")
    return beta_bdh, beta_dict


def h4_checks(model, tok, args, beta_bdh):
    """Amended H4: empty-memory identity + degeneration (no-fact prompt)."""
    trial_seed = 900002
    filler = filler_block(args.filler, tok, seed=trial_seed + 100000)
    turn1 = "Please read this report.\n" + filler
    voc_nf = {"x": {"value": "\x00", "value_id": 0}}
    probes = [("x", "Please continue the report:")]

    recs_w, _ = run_condition(model, tok, "winKV", turn1, "nofacts", probes,
                              voc_nf, beta=0.0, kv_budget=args.kv_budget,
                              trial_seed=trial_seed)
    recs_e, _ = run_condition(model, tok, "winKV+bdh", turn1, "nofacts",
                              probes, voc_nf, beta=beta_bdh,
                              kv_budget=args.kv_budget, trial_seed=trial_seed,
                              empty_memory=True)
    recs_b, _ = run_condition(model, tok, "winKV+bdh", turn1, "nofacts",
                              probes, voc_nf, beta=beta_bdh,
                              kv_budget=args.kv_budget, trial_seed=trial_seed)
    identity = recs_w[0]["gen_ids"] == recs_e[0]["gen_ids"]

    def degenerate(ids):
        return any(ids[i:i + 4] == [ids[i]] * 4 for i in range(len(ids) - 3))

    degen = degenerate(recs_b[0]["gen_ids"])
    print(f"H4: empty-memory identity={identity}  degeneration={degen}")
    print("   winKV:", repr(recs_w[0]["gen"]))
    print("   bdh  :", repr(recs_b[0]["gen"]))
    write_jsonl(os.path.join(RES_DIR, "e1_h4.jsonl"), {
        "beta_bdh": beta_bdh, "identity": identity, "degeneration": degen,
        "gen_winkv": recs_w[0]["gen"], "gen_bdh": recs_b[0]["gen"],
        "kl_bdh": recs_b[0]["mean_kl"]})
    return identity and not degen


def test_battery(model, tok, args, beta_bdh, beta_dict):
    for trial in range(args.trials):
        trial_seed = 910001 + trial
        voc, facts_text, turn1 = make_trial(tok, args.k, trial_seed,
                                            args.filler)
        keys = deranged_keys(voc, trial_seed + 7)
        probes_same = [(k, probe_same(k)) for k in keys]
        probes_same_cap = [(k, probe_same_cap(k)) for k in keys]
        probes_reform = [(k, probe_reformulated(k)) for k in keys]
        probes_cap = [(k, probe_reformulated_cap(k)) for k in keys]
        for cond in CONDITIONS:
            beta = beta_bdh if "bdh" in cond else (
                beta_dict if cond == "winKV+dict" else 0.0)
            for pform, probes in (("same", probes_same),
                                  ("same_cap", probes_same_cap),
                                  ("reform", probes_reform),
                                  ("cap", probes_cap)):
                recs, storage = run_condition(
                    model, tok, cond, turn1, facts_text, probes, voc,
                    beta=beta, kv_budget=args.kv_budget,
                    trial_seed=trial_seed)
                em_first = float(recs[0]["em"])
                em_all = sum(r["em"] for r in recs) / len(recs)
                exact1_all = sum(r["exact1"] for r in recs) / len(recs)
                print(f"T{trial} {pform:6s} {cond:14s} EM(first)={em_first} "
                      f"EM(all)={em_all:.2f} exact1={exact1_all:.2f}")
                write_jsonl(os.path.join(RES_DIR, "e1_test.jsonl"), {
                    "stage": "test", "trial": trial_seed, "probe": pform,
                    "cond": cond, "beta": beta,
                    "em_first": em_first, "em_all": em_all,
                    "exact1_all": exact1_all, "storage": storage,
                    "recs": recs})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--filler", type=int, default=4000)
    ap.add_argument("--kv-budget", type=int, default=512)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--betas", type=float, nargs="+",
                    default=[0.0, 4.0, 8.0, 16.0, 32.0, 64.0, 96.0])
    ap.add_argument("--skip-dev", action="store_true")
    args = ap.parse_args()

    model, tok = load()
    if args.skip_dev and os.path.exists(BETA_FILE):
        with open(BETA_FILE) as f:
            picked = json.load(f)
        beta_bdh, beta_dict = picked["beta_bdh"], picked["beta_dict"]
    else:
        beta_bdh, beta_dict = dev_sweep(model, tok, args)
    h4_checks(model, tok, args, beta_bdh)
    test_battery(model, tok, args, beta_bdh, beta_dict)
    print("E1/E2 done")


if __name__ == "__main__":
    main()
