"""The ffcur S1-END classification — the curriculum arm's PRIMARY
decision rule, made mechanical.

task_designs.md Amendment 4 §A4.7 clause 5 filed the curriculum arm's
primary branch as "rising but below 0.45 at S1-end => RE-CUT the
schedule". The vg3 FF verifier's BLOCKER finding is that 0.45 names no
key and that every key it could bind to is defective: `gate_ff_value`
tops out at 0.45763 for a PERFECT S1 learner (81/177 on the frozen
cell — 1.35 episodes above the cut, so a faithful learner trips the
re-cut branch with probability ~0.42), the raw gate is forbidden by
§A4.7's own preamble (and 0.45 sits inside its bounded-lookback family
anyway), and on `gate_ff_s1` the band (0.45, 0.82] fell in neither
clause 5 nor clause 6.

The Amendment 4 correction §A4C.1 re-binds the branch to `gate_ff_s1`
with bars derived from the frozen generators. This script is that rule's
implementation: no post-hoc judgement is left for the reader, and the
bars are RE-DERIVED at run time and asserted against the committed
table, so a generator drift fails loudly instead of silently
re-baselining the decision (the §A3C.9 / `u_loadsweep.py` pattern).

What it does, on the run jsonl of one or more `ffcur` rows:

  * LEVEL = `gate_ff_s1` at the S1-end gate record (it == FF_S1_END, or
    the last record with it <= FF_S1_END if the cadence differs),
  * RISE  = LEVEL - max(`gate_ff_s1`) over every record with
    it <= BASE_IT (4000; 8 reads at the pre-registered cadence 500) —
    a rise must beat the EARLY MAXIMUM, not the early mean,
  * re-derives the S1-surface cell's query-blind envelope QB and its
    strictly-bounded keyed ceiling B from p7.data_tasks generators and
    asserts them against the pinned values, then
  * prints the pre-registered classification F0 / F1 / F2 per row and
    the arm classification (the max over rows), plus the companion keys
    `gate_ff` / `gate_ff_value` / `gate_ff_unset` at the same record,
    which are REPORTED and never classify.

Bands (§A4C.1, n=256, margin m=0.10 as in §A3C.2):
  F0 flat     LEVEL <= QB+m (0.29) AND RISE < 0.10 -> the curriculum
              lever closes (A4.7 clause 6 as corrected)
  F1 forming  otherwise, LEVEL <= B+m (0.92)       -> RE-CUT (primary)
  F2 formed   LEVEL > B+m (0.92)                   -> S1 mastered, the
              schedule stands

Usage (CPU only — it reads logs and closed-form generators, no
checkpoint and no GPU):
  PYTHONPATH=. python p8diag/ff_s1end.py \
      results/p8/fleet/vg3ff_cur_gpt_s0.*.jsonl \
      results/p8/fleet/vg3ff_cur_gpt_s1.*.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from p7.data_tasks import FF_S1_END, ff_eval_episodes          # noqa: E402
from p7.gates import FF_GATE_R, FF_S1_SEED_OFF                 # noqa: E402

GATE_N = 256                          # the phase-wide --gate-n
S1_SEED = 777 + FF_S1_SEED_OFF + FF_GATE_R                     # 1683
BASE_IT = 4000                        # the RISE baseline window
MARGIN = 0.10                         # §A3C.2's bar margin, reused
# pinned from results/p8/bench/ff_verifier_fixpass.txt PART B; both are
# re-derived below and asserted, so a generator drift is loud
QB_PINNED = 0.1796875                 # query-blind envelope, cell 1683
BOUND_PINNED = 0.8203125              # strictly-bounded keyed ceiling
CRIT_BAR, CRIT_CONSEC = 0.9, 2        # the gate_ff criterion, for the
#                                       pass-before-S1-end case


# ------------------------------------------------- closed-form envelopes

def _val(c):
    return c[2] if c[0] == "set" else "<unset>"


def _state(cmds):
    st = {}
    for c in cmds:
        st[c[1]] = _val(c)
    return st


def _window(toks, X, key):
    win = toks[-X:] if X < len(toks) else list(toks)
    st, i = {}, 0
    while i < len(win):
        if win[i] == "<set>" and i + 2 < len(win):
            st[win[i + 1]] = win[i + 2]
            i += 4
        elif win[i] == "<reset>" and i + 1 < len(win):
            st[win[i + 1]] = "<unset>"
            i += 3
        else:
            i += 1
    return st.get(key, "<unset>")


def envelopes(n: int = GATE_N):
    """(QB, BOUND) on the S1-surface cell, from the frozen generator.

    QB    = max over the ADMISSIBLE query-blind family (constant,
            last-written-any, last/first-SET-any, uniform-state,
            uniform-value, and the per-episode ARGMAX over register
            states under its three admissible tie conventions — uniform,
            recency and primacy in COMMAND order. The argmax is the
            member A4.5's committed table omitted; a `keys`-order
            tie-break is excluded because that order is not on the
            model's input, §A4C.3).
    BOUND = max over KEY-CONDITIONAL readouts that never see a whole
            episode on this cell (w-command lookback with w < the
            episode's command count, positional windows shorter than the
            shortest input). On a 6.0-command / ~296-token S1 episode
            that is lookback-w5; anything wider IS the task.
    """
    eps = ff_eval_episodes(S1_SEED, FF_GATE_R, n, flips_hi=1)
    # ONE grid for the whole pool, sized so that every member is
    # strictly bounded on EVERY episode (w below the shortest command
    # count, X below the shortest input) — a per-episode grid would
    # score different readouts on different episodes.
    w_grid = range(1, min(len(e["events"]) for e in eps))
    x_grid = range(32, min(len(e["ctx"]) + len(e["probe"])
                           for e in eps), 32)
    qb, bound = 0.0, 0.0
    fams = Counter()
    for e in eps:
        ans, ev = e["answer"], e["events"]
        st = _state(ev)
        sets = [c for c in ev if c[0] == "set"]
        vals = []
        for c in ev:
            if _val(c) not in vals:
                vals.append(_val(c))
        if "<unset>" not in vals:
            vals.append("<unset>")
        cnt = Counter(st.values())
        top = max(cnt.values())
        modes = [v for v in cnt if cnt[v] == top]
        pri, rec = [], []
        for c in ev:
            if c[1] not in pri:
                pri.append(c[1])
            if c[1] in rec:
                rec.remove(c[1])
            rec.append(c[1])
        fams["constant-unset"] += float(ans == "<unset>")
        fams["last-written-any"] += float(_val(ev[-1]) == ans)
        fams["last-SET-any"] += float(bool(sets) and sets[-1][2] == ans)
        fams["first-SET-any"] += float(bool(sets) and sets[0][2] == ans)
        fams["uniform-state"] += sum(v == ans for v in st.values()) / len(st)
        fams["uniform-value"] += float(ans in vals) / len(vals)
        fams["argmax-state-unif"] += float(ans in modes) / len(modes)
        for tag, o in (("rec", list(reversed(rec))), ("pri", pri)):
            pick = next(st[k] for k in o if cnt[st[k]] == top)
            fams[f"argmax-state-{tag}"] += float(pick == ans)
        toks = e["ctx"] + e["probe"]
        for w in w_grid:
            fams[f"lookback-w{w}"] += float(
                _state(ev[-w:]).get(e["probe_key"], "<unset>") == ans)
        for X in x_grid:
            fams[f"window-x{X}"] += float(
                _window(toks, X, e["probe_key"]) == ans)
    for k, v in fams.items():
        s = v / n
        if k.startswith("lookback") or k.startswith("window"):
            bound = max(bound, s)
        else:
            qb = max(qb, s)
    return qb, bound


def classify(level: float, rise: float, lo: float, hi: float) -> str:
    if level <= lo and rise < MARGIN:
        return "F0"
    return "F1" if level <= hi else "F2"


READING = {
    "F0": "flat inside the query-blind envelope -> the curriculum lever "
          "CLOSES (§A4.7 clause 6 as corrected by §A4C.1)",
    "F1": "keyed but window-bounded -> RE-CUT the schedule (the PRIMARY "
          "branch; one re-cut only, §A4C.1)",
    "F2": "beyond every strictly bounded reader -> S1 mastered, the "
          "schedule STANDS and the row is read by clause 7",
}


# ------------------------------------------------------------- the rows

def read_row(path: str, s1_end: int):
    recs = [json.loads(x) for x in open(path) if x.strip()]
    head = next((r for r in recs if r.get("header")), {})
    gates = [r for r in recs if "it" in r]
    have = [r for r in gates if "gate_ff_s1" in r]
    if not have:
        raise SystemExit(f"{path}: no gate_ff_s1 key — not an ffcur row "
                         f"(recipe {head.get('args', {}).get('recipe')!r})")
    at = [r for r in have if r["it"] <= s1_end]
    if not at:
        raise SystemExit(f"{path}: no gate record at or before "
                         f"it={s1_end}")
    end = max(at, key=lambda r: r["it"])
    base = max(r["gate_ff_s1"] for r in have if r["it"] <= BASE_IT)
    fired = 0
    passed_before = False
    for r in gates:
        if r.get("gate_ff", 0.0) >= CRIT_BAR:
            fired += 1
            if fired >= CRIT_CONSEC and r["it"] <= s1_end:
                passed_before = True
        else:
            fired = 0
    return {"tag": head.get("tag", os.path.basename(path)),
            "path": path, "it": end["it"], "level": end["gate_ff_s1"],
            "base": base, "rise": end["gate_ff_s1"] - base,
            "n_reads": len(have), "last_it": max(r["it"] for r in gates),
            "gate_ff": end.get("gate_ff"),
            "value": end.get("gate_ff_value"),
            "unset": end.get("gate_ff_unset"),
            "passed_before": passed_before}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jsonl", nargs="+", help="ffcur run jsonl paths")
    ap.add_argument("--s1-end", type=int, default=FF_S1_END)
    ap.add_argument("--gate-n", type=int, default=GATE_N)
    a = ap.parse_args()

    qb, bound = envelopes(a.gate_n)
    print(f"S1-surface cell {S1_SEED} (R={FF_GATE_R}, n={a.gate_n}, "
          f"flips_hi=1), envelopes RE-DERIVED from the generators:")
    print(f"  query-blind envelope QB      {qb:.7f}   pinned "
          f"{QB_PINNED:.7f}")
    print(f"  strictly-bounded ceiling B   {bound:.7f}   pinned "
          f"{BOUND_PINNED:.7f}")
    if a.gate_n == GATE_N:
        assert abs(qb - QB_PINNED) < 1e-9 and \
            abs(bound - BOUND_PINNED) < 1e-9, \
            ("S1-cell envelopes moved: the frozen generator drifted, or "
             "the pinned table in ff_verifier_fixpass.txt is stale. The "
             "S1-end decision rule is NOT readable until this is "
             "resolved (§A4C.1).")
    lo, hi = round(qb + MARGIN, 2), round(bound + MARGIN, 2)
    print(f"  bars: F0 <= {lo:.2f} AND rise < {MARGIN}   |   F1 up to "
          f"{hi:.2f}   |   F2 > {hi:.2f}\n")

    rows, cls = [], []
    for p in a.jsonl:
        r = read_row(p, a.s1_end)
        if r["passed_before"]:
            k = "PASS"
            note = (f"criterion fired at or before it={a.s1_end}: the "
                    f"trajectory branch does not apply, AND this is the "
                    f"§A4C.1 ANOMALY case — A4.4's no-spurious-fire "
                    f"claim says an S1-perfect model tops out at 0.691 "
                    f"on the frozen cell, so gate_ff >= 0.9 during S1 "
                    f"is treated as a suspected instrument fault and "
                    f"the row is re-scored from its checkpoint before "
                    f"ANY reading")
        else:
            k = classify(r["level"], r["rise"], lo, hi)
            note = READING[k]
        rows.append(r)
        cls.append(k)
        print(f"{r['tag']}  (it={r['it']}, {r['n_reads']} gate_ff_s1 "
              f"reads, last it={r['last_it']})")
        print(f"  gate_ff_s1 LEVEL {r['level']:.4f}   base(max it<="
              f"{BASE_IT}) {r['base']:.4f}   RISE {r['rise']:+.4f}")
        print(f"  companion keys, REPORTED AND NEVER CLASSIFYING: "
              f"gate_ff {r['gate_ff']}, gate_ff_value {r['value']}, "
              f"gate_ff_unset {r['unset']}")
        print(f"  => {k}: {note}\n")

    order = ["F0", "F1", "F2", "PASS"]
    arm = max(cls, key=order.index)
    print(f"ARM CLASSIFICATION (max over {len(cls)} rows, §A4C.1): {arm}"
          f"   [{', '.join(cls)}]")
    if arm != "PASS":
        print(f"  {READING[arm]}")
    if len(set(cls)) > 1:
        print("  SPLIT ARM: the classification is the MAX over rows, so "
              "clause 6 (the lever closes) requires EVERY row to be F0; "
              "the\n  per-row classes above are reported with it, and a "
              "1/2 CRITERION split still triggers §A4.7 clause 4's "
              "third seed\n  independently of this trajectory key.")


if __name__ == "__main__":
    main()
