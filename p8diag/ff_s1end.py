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
  * re-derives the S1-surface cell's query-blind envelope QB, its
    strictly-bounded w-COMMAND lookback ceiling B and its
    strictly-bounded POSITIONAL-WINDOW ceiling W from p7.data_tasks
    generators and asserts all three against the pinned values, then
  * prints the pre-registered classification F0 / F1 / F2 per row and
    the arm classification (the max over the classifying rows), plus the
    companion keys `gate_ff` / `gate_ff_value` / `gate_ff_unset` at the
    same record, which are REPORTED and never classify, and
  * prints the §A4.7 clause 7 TERMINAL signature at the row's last gate
    record, bound to numbers by §A4C2.3 (default UNCLASSIFIED).

Bands (§A4C.1 as corrected by §A4C2.1; n=256, margin m=0.10 as in
§A3C.2):
  F0 flat     LEVEL <= QB+m (0.28) AND RISE < 0.10 -> the curriculum
              lever closes (A4.7 clause 6 as corrected)
  F1 forming  otherwise, LEVEL <= B+m (0.92)       -> RE-CUT (primary)
  F2 high     LEVEL > B+m (0.92)                   -> no re-cut

§A4C2.1 (BINDING, and the reason F2 no longer reads "formed"): the 0.92
boundary is B_lookback + m and clears every strictly bounded w-COMMAND
lookback reader (ceiling 0.8203 at w=5) — but NOT the positional-window
family, whose strictly bounded ceiling on this same cell is 0.9414 at
X=287 (min input 288 tokens, whole-episode coverage 0/256). So F2 means
"at or above the bounded-window band" and does NOT certify S1 mastery or
unbounded keyed retrieval. What the cell DOES certify is the F0/F1
boundary: 0.28 is above the query-blind envelope with a 4.2-se margin.

Usage (CPU only — it reads logs and closed-form generators, no
checkpoint and no GPU). Fleet spec tags are `ff_cur_s0` / `ff_cur_s1` /
`ff_cur_bdh_pilot` (p8ops/specs/vg3_ff.json); §A4.6 names the same rows
`vg3ff_cur_gpt_s0` / `_s1` / `vg3ff_cur_bdh_pilot` — the mapping is
filed in §A4C2.5 and either spelling works below:
  PYTHONPATH=. python p8diag/ff_s1end.py \
      results/p8/fleet/ff_cur_s0.*.jsonl \
      results/p8/fleet/ff_cur_s1.*.jsonl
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
# pinned from results/p8/bench/ff_verifier_fixpass.txt PART B; all three
# are re-derived below and asserted, so a generator drift is loud
QB_PINNED = 0.1796875                 # query-blind envelope, cell 1683
BOUND_PINNED = 0.8203125              # strictly-bounded w-COMMAND
#                                       lookback ceiling (w=5) — THE BAR
WINDOW_PINNED = 0.94140625            # strictly-bounded POSITIONAL
#                                       window ceiling (X=287) — sets no
#                                       bar; it is the §A4C2.1 disclosure
CRIT_BAR, CRIT_CONSEC = 0.9, 2        # the gate_ff criterion, for the
#                                       pass-before-S1-end case
# §A4C2.3: §A4.7 clause 7's terminal signatures, bound to numbers.
# Anchors re-derived from the frozen gate cell 983 (§A4.4's state table,
# reproduced by this round): first-SET-probed = (value 0.4576, unset
# 0.0000) is the value-EM CEILING of a state that only learned the S1
# law; last-written-any = (0.1751, 0.5696) is the recency member;
# constant-`<unset>` = (0.0000, 1.0000) is the basin. Margin m = 0.10.
EE_VALUE_LO = 0.56                    # 0.4576 + m, rounded to 2 dp
EE_UNSET_HI = 0.10                    # "~ 0" + m
REC_VALUE_LO, REC_VALUE_HI = 0.10, 0.28   # "mid": above the pure basin,
#                                       at or below 0.1751 + m
REC_UNSET_LO = 0.47                   # 0.5696 - m
# §A4C.1: the BDH pilot carries no bar and no capability read, so it is
# reported and EXCLUDED from the arm class. §A4.6 spells it
# `vg3ff_cur_bdh_pilot`; p8ops/specs/vg3_ff.json spells it
# `ff_cur_bdh_pilot` (the mapping is filed in §A4C2.5) — this substring
# matches both.
PILOT_MARK = "bdh_pilot"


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
    """(QB, BOUND, WINDOW) on the S1-surface cell, from the frozen
    generator.

    QB     = max over the ADMISSIBLE query-blind family (constant,
             last-written-any, last/first-SET-any, uniform-state,
             uniform-value, and the per-episode ARGMAX over register
             states under its three admissible tie conventions —
             uniform, recency and primacy in COMMAND order. The argmax
             is the member A4.5's committed table omitted; a `keys`-order
             tie-break is excluded because that order is not on the
             model's input, §A4C.3).
    BOUND  = max over KEY-CONDITIONAL w-COMMAND lookback readouts that
             never see a whole episode (w < the shortest command count).
             On a 6.0-command S1 episode that is lookback-w5 = 0.8203;
             w >= 6 IS the task. This is the family the F1/F2 bar
             clears.
    WINDOW = max over KEY-CONDITIONAL POSITIONAL-WINDOW readouts that
             never see a whole episode (X < the shortest input, swept at
             STRIDE 1 — §A4C2.1's finding is that a hand-set stride of
             32 stopped at X=256 and missed the top of the family). On
             this cell that is X=287 = 0.9414, which is ABOVE the 0.92
             bar. It sets no bar; it is returned so the tool can print
             the disclosure and so a drift in it is loud too.
    """
    eps = ff_eval_episodes(S1_SEED, FF_GATE_R, n, flips_hi=1)
    # ONE grid for the whole pool, sized so that every member is
    # strictly bounded on EVERY episode (w below the shortest command
    # count, X below the shortest input) — a per-episode grid would
    # score different readouts on different episodes. The X grid is
    # swept at stride 1 to the boundary: §A4C2.1.
    w_grid = range(1, min(len(e["events"]) for e in eps))
    x_grid = range(1, min(len(e["ctx"]) + len(e["probe"]) for e in eps))
    qb, bound, window = 0.0, 0.0, 0.0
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
        if k.startswith("lookback"):
            bound = max(bound, s)
        elif k.startswith("window"):
            window = max(window, s)
        else:
            qb = max(qb, s)
    return qb, bound, window


def classify(level: float, rise: float, lo: float, hi: float) -> str:
    if level <= lo and rise < MARGIN:
        return "F0"
    return "F1" if level <= hi else "F2"


READING = {
    "F0": "flat inside the query-blind envelope -> the curriculum lever "
          "CLOSES (§A4.7 clause 6 as corrected by §A4C.1)",
    "F1": "keyed but window-bounded -> RE-CUT the schedule (the PRIMARY "
          "branch; one re-cut only, §A4C.1)",
    "F2": "at or above the bounded-window band -> no re-cut, the "
          "schedule STANDS, and the row is read by clause 7. §A4C2.1: "
          "this does NOT certify S1 mastery or unbounded keyed "
          "retrieval — a strictly bounded 287-token window scores "
          "0.9414 on this cell, so no value below 1.0000 separates the "
          "two here",
    "PASS": "the criterion fired at or before S1-end: the trajectory "
            "branch does not apply, AND this is the §A4C.1 ANOMALY case "
            "— A4.4's no-spurious-fire claim says an S1-perfect model "
            "tops out at 0.691 on the frozen cell, so gate_ff >= 0.9 "
            "during S1 is a suspected instrument fault and the row is "
            "re-scored from its checkpoint before ANY reading",
    "PASS-LATE": "the criterion fired AFTER S1-end. §A4C2.2 precedence: "
                 "the criterion governs the capability verdict (A4.7 "
                 "clauses 8/9 bind and this row counts toward the "
                 "ffcur pair), the S1 class below is MECHANISM evidence "
                 "only, and NO re-cut is taken on a row that passed",
}

TERMINAL = {
    "EE": "value-EM high / unset-EM ~ 0 = 'retrieval formed, erase rule "
          "did not' — below bar, and the pre-stated indicator for the "
          "deferred EE lever (§A4.9)",
    "RECENCY": "value-EM mid / unset-EM high = the constant basin plus "
               "recency noise. Scoped by §A4C2.3: it collapses onto U's "
               "shared recency diagnosis ONLY where no FF variant passes "
               "(clause 10); where some FF variant passes, clause 11(2) "
               "applies and no shared FF/U cause may be written up",
    "UNCLASSIFIED": "outside both named signature boxes -> §A4C2.3's "
                    "default: it licenses NEITHER the EE lever NOR the "
                    "U-recency collapse. Reported against §A4.4's state "
                    "table and given no write-up entitlement",
}


def terminal_signature(value, unset) -> str:
    """§A4.7 clause 7's terminal signatures, bound to numbers by
    §A4C2.3. Two named boxes and an explicit default, so the partition
    is exhaustive and no pair is readable both ways."""
    if value is None or unset is None:
        return "UNCLASSIFIED"
    if value >= EE_VALUE_LO and unset <= EE_UNSET_HI:
        return "EE"
    if (REC_VALUE_LO <= value <= REC_VALUE_HI
            and unset >= REC_UNSET_LO):
        return "RECENCY"
    return "UNCLASSIFIED"


# ------------------------------------------------------------- the rows

def read_row(path: str, s1_end):
    recs = [json.loads(x) for x in open(path) if x.strip()]
    head = next((r for r in recs if r.get("header")), {})
    if s1_end is None:
        # The row's OWN S1 end. A re-cut row records its breaks; anything
        # older falls back to the shipped constant.
        brk = ((head.get("ff_stage") or {}).get("breaks")
               or (head.get("args", {}) or {}).get("ff_stage_breaks"))
        s1_end = int(brk[0]) if brk else FF_S1_END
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
    # §A4C2.4: the cadence-differs case §A4C.1 contemplates for LEVEL
    # applies to RISE's baseline too. With no read at or before
    # BASE_IT there is no early MAXIMUM to beat, so RISE is not
    # computable and the pre-stated refusal is the same one: the row is
    # re-run, not interpreted. (Was an uncaught ValueError.)
    early = [r["gate_ff_s1"] for r in have if r["it"] <= BASE_IT]
    if not early:
        raise SystemExit(
            f"{path}: no gate_ff_s1 record at or before it={BASE_IT}, so "
            f"RISE has no early-maximum baseline (first record at "
            f"it={min(r['it'] for r in have)}). The row is re-run at the "
            f"pre-registered cadence 500, not interpreted (§A4C.1 edge "
            f"cases, extended to the RISE baseline by §A4C2.4).")
    base = max(early)
    fired = 0
    passed_before = passed_after = False
    for r in gates:
        if r.get("gate_ff", 0.0) >= CRIT_BAR:
            fired += 1
            if fired >= CRIT_CONSEC:
                if r["it"] <= s1_end:
                    passed_before = True
                else:
                    passed_after = True
        else:
            fired = 0
    term = max(gates, key=lambda r: r["it"])
    return {"tag": head.get("tag", os.path.basename(path)),
            "path": path, "it": end["it"], "level": end["gate_ff_s1"],
            "base": base, "rise": end["gate_ff_s1"] - base,
            "n_reads": len(have), "last_it": max(r["it"] for r in gates),
            "gate_ff": end.get("gate_ff"),
            "value": end.get("gate_ff_value"),
            "unset": end.get("gate_ff_unset"),
            "term_it": term["it"], "term_gate_ff": term.get("gate_ff"),
            "term_value": term.get("gate_ff_value"),
            "term_unset": term.get("gate_ff_unset"),
            "passed_before": passed_before,
            "passed_after": passed_after}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jsonl", nargs="+", help="ffcur run jsonl paths")
    # DEFAULT None, not FF_S1_END. A re-cut row carries its own breaks in
    # its header (`ff_stage.breaks`, shipped at be03c5f); defaulting to the
    # module constant silently classified Amendment 7's re-cut rows at
    # it=20000 — a step at which BOTH schedules have had identical
    # training, so the reading could not possibly measure the re-cut.
    # Read the row's own S1 end unless explicitly overridden.
    ap.add_argument("--s1-end", type=int, default=None,
                    help="override the S1 end; default reads each row's "
                         "own ff_stage.breaks from its header, falling "
                         "back to FF_S1_END for rows that carry none")
    ap.add_argument("--gate-n", type=int, default=GATE_N)
    ap.add_argument("--pilot-tag", default=PILOT_MARK,
                    help="substring marking the no-bar BDH pilot row, "
                         "excluded from the arm class (§A4C.1)")
    a = ap.parse_args()

    qb, bound, window = envelopes(a.gate_n)
    print(f"S1-surface cell {S1_SEED} (R={FF_GATE_R}, n={a.gate_n}, "
          f"flips_hi=1), envelopes RE-DERIVED from the generators:")
    print(f"  query-blind envelope QB          {qb:.7f}   pinned "
          f"{QB_PINNED:.7f}")
    print(f"  bounded w-lookback ceiling B     {bound:.7f}   pinned "
          f"{BOUND_PINNED:.7f}   <- sets the F1/F2 bar")
    print(f"  bounded pos-window ceiling W     {window:.7f}   pinned "
          f"{WINDOW_PINNED:.7f}   <- sets NO bar (§A4C2.1)")
    if a.gate_n == GATE_N:
        assert abs(qb - QB_PINNED) < 1e-9 and \
            abs(bound - BOUND_PINNED) < 1e-9 and \
            abs(window - WINDOW_PINNED) < 1e-9, \
            ("S1-cell envelopes moved: the frozen generator drifted, or "
             "the pinned table in ff_verifier_fixpass.txt is stale. The "
             "S1-end decision rule is NOT readable until this is "
             "resolved (§A4C.1).")
    lo, hi = round(qb + MARGIN, 2), round(bound + MARGIN, 2)
    print(f"  bars: F0 <= {lo:.2f} AND rise < {MARGIN}   |   F1 up to "
          f"{hi:.2f}   |   F2 > {hi:.2f}")
    print(f"  DISCLOSED (§A4C2.1): the F1/F2 bar {hi:.2f} clears the "
          f"w-COMMAND lookback family but NOT the positional-window\n"
          f"  family ({window:.4f} at X=287, strictly bounded). F2 is "
          f"'high', not 'formed'; the F0/F1 boundary is unaffected.\n")

    rows, cls, pil = [], [], []
    for p in a.jsonl:
        r = read_row(p, a.s1_end)
        pilot = a.pilot_tag in r["tag"] or a.pilot_tag in os.path.basename(p)
        band = classify(r["level"], r["rise"], lo, hi)
        if r["passed_before"]:
            k = "PASS"
        elif r["passed_after"]:
            k = "PASS-LATE"
        else:
            k = band
        sig = terminal_signature(r["term_value"], r["term_unset"])
        rows.append(r)
        (pil if pilot else cls).append(k)
        print(f"{r['tag']}  (it={r['it']}, {r['n_reads']} gate_ff_s1 "
              f"reads, last it={r['last_it']})"
              + ("   [PILOT — no bar, EXCLUDED from the arm class, "
                 "§A4C.1]" if pilot else ""))
        print(f"  gate_ff_s1 LEVEL {r['level']:.4f}   base(max it<="
              f"{BASE_IT}) {r['base']:.4f}   RISE {r['rise']:+.4f}")
        print(f"  companion keys, REPORTED AND NEVER CLASSIFYING: "
              f"gate_ff {r['gate_ff']}, gate_ff_value {r['value']}, "
              f"gate_ff_unset {r['unset']}")
        print(f"  terminal (it={r['term_it']}): gate_ff "
              f"{r['term_gate_ff']}, value {r['term_value']}, unset "
              f"{r['term_unset']}  => clause 7 signature {sig}")
        print(f"     {TERMINAL[sig]}")
        print(f"  => {k}: {READING[k]}")
        if k == "PASS-LATE":
            print(f"     S1 band at it={r['it']} was {band} — reported "
                  f"as mechanism evidence, NOT as the arm's outcome.")
            if band == "F0":
                print("     §A4C2.2: an F0 S1 surface with a later "
                      "criterion pass is evidence AGAINST clause 8's "
                      "basin\n     mechanism (the circuit formed while "
                      "the basin was present), so clause 8's "
                      "attribution\n     is VOIDED for this row while "
                      "its recipe pass stands.")
        print()

    if not cls:
        raise SystemExit("no classifying rows: every jsonl given was the "
                         "no-bar pilot (§A4C.1 excludes it from the arm "
                         "class).")
    order = ["F0", "F1", "F2", "PASS-LATE", "PASS"]
    arm = max(cls, key=order.index)
    print(f"ARM CLASSIFICATION (max over {len(cls)} classifying rows, "
          f"§A4C.1): {arm}   [{', '.join(cls)}]"
          + (f"   (pilot, excluded: {', '.join(pil)})" if pil else ""))
    print(f"  {READING[arm]}")
    if len(set(cls)) > 1:
        print("  SPLIT ARM: the classification is the MAX over rows, so "
              "clause 6 (the lever closes) requires EVERY row to be F0; "
              "the\n  per-row classes above are reported with it, and a "
              "1/2 CRITERION split still triggers §A4.7 clause 4's "
              "third seed\n  independently of this trajectory key.")


if __name__ == "__main__":
    main()
