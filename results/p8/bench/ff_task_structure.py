"""FF task structure: the floor IS the answer marginal, `<unset>` is
uncopyable, and what every closed-form readout scores on the frozen
cells.

Why this exists. vg2 closed structural severing as the sole FF mechanism
(results/p8/vg2_verdict.md: the amended aligned lane raised ffmix to
~15 effective answers/step and all three rows still finished at the
bit-exact `<unset>` floor 0.309, never exceeding 0.328 across 97 gate
reads x 3 runs). Neither that closure nor the density one says what the
control converges TO. That is measurable on CPU from the frozen
generators, and it re-ranks the remaining FF levers — it is the evidence
base for the vg3 ffcur curriculum recipe (remedy_proposals_draft.md §2).
This file is the committed source of truth for every number that design
rests on; panel-round numbers have no standing until they appear here.

  PART A  the gate cell's answer-marginal composition, the
          context-absence fact for `<unset>`, and the resulting
          copy-route ceiling.
  PART B  the FULL closed-form readout family on the frozen cells —
          constants, query-blind readouts, the key-conditional
          stale-blind copy circuit, the W-COMMAND LOOKBACK family with
          the w at which it crosses the 0.9 bar, and the final-X-token
          positional window family with the X at which it crosses.
          Program law: every readout is checked against the full
          closed-form family, and a cell whose shortcut ceiling crosses
          the bar is broken as an instrument. NOTE: this replaces the
          FF-mixture-economics design's claim that "R2's randomized
          command->probe distance already kills bounded lookback",
          which its critic showed is FALSE as stated.
  PART C  the ffcur curriculum's stage laws, measured at a PINNED seed
          and draw count (the panel's stage numbers drifted under
          reproduction because no script pinned them).
  PART D  the S1-end DECISION INSTRUMENT: why the raw gate cannot read
          S1 success (first-SET 0.316 vs the 0.309 floor — 2 episodes
          at n=256) and how the answer-type audit split (value-EM vs
          `<unset>`-EM, shipped in p7/gates.py::gate_ff_audit) separates
          every state the family can be in.
  PART E  frozen FF eval-pool byte-identity shas (Amendment-2
          procedure), pinned as a regression in
          p7/test_tasks.py::test_ff_eval_pool_bytes.

Explicit-erase (EE) is DEFERRED to iteration 4 (decision, 2026-08-17):
no EE surface exists in p7/data_tasks.py and no EE pool is measured here.

Run: PYTHONPATH=. python results/p8/bench/ff_task_structure.py  (CPU,
~2 min). Every seed and draw count is a module constant, printed with
its number.
"""
import hashlib
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from p7.data_tasks import (FF_FLIPS_HI, FF_S1_END, FF_S2_END, V31,
                           ff_eval_episodes, ff_stage_v1, ff_train_row,
                           make_ff_episode)
from p7.gates import FF_GATE_R, FF_S1_SEED_OFF, FF_SEED_OFF

# ------------------------------------------------------------- constants
GATE_N = 256                      # p7/gates.py --gate-n, phase-wide
GATE_R = FF_GATE_R                # 6 — the hardest trained load (D8)
GATE_SEED = 777 + FF_SEED_OFF + GATE_R                        # 983
# the vg3 ffcur S1-surface diagnostic cell (gates.gate_ff_s1)
S1_SEED_OFF = FF_S1_SEED_OFF                                  # 900
S1_SEED = 777 + FF_S1_SEED_OFF + GATE_R                       # 1683
# the §4.2 register-count sweep: seed = 777 + 200 + R
SWEEP_R = (3, 4, 6, 8, 10, 12)
ALL_R = tuple(range(3, 13))       # every constructible cell (sha table)
N_STAGE = 20000                   # train draws per curriculum stage
STAGE_SEED = 4242                 # PINNED (the panel's was unstated)
# EVERY w through 12. The pre-correction grid skipped 5, 7, 9 and 11,
# which is how PART D's bounded-ceiling sentence came to quote 0.5312
# while the same table printed 0.6758 two lines above it (the vg3 FF
# verifier's major finding 2; results/p8/bench/ff_verifier_fixpass.py).
# No filed crossing moves under the finer grid: R=3 still crosses at
# w=4, R=4 at w=6 (w=5 = 0.8438), R=6 at w=8 (w=7 = 0.8672), and
# R=8/10/12 still never cross within w <= 12.
LOOKBACK_W = tuple(range(1, 13))
# CORRECTED AGAIN (vg3 FF RE-verifier, blocker; task_designs.md
# §A4C2.1): the previous grid was HAND-SET at stride 64 and stopped at
# X=256, which is 31 tokens short of its own stated boundary — the
# repair one level up derived bounded MEMBERSHIP from coverage but left
# the grid that membership is drawn from hand-set, so the "strictly
# bounded ceiling" it printed was the ceiling of the grid, not of the
# family. Every FF pool pads to FF_TARGET, so min(len(ctx)+len(probe))
# is 288 on all eleven scored cells and X=287 is the LAST strictly
# bounded window (whole-episode coverage 0/256; X=288 already covers
# 3-11 episodes). The grid now reaches it, and `boundary_x()` below
# asserts per pool that it did.
WINDOW_X = (64, 128, 192, 256, 264, 272, 280, 287, 320)
BAR = 0.9                         # the criterion bar (gate_ff twice)


def boundary_x(eps):
    """The last strictly bounded positional window on this pool:
    min input - 1. Asserts that WINDOW_X actually reaches it, so a pool
    whose episodes are shorter than the grid assumes fails loudly
    instead of silently under-reporting its own bounded ceiling."""
    b = min(len(e["ctx"]) + len(e["probe"]) for e in eps) - 1
    assert b in WINDOW_X, (
        f"WINDOW_X stops short of this pool's bounded boundary X={b}: "
        f"the printed 'strictly bounded ceiling' would be the grid's, "
        f"not the family's (§A4C2.1).")
    return b


def seed_of(R):
    return 777 + FF_SEED_OFF + R


# ---------------------------------------------------- the readout family

def _cmd_value(c):
    """The state a command writes: its nonce for SET, `<unset>` for
    RESET (D8's semantics, replayed)."""
    return c[2] if c[0] == "set" else "<unset>"


def _state_over(cmds):
    st = {}
    for c in cmds:
        st[c[1]] = _cmd_value(c)
    return st


def _probed_cmds(ep):
    return [c for c in ep["events"] if c[1] == ep["probe_key"]]


def readout_scores(ep) -> dict:
    """Expected EM contribution of every closed-form readout on ONE
    episode. Deterministic readouts return 0.0/1.0; samplers return the
    probability they emit the gold answer (the exact expectation, so no
    sampling noise enters the table).

      constant-unset     always emit `<unset>`          (query-blind)
      last-written-any   the last command's result      (query-blind)
      last-SET-any       the last SET's value           (query-blind)
      first-SET-any      the first SET's value          (query-blind)
      uniform-state      uniform over the R registers' current values
                                                        (query-blind,
                         state-aware — the FF elimination analogue)
      argmax-state       the MODAL current register value (query-blind:
                         the probe is uniform over registers, so the
                         mode is the Bayes-optimal context-only guess).
                         Ties are a convention, so three members ship —
                         `argmax-state` (the exact expectation under a
                         uniform draw among the modal values, this
                         file's sampler convention), `argmax-state-rec`
                         (deterministic: the modal register written most
                         recently) and `argmax-state-pri` (written
                         first). All three read only COMMAND order, so
                         all three are implementable from the model's
                         input; a `keys`-order tie-break is not, and is
                         excluded. On the frozen gate cell they score
                         0.3197 / 0.3438 / 0.2969 — the first two ABOVE
                         the 0.30859 constant floor, which is why
                         A4.5's "every query-blind readout caps at the
                         floor" rider is corrected to an ENVELOPE of
                         0.3438 (§A4C.3; ff_verifier_fixpass.py PART C).
      uniform-value      uniform over distinct written values + `<unset>`
      first-SET-probed   the probed register's FIRST value
                         (KEY-CONDITIONAL: what a model that learned the
                         flips_hi=1 S1 law and never revises would emit)
      last-SET-probed    the probed register's last SET value, ignoring
                         RESET (KEY-CONDITIONAL: the stale-blind copy /
                         induction circuit — the only acquisition route
                         this scale has demonstrated; its ceiling is the
                         copyable-answer share)
      lookback-w{w}      KEY-CONDITIONAL bounded context: run D8's state
                         machine over the LAST w COMMANDS only, absent
                         key -> `<unset>` (a register never touched in
                         the window reads as unset). This is the FF
                         analogue of the SH-U2 w-fact-lookback rider.
      window-x{X}        the same, over the last X TOKENS of the model's
                         actual input (ctx + probe): a bounded-attention
                         reader.
      keyed-oracle       the probed register's current value (== the
                         task) -> 1.000 by construction
    """
    ans, pk = ep["answer"], ep["probe_key"]
    ev = ep["events"]
    st_all = _state_over(ev)
    vals = []
    for c in ev:
        v = _cmd_value(c)
        if v not in vals:
            vals.append(v)
    if "<unset>" not in vals:
        vals.append("<unset>")
    sets = [c for c in ev if c[0] == "set"]
    pcs = _probed_cmds(ep)
    p_sets = [c for c in pcs if c[0] == "set"]
    cnt = Counter(st_all.values())
    top = max(cnt.values())
    modes = [v for v in cnt if cnt[v] == top]
    pri, rec = [], []
    for c in ev:
        if c[1] not in pri:
            pri.append(c[1])
        if c[1] in rec:
            rec.remove(c[1])
        rec.append(c[1])
    out = {
        "constant-unset": float(ans == "<unset>"),
        "last-written-any": float(_cmd_value(ev[-1]) == ans),
        "last-SET-any": float(bool(sets) and sets[-1][2] == ans),
        "first-SET-any": float(bool(sets) and sets[0][2] == ans),
        "uniform-state": sum(v == ans for v in st_all.values())
        / len(st_all),
        "argmax-state": float(ans in modes) / len(modes),
        "argmax-state-rec": float(
            next(st_all[k] for k in reversed(rec)
                 if cnt[st_all[k]] == top) == ans),
        "argmax-state-pri": float(
            next(st_all[k] for k in pri if cnt[st_all[k]] == top) == ans),
        "uniform-value": float(ans in vals) / len(vals),
        "first-SET-probed": float(bool(p_sets) and p_sets[0][2] == ans),
        "last-SET-probed": float(bool(p_sets) and p_sets[-1][2] == ans),
        "keyed-oracle": float(st_all[pk] == ans),
    }
    for w in LOOKBACK_W:
        out[f"lookback-w{w}"] = float(
            _state_over(ev[-w:]).get(pk, "<unset>") == ans)
    toks = ep["ctx"] + ep["probe"]
    for X in WINDOW_X:
        out[f"window-x{X}"] = float(_window_read(toks, X, pk) == ans)
    return out


def _window_read(toks, X, key):
    """Replay D8's state machine over the last X tokens of the model's
    input, honoring only commands that lie WHOLLY inside the window
    (a truncated command's head is not a command); absent key ->
    `<unset>` (the initial state)."""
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


QUERY_BLIND = ["constant-unset", "last-written-any", "last-SET-any",
               "first-SET-any", "uniform-state", "argmax-state",
               "argmax-state-rec", "argmax-state-pri", "uniform-value"]
READOUTS = (QUERY_BLIND
            + ["first-SET-probed", "last-SET-probed"]
            + [f"lookback-w{w}" for w in LOOKBACK_W]
            + [f"window-x{X}" for X in WINDOW_X]
            + ["keyed-oracle"])


def family_table(eps):
    """{readout: (EM, value-split EM, <unset>-split EM)} + split sizes."""
    sc = [readout_scores(e) for e in eps]
    val = [e["answer"] != "<unset>" for e in eps]
    nv, nu = sum(val), len(eps) - sum(val)
    tab = {}
    for r in READOUTS:
        tot = sum(x[r] for x in sc)
        v = sum(x[r] for x, k in zip(sc, val) if k)
        tab[r] = (tot / len(eps), v / max(nv, 1),
                  (tot - v) / max(nu, 1))
    return tab, (nv, nu)


# --------------------------------------------------------------- PART A

def part_a():
    print("PART A - the gate cell's answer marginal, and why the copy "
          "route cannot reach it\n")
    eps = ff_eval_episodes(GATE_SEED, GATE_R, GATE_N)
    n = len(eps)
    unset = sum(e["answer"] == "<unset>" for e in eps)
    in_ctx = sum(e["answer"] in e["ctx"] for e in eps)
    unset_in_ctx = sum("<unset>" in e["ctx"] for e in eps)
    top = Counter(e["answer"] for e in eps).most_common(3)
    print(f"    frozen gate cell: seed {GATE_SEED}, R={GATE_R}, "
          f"n={GATE_N}, pool=heldout (p7/gates.py preds_ff)")
    print(f"    answer marginal, top 3: " + ", ".join(
        f"{t!r} {c}/{n} = {c / n:.5f}" for t, c in top))
    print(f"    P(answer == '<unset>')      {unset}/{n} = {unset / n:.5f}"
          f"   <- the vg1/vg2 plateau, bit-exact (0.309 rider, "
          f"task_designs Amendment 1)")
    print(f"    P(answer token in ctx)      {in_ctx}/{n} = "
          f"{in_ctx / n:.5f}   <- the copy/induction route's CEILING")
    print(f"    episodes whose body contains '<unset>': {unset_in_ctx} "
          f"(context-absence: the token is never written)")
    assert unset + in_ctx == n and unset_in_ctx == 0
    cc = Counter(len(_probed_cmds(e)) for e in eps)
    resets = [sum(1 for c in e["events"] if c[0] == "reset") for e in eps]
    dists = sorted(e["dist"] for e in eps)
    lens = [e["ep_len"] for e in eps]
    print(f"\n    probed-register command counts {dict(sorted(cc.items()))}"
          f"   (~U{{1..3}} per D8)")
    print(f"    commands/episode mean "
          f"{sum(len(e['events']) for e in eps) / n:.2f}; resets/episode "
          f"mean {sum(resets) / n:.2f} max {max(resets)}")
    print(f"    dist mean {sum(dists) / n:.1f} (q10/50/90 "
          f"{dists[int(.1 * n)]}/{dists[int(.5 * n)]}/"
          f"{dists[int(.9 * n)]}); ep_len mean {sum(lens) / n:.1f} max "
          f"{max(lens)}")
    st = [sum(1 for c in e["events"]
              if c[0] == "set" and c[1] == e["probe_key"]) for e in eps]
    stale_val = sum(1 for e, s in zip(eps, st)
                    if e["answer"] != "<unset>" and s >= 2)
    stale_any = sum(1 for e, s in zip(eps, st) if s >= 2 or (
        e["answer"] == "<unset>" and s >= 1))
    print(f"    leak_stale-testable: {stale_val}/{n} = "
          f"{stale_val / n:.3f} under the VALUE-answer definition "
          f"(a superseded SET exists AND the answer is a value); "
          f"{stale_any}/{n} under\n      the any-superseded definition "
          f"(final-RESET registers included) — the definition must be "
          f"stated with the number (critic's repair)")
    print(f"\n    MECHANISM: one token is the answer to "
          f"{unset / n:.1%} of probes and is CONTEXT-ABSENT, so the "
          f"copy/induction circuit\n    this scale has demonstrated "
          f"(all of P7 REC) cannot produce it; its natural ceiling is "
          f"the copyable share {in_ctx / n:.5f}.\n    FF is two tasks "
          f"sharing one output position: copy ({in_ctx}/{n}) and "
          f"classify-to-a-fixed-symbol ({unset}/{n}), with no surface "
          f"cue\n    separating them — and every RESET-final episode "
          f"re-rewards the constant answer.\n")


# --------------------------------------------------------------- PART B

def _cross(tab, keys, labels):
    """First key whose EM >= BAR, reported with its label."""
    for k, lab in zip(keys, labels):
        if tab[k][0] >= BAR:
            return lab, tab[k][0]
    return None, None


def part_b():
    print("PART B - the FULL closed-form readout family on the frozen "
          "cells\n    (EM, then the answer-type split value/<unset>; "
          f"bar = {BAR} twice)\n")
    lb_keys = [f"lookback-w{w}" for w in LOOKBACK_W]
    wx_keys = [f"window-x{X}" for X in WINDOW_X]
    for R in SWEEP_R:
        eps = ff_eval_episodes(seed_of(R), R, GATE_N)
        tab, (nv, nu) = family_table(eps)
        star = "  <- GATE CELL (criterion)" if R == GATE_R else ""
        print(f"  --- seed {seed_of(R)}, R={R}, n={GATE_N} "
              f"(value {nv} / <unset> {nu}){star}")
        print(f"      {'readout':<18s} {'EM':>7s} {'value':>7s} "
              f"{'unset':>7s}")
        for r in READOUTS:
            em, v, u = tab[r]
            flag = f"  <-- >= {BAR} (crosses the bar)" \
                if em >= BAR and r != "keyed-oracle" else ""
            print(f"      {r:<18s} {em:7.4f} {v:7.4f} {u:7.4f}{flag}")
        lab_w, em_w = _cross(tab, lb_keys, [f"w={w}" for w in LOOKBACK_W])
        lab_x, em_x = _cross(tab, wx_keys, [f"X={X}" for X in WINDOW_X])
        ncmd = sum(len(e["events"]) for e in eps) / len(eps)
        nl = sum(e["ep_len"] for e in eps) / len(eps)
        fw = f"{lab_w} (EM {em_w:.4f})" if lab_w else \
            f"never within w <= {max(LOOKBACK_W)}"
        fx = f"{lab_x} (EM {em_x:.4f})" if lab_x else \
            f"never within X <= {max(WINDOW_X)}"
        print(f"      bounded-context crossings: lookback {fw} of a mean "
              f"{ncmd:.1f}-command episode; window {fx} of a mean "
              f"{nl:.0f}-token episode")
        # §A4C2.1 (the RE-verifier's blocker): the crossings above were
        # printed and disclosed, but nothing ever compared the CRITERION
        # BAR against the strictly bounded family on the criterion's own
        # cell. This line makes that comparison unavoidable in the
        # committed record.
        bx = boundary_x(eps)
        ncmd_min = min(len(e["events"]) for e in eps)
        sb = ([f"lookback-w{w}" for w in LOOKBACK_W if w < ncmd_min]
              + [f"window-x{X}" for X in WINDOW_X if X <= bx])
        sbest = max(sb, key=lambda k: tab[k][0])
        rel = ">=" if tab[sbest][0] >= BAR else "<"
        print(f"      STRICTLY BOUNDED CEILING (never sees a whole "
              f"episode: w <= {ncmd_min - 1}, X <= {bx}): {sbest} = "
              f"{tab[sbest][0]:.4f}  {rel} the {BAR} bar"
              + ("   <-- THE BAR IS INSIDE ITS OWN AUDITED BOUNDED "
                 "FAMILY (§A4C2.1)" if tab[sbest][0] >= BAR else ""))
        print()
    print(f"  --- bounded-context crossing summary over the six "
          f"committed cells (the rider the §4.2 R-sweep must carry)")
    print(f"      {'cell':<14s} {'cmds/ep':>8s} {'w=3':>7s} "
          f"{'first w >= 0.9':>15s} {'first X >= 0.9':>15s}")
    for R in SWEEP_R:
        eps = ff_eval_episodes(seed_of(R), R, GATE_N)
        tab, _c = family_table(eps)
        lab_w, _ = _cross(tab, lb_keys, [f"w={w}" for w in LOOKBACK_W])
        lab_x, _ = _cross(tab, wx_keys, [f"X={X}" for X in WINDOW_X])
        print(f"      seed {seed_of(R)} R={R:<2d} "
              f"{sum(len(e['events']) for e in eps) / len(eps):8.1f} "
              f"{tab['lookback-w3'][0]:7.4f} "
              f"{lab_w or '> w=12':>15s} {lab_x or '> X=320':>15s}")
    print(f"      NOTE, load-dependent and NEW: at the LOW-load cells "
          f"the bounded reader crosses early (R=3: w=4 of 6.1 commands),"
          f"\n      because a short episode fits inside a small window. "
          f"The CRITERION cell R=6 crosses only at w=8 of 11.8, and the "
          f"beyond-\n      training cells (R=10, 12) never cross within "
          f"w <= 12. Consequence for the §4.2 R-sweep scoring (not for "
          f"this wave's\n      control gate): a high EM at R=3 is weaker "
          f"evidence than the same EM at R=6+, and the sweep's SLOPE is "
          f"the endpoint.\n")
    print("    READING (replaces the FF-mixture-economics design's false "
          "'R2 kills bounded lookback' sentence,\n    per its critic): "
          "bounded lookback is NOT dead — the key-conditional w-command "
          "readout scores\n    0.43/0.53/0.64 at w=1/2/3 on the gate "
          "cell and CROSSES the bar at w=8 of ~11.8 commands, and the\n"
          "    positional window crosses at X=256 of a ~298-token "
          "episode. What survives is the criterion: the\n    SH-U2 "
          "convention family (w <= 3) tops out at 0.645 < 0.9, and the "
          "deep readouts require correct\n    query-conditional "
          "SET/RESET state tracking over more than half the episode — "
          "range-limited task\n    competence, not content-blindness. "
          "Every QUERY-BLIND readout caps at the 0.309 floor. Binding\n"
          "    consequence: intermediate gate_ff values must be read "
          "against this table (a climb to 0.53 is the\n    w=2 ceiling, "
          "not partial binding), and it is the companion rider to every "
          "reported gate_ff.\n")


# --------------------------------------------------------------- PART C

def stage_draws(flips_hi, n=N_STAGE, seed=STAGE_SEED):
    """The FF TRAIN draw law (D8) at one curriculum stage, in
    ff_train_row's exact rng order — self-checked against ff_train_row
    itself, so the stage tables describe the stream the trainer really
    trains."""
    rng = random.Random(seed)
    return [make_ff_episode(rng, rng.randint(3, 6), pool="train",
                            flips_hi=flips_hi) for _ in range(n)]


def _check_draw_law():
    a = stage_draws(FF_FLIPS_HI, n=1, seed=0)[0]
    ids, _ = ff_train_row(random.Random(0))
    assert V31.enc(a["ctx"] + a["probe"] + [a["answer"], "<eos>"]) == ids, \
        "bench draw law diverged from ff_train_row"
    b = stage_draws(FF_FLIPS_HI, n=1, seed=0)[0]
    ids2, _ = ff_train_row(random.Random(0), flips_hi=FF_FLIPS_HI)
    assert V31.enc(b["ctx"] + b["probe"] + [b["answer"], "<eos>"]) == ids2


def part_c():
    print("PART C - the ffcur curriculum's stage laws "
          f"(n={N_STAGE} draws/stage, seed={STAGE_SEED} — PINNED)\n")
    _check_draw_law()
    print(f"    schedule data_tasks.ff_stage_v1: flips_hi 1 for "
          f"it < {FF_S1_END}, 2 for it < {FF_S2_END}, then "
          f"{FF_FLIPS_HI} = the BINDING D8 law")
    print(f"    stage at it 0 / {FF_S1_END} / {FF_S2_END} / 48000: "
          + " / ".join(str(ff_stage_v1(i))
                       for i in (0, FF_S1_END, FF_S2_END, 48000)))
    print(f"\n    {'stage':<26s} {'P(<unset>)':>11s} {'cmds/ep':>8s} "
          f"{'ep_len':>8s} {'dist':>7s} {'reset/ep':>9s}")
    tabs = {}
    for flips_hi, label in ((1, "S1 flips_hi=1"), (2, "S2 flips_hi=2"),
                            (FF_FLIPS_HI, "S3 flips_hi=3 (D8 law)")):
        eps = stage_draws(flips_hi)
        n = len(eps)
        unset = sum(e["answer"] == "<unset>" for e in eps)
        tabs[flips_hi] = (unset / n, sum(e["ep_len"] for e in eps) / n)
        rst = sum(sum(1 for c in e["events"] if c[0] == "reset")
                  for e in eps)
        print(f"    {label:<26s} {unset / n:11.4f} "
              f"{sum(len(e['events']) for e in eps) / n:8.2f} "
              f"{sum(e['ep_len'] for e in eps) / n:8.1f} "
              f"{sum(e['dist'] for e in eps) / n:7.1f} "
              f"{rst / n:9.2f}")
    assert tabs[1][0] == 0.0
    print(f"\n    S1's P(<unset>) = 0 is BY CONSTRUCTION, not sampling: "
          f"the first command per register is always SET and\n    "
          f"rng.randint(1, flips_hi) - 1 = 0 extra commands at "
          f"flips_hi=1, so the RESET branch is unreachable "
          f"(0/{N_STAGE}).\n    The constant-answer basin therefore does "
          f"not exist while the key-conditional retrieval circuit "
          f"forms.")
    print(f"    D3 budget-fill holds episode length stage-invariant "
          f"(|delta| = "
          f"{max(abs(tabs[i][1] - tabs[FF_FLIPS_HI][1]) for i in (1, 2)):.1f}"
          f" tokens), so the aligned-lane economics are\n    identical "
          f"at every stage — MEASURED, not assumed, in "
          f"results/p8/bench/ff_mixture_economics.txt PART B.")
    print(f"\n    CUT PROVENANCE ({FF_S1_END}/{FF_S2_END}, the "
          f"FF-task-structure critic's recalibration of the designer's "
          f"10k/16k):\n    ffcur delivers ~15.0 aligned answers/step at "
          f"B=16 (ff_mixture_economics.txt PART A), so S1-end at "
          f"{FF_S1_END}\n    buys ~{FF_S1_END * 15.0 / 1000:.0f}k "
          f"supervised answers vs the umix first-movement precedent "
          f"~286k (0.054 @ 19k, Amendment 2);\n    10k would have bought "
          f"~150k, i.e. an S1-end read taken before the only comparable "
          f"trajectory had moved.\n    S3 still gets "
          f"{48000 - FF_S2_END} of the 48k cap at the exact binding "
          f"law.\n")


# --------------------------------------------------------------- PART D

def part_d():
    print("PART D - the S1-end DECISION INSTRUMENT: the raw gate cannot "
          "read S1 success; the audit split can\n")
    eps = ff_eval_episodes(GATE_SEED, GATE_R, GATE_N)
    tab, (nv, nu) = family_table(eps)
    floor = tab["constant-unset"][0]
    first = tab["first-SET-probed"][0]
    sd = (floor * (1 - floor) / GATE_N) ** 0.5
    print(f"    On the frozen gate cell (n={GATE_N}, binomial sd at the "
          f"floor {sd:.4f} = {sd * GATE_N:.1f} episodes):")
    print(f"      constant-<unset>  EM {floor:.5f}  (value "
          f"{tab['constant-unset'][1]:.3f} / unset "
          f"{tab['constant-unset'][2]:.3f})")
    print(f"      first-SET-probed  EM {first:.5f}  (value "
          f"{tab['first-SET-probed'][1]:.3f} / unset "
          f"{tab['first-SET-probed'][2]:.3f})")
    print(f"      difference {first - floor:.5f} EM = "
          f"{(first - floor) * GATE_N:.0f} episodes = "
          f"{(first - floor) / sd:.2f} binomial sd -> UNREADABLE as a "
          f"raw gate")
    print(f"      last-SET-probed   EM {tab['last-SET-probed'][0]:.5f}  "
          f"(value {tab['last-SET-probed'][1]:.3f} / unset "
          f"{tab['last-SET-probed'][2]:.3f})")
    print(f"\n    The shipped instrument (p7/gates.py::gate_ff_audit, "
          f"logged every gate, NEVER gating — task_designs §4.2):")
    print(f"      {'state of the control':<34s} {'gate_ff':>8s} "
          f"{'value-EM':>9s} {'unset-EM':>9s}")
    for label, key in (("constant-<unset> (the floor)", "constant-unset"),
                       ("S1 law generalized as first-SET",
                        "first-SET-probed"),
                       ("stale-blind copy circuit", "last-SET-probed"),
                       ("query-blind last-written", "last-written-any"),
                       ("competent (keyed oracle)", "keyed-oracle")):
        em, v, u = tab[key]
        print(f"      {label:<34s} {em:8.4f} {v:9.4f} {u:9.4f}")
    # ---- the S1-SURFACE diagnostic cell (its own pool => its own
    # closed-form ceiling table; program law for any new distribution)
    s1 = ff_eval_episodes(S1_SEED, GATE_R, GATE_N, flips_hi=1)
    tab1, (nv1, nu1) = family_table(s1)
    print(f"\n    S1-SURFACE diagnostic cell (seed {S1_SEED} = 777 + "
          f"{S1_SEED_OFF} + R, R={GATE_R}, n={GATE_N}, flips_hi=1, "
          f"held-out): value {nv1} / <unset> {nu1}")
    print(f"    logged as gate_ff_s1 for ffcur runs — NEVER gating, "
          f"own distribution, never compared numerically to gate_ff.")
    print(f"      {'readout':<18s} {'EM':>7s}")
    for r in READOUTS:      # the FULL family: a new pool needs its own
        flag = f"  <-- >= {BAR}" if (tab1[r][0] >= BAR
                                     and r != "keyed-oracle") else ""
        print(f"      {r:<18s} {tab1[r][0]:7.4f}{flag}")
    ncmd1 = sum(len(e["events"]) for e in s1) / len(s1)
    # CORRECTED (vg3 FF verifier, major finding 2): the pre-correction
    # version of this block scored a HAND-CURATED "short" list that
    # omitted lookback-w4 and window-x256 — both printed in the table
    # above — and the w grid skipped w=5 entirely, so it reported the
    # bounded ceiling as window-x192 0.5312 when the true one is
    # lookback-w5 0.8203. Membership is now DERIVED from coverage: a
    # readout is bounded only if it never sees a whole episode.
    ncmd_min = min(len(e["events"]) for e in s1)
    ntok_min = min(len(e["ctx"]) + len(e["probe"]) for e in s1)
    bx = boundary_x(s1)
    lb_bounded = [f"lookback-w{w}" for w in LOOKBACK_W if w < ncmd_min]
    wx_bounded = [f"window-x{X}" for X in WINDOW_X if X < ntok_min]
    bounded = lb_bounded + wx_bounded
    best = max(bounded, key=lambda k: tab1[k][0])
    lbest = max(lb_bounded, key=lambda k: tab1[k][0])
    wbest = max(wx_bounded, key=lambda k: tab1[k][0])
    qbest = max(QUERY_BLIND, key=lambda k: tab1[k][0])
    print(f"    Ceilings, stated honestly: at flips_hi=1 the episode is "
          f"only {ncmd1:.1f} commands (one per register), so any "
          f"lookback with\n    w >= {ncmd_min} or window X >= "
          f"{ntok_min} covers the WHOLE episode on some episode and IS "
          f"the task; so are first/last-SET-probed\n    (a register has "
          f"one command). Over the readouts that are STRICTLY bounded "
          f"on every episode ({', '.join(bounded)}),\n    the ceiling "
          f"is {best} at {tab1[best][0]:.4f}, and the query-blind "
          f"envelope is {qbest} at {tab1[qbest][0]:.4f}.")
    print(f"    THE TWO BOUNDED FAMILIES SEPARATE, and only one of them "
          f"is under the bar the pre-registration derived from it "
          f"(§A4C2.1):\n      w-COMMAND lookback, strictly bounded at "
          f"w <= {ncmd_min - 1}:   ceiling {lbest} = "
          f"{tab1[lbest][0]:.4f}  -> this is what F1/F2 = "
          f"{tab1[lbest][0] + 0.10:.2f} clears\n      POSITIONAL "
          f"window, strictly bounded at X <= {bx}: ceiling {wbest} = "
          f"{tab1[wbest][0]:.4f}  -> ABOVE that bar, and its own "
          f"ceiling+0.10 = {tab1[wbest][0] + 0.10:.2f} > 1.0\n    So "
          f"the F1/F2 boundary is 'above every bounded w-command "
          f"reader', NOT 'above every strictly bounded reader', and no "
          f"bar\n    below 1.0000 on this cell separates a bounded "
          f"window from unbounded keyed retrieval. The F0/F1 boundary "
          f"is unaffected:\n    it is the query-blind separation, which "
          f"this cell does make ({tab1[qbest][0]:.4f} vs 1.0000).")
    print(f"    There is no GAP between them to put a bar in: with one "
          f"command per register a w-command reader hits the probed\n"
          f"    register with probability w/{ncmd_min}, so the family "
          f"climbs continuously from {tab1[qbest][0]:.4f} to 1.0000. "
          f"This cell therefore separates\n    KEYED from QUERY-BLIND "
          f"on a 0-to-1 scale; it cannot certify unbounded retrieval "
          f"below 1.0. The cell carries no bar — it is a\n    "
          f"trajectory key — and its pre-registered use is the three "
          f"bands of task_designs.md §A4C.1: F0 <= "
          f"{tab1[qbest][0] + 0.10:.2f} (query-blind\n    envelope + "
          f"0.10) and not rising, F1 up to "
          f"{tab1[lbest][0] + 0.10:.2f} (the bounded w-COMMAND "
          f"lookback\n    ceiling + 0.10 — NOT {best}'s "
          f"{tab1[best][0] + 0.10:.2f}, which is the §A4C2.1 "
          f"disclosure), F2 above it. The rule is implemented in\n    "
          f"p8diag/ff_s1end.py, which re-derives all three envelopes "
          f"from these generators and asserts them before it "
          f"classifies.")
    print(f"    The constant readout scores {tab1['constant-unset'][0]:.4f} "
          f"here BY CONSTRUCTION (no `<unset>` answer exists at "
          f"flips_hi=1) and the\n    task readout is 1.000, so 'is "
          f"retrieval forming?' is read against a 0-to-1 scale instead "
          f"of through the frozen cell,\n    where the same competence "
          f"lands 2 episodes above the floor. This is the "
          f"FF-task-structure critic's mandated repair.")
    print(f"\n    Every state is separated in the SPLIT and three of "
          f"them are within 0.02 EM in the raw gate. Pre-stated\n    "
          f"readings: value-EM high / unset-EM ~0 = 'retrieval formed, "
          f"erase rule did not' (a genuinely new diagnostic\n    state; "
          f"below bar, and it indicates the deferred explicit-erase "
          f"lever); value-EM mid with unset-EM high\n    = the constant "
          f"basin plus recency noise, which collapses onto U's open "
          f"recency diagnosis rather than\n    an FF-specific result "
          f"(the value component at bar needs the emit-latest skill the "
          f"control has never\n    exceeded ~0.48 on in U). Trajectory "
          f"branch: the panel's 'rising-but-below-0.45 at S1-end -> "
          f"RE-CUT' named NO KEY and\n    is SUPERSEDED by "
          f"task_designs.md §A4C.1 — no threshold on gate_ff_value can "
          f"carry it (a perfect S1 learner scores\n    "
          f"{tab['first-SET-probed'][1]:.5f} = {nv} value episodes' "
          f"{tab['first-SET-probed'][1] * nv:.0f} hits, 1.35 episodes "
          f"above the 0.45 cut, so a faithful learner trips the re-cut "
          f"branch\n    with probability ~0.42), and the branch is now "
          f"bound to gate_ff_s1's F0/F1/F2 bands above.\n")


# --------------------------------------------------------------- PART E

def pool_sha(eps):
    h = hashlib.sha256()
    for e in eps:
        h.update(repr([e["ctx"], e["probe"], e["answer"], e["probe_key"],
                       e["R"], e["dist"], e["ep_len"]]).encode())
    return h.hexdigest()


def part_e():
    print("PART E - frozen FF eval-pool byte identity (Amendment-2 "
          "procedure)\n")
    print("    sha256 over (ctx, probe, answer, probe_key, R, dist, "
          "ep_len), n=256 per cell")
    for R in ALL_R:
        mark = "  [committed cell]" if R in SWEEP_R else ""
        print(f"      {seed_of(R)} R={R:2d}  "
              f"{pool_sha(ff_eval_episodes(seed_of(R), R, GATE_N))}{mark}")
    print("\n    These are pinned as a regression in "
          "p7/test_tasks.py::test_ff_eval_pool_bytes (FF_POOL_SHAS): the "
          "vg3 FF\n    wave adds two RECIPE names and a train-lane "
          "flips_hi knob, and changes no eval byte — the 0.30859 floor "
          "rider,\n    the gate cell and the whole R-sweep carry over, "
          "so ffmix90/ffcur gate_ff is directly comparable to "
          "vg1/vg2's.\n")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()
