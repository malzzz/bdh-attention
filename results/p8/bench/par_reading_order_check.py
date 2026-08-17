"""vg3 PAR re-verifier round (Amendment 5 correction 2): the reading
order's own structural claims, MACHINE-CHECKED.

Amendment 5 correction asserted three structural properties of the
corrected PAR reading order and none of them was ever executed:

  * that R3's criterion-side conjunct picks out a count-resolution
    ceiling (it is scoped "on some row of the wave" — and the wave
    contains the H1-blocked BDH pilot);
  * that R4's Arm-A branch list is "an exhaustive partition" of the
    Arm-A 0/2 outcomes;
  * that R8' classifies every non-zero `gate_par` read into exactly one
    of three bands.

This file executes all three, plus the two the re-verifier round adds
(the `gate_par_run` HIGH/middle/LOW reduction and the hand-off matrix).
Every predicate below is transcribed from the filed clause it names, and
each PART prints both the FILED form and the CORRECTED form so the defect
and its repair are visible in the same table.

  PART A  (BLOCKER, §A5C2.1) ROW SCOPE. R3's criterion-side conjunct,
          evaluated literally over every committed vg1 PAR row, and then
          again scoped to CONTROL rows. Unscoped it fires — and every
          firing pair is on `vg_par_bdh_pilot`, the row §A5.5 gives "no
          bar, no capability read" and §A5.10 gives no conclusion.
  PART B  (major, §A5C2.2) R4's Arm-A branch list as a partition. The
          filed list is checked cell by cell over the outcome grid: it
          has OVERLAPS (cells matching >= 2 cases) and a GAP (cells
          matching none). The corrected ordered list with its catch-all
          matches exactly one case in every cell.
  PART C  (minor, §A5C2.7) R8''s bands. Every attainable pair-sum pair
          (multiples of 1/256, n = 256 EM cells) is classified under the
          filed three-clause form and under the corrected single
          statistic S = max(pair sums). The filed form double-classifies
          S = 1.50 exactly, which is attainable (384/256).
  PART D  (major, §A5C2.4) the `gate_par_run` reduction. The filed text
          states no reduction over a row's gate reads or over the two
          Arm-B seeds; the corrected reduction is checked for
          exhaustiveness and disjointness, and the max-vs-median
          divergence is exhibited on the one trajectory that is actually
          measured (the bounded-window sweep of §A5C.1).
  PART E  (minor, §A5C2.8) the hand-off matrix. Every (Arm-A case x
          Arm-B branch) combination is enumerated; the filed levers admit
          a MUTUAL hand-off (each arm pointing at the other, no
          executable lever); the corrected precedence rule 4 leaves
          exactly one executable assignment in every combination.

Deterministic, CPU-only, no torch, no model. PART A reads the three
committed `results/p8/fleet/vg_par_*.jsonl`; everything else is closed
form over the clause text.

Run: PYTHONPATH=. python results/p8/bench/par_reading_order_check.py
(~2 s)
"""
import glob
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

FLEET = os.path.join(ROOT, "results", "p8", "fleet")
VG1_ROWS = ("vg_par_gpt_s0", "vg_par_gpt_s1", "vg_par_bdh_pilot")
# §A5.5: the pilot is a bdh row; the two gptrope rows are the vg1
# predecessors of vg3's CONTROL rows.  §A5C2.1 scopes every
# branch-selecting conjunct to control rows.
VG1_CONTROL = ("vg_par_gpt_s0", "vg_par_gpt_s1")
GATE_N = 256                      # EM denominator on every PAR cell


def rule(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# --------------------------------------------------------------- PART A

def gate_reads(tag):
    paths = sorted(glob.glob(os.path.join(FLEET, f"{tag}.*.jsonl")))
    assert len(paths) == 1, f"{tag}: {paths}"
    out = []
    for line in open(paths[0]):
        d = json.loads(line)
        if "gate_par" in d:
            out.append(d)
    return out


def pairmins(d):
    """(m78, m1516) — the §A5C.3 instrument definitions."""
    return (min(d["gate_par_k7"], d["gate_par_k8"]),
            min(d["gate_par_k15"], d["gate_par_k16"]))


def r3_criterion_side(rows):
    """§A5C.3 R3's criterion-side conjunct, transcribed literally:
    `m78` >= 0.9 at two consecutive gates while `m1516` <= 0.6.
    `rows` is the set of rows the conjunct is allowed to read."""
    fired = []
    for tag in rows:
        rs = gate_reads(tag)
        for a, b in zip(rs, rs[1:]):
            ma, mb = pairmins(a), pairmins(b)
            if ma[0] >= 0.9 and mb[0] >= 0.9 and ma[1] <= 0.6 \
                    and mb[1] <= 0.6:
                fired.append((tag, a["it"], b["it"], ma, mb))
    return fired


def part_a():
    rule("PART A (BLOCKER, §A5C2.1) - R3's criterion-side conjunct, "
         "unscoped vs CONTROL-scoped")
    print("\n  Per-row census of the conjunct's ingredients "
          "(97 gate reads each):\n")
    print(f"      {'row':<22s} {'reads':>6s} {'m78>=0.9':>9s} "
          f"{'consecutive pairs firing':>26s}")
    for tag in VG1_ROWS:
        rs = gate_reads(tag)
        hi = sum(1 for d in rs if pairmins(d)[0] >= 0.9)
        f = r3_criterion_side((tag,))
        print(f"      {tag:<22s} {len(rs):6d} {hi:9d} {len(f):26d}")

    unscoped = r3_criterion_side(VG1_ROWS)
    scoped = r3_criterion_side(VG1_CONTROL)
    print(f"\n  FILED (\"on some row of the wave\"): "
          f"{len(unscoped)} firing pairs.")
    for tag, it_a, it_b, ma, mb in unscoped:
        print(f"      {tag}  it {it_a} -> {it_b}   "
              f"m78 {ma[0]:.4f}/{mb[0]:.4f}   "
              f"m1516 {ma[1]:.4f}/{mb[1]:.4f}")
    print(f"\n  CORRECTED (§A5C2.1, control rows only): "
          f"{len(scoped)} firing pairs.")
    assert len(unscoped) > 0 and len(scoped) == 0
    src = sorted({t for t, *_ in unscoped})
    assert src == ["vg_par_bdh_pilot"]
    print(f"\n  Every firing pair under the filed scope comes from "
          f"{src[0]} - the row §A5.5 gives\n  \"no bar, no capability "
          f"read\" and §A5.10 gives no conclusion of any kind. Under "
          f"the filed text\n  that row alone can license R3's "
          f"eval-pool-CHANGING redesign; under §A5C2.1 it cannot "
          f"license\n  anything. THE H1 FORM IS THE RULE THIS CLOSES.")
    return unscoped, scoped


# --------------------------------------------------------------- PART B
# The Arm-A outcome is summarised by four statistics of one row's gate
# reads (§A5C2.2 names them once):
#   M34w    = max m34 over gates with it <= PAR_WARM_END
#   M34     = max m34 over ALL gates
#   MED34   = median m34 over the row's final four gate reads
#   M1516p  = max m1516 over gates with it >= PAR_RAMP_END
# M34w <= M34 always.

GRID_M = (0.00, 0.50, 0.55, 0.59, 0.60, 0.65, 0.80, 0.89, 0.90, 0.95,
          1.00)
GRID_P = (0.00, 0.50, 0.60, 0.70, 0.75, 0.76, 0.80, 0.90, 1.00)


def outcomes():
    for m34w, m34, med, p in itertools.product(GRID_M, GRID_M, GRID_M,
                                               GRID_P):
        if m34w <= m34:
            yield {"M34w": m34w, "M34": m34, "MED34": med, "M1516p": p}


# --- the FILED list, transcribed from §A5C.3 R4 ------------------------
def filed_cases(o):
    """Which of the filed (i)-(iv) match this outcome. The filed text:
      (i)   `m34` < 0.60 at every gate with `it` <= PAR_WARM_END
      (ii)  `m34` >= 0.9 at some gate AND median of final four < 0.8
      (iii) `m34` >= 0.9 at some gate AND median >= 0.8 AND
            `m1516` <= 0.75 at EVERY gate with `it` >= PAR_RAMP_END
      (iv)  `m34` >= 0.60 at some gate but never >= 0.9
    """
    hit = []
    if o["M34w"] < 0.60:
        hit.append("i")
    if o["M34"] >= 0.90 and o["MED34"] < 0.80:
        hit.append("ii")
    if o["M34"] >= 0.90 and o["MED34"] >= 0.80 and o["M1516p"] <= 0.75:
        hit.append("iii")
    if 0.60 <= o["M34"] < 0.90:
        hit.append("iv")
    return hit


# --- the CORRECTED list, transcribed from §A5C2.2 ----------------------
CORRECTED_ORDER = ("i", "ii", "iii", "iv", "v")


def corrected_case(o):
    """First match wins (disjoint by construction); (v) is the catch-all
    (exhaustive by construction). Note (i) now reads the WHOLE run."""
    if o["M34"] < 0.60:
        return "i"
    if o["M34"] >= 0.90 and o["MED34"] < 0.80:
        return "ii"
    if o["M34"] >= 0.90 and o["MED34"] >= 0.80 and o["M1516p"] <= 0.75:
        return "iii"
    if 0.60 <= o["M34"] < 0.90:
        return "iv"
    return "v"


def part_b():
    rule("PART B (major, §A5C2.2) - is R4's Arm-A branch list a "
         "partition?")
    cells = list(outcomes())
    gaps = [o for o in cells if len(filed_cases(o)) == 0]
    overlaps = [o for o in cells if len(filed_cases(o)) >= 2]
    print(f"\n  Outcome grid: {len(cells)} cells over "
          f"(M34w <= M34, MED34, M1516p).")
    print(f"  §A5C.3 claims: \"Every Arm-A 0/2 falls in exactly one "
          f"case.\"\n")
    print(f"      FILED list      cells matching 0 cases (GAP): "
          f"{len(gaps):6d}")
    print(f"      FILED list      cells matching >=2 (OVERLAP): "
          f"{len(overlaps):6d}")
    assert gaps and overlaps, "the filed list must fail both ways"

    def show(o):
        return (f"M34w={o['M34w']:.2f} M34={o['M34']:.2f} "
                f"MED34={o['MED34']:.2f} M1516p={o['M1516p']:.2f}")

    print(f"\n  A GAP witness (matches NO filed case) - the most "
          f"encouraging null Arm A can produce:")
    g = min(gaps, key=lambda o: (o["M34w"], -o["M1516p"]))
    print(f"      {show(g)}   filed={filed_cases(g)}   "
          f"corrected={corrected_case(g)}")
    print(f"      i.e. {{3,4}} acquired and held while {{15,16}} rose "
          f"above 0.75 post-ramp, and the row is still 0/2.")
    print(f"\n  An OVERLAP witness (matches (i) AND a case scoped to "
          f"the whole run):")
    ov = [o for o in overlaps if "i" in filed_cases(o)
          and "iii" in filed_cases(o)]
    assert ov
    w = min(ov, key=lambda o: (o["M34w"], o["M34"]))
    print(f"      {show(w)}   filed={filed_cases(w)}   "
          f"corrected={corrected_case(w)}")
    print(f"      (i) is scoped to warm gates only; (iii) is scoped to "
          f"the whole run, so a row that is flat")
    print(f"      through warm and moves during the ramp satisfies "
          f"BOTH - and (iii) forbids the lever (i) prescribes.")
    print(f"      §A5.3/R5's own exposure arithmetic (72k warm answers "
          f"vs the ~286k first-movement")
    print(f"      precedent) makes that the MODAL Arm-A trajectory, "
          f"not a corner case.")

    n_i_iii = len(ov)
    n_i_ii = len([o for o in overlaps if "i" in filed_cases(o)
                  and "ii" in filed_cases(o)])
    n_i_iv = len([o for o in overlaps if "i" in filed_cases(o)
                  and "iv" in filed_cases(o)])
    n_no_i = len([o for o in overlaps if "i" not in filed_cases(o)])
    print(f"\n      overlap breakdown:  (i)&(ii) {n_i_ii}   "
          f"(i)&(iii) {n_i_iii}   (i)&(iv) {n_i_iv}   "
          f"overlaps NOT involving (i): {n_no_i}")
    assert n_no_i == 0, "every filed overlap runs through case (i)"

    counts = {c: 0 for c in CORRECTED_ORDER}
    for o in cells:
        c = corrected_case(o)
        counts[c] += 1
    print(f"\n      CORRECTED list  cells matching exactly one case: "
          f"{len(cells):6d}  (0 gaps, 0 overlaps by construction:")
    print(f"                      ordered first-match + catch-all (v))")
    print(f"      corrected occupancy: "
          + "  ".join(f"({c}) {counts[c]}" for c in CORRECTED_ORDER))
    assert sum(counts.values()) == len(cells)
    assert counts["v"] > 0, "(v) must be reachable or it is decoration"
    # every gap cell must land in (v): (v) IS the gap, named.
    assert all(corrected_case(o) == "v" for o in gaps)
    print(f"\n      Every one of the {len(gaps)} filed-GAP cells lands "
          f"in corrected case (v). (v) is the gap, named -")
    print(f"      and §A5C2.2 files it as an OPEN limitation: no "
          f"pre-registered lever fires there.")
    return gaps, overlaps, counts


# --------------------------------------------------------------- PART C

def filed_r8(s78, s1516):
    """§A5C.5 R8', transcribed: '<= 1.20 on both pairs => constant';
    '>= 1.50 on either pair => genuine partial counting';
    '1.20-1.50 => unresolved'."""
    hit = []
    if s78 <= 1.20 and s1516 <= 1.20:
        hit.append("constant")
    if s78 >= 1.50 or s1516 >= 1.50:
        hit.append("counting")
    if any(1.20 <= s <= 1.50 for s in (s78, s1516)):
        hit.append("unresolved")
    return hit


def corrected_r8(s78, s1516):
    """§A5C2.7: one statistic, S = max(pair sums); 1.50 belongs to the
    counting band alone. Semantics of the filed bands preserved:
    '<= 1.20 on both' == S <= 1.20; '>= 1.50 on either' == S >= 1.50."""
    s = max(s78, s1516)
    if s >= 1.50:
        return "counting"
    if s > 1.20:
        return "unresolved"
    return "constant"


def part_c():
    rule("PART C (minor, §A5C2.7) - R8''s bands over every attainable "
         "pair sum")
    vals = [i / GATE_N for i in range(0, 2 * GATE_N + 1)]
    assert 1.50 in vals and 1.20 not in vals
    print(f"\n  Pair sums are sums of two EMs over n = {GATE_N}, so they "
          f"are multiples of 1/{GATE_N}:")
    print(f"      1.50 = {int(1.5 * GATE_N)}/{GATE_N} is ATTAINABLE; "
          f"1.20 = {1.2 * GATE_N:.1f}/{GATE_N} is not.")
    amb = [(a, b) for a in vals for b in vals
           if len(filed_r8(a, b)) != 1]
    double = [(a, b) for a, b in amb if len(filed_r8(a, b)) >= 2]
    none = [(a, b) for a, b in amb if len(filed_r8(a, b)) == 0]
    print(f"\n      FILED bands     ({len(vals)}^2 = {len(vals) ** 2} "
          f"cells): {len(double)} double-classified, "
          f"{len(none)} unclassified")
    assert double
    a, b = double[0]
    print(f"      witness: k7+k8 = {a:.4f}, k15+k16 = {b:.4f}  ->  "
          f"{filed_r8(a, b)}   (opposite readings)")
    bad = sum(1 for a2, b2 in double if max(a2, b2) == 1.50)
    print(f"      {bad} of the {len(double)} double-classified cells "
          f"sit at exactly max(pair sums) = 1.50.")
    labels = {"constant", "unresolved", "counting"}
    moved = 0
    for a2 in vals:
        for b2 in vals:
            got = corrected_r8(a2, b2)
            assert got in labels
            f = filed_r8(a2, b2)
            if len(f) == 1 and f[0] != got:
                moved += 1
    print(f"      cells where the filed bands were UNAMBIGUOUS and the "
          f"corrected statistic disagrees: {moved}")
    assert moved == 0, "the correction must close ambiguity, not move " \
                       "an unambiguous reading"
    print(f"\n      CORRECTED       every cell classified exactly once "
          f"(single statistic, half-open bands).")
    print(f"      S >= 1.50 counting | 1.20 < S < 1.50 unresolved | "
          f"S <= 1.20 constant")
    # the calibration points from §A5C.5's table must not move
    cal = {"gpt_s1 it=500": (0.988, 0.977, "constant"),
           "gpt_s1 it=11500": (1.074, 1.027, "constant"),
           "gpt_s1 it=22500": (1.047, 1.020, "constant"),
           "pilot rise it=44500": (1.398, 1.000, "unresolved"),
           "pilot acq it=45000": (1.949, 1.000, "counting"),
           "pilot recapture it=47999": (1.566, 1.000, "counting")}
    print(f"\n      the §A5C.5 calibration points, re-classified under "
          f"the corrected statistic:")
    for k, (s1, s2, want) in cal.items():
        got = corrected_r8(s1, s2)
        assert got == want, (k, got, want)
        print(f"        {k:<28s} S = {max(s1, s2):.3f}  ->  {got}")
    print(f"      All six unchanged: the correction closes the "
          f"boundary, it does not move a reading.")
    return double, none


# --------------------------------------------------------------- PART D

def reduction(g_seed0, g_seed1):
    """§A5C2.4: per row G = median of the final four `gate_par_run`
    reads; arm-level HIGH iff G >= 0.9 on BOTH Arm-B control seeds, LOW
    iff G <= 0.6 on both, MIDDLE otherwise."""
    if g_seed0 >= 0.9 and g_seed1 >= 0.9:
        return "HIGH"
    if g_seed0 <= 0.6 and g_seed1 <= 0.6:
        return "LOW"
    return "MIDDLE"


def part_d():
    rule("PART D (major, §A5C2.4) - the `gate_par_run` reduction")
    vals = [i / 100 for i in range(0, 101)]
    seen = {}
    for a in vals:
        for b in vals:
            seen[(a, b)] = reduction(a, b)
    labs = sorted(set(seen.values()))
    print(f"\n  Arm-level reduction over the two Arm-B control seeds: "
          f"{len(seen)} (G0, G1) cells, labels {labs}")
    print(f"      exactly one label per cell (total function): "
          f"{len(seen) == len(vals) ** 2}")
    for lab in labs:
        n = sum(1 for v in seen.values() if v == lab)
        print(f"        {lab:<7s} {n:6d} cells")
    assert reduction(0.95, 0.55) == "MIDDLE"
    print(f"\n      A SPLIT arm (0.95 / 0.55) reads MIDDLE -> raise "
          f"`running_frac`, the cheap lever;")
    print(f"      it does NOT read HIGH, so it cannot reach R3's "
          f"pool change. That is the point of the rule.")
    print(f"\n  Why the final-four MEDIAN and not max-over-gates: the "
          f"one trajectory that IS measured")
    print(f"  (§A5C.1's bounded-window sweep on the seed-1177 pool) "
          f"rises through training -")
    sweep = ((192, 0.6719), (256, 0.8398), (288, 0.8711),
             (320, 0.9297), (352, 0.9688))
    print(f"      " + "   ".join(f"w={w}: {v:.4f}" for w, v in sweep))
    print(f"      so a reader whose effective window grows crosses "
          f"0.9 late; max-over-gates lets ONE transient")
    print(f"      read at the bar license the most expensive branch "
          f"in the wave, and the median of the final")
    print(f"      four cannot. Both are reported; only the median "
          f"decides.")
    return seen


# --------------------------------------------------------------- PART E

ARM_A_LEVER = {"i": "double warm", "ii": "slow ramp",
               "iii": "HANDOFF->B", "iv": "slow ramp",
               "v": "none (amendment)"}
ARM_B_LEVER = {"R3": "pool change (deferred, prec.3)",
               "R3b": ["raise frac", "HANDOFF->A"],
               "MIDDLE": "raise frac",
               "LOW": ["raise frac", "HANDOFF->A"]}


def part_e():
    rule("PART E (minor, §A5C2.8) - the hand-off matrix")
    print("\n  Filed levers, enumerated over (Arm-A case x Arm-B "
          "branch). A cell DEADLOCKS when Arm A hands")
    print("  the family to Arm B while Arm B hands it to Arm A: no "
          "executable lever anywhere in the wave.\n")
    print(f"      {'Arm A':<6s} {'Arm B':<7s} {'Arm A lever':<17s} "
          f"{'Arm B lever (filed disjuncts)':<32s} {'filed':<9s} "
          f"corrected Arm B")
    dead_filed = dead_corr = 0
    for ca in CORRECTED_ORDER:
        for cb in ("R3", "R3b", "MIDDLE", "LOW"):
            la = ARM_A_LEVER[ca]
            lbs = ARM_B_LEVER[cb]
            lbs = lbs if isinstance(lbs, list) else [lbs]
            # FILED: Arm B may take either disjunct freely.
            filed_dead = (la == "HANDOFF->B" and "HANDOFF->A" in lbs)
            # CORRECTED precedence 4: a hand-off is not executable
            # against a hand-off; Arm B takes its within-mechanism
            # disjunct instead.
            lb_corr = ("raise frac"
                       if (la == "HANDOFF->B" and "HANDOFF->A" in lbs)
                       else lbs[0])
            corr_dead = (la == "HANDOFF->B" and lb_corr == "HANDOFF->A")
            dead_filed += filed_dead
            dead_corr += corr_dead
            print(f"      {ca:<6s} {cb:<7s} {la:<17s} "
                  f"{' / '.join(lbs):<32s} "
                  f"{'DEADLOCK' if filed_dead else 'ok':<9s} "
                  f"{'DEADLOCK' if corr_dead else lb_corr}")
    print(f"\n      filed: {dead_filed} deadlocking combinations; "
          f"corrected: {dead_corr}.")
    assert dead_filed > 0 and dead_corr == 0
    print(f"      The residual case §A5C2.8 files OPEN: Arm A in (iii) "
          f"with Arm B's `running_frac` ALREADY at")
    print(f"      0.75 has no within-mechanism lever left on either "
          f"arm; that outcome routes to §A5C2.2(v)'s")
    print(f"      amendment route and is disclosed, not papered over.")
    return dead_filed, dead_corr


if __name__ == "__main__":
    print(__doc__.split("Run:")[0].rstrip())
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()
    print("\n" + "=" * 78)
    print("ALL READING-ORDER CHECKS PASS")
    print("=" * 78)
