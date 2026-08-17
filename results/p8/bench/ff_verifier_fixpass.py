"""FF verifier fix pass: the four numeric findings, re-measured.

The vg3 FF adversarial verifier returned fix_required with five findings
against task_designs.md Amendment 4. Four of them are numeric, and this
file is the committed source of truth for the corrected numbers — the
verifier's own measurements have no standing here either, so every one
is re-derived from the frozen generators by an implementation written in
THIS file (the readout family, the window reader and the per-family
supervision accounting are NOT imported from
results/p8/bench/ff_task_structure.py or ff_mixture_economics.py).

  PART A  (blocker) the S1-END DECISION INSTRUMENT. Why no threshold on
          `gate_ff_value` can carry the curriculum arm's primary branch
          (a perfect S1 learner tops out 2 episodes above the filed 0.45
          cut), why 0.45 on the raw gate is a bounded-reader value, and
          the band table that replaces it on `gate_ff_s1`.
  PART B  (major) the S1-surface cell's TRUE bounded ceiling. A4.4's
          "the largest bounded readout is window-x192 at 0.5312" is
          contradicted by the committed bench's own printed table; the
          w grid there skips w=5. Full grid here, with the coverage
          count that says which readouts are strictly bounded on a
          6.0-command / ~296-token episode.
  PART C  (minor) the QUERY-BLIND ENVELOPE. A4.5's rider "every
          query-blind readout caps at the 0.309 floor" is false: the
          per-episode ARGMAX over register states is query-blind and
          beats it. Measured on the frozen gate cell and all six §4.2
          sweep cells, under three tie-break conventions (the readout is
          a family, not a single number).
  PART D  (minor) BATCH-MATCHED supervision economics. A4.7's
          contrasts-only clause compares `mix` at B=16 against `ffmix90`
          at B=64 and calls the ratio a supervision deficit. Per-family
          answers/step for mix / ffmix / ffmix90 at BOTH batches, so the
          mixture factor and the batch factor are separated.

Every seed and draw count is a module constant, printed with its number.
Deterministic and CPU-only.

Run: PYTHONPATH=. python results/p8/bench/ff_verifier_fixpass.py (~6 min)
"""
import math
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from p7.data_tasks import MIX_FRACS, MixedStreamer, ff_eval_episodes
from p7.gates import FF_GATE_R, FF_S1_SEED_OFF, FF_SEED_OFF

# ------------------------------------------------------------- constants
GATE_N = 256                        # p7/gates.py --gate-n, phase-wide
GATE_R = FF_GATE_R                  # 6 — the hardest trained load (D8)
GATE_SEED = 777 + FF_SEED_OFF + GATE_R                          # 983
S1_SEED = 777 + FF_S1_SEED_OFF + GATE_R                         # 1683
SWEEP_R = (3, 4, 6, 8, 10, 12)      # the §4.2 register-count sweep
W_GRID = tuple(range(1, 13))        # EVERY w (the committed grid skips 5)
X_GRID = tuple(range(32, 353, 32))  # every 32 tokens through 352
MARGIN = 0.10                       # the §A3C.2 bar margin, reused
T = 512
NB16, NB64 = 600, 300               # replay steps at B=16 / B=64
ECON_SEEDS = (7, 11)                # ff_mixture_economics.py's seeds
CAP = 48000
VG2_MAX_GATE_FF = 0.328             # max over 97x3 vg2 reads (A4.1)
FILED_CUT = 0.45                    # the clause-5 number under repair


# ------------------------------------------------ readouts (own impl.)

def cmd_value(c):
    """The state a command writes: its nonce for SET, `<unset>` for
    RESET (D8's semantics, replayed here rather than imported)."""
    return c[2] if c[0] == "set" else "<unset>"


def state_over(cmds):
    st = {}
    for c in cmds:
        st[c[1]] = cmd_value(c)
    return st


def window_read(toks, X, key):
    """D8's state machine over the last X tokens of the model's actual
    input (ctx+probe), honoring only commands wholly inside the
    window; absent key -> `<unset>`."""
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


def qb_family(ep):
    """QUERY-BLIND readouts: every member ignores the probe key.

    argmax-state is the member A4.5's committed table omits. It emits
    the MODAL current register value — legal because the probe is
    uniform over registers, so the modal state is the Bayes-optimal
    context-only guess. Ties are a convention, not a fact, so all three
    admissible ones are reported:
      -unif  expectation under a uniform draw among the modal values
             (this family's convention for samplers)
      -rec   deterministic, the modal register written MOST RECENTLY
      -pri   deterministic, the modal register written FIRST

    ADMISSIBILITY, checked by this filing rather than inherited: a
    readout is a shortcut ceiling only if a model could implement it
    from its OWN INPUT. The three above use command order, which is on
    the surface. A fourth tie-break — first register in the episode's
    `keys` list — is EXCLUDED even though it scores 0.3359 on the
    frozen gate cell: `keys` is the rng.sample order, the command
    stream is a weighted merge of it, and that order is not recoverable
    from the tokens. It is an artifact of the episode dict, not a
    circuit a model can have. (The verifier's finding quoted 0.3307 for
    "the argmax"; no tie convention reproduces that number here. The
    finding stands on the admissible members: -rec scores 0.3438.)
    """
    ans, ev = ep["answer"], ep["events"]
    st = state_over(ev)
    sets = [c for c in ev if c[0] == "set"]
    vals = []
    for c in ev:
        if cmd_value(c) not in vals:
            vals.append(cmd_value(c))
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
    out = {
        "constant-unset": float(ans == "<unset>"),
        "last-written-any": float(cmd_value(ev[-1]) == ans),
        "last-SET-any": float(bool(sets) and sets[-1][2] == ans),
        "first-SET-any": float(bool(sets) and sets[0][2] == ans),
        "uniform-state": sum(v == ans for v in st.values()) / len(st),
        "uniform-value": float(ans in vals) / len(vals),
        "argmax-state-unif": float(ans in modes) / len(modes),
    }
    for tag, order in (("rec", list(reversed(rec))), ("pri", pri)):
        pick = next(st[k] for k in order if cnt[st[k]] == top)
        out[f"argmax-state-{tag}"] = float(pick == ans)
    out["argmax-state-KEYS-inadmissible"] = float(
        next(st[k] for k in ep["keys"] if cnt[st[k]] == top) == ans)
    return out


QB_NAMES = ("constant-unset", "last-written-any", "last-SET-any",
            "first-SET-any", "uniform-state", "uniform-value",
            "argmax-state-unif", "argmax-state-rec", "argmax-state-pri")
QB_SHORT = {"constant-unset": "const", "last-written-any": "lastWrit",
            "last-SET-any": "lastSET", "first-SET-any": "firstSET",
            "uniform-state": "unifState", "uniform-value": "unifValue",
            "argmax-state-unif": "amx-unif",
            "argmax-state-rec": "amx-rec",
            "argmax-state-pri": "amx-pri"}


def keyed_family(ep):
    """KEY-CONDITIONAL readouts: bounded lookbacks (last w COMMANDS),
    bounded positional windows (last X TOKENS of ctx+probe), and the
    two unbounded probed-register rules."""
    ans, pk, ev = ep["answer"], ep["probe_key"], ep["events"]
    pcs = [c for c in ev if c[1] == pk]
    ps = [c for c in pcs if c[0] == "set"]
    out = {"first-SET-probed": float(bool(ps) and ps[0][2] == ans),
           "last-SET-probed": float(bool(ps) and ps[-1][2] == ans),
           "keyed-oracle": float(state_over(ev)[pk] == ans)}
    for w in W_GRID:
        out[f"lookback-w{w}"] = float(
            state_over(ev[-w:]).get(pk, "<unset>") == ans)
    toks = ep["ctx"] + ep["probe"]
    for X in X_GRID:
        out[f"window-x{X}"] = float(window_read(toks, X, pk) == ans)
    return out


def score(eps, fam):
    tab = Counter()
    for e in eps:
        for k, v in fam(e).items():
            tab[k] += v
    return {k: v / len(eps) for k, v in tab.items()}


def se(p, n):
    return math.sqrt(max(p * (1 - p), 0.0) / n)


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def hdr(title):
    print(f"\n{title}\n")


# --------------------------------------------------------------- PART B

def part_b():
    """Run first: PART A's bars are derived from these numbers."""
    hdr("PART B - the S1-SURFACE cell's TRUE bounded ceiling "
        f"(seed {S1_SEED}, R={GATE_R}, n={GATE_N}, flips_hi=1)")
    eps = ff_eval_episodes(S1_SEED, GATE_R, GATE_N, flips_hi=1)
    ncmd = sum(len(e["events"]) for e in eps) / len(eps)
    nlen = sum(e["ep_len"] for e in eps) / len(eps)
    nun = sum(e["answer"] == "<unset>" for e in eps)
    print(f"    cell shape: {ncmd:.2f} commands/episode (max "
          f"{max(len(e['events']) for e in eps)}), ep_len mean "
          f"{nlen:.1f} (max {max(e['ep_len'] for e in eps)}), "
          f"`<unset>` answers {nun}/{len(eps)}")
    print("    A4.4/PART D claim under repair: \"the largest BOUNDED "
          "readout is window-x192 at 0.5312\"")
    print("    bounded = a reader that NEVER sees a whole episode on "
          "this cell (coverage 0/256 below).\n")
    kf, qf = score(eps, keyed_family), score(eps, qb_family)
    print(f"    {'readout':<20s} {'EM':>7s}  {'whole-episode coverage':>22s}")
    bounded = {}
    for w in W_GRID:
        cov = sum(len(e["events"]) <= w for e in eps)
        k = f"lookback-w{w}"
        flag = "BOUNDED" if cov == 0 else "unbounded (IS the task)"
        if cov == 0:
            bounded[k] = kf[k]
        print(f"    {k:<20s} {kf[k]:7.4f}  {cov:3d}/{len(eps)}  {flag}")
    for X in X_GRID:
        cov = sum(len(e["ctx"]) + len(e["probe"]) <= X for e in eps)
        k = f"window-x{X}"
        flag = "BOUNDED" if cov == 0 else "unbounded on some episodes"
        if cov == 0:
            bounded[k] = kf[k]
        print(f"    {k:<20s} {kf[k]:7.4f}  {cov:3d}/{len(eps)}  {flag}")
    for k in ("first-SET-probed", "last-SET-probed", "keyed-oracle"):
        print(f"    {k:<20s} {kf[k]:7.4f}  "
              f"{len(eps)}/{len(eps)}  unbounded (IS the task)")
    top = max(bounded, key=lambda k: bounded[k])
    print(f"\n    query-blind family on this cell: " + ", ".join(
        f"{k} {qf[k]:.4f}" for k in QB_NAMES))
    qb = max(qf[k] for k in QB_NAMES)
    qbk = max(QB_NAMES, key=lambda k: qf[k])
    print(f"    QUERY-BLIND ENVELOPE QB(1683) = {qb:.4f}  ({qbk})")
    print(f"    TRUE BOUNDED CEILING  B(1683) = {bounded[top]:.4f}  "
          f"({top}) — the committed claim understates it by "
          f"{bounded[top] - 0.5312:.4f}")
    print(f"    window-x192 {kf['window-x192']:.4f} is NOT the family "
          f"max: lookback-w4 {kf['lookback-w4']:.4f} and window-x256 "
          f"{kf['window-x256']:.4f} are\n    printed in the committed "
          f"PART D table itself, and lookback-w5 "
          f"{kf['lookback-w5']:.4f} is absent from it because "
          f"ff_task_structure.py's\n    LOOKBACK_W grid skips w=5.")
    print(f"\n    WHY THERE IS NO GAP TO PUT A BAR IN: at flips_hi=1 "
          f"every register carries exactly one command, so a\n    "
          f"w-command reader hits the probed register with probability "
          f"w/{ncmd:.0f} and the family climbs CONTINUOUSLY from "
          f"{qb:.4f}\n    to 1.0000. The cell therefore cannot certify "
          f"unbounded retrieval at any value below 1.0; what it CAN do "
          f"is\n    separate keyed from query-blind on a 0-to-1 scale "
          f"(constant readout 0.0000 by construction, task 1.0000).")
    return qb, bounded[top], kf, qf


# --------------------------------------------------------------- PART C

def part_c():
    hdr("PART C - the QUERY-BLIND ENVELOPE on the frozen cells "
        "(A4.5's \"every query-blind readout caps at the 0.309 floor\")")
    print(f"    {'cell':<22s} " + " ".join(f"{QB_SHORT[k]:>10s}"
                                           for k in QB_NAMES))
    env = {}
    for R in SWEEP_R:
        seed = 777 + FF_SEED_OFF + R
        eps = ff_eval_episodes(seed, R, GATE_N)
        q = score(eps, qb_family)
        env[R] = (max(q[k] for k in QB_NAMES),
                  max(QB_NAMES, key=lambda k: q[k]), q["constant-unset"])
        tag = f"{seed} R={R}" + (" GATE" if R == GATE_R else "")
        print(f"    {tag:<22s} " + " ".join(f"{q[k]:10.4f}"
                                            for k in QB_NAMES))
    print()
    print(f"    {'cell':<22s} {'floor':>8s} {'QB envelope':>12s} "
          f"{'member':>18s} {'excess':>8s}")
    for R in SWEEP_R:
        e, k, fl = env[R]
        print(f"    {777 + FF_SEED_OFF + R} R={R:<15d} {fl:8.4f} "
              f"{e:12.4f} {k:>18s} {e - fl:+8.4f}")
    ge, gk, gfl = env[GATE_R]
    geps = ff_eval_episodes(GATE_SEED, GATE_R, GATE_N)
    gq = score(geps, qb_family)
    amx = [gq[k] for k in QB_NAMES if k.startswith("argmax")]
    dup = sum(any(v != "<unset>" and c > 1 for v, c in
                  Counter(state_over(e["events"]).values()).items())
              for e in geps)
    multi = sum(sum(v == "<unset>" for v in
                    state_over(e["events"]).values()) >= 2
                for e in geps)
    print(f"\n    FROZEN GATE CELL: the constant floor is {gfl:.5f} but "
          f"the query-blind ENVELOPE is {ge:.4f} ({gk}),")
    print(f"    +{ge - gfl:.4f} = {(ge - gfl) * GATE_N:.0f} episodes = "
          f"{(ge - gfl) / se(gfl, GATE_N):.2f} binomial sd. The rider is "
          f"FALSE as a universal.")
    print(f"    Mechanism, measured on this cell: {multi}/{GATE_N} "
          f"episodes hold >=2 registers at `<unset>` and only "
          f"{dup}/{GATE_N} hold a repeated\n    NONCE, so the modal "
          f"state is `<unset>` on the majority of episodes — the argmax "
          f"emits the same mass point the constant\n    readout does "
          f"and additionally wins the episodes where a nonce is modal. "
          f"Tie convention moves the member across "
          f"{min(amx):.4f}-{max(amx):.4f};\n    the ENVELOPE binding "
          f"the reading is the MAX over the whole ADMISSIBLE family, "
          f"{ge:.4f}. The inadmissible `keys`-order tie-break scores "
          f"{gq['argmax-state-KEYS-inadmissible']:.4f}\n    and is "
          f"excluded on the ground stated in qb_family's docstring — "
          f"it reads an order the model's input does not carry.")
    print(f"\n    CONSEQUENCE for A4.7 clause 7 and the bridge row: "
          f"\"pinned at 0.309\" and \"floors\" must be read against "
          f"{ge:.4f},\n    not 0.309. The vg2 maximum over 97x3 gate "
          f"reads was {VG2_MAX_GATE_FF:.3f} — BELOW the query-blind "
          f"envelope, so the vg2 rows'\n    largest excursion is still "
          f"inside the query-blind family (the A4.1 reading is "
          f"unchanged and, if anything, stronger).")
    return ge


# --------------------------------------------------------------- PART A

def part_a(qb_s1, bound_s1, kf_s1, ge_gate):
    hdr("PART A - the S1-END DECISION INSTRUMENT: what the primary "
        "branch can and cannot bind to")
    eps = ff_eval_episodes(GATE_SEED, GATE_R, GATE_N)
    val = [e for e in eps if e["answer"] != "<unset>"]
    nv = len(val)
    hits = 0
    for e in val:
        ps = [c for c in e["events"]
              if c[1] == e["probe_key"] and c[0] == "set"]
        hits += float(bool(ps) and ps[0][2] == e["answer"])
    ceil = hits / nv
    need = math.ceil(FILED_CUT * nv - 1e-12)
    print(f"    CANDIDATE KEY 1 - gate_ff_value (frozen cell "
          f"{GATE_SEED}, value split n={nv} of {GATE_N}).")
    print(f"      A model that generalizes the S1 law as first-SET-of-"
          f"probed scores EXACTLY {hits:.0f}/{nv} = {ceil:.5f} — that "
          f"is the\n      CEILING of a fully successful S1, not a "
          f"midpoint. The filed {FILED_CUT} cut needs {need}/{nv} = "
          f"{need / nv:.5f}.")
    p_fire = phi((FILED_CUT - ceil) / se(ceil, nv))
    print(f"      Margin {ceil - FILED_CUT:+.5f} EM = "
          f"{(ceil - FILED_CUT) * nv:.2f} episodes = "
          f"{(ceil - FILED_CUT) / se(ceil, nv):.2f} binomial sd at "
          f"n={nv}; a learner faithful to the rule with independent\n"
          f"      per-episode errors trips the RE-CUT branch with "
          f"probability {p_fire:.2f}. {int(hits) - need + 1} missed "
          f"episodes out of {hits:.0f} is enough. NOT BINDABLE.")
    kf = score(eps, keyed_family)
    lo = max(k for k in W_GRID if kf[f"lookback-w{k}"] <= FILED_CUT)
    print(f"\n    CANDIDATE KEY 2 - the RAW gate (forbidden by A4.7's "
          f"own preamble; the panel's original instrument).")
    print(f"      On the frozen cell {FILED_CUT} sits between "
          f"lookback-w{lo} ({kf[f'lookback-w{lo}']:.4f}) and "
          f"lookback-w{lo + 1} ({kf[f'lookback-w{lo + 1}']:.4f}), i.e. "
          f"inside the\n      bounded-reader family and "
          f"{FILED_CUT - ge_gate:+.4f} from the query-blind envelope "
          f"{ge_gate:.4f} (PART C). It is a bounded-reader value, not "
          f"a\n      retrieval-formation value, on this key too.")
    print(f"\n    CANDIDATE KEY 3 - gate_ff_s1 (the shipped S1-surface "
          f"cell; the only key measured on the S1 LAW).")
    print(f"      A4.4 reads it \"only above 0.53\"; PART B shows the "
          f"true bounded ceiling is {bound_s1:.4f}, so {FILED_CUT} and "
          f"0.53 both sit\n      BELOW the evidence floor and the band "
          f"({FILED_CUT}, {bound_s1:.4f}] falls in neither clause 5 nor "
          f"clause 6 as filed.")
    lo_bar = round(qb_s1 + MARGIN, 2)
    hi_bar = round(bound_s1 + MARGIN, 2)
    print(f"\n    THE REPLACEMENT BANDS on gate_ff_s1 (n={GATE_N}, "
          f"margin m={MARGIN} as in §A3C.2):")
    print(f"      QB(1683) = {qb_s1:.4f}  -> F0/F1 boundary "
          f"{qb_s1:.4f} + {MARGIN} = {lo_bar:.2f}   "
          f"(binomial se {se(qb_s1, GATE_N):.4f}; m = "
          f"{MARGIN / se(qb_s1, GATE_N):.1f} se)")
    print(f"      B (1683) = {bound_s1:.4f}  -> F1/F2 boundary "
          f"{bound_s1:.4f} + {MARGIN} = {hi_bar:.2f}   "
          f"(binomial se {se(bound_s1, GATE_N):.4f}; m = "
          f"{MARGIN / se(bound_s1, GATE_N):.1f} se)")
    sed = math.sqrt(se(qb_s1, GATE_N) ** 2 + se(lo_bar, GATE_N) ** 2)
    print(f"      RISE bar {MARGIN} on (level - max over reads with "
          f"it<=4000): se of that difference <= {sed:.4f}, so the bar "
          f"is {MARGIN / sed:.1f} se.")
    print(f"\n      F0 flat    : level <= {lo_bar:.2f} AND rise < "
          f"{MARGIN}      -> inside the query-blind envelope, nothing "
          f"keyed formed")
    print(f"      F1 forming : otherwise, level <= {hi_bar:.2f}      "
          f"        -> keyed but window-bounded (the PRIMARY re-cut "
          f"band)")
    print(f"      F2 formed  : level > {hi_bar:.2f}                   "
          f"   -> beyond every strictly bounded reader on the cell")
    print(f"\n    The three bands partition [0,1] x rise with no gap "
          f"and no overlap, which the filed clause 5/6 pair does not.")
    return lo_bar, hi_bar


# --------------------------------------------------------------- PART D

def econ_by_family(mixture, batch, seed, nbatch):
    """Per-FAMILY realized supervision per optimizer step. Same replay
    method as ff_mixture_economics.econ (wrap _draw_episode, count the
    mask the trainer multiplies in), but the aligned-lane token count is
    SPLIT BY FAMILY — which is what a `mix` row needs, since its aligned
    batches carry U rows and FF rows together."""
    s = MixedStreamer(seed, mixture=mixture)
    orig, tags = s._draw_episode, []

    def wrapped():
        pre = dict(s.counts)
        out = orig()
        kind = next(k for k in s.counts if s.counts[k] != pre.get(k))
        if out is None:
            tags.append(kind)
        return out
    s._draw_episode = wrapped
    tok, rows = Counter(), Counter()
    for _ in range(nbatch):
        pre = len(s.align_queue)
        _x, _y, m = s.batch(batch, T, "cpu")
        if len(s.align_queue) == pre - batch:
            for b, k in enumerate(tags[:batch]):
                rows[k] += 1
                tok[k] += int(m[b].sum())
            del tags[:batch]
    return {k: (tok[k] / nbatch, rows[k] / nbatch * CAP)
            for k in ("ff", "u")}


def part_d():
    hdr("PART D - BATCH-MATCHED supervision economics (A4.7's "
        "contrasts-only clause compares B=16 against B=64)")
    print(f"    real MixedStreamer.batch, T={T}, {NB16} steps at B=16 / "
          f"{NB64} at B=64, seeds {ECON_SEEDS[0]} and {ECON_SEEDS[1]}\n")
    print(f"    {'recipe':<9s} {'B':>3s} {'seed':>4s} "
          f"{'FF ans/step':>11s} {'U ans/step':>10s} "
          f"{'FF eps/48k':>11s}")
    res = {}
    for mixture in ("mix", "ffmix", "ffmix90"):
        for batch, nb in ((16, NB16), (64, NB64)):
            got = []
            for seed in ECON_SEEDS:
                r = econ_by_family(mixture, batch, seed, nb)
                got.append(r["ff"][0])
                print(f"    {mixture:<9s} {batch:3d} {seed:4d} "
                      f"{r['ff'][0]:11.2f} {r['u'][0]:10.2f} "
                      f"{r['ff'][1] / 1e6:10.2f}M")
            res[(mixture, batch)] = sum(got) / len(got)
        print()
    print(f"    {'comparison':<44s} {'ratio':>7s}  status")
    pairs = [("mix B=16 -> ffmix90 B=16", ("mix", 16), ("ffmix90", 16),
              "MATCHED batch: the mixture-share factor"),
             ("mix B=64 -> ffmix90 B=64", ("mix", 64), ("ffmix90", 64),
              "MATCHED batch: the mixture-share factor"),
             ("mix B=16 -> ffmix90 B=64", ("mix", 16), ("ffmix90", 64),
              "CROSS-batch: mixture x batch, the filed 11.9x"),
             ("mix B=16 -> mix B=64", ("mix", 16), ("mix", 64),
              "the batch factor alone")]
    for label, a, b, note in pairs:
        print(f"    {label:<44s} {res[b] / res[a]:6.2f}x  {note}")
    print(f"\n    The filed \"~3.0x / ~11.9x supervision deficit\" mixes "
          f"one matched-batch ratio with one cross-batch ratio. At "
          f"matched\n    batch the mixture-share deficit is "
          f"{res[('ffmix90', 16)] / res[('mix', 16)]:.2f}x (B=16) and "
          f"{res[('ffmix90', 64)] / res[('mix', 64)]:.2f}x (B=64); the "
          f"batch factor is a separate "
          f"{res[('mix', 64)] / res[('mix', 16)]:.2f}x that the bridge "
          f"row\n    closes only if it is RUN at the calibrated "
          f"recipe's batch.")
    print(f"\n    cross-check against the committed benches: "
          f"u_plateau_readouts.txt PART E reports mix B=16 ff 5.25 "
          f"answers/step\n    (seed 7, 600 steps) -> here "
          f"{res[('mix', 16)]:.2f} as a 2-seed mean; "
          f"ff_mixture_economics.txt PART A reports ffmix90 B=16 "
          f"15.63/15.68 and\n    B=64 62.51/62.72 -> here "
          f"{res[('ffmix90', 16)]:.2f} and {res[('ffmix90', 64)]:.2f} "
          f"(that table's ff column is the whole aligned lane, which "
          f"for ffmix/ffmix90\n    is FF only; for `mix` it is not, "
          f"which is why this part splits by family).")
    return res


if __name__ == "__main__":
    print(f"FF verifier fix pass — every number re-derived here "
          f"(MIX_FRACS rows: {', '.join(sorted(MIX_FRACS))})")
    qb1683, b1683, kfs1, qfs1 = part_b()
    ge = part_c()
    lo, hi = part_a(qb1683, b1683, kfs1, ge)
    res = part_d()
    hdr("SUMMARY - the numbers the Amendment-4 correction (§A4C) cites")
    print(f"    S1 cell 1683: query-blind envelope {qb1683:.4f}, TRUE "
          f"bounded ceiling {b1683:.4f} (lookback-w5) — filed 0.5312 "
          f"understates by {b1683 - 0.5312:.4f}")
    print(f"    clause-5 bands on gate_ff_s1: F0 <= {lo:.2f} & rise < "
          f"{MARGIN} | F1 otherwise up to {hi:.2f} | F2 > {hi:.2f}")
    print(f"    frozen gate cell 983: query-blind envelope {ge:.4f} "
          f"(NOT the 0.30859 floor); bridge-row \"floors\" bar "
          f"{round(ge + MARGIN, 2):.2f}")
    print(f"    gate_ff_value cannot carry a 0.45 cut: a perfect S1 "
          f"learner scores 0.45763 (81/177), 1.35 episodes above it")
    print(f"    batch-matched FF supervision deficit vs frozen `mix`: "
          f"{res[('ffmix90', 16)] / res[('mix', 16)]:.2f}x at B=16, "
          f"{res[('ffmix90', 64)] / res[('mix', 64)]:.2f}x at B=64 "
          f"(the filed 11.9x is 3.0x mixture x 4.0x batch)")
