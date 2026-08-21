"""q0x_lint — number provenance and decision fidelity over results/p9/.

Architecture change 5. This exists because three claims were published,
committed, and quoted back to a reviewer before anyone noticed they were
false: the tautological null row, the `[8.04, 10.15]` figure that shipped
code could not produce, and `RMST_TAU = 512` surviving its own amendment.
Each was caught by a human reading prose. None had to be.

RULES, and each one is here because it was broken
-------------------------------------------------
L1  PROTOCOL DRIFT. Every artifact carrying a `design.protocol_sha` must
    match the current `q0x_protocol.DESIGN`. Stops a number computed under
    one protocol being reported under another.

L2  CONSTANT LITERALS. No module under `p9/` except `q0x_protocol.py` may
    spell a pre-registered constant as a bare literal. `RMST_TAU = 512`
    lived one keyword away from every reported number for a day.

L3  VERDICT FIDELITY. Every verdict stored in an artifact must equal what
    `DESIGN.verdict()` returns from that artifact's own stored interval.
    A verdict is a derived quantity; if it disagrees with its own CI, one
    of them is a typo and both are untrustworthy.

L4  FLAG SENSITIVITY. A validity flag that is `False` everywhere must be
    shown capable of a true positive in the shipped design, or declared
    decoration. `extrapolated` cannot fire truly at tau=384 with these
    starts -- censoring is only ever assigned at the window edge.

L5  NUMBER PROVENANCE. Every distinctive numeric literal in a results
    document should resolve to a value in a committed artifact. This is
    the rule that would have caught `[8.04, 10.15]`.

L8  RULE IMPLEMENTATION. Every decision rule the protocol declares must
    have a serialised verdict in the artifact. The secondary +-15pp/+-5pp
    endpoint was pre-registered, restated in the runner docstring, and
    never implemented -- so it was a post-hoc reading wearing a
    pre-registered label. A rule with no serialised verdict is not a rule.

L7  VERDICT ENVELOPE. A verdict may not ship without its envelope --
    unit table, per-stratum effect with a homogeneity verdict, an all-arm
    threshold sweep, a declared analysis family, and quantile estimability.
    This is what stops the envelope being quietly dropped the way the KM
    curves were.

L6  WITHDRAWN-CLAIM SWEEP. A string registered as withdrawn may not appear
    unstamped in any non-frozen document, INCLUDING code docstrings --
    executable code is a claim site too.

Exit code is non-zero when any rule fails, so it can gate a commit.
Run:  PYTHONPATH=. python p9/q0x_lint.py
      PYTHONPATH=. python p9/q0x_lint.py --rules L3,L5
"""
import argparse
import glob
import json
import os
import re
import sys

RESULTS = "results/p9"
CODE = "p9"

# SEED ONLY. L6 no longer depends on this list -- it harvests its own needles
# from the withdrawal markers already present in the corpus (see _harvest).
# These five are kept because they were retired BEFORE the markers existed.
WITHDRAWN = [
    "essentially uniform across all 48",
    "median 6.5",
    "0 > 28 > {1, 57}",
    "n ≥ 768 per arm",
    "small 100 %",
]

# Any of these near a withdrawn claim discharges it. Matched case-insensitively
# over an enclosing block, because a markdown callout that withdraws a claim
# routinely sits further from it than a couple of lines.
DISCHARGE = ("withdrawn", "superseded", "falsified", "tautolog", "reversed",
             "~~", "do not quote", "no longer", "— dead", "- dead", "retired",
             "retracted", "corrected")

# Pre-registered values that must not appear as bare literals outside the
# protocol module. Written as regexes matching an assignment or default.
CONST_PAT = re.compile(
    r"(?:^|[\s(,])(?:TAU|RMST_TAU|THRESH|EQUIV_LO|EQUIV_HI|IMPORTANT)\s*=\s*"
    r"(?:384|512|0\.5|0\.80|0\.8|1\.25|2\.0)\b")


# Artifacts predating q0x_protocol.py. Exempt from L1 EXPLICITLY, so the
# exemption is a declared decision rather than a silent skip -- adding a new
# artifact does not inherit the exemption.
PRE_PROTOCOL = {
    "e0_gdn_provenance.json", "e0a_key_alignment.json",
    "e0b_pre_reconstruction.json", "e0c_alignment_causal.json",
    "q02_counterfactual_replay.json", "q02b_order_sensitivity.json",
    "q0x_article_map.json",          # a data map, not a measurement
    # PAR analyses: same repo, different experiment. They are NOT governed
    # by the Q-0x protocol, so requiring its sha would be theatre. Listed
    # explicitly so the exemption is a decision, not a silent skip.
    "par_state_graph.json", "par_interference.json", "par_basin_2x2.json",
}


def rule_L1(art, fails):
    from p9.q0x_protocol import DESIGN
    for p, d in art:
        if os.path.basename(p) in PRE_PROTOCOL:
            continue
        sha = (d.get("design") or {}).get("protocol_sha")
        if sha is None:
            fails.append((f"L1 {p}", "no design.protocol_sha stamp"))
        elif sha != DESIGN.sha():
            fails.append((f"L1 {p}", f"protocol drift: artifact {sha} vs "
                                     f"current {DESIGN.sha()}"))


def rule_L2(fails):
    for f in sorted(glob.glob(f"{CODE}/*.py")):
        if os.path.basename(f) == "q0x_protocol.py":
            continue
        for i, line in enumerate(open(f), 1):
            if line.lstrip().startswith("#"):
                continue
            if CONST_PAT.search(line):
                fails.append((f"L2 {f}:{i}",
                              f"pre-registered constant as a bare literal: "
                              f"{line.strip()[:70]}"))


def rule_L3(art, fails):
    from p9.q0x_protocol import DESIGN
    n = 0
    for p, d in art:
        for li, L in (d.get("layers") or {}).items():
            for arm, R in (L.get("ratio_vs_observed") or {}).items():
                ci = R.get("ci_cluster") or {}
                if not ci.get("estimable"):
                    continue
                want = DESIGN.verdict(ci["lo"], ci["hi"])
                if R.get("verdict") != want:
                    fails.append((f"L3 {p} L{li}/{arm}",
                                  f"stored verdict {R.get('verdict')!r} but "
                                  f"CI [{ci['lo']:.3f},{ci['hi']:.3f}] "
                                  f"implies {want!r}"))
                n += 1
    return n


def rule_L4(art, fails):
    for p, d in art:
        seen, true_pos = 0, 0
        for L in (d.get("layers") or {}).values():
            for arm, A in (L.get("arms") or {}).items():
                r = A.get("rmst") or {}
                if "extrapolated" not in r:
                    continue
                seen += 1
                if r.get("extrapolated"):
                    true_pos += 1
        declared = (d.get("design") or {}).get("flag_sensitivity", {})
        if seen and not true_pos and "extrapolated" not in declared:
            fails.append((f"L4 {p}",
                          f"`extrapolated` is False in all {seen} cells and "
                          f"cannot fire truly in this design (censoring is "
                          f"assigned only at the window edge >= 447 > tau). "
                          f"Declare it decoration or make it sensitive. "
                          f"(Add design.flag_sensitivity.extrapolated.)"))


def rule_L5(art, fails, docs):
    """Distinctive numbers in prose should exist in some artifact."""
    pool = set()

    def harvest(o):
        if isinstance(o, dict):
            for v in o.values():
                harvest(v)
        elif isinstance(o, list):
            for v in o:
                harvest(v)
        elif isinstance(o, (int, float)):
            pool.add(round(float(o), 2))
    for _, d in art:
        harvest(d)
    # 3+ significant digits with a decimal point -- distinctive enough that a
    # coincidental match is unlikely, loose enough not to flag prose like "35".
    num = re.compile(r"(?<![\w.])(\d{1,3}\.\d{2,3})(?![\w])")
    # PERCENT-FORM: a doc writing '90.667 %' is backed by an artifact storing
    # the fraction 0.90667. Matching only the literal string reported six
    # false holes on 2026-08-21 and hid the one real one among them.
    def _variants(tok):
        out = {tok}
        try:
            x = float(tok)
            for y in (x / 100.0, x * 100.0):
                out |= {f"{y:.{d}f}".rstrip('0') for d in (3, 4, 5, 6)}
        except ValueError:
            pass
        return out

    for f in docs:
        txt = open(f).read()
        body = "\n".join(l for l in txt.splitlines()
                         if not l.lstrip().startswith(("~~", ">")))
        miss = set()
        for m in num.finditer(body):
            v = round(float(m.group(1)), 2)
            if v not in pool:
                miss.add(m.group(1))
        if miss:
            fails.append((f"L5 {f}",
                          f"{len(miss)} number(s) not found in any committed "
                          f"artifact: {sorted(miss)[:8]}"))


MIN_NEEDLE = 30          # shorter fragments false-positive on ordinary prose
MAX_NEEDLE = 200


def _flat(path):
    """Whole file as one normalised string + a char->line index.

    Withdrawals in this repo wrap across lines, so per-line matching cannot
    see them. Everything here works on the flattened text and maps back.
    """
    lines = open(path, encoding="utf-8").read().splitlines()
    buf, idx = [], []
    for n, ln in enumerate(lines, 1):
        t = re.sub(r"\s+", " ", ln).strip()
        buf.append(t)
        idx.extend([n] * (len(t) + 1))
    return " ".join(buf), idx


def _clean(t):
    return re.sub(r"\s+", " ", re.sub(r"[*`_]", "", t)).strip(" .,;:\"'“”")


def _harvest(docs):
    """Derive withdrawn-claim needles FROM the corpus, not from a hand list.

    The old rule swept a curated list, so a claim was guarded only if whoever
    retired it also remembered to register it. That is a vigilance control and
    it failed: on 2026-08-21 lint was green while a claim withdrawn 42 minutes
    earlier still sat in a document TITLE.

    Two shapes are harvested, because withdrawals here are written both ways:
        ~~the claim~~                       struck through
        ... withdrawn ... "the claim" ...   quoted on a marker line
    Marking a claim withdrawn now registers its needle automatically, so the
    guard can no longer lag the retraction.

    Returns {needle: (file, line)} of the withdrawing site, which is skipped
    when sweeping so it never flags itself.
    """
    needles = {}
    markers = tuple(m for m in DISCHARGE if m != "~~")
    for f in docs:
        flat, idx = _flat(f)
        for m in re.finditer(r"~~(.+?)~~", flat):
            t = _clean(m.group(1))
            if MIN_NEEDLE <= len(t) <= MAX_NEEDLE:
                needles.setdefault(t, (f, idx[m.start()]))
        for m in re.finditer(r"[\"“]([^\"“”]{30,200})[\"”]", flat):
            lo = max(0, m.start() - 180)
            if not any(k in flat[lo:m.end() + 180].lower() for k in markers):
                continue
            t = _clean(m.group(1))
            if MIN_NEEDLE <= len(t) <= MAX_NEEDLE:
                needles.setdefault(t, (f, idx[m.start()]))
    return needles


def _harvest_numeric(docs, min_group=2):
    """Second needle class: struck NUMERIC fragments, e.g. a withdrawn table row.

    `~~5.4x~~ | ~~10.1x~~ | ~~5.8x~~` yields fragments far under MIN_NEEDLE, so
    the text harvester registers nothing -- which is exactly how O12 survived
    into the external-review brief one commit after L6 was rewritten.

    Harvested PER LINE, not over the flattened text: a markdown table row never
    wraps, and a flattened scan merges adjacent rows into spurious groups.

    A group fires only when >= min_group of its numbers co-occur in a short
    window, so an incidental lone "5.4x" elsewhere is not a hit.
    """
    groups = []
    for f in docs:
        for n, line in enumerate(open(f, encoding="utf-8").read().splitlines(), 1):
            frags = [_clean(x) for x in re.findall(r"~~([^~]{1,60})~~", line)]
            nums = [x for x in frags if re.search(r"\d", x) and 3 <= len(x) <= 40]
            if len(nums) >= min_group:
                groups.append((nums, f, n))
    return groups


def rule_L6(fails, docs, window=8):
    targets = docs + sorted(glob.glob(f"{CODE}/*.py"))
    flats = {f: _flat(f) for f in targets}
    harvested = _harvest(docs)
    for needle, (src, sl) in sorted(harvested.items()):
        for f in targets:
            flat, idx = flats[f]
            for m in re.finditer(re.escape(needle), flat):
                ln = idx[m.start()]
                if f == src and abs(ln - sl) <= 3:
                    continue                       # the withdrawal site itself
                lo, hi = max(0, m.start() - 400), m.end() + 400
                if any(k in flat[lo:hi].lower() for k in DISCHARGE):
                    continue                       # discharged in place
                fails.append((f"L6 {f}:{ln}",
                              f"claim withdrawn at {src}:{sl} is still asserted "
                              f"here undischarged: {needle[:70]!r}"))
    for nums, src, sl in _harvest_numeric(docs):
        for f in targets:
            flat, idx = flats[f]
            for m in re.finditer(re.escape(nums[0]), flat):
                lo, hi = max(0, m.start() - 220), m.end() + 220
                win = flat[lo:hi]
                if sum(n in win for n in nums) < 2:
                    continue
                ln = idx[m.start()]
                if f == src and abs(ln - sl) <= 3:
                    continue
                if any(k in flat[max(0, m.start() - 400):m.end() + 400].lower()
                       for k in DISCHARGE):
                    continue
                fails.append((f"L6 {f}:{ln}",
                              f"withdrawn numeric group from {src}:{sl} still "
                              f"asserted undischarged: {', '.join(nums[:4])}"))

    for f in targets:
        flat, idx = flats[f]
        for needle in WITHDRAWN:
            for m in re.finditer(re.escape(needle), flat):
                lo, hi = max(0, m.start() - 400), m.end() + 400
                if not any(k in flat[lo:hi].lower() for k in DISCHARGE):
                    fails.append((f"L6 {f}:{idx[m.start()]}",
                                  f"withdrawn claim {needle!r} appears with no "
                                  f"discharge marker nearby"))


REQUIRED_ENVELOPE = ("family", "units", "stratified", "threshold_sweep",
                     "quantile_estimability")


def rule_L7(art, fails):
    n = 0
    for p, d in art:
        for li, L in (d.get("layers") or {}).items():
            for arm, R in (L.get("ratio_vs_observed") or {}).items():
                if "verdict" not in R:
                    continue
                env = R.get("envelope")
                if not env:
                    fails.append((f"L7 {p} L{li}/{arm}",
                                  "verdict reported with NO envelope"))
                    continue
                missing = [k for k in REQUIRED_ENVELOPE if k not in env]
                if missing:
                    fails.append((f"L7 {p} L{li}/{arm}",
                                  f"envelope missing {missing}"))
                    continue
                n += 1
                # An exploratory contrast must say so where it is read.
                if (not ARM_PREREG.get(arm, True)
                        and not env["family"].startswith("EXPLORATORY")):
                    fails.append((f"L7 {p} L{li}/{arm}",
                                  "post-hoc arm not labelled EXPLORATORY"))
    return n


def rule_L8(art, fails):
    n = 0
    for p, d in art:
        for li, L in (d.get("layers") or {}).items():
            for arm, R in (L.get("ratio_vs_observed") or {}).items():
                if "verdict" not in R:
                    continue
                sec = R.get("secondary")
                if not sec or "verdict" not in sec:
                    fails.append((f"L8 {p} L{li}/{arm}",
                                  "primary verdict serialised but the "
                                  "PRE-REGISTERED secondary endpoint is not"))
                    continue
                # the serialised secondary verdict must equal what the rule
                # returns from its own stored intervals
                from p9.q0x_protocol import DESIGN
                cis = {int(k): v for k, v in (sec.get("ci_pp") or {}).items()}
                want = DESIGN.secondary_verdict(cis)
                if sec["verdict"] != want:
                    fails.append((f"L8 {p} L{li}/{arm}",
                                  f"secondary verdict {sec['verdict']!r} but "
                                  f"its own CIs imply {want!r}"))
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default="L1,L2,L3,L4,L5,L6,L7,L8")
    ap.add_argument("--warn-only", default="L5",
                    help="rules that report but do not fail the run")
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9.q0x_protocol import ARM_REGISTRY
    globals()["ARM_PREREG"] = {k: v.preregistered for k, v in ARM_REGISTRY.items()}

    art = []
    for p in sorted(glob.glob(f"{RESULTS}/*.json")):
        try:
            art.append((p, json.load(open(p))))
        except Exception as e:
            print(f"  ! unreadable artifact {p}: {e}")
    docs = sorted(glob.glob(f"{RESULTS}/*.md"))
    want = set(args.rules.split(","))
    warn = set(args.warn_only.split(","))

    fails = []
    if "L1" in want:
        rule_L1(art, fails)
    if "L2" in want:
        rule_L2(fails)
    n3 = rule_L3(art, fails) if "L3" in want else 0
    if "L4" in want:
        rule_L4(art, fails)
    if "L5" in want:
        rule_L5(art, fails, docs)
    if "L6" in want:
        rule_L6(fails, docs)
    n7 = rule_L7(art, fails) if "L7" in want else 0
    n8 = rule_L8(art, fails) if "L8" in want else 0

    print(f"q0x_lint: {len(art)} artifacts, {len(docs)} documents, "
          f"{n3} verdicts re-derived, {n7} envelopes, "
          f"{n8} secondary verdicts re-derived\n")
    hard = [f for f in fails if f[0].split()[0] not in warn]
    soft = [f for f in fails if f[0].split()[0] in warn]
    for tag, msg in soft:
        print(f"  warn  {tag}\n        {msg}")
    for tag, msg in hard:
        print(f"  FAIL  {tag}\n        {msg}")
    if not fails:
        print("  all rules pass")
    print(f"\n{len(hard)} failures, {len(soft)} warnings")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
