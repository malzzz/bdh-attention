"""Self-test for p8diag/synth_lint.py.

CPU only, no checkpoint, no GPU: every claim the linter makes is a
property of committed text plus committed jsonl. The load-bearing tests
are the REGRESSIONS — each one pins a defect the vg3 audit found by
hand, against the document that contained it (`git show
99d94b6:results/p8/vg3_verdict.md`, reproduced here as the fixtures
each test needs), so a future edit that stops catching it fails here.

  PYTHONPATH=. python p8diag/test_synth_lint.py
  PYTHONPATH=. python p8diag/synth_lint.py --self-test   (same thing)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from p8diag.synth_lint import (BULK_LIST, Claims, Report,   # noqa: E402
                               _crit_fire_u, _ff_econ, _median4,
                               _par_case, _par_lever, _sites, _walk,
                               check_artifacts, check_branches,
                               check_limitations, check_numbers,
                               check_rows, check_scope, deciding,
                               doc_numbers, index_measurements,
                               instrument_par, load_claims,
                               load_scope_table, paragraphs,
                               prereg_limitations, spec_rows,
                               strip_fences, unwrap)

CLAIMS_DIR = os.path.join(ROOT, "p8diag/claims")
ORIG_CLAIMS = os.path.join(CLAIMS_DIR, "vg3_verdict_99d94b6.synth-claims")
CUR_CLAIMS = os.path.join(CLAIMS_DIR, "vg3_verdict.synth-claims")


def _claims(text):
    return Claims(text, "(test)")


def _codes(rep, check):
    return [i["code"] for i in rep.of(check)]


# ------------------------------------------------------- the claims block

def test_a_document_with_no_claims_block_fails():
    """The convention's whole point: branch fidelity is not attempted on
    prose, so a document that declares nothing cannot pass check 2."""
    rep = Report()
    check_branches(rep, load_claims("# a verdict\n\nno block here.",
                                    None, None),
                   ["p8ops/specs/vg3_u.json"])
    assert "NO_CLAIMS_BLOCK" in _codes(rep, "branches")
    assert rep.failed(["branches"]) == ["branches"]
    print("claims block: absent -> branches FAIL (NO_CLAIMS_BLOCK)")


def test_the_block_is_found_inside_the_document():
    """An embedded block and an external --claims file must parse the
    same, or moving the block into the document would change a verdict's
    lint result."""
    body = ("branch.u.family: R8b\nspecs: a.json, b.json\n"
            "cell: gate cell = 983\n# a comment\n\n")
    doc = f"# verdict\n\ntext\n\n```synth-claims\n{body}```\n\nmore text\n"
    a = load_claims(doc, "d.md", None)
    with tempfile.NamedTemporaryFile("w", suffix=".claims",
                                     delete=False) as f:
        f.write(body)
        path = f.name
    b = load_claims(doc, "d.md", path)
    os.unlink(path)
    for c in (a, b):
        assert c.present
        assert c.branch["u.family"] == "R8b"
        assert c.list("specs") == ["a.json", "b.json"]
        assert c.pair("cell") == [("gate cell", "983")]
    print("claims block: embedded and external parse identically")


def test_the_claims_block_is_not_scanned_for_numbers():
    """The block declares 0.5273; the prose does not. A linter that
    read its own block would resolve the document against itself."""
    doc = ("# v\n\nprose with 0.9062 in it.\n\n```synth-claims\n"
           "branch.par.arm_b.G.par_rp_s0: 0.5273\n```\n")
    lits = {n["literal"] for n in doc_numbers(doc)}
    assert lits == {"0.9062"}, lits
    print("claims block: fenced content excluded from check 1")


# ------------------------------------------------ 1. number extraction

def test_a_figure_that_ends_a_sentence_is_extracted():
    """REGRESSION: the first cut's trailing guard rejected any number
    followed by '.', which is exactly where a verdict puts a
    conclusion — 0.9883, the wrong-cell figure, was invisible."""
    doc = "# v\n\nthe strictly-bounded ceiling reaches 0.9883.\n"
    assert [n["literal"] for n in doc_numbers(doc)] == ["0.9883"]
    print("numbers: a sentence-final figure is extracted")


def test_identifiers_are_not_measurements():
    doc = ("# v\n\n2026-08-17, §A3C2.8 L3, R8b, k7, w=8, X=287, n=256,\n"
           "commit 99d94b6, Amendment 6, 22/25, seed 983, cell 1683,\n"
           "torch 2.13.0 — and the one real figure, 0.9727 at last.\n")
    lits = [n["literal"] for n in doc_numbers(doc)]
    assert lits == ["0.9727"], lits
    print("numbers: dates, section ids, cell ids, ratios and "
          "key=value settings are not measurements")


def test_hard_wrapped_sentences_are_one_scope():
    """This repo hard-wraps at ~72 columns, so a figure and the cell
    that qualifies it routinely land on different lines."""
    doc = ("# v\n\non the frozen gate cell the strictly-bounded\n"
           "ceiling reaches 0.9883 exactly.\n")
    n, = doc_numbers(doc, [("gate cell", "983")])
    assert n["cell"] == "983", n
    assert unwrap("a\nb") == "a b" and len(unwrap("a\nb")) == 3
    print("numbers: a soft wrap does not break cell attribution "
          "(and is length-preserving)")


def test_cell_attribution_walks_outward_and_stops_at_ambiguity():
    """A corrections paragraph holds the corrected figure AND the
    superseded one with the cell it came from. Attributing the whole
    paragraph to whichever cell it names first manufactures findings;
    the parenthetical is its own scope, and a clause naming two cells
    attributes nothing."""
    doc = ("# v\n\nFF gate-cell ceiling 0.9727 and 11.8 commands "
           "(were seed 981's 0.9883 and 7.9).\n")
    got = {n["literal"]: n["cell"]
           for n in doc_numbers(doc, [("gate-cell", "983")])}
    assert got == {"0.9727": "983", "11.8": "983",
                   "0.9883": "981", "7.9": "981"}, got
    amb = doc_numbers("# v\n\nseed 981 and seed 983 both give 0.5.\n")
    assert amb[0]["ambiguous"] and amb[0]["cell"] is None
    print("numbers: parenthetical > clause > paragraph, and a "
          "two-cell clause attributes nothing")


def test_a_quoted_number_is_not_an_assertion():
    """The corrected verdict quotes the first version's wrong figure in
    order to withdraw it. Cell-checking a withdrawal is a false
    positive; the count is still reported so quotes cannot hide one."""
    doc = ('# v\n\nThe gate cell averages 11.8 commands — the first '
           'version\'s "episodes average 7.9 commands" overstated it.\n')
    got = {n["literal"]: (n["cell"], n["quoted"])
           for n in doc_numbers(doc, [("gate cell", "983")])}
    assert got["11.8"] == ("983", False), got
    assert got["7.9"] == (None, True), got
    print("numbers: a quoted figure resolves but is never cell-checked")


def test_bulk_arrays_are_not_indexed():
    """A per-episode dump makes every four-decimal number in the phase
    'resolve' somewhere, which is the false clean bill check 1 exists
    to prevent."""
    idx = {}
    _walk({"scores": [0.123456] * (BULK_LIST + 1), "mean": 0.987654},
          "f.json", idx, "f.json", None, "")
    assert _sites(idx, "0.9877", 0.9877, False)
    assert not _sites(idx, "0.1235", 0.1235, False)
    print(f"numbers: lists longer than {BULK_LIST} are not indexed")


# ---------------------------------- 1. the wrong-cell regression, pinned

def test_the_seed_981_figures_are_caught_and_the_983_ones_are_not():
    """REGRESSION, defect kind (4). 99d94b6 quoted the strictly-bounded
    ceiling 0.9883 and the 7.9-command mean from seed 981 while naming
    the FF gate cell, which is seed 983 (0.9727 and 11.8). The two
    correct figures in the same sentence, 0.9062 and 0.9141, must NOT
    flag — a check that flags the sentence is no better than reading
    it."""
    idx, files, _skip = index_measurements(
        ["results/p8/bench/ff_task_structure.txt"])
    assert len(files) == 1, files
    doc = ("# v\n\nthe criterion bar (0.9) sits inside its own audited "
           "bounded family — key-conditional lookback-w8 scores 0.9062 "
           "and window-x256 scores 0.9141 on the frozen gate cell, and "
           "the strictly-bounded ceiling reaches 0.9883. Since the "
           "episodes average 7.9 commands, bounded barely constrains "
           "anything.\n")
    rep = Report()
    check_numbers(rep, doc, _claims("cell: gate cell = 983"),
                  idx, files, [])
    bad = sorted(i["literal"] for i in rep.of("numbers", "fail"))
    assert bad == ["0.9883", "7.9"], bad
    for i in rep.of("numbers", "fail"):
        assert i["doc_cell"] == "983" and "983" not in i["file_cells"]
    doc_ok = doc.replace("0.9883", "0.9727").replace("7.9", "11.8")
    rep2 = Report()
    check_numbers(rep2, doc_ok, _claims("cell: gate cell = 983"),
                  idx, files, [])
    assert not rep2.of("numbers", "fail"), rep2.of("numbers", "fail")
    print("numbers: 0.9883 and 7.9 flag as seed-981 figures under a "
          "seed-983 heading; 0.9062 / 0.9141 do not, and the corrected "
          "0.9727 / 11.8 do not")


# ------------------------------------------------- 2. branch instruments

def test_par_arm_b_reduction_is_the_final_four_median():
    """§A5C2.4: G is the median of the final four gate reads and a
    median of four is the mean of the middle two. §A5C2.2 binds that
    sentence. The wrong reduction — one row's final read — is what
    99d94b6 quoted as 0.535."""
    assert _median4([0.1, 0.2, 0.3, 0.4]) == 0.25
    assert _median4([9, 9, 0.4727, 0.5273, 0.5273, 0.5273]) == 0.5273
    out = instrument_par(spec_rows("p8ops/specs/vg3_par.json"))
    assert out["par.arm_b.G.par_rp_s0"] == "0.5273", out
    assert out["par.arm_b.G.par_rp_s1"] == "0.5273", out
    assert out["par.arm_b.final.par_rp_s1"] == "0.5352", out
    assert out["par.arm_b.level"] == "LOW"
    assert out["par.arm_b.route"] == "R4-arm-b-lever"
    print("PAR: G = 0.5273 on both RP seeds -> LOW -> R4's Arm-B "
          "lever (the final read 0.5352 is reported, never deciding)")


def test_par_arm_a_partition_is_disjoint_and_exhaustive():
    """§A5C2.2 asserts both properties over the whole grid; if the
    ordered list stops being a partition, the case a document quotes
    stops meaning anything."""
    seen = set()
    for a in range(0, 101, 5):
        for b in range(0, 101, 5):
            for c in range(0, 101, 5):
                seen.add(_par_case(a / 100, b / 100, c / 100))
    assert seen == {"(i)", "(ii)", "(iii)", "(iv)", "(v)"}, seen
    out = instrument_par(spec_rows("p8ops/specs/vg3_par.json"))
    assert out["par.arm_a.par_curr_s0"] == "(i)"
    assert out["par.arm_a.par_curr_s1"] == "(i)"
    assert out["par.arm_a.M34.par_curr_s0"] == "0.1250"
    assert out["par.arm_a.MED34.par_curr_s0"] == "0.0000"
    assert out["par.arm_a.M1516p.par_curr_s0"] == "0.0977"
    assert out["par.arm_a.lever"] == _par_lever("(i)")
    print("PAR: both Arm-A control seeds land in case (i) NEVER LEFT "
          "THE FLOOR -> R5's double-the-warm; the ordered list is a "
          "partition on the grid")


def test_r10_precedence_is_the_conservative_branch():
    """§A3C2.4: R10(b) wins every overlap. A fire preceded by one
    sub-bar read satisfies both triggers and the branches are
    opposite."""
    hi = {k: 0.95 for k in ("gate_u_latest", "gate_u_retain",
                            "gate_u_decor")}
    lo = {k: 0.10 for k in hi}
    assert _crit_fire_u([{**lo, "it": 0}, {**hi, "it": 1},
                         {**hi, "it": 2}])
    assert not _crit_fire_u([{**hi, "it": 0}, {**lo, "it": 1},
                             {**hi, "it": 2}])
    print("U: R2's fire needs two CONSECUTIVE reads; R10(b) wins the "
          "overlap by construction")


def test_ff_economics_branch_is_read_off_the_criterion():
    """§A4.7 clauses 1-4, in the filed order. Clause 1 is the branch
    99d94b6 took, and taking it is not the defect — dropping its scope
    is (check 6)."""
    assert _ff_econ([2, 0], [2, 0]) == "clause1-closed-at-protocol-recipe"
    assert _ff_econ([2, 0], [2, 2]) == "clause2-calibrated-b64"
    assert _ff_econ([2, 2], [2, 0]) == "clause3-calibrated-b16"
    assert _ff_econ([2, 1], [2, 0]) == "clause4-third-seed"
    print("FF: the economics arm routes by clause 1-4 in filed order")


def test_deciding_and_reported_only_keys_are_separated():
    """§A5C2.4's own distinction: G decides, Gmax and the final read are
    'reported beside G but not deciding'. Only a DECIDING key the
    document never declares is a defect."""
    assert deciding("par.arm_b.G.par_rp_s0")
    assert deciding("u.r10") and deciding("par.arm_a.case")
    assert not deciding("par.arm_b.Gmax.par_rp_s0")
    assert not deciding("u.r8b_linf.u_diag_mix_s0")
    print("branches: deciding keys fail when undeclared, "
          "reported-not-deciding keys triage")


def test_a_declared_statistic_is_compared_at_its_own_precision():
    """A document that writes 0.144 has not misquoted 0.1440."""
    rep = Report()
    cl = _claims("specs: p8ops/specs/vg3_par.json\n"
                 "branch.par.arm_b.G.par_rp_s0: 0.53\n")
    check_branches(rep, cl, ["p8ops/specs/vg3_par.json"])
    ok = [i for i in rep.of("branches")
          if i.get("key") == "par.arm_b.G.par_rp_s0"]
    assert ok and ok[0]["code"] == "AGREES", ok
    rep2 = Report()
    cl2 = _claims("specs: p8ops/specs/vg3_par.json\n"
                  "branch.par.arm_b.G.par_rp_s0: 0.535\n")
    check_branches(rep2, cl2, ["p8ops/specs/vg3_par.json"])
    bad = [i for i in rep2.of("branches")
           if i.get("key") == "par.arm_b.G.par_rp_s0"]
    assert bad and bad[0]["code"] == "BRANCH_MISMATCH", bad
    print("branches: 0.53 agrees with 0.5273 at its own precision, "
          "0.535 does not")


# ------------------------------------------------------- 3. row coverage

def test_a_row_is_covered_by_name_or_by_a_phrase_that_exists():
    """REGRESSION, defect kind (3): three FF rows were simply absent
    from 99d94b6. A `row-covered-by` phrase is an out that must itself
    be checkable — the phrase has to be IN the document."""
    doc = "# v\n\nff_econ90_b16_s0 and ff_econ90_b16_s1 and ff_cur_s1.\n"
    rep = Report()
    check_rows(rep, doc, _claims(""), ["p8ops/specs/vg3_ff.json"])
    absent = sorted(i["tag"] for i in rep.of("rows", "fail"))
    assert absent == ["ff_cur_s0", "ff_econ90_b64_s0",
                      "ff_econ90_b64_s1"], absent
    rep2 = Report()
    check_rows(rep2, doc, _claims(
        "row-covered-by: ff_cur_s0 = the curriculum pair\n"
        "out-of-scope: ff_econ90_b64_s0, ff_econ90_b64_s1"),
        ["p8ops/specs/vg3_ff.json"])
    codes = _codes(rep2, "rows")
    assert "COVER_PHRASE_ABSENT" in codes and "OUT_OF_SCOPE" in codes
    print("rows: the three FF rows 99d94b6 omitted are named, and a "
          "cover phrase that is not in the document does not excuse one")


# ------------------------------------------------ 4. limitation coverage

def test_the_seventeen_disclosed_limitations_parse():
    """The count and the split are the pre-registration's, not the
    linter's: 6 in §A3C2.8, 4 in §A4C2.7, 7 in §A5C2.9."""
    lims = prereg_limitations()
    by = {}
    for sec, ln, _t in lims:
        by.setdefault(sec, []).append(ln)
    assert len(lims) == 17, lims
    assert len(by["§A3C2.8"]) == 6 and len(by["§A4C2.7"]) == 4 \
        and len(by["§A5C2.9"]) == 7, by
    rep = Report()
    check_limitations(rep, "# v\n\nnothing here.\n", _claims(""))
    assert len(rep.of("limitations", "fail")) == 17
    rep2 = Report()
    check_limitations(rep2, "# v\n\n§A3C2.8 L3 bears on this.\n",
                      _claims("limitation-deferred: " + ", ".join(
                          f"{s} {n}" for s, n in
                          [(s, n) for s, n, _ in lims]
                          if (s, n) != ("§A3C2.8", "L3"))))
    assert not rep2.of("limitations", "fail")
    print("limitations: 17 parsed (6/4/7); an unmentioned, undeferred "
          "one fails and a deferral discharges it")


# ---------------------------------------------- 5. artifact completeness

def test_the_six_lost_checkpoints_are_the_ones_reported_missing():
    """REGRESSION, defect kind (6): the check whose absence lost them.
    99d94b6 said 'zero failed runs' while six checkpoints were gone
    from local disk and both mirrors."""
    specs = ["p8ops/specs/vg3_ff.json", "p8ops/specs/vg3_par.json",
             "p8ops/specs/vg3_u.json"]
    rep = Report()
    check_artifacts(rep, _claims(""), specs)
    lost = sorted(i["tag"] for i in rep.of("artifacts", "fail"))
    assert lost == ["ff_cur_s0", "ff_econ90_b16_s1", "ff_econ90_b64_s0",
                    "ff_econ90_b64_s1", "par_rp_s0", "par_rp_s1"], lost
    rep2 = Report()
    check_artifacts(rep2, _claims(
        "\n".join(f"artifact-waiver: {t} = §6 data loss" for t in lost)),
        specs)
    assert not rep2.of("artifacts", "fail")
    assert len(rep2.of("artifacts", "ok")) == len(lost) + 1
    print(f"artifacts: exactly the {len(lost)} lost checkpoints are "
          f"reported missing; a waiver discharges one and prints why")


def test_artifacts_runs_with_no_document_at_all():
    """Its more important use is the pre-teardown gate, where there is
    no document — only a spec and a fleet about to be destroyed."""
    rep = Report()
    check_artifacts(rep, load_claims(None, None, None),
                    ["p8ops/specs/vg3_u.json"])
    assert not rep.of("artifacts", "fail")
    print("artifacts: runs standalone against a spec, no document")


# --------------------------------------------------------- 6. scope table

def test_the_economics_closure_needs_its_scope():
    """REGRESSION, defect kind (2): §A4.7 clause 1 grants the closure
    only 'at the §A3 protocol recipe' and forbids dropping that scope
    in its own text. 99d94b6 dropped it."""
    bad = ("# v\n\nFF — the named economics lever closes at the "
           "floor.\n")
    good = ("# v\n\nthe supervision-economics axis is CLOSED for FF at "
            "the §A3 protocol recipe (lr 2e-3, 48k cap).\n")
    for doc, want in ((bad, True), (good, False)):
        rep = Report()
        check_scope(rep, doc, _claims(""))
        got = [i for i in rep.of("scope", "fail")
               if i["clause"] == "A4.7-1"]
        assert bool(got) == want, (doc, got)
    print("scope: the economics closure fails without 'protocol "
          "recipe' in the same paragraph and passes with it")


def test_the_scope_table_is_data_and_not_code():
    """A future clause must be addable without touching the script."""
    table = load_scope_table()
    assert {c["id"] for c in table["clauses"]} >= {"A4.7-1"}
    for c in table["clauses"]:
        assert c["assertion_patterns"] and c["required_phrases"]
        assert c["source"] and c["note"]
    table["clauses"].append({
        "id": "TEST-1", "family": "t", "window": "paragraph",
        "source": "(test)", "note": "(test)",
        "assertion_patterns": ["the widget is closed"],
        "required_phrases": ["at the small size"]})
    with tempfile.NamedTemporaryFile("w", suffix=".json",
                                     delete=False) as f:
        json.dump(table, f)
        path = f.name
    rep = Report()
    check_scope(rep, "# v\n\nthe widget is closed.\n", _claims(""), path)
    os.unlink(path)
    got = [i for i in rep.of("scope", "fail") if i["clause"] == "TEST-1"]
    assert got, rep.of("scope")
    print("scope: a clause added to the committed json fires with no "
          "code change")


def test_a_document_wide_clause_needs_the_sentence_only_once():
    """R8b's content is a standing statement, not a per-paragraph
    qualifier; a clause says which it is and the checker obeys."""
    doc = ("# v\n\nThe governing branch is R8b, not R8.\n\nR8's axis "
           "closures do not fire on a partial move.\n")
    rep = Report()
    check_scope(rep, doc, _claims(""))
    assert not [i for i in rep.of("scope", "fail")
                if i["clause"] == "A3C.2-R8b"]
    rep2 = Report()
    check_scope(rep2, "# v\n\nThe governing branch is R8b.\n",
                _claims(""))
    assert [i for i in rep2.of("scope", "fail")
            if i["clause"] == "A3C.2-R8b"]
    print("scope: a document-window clause is satisfied once, anywhere")


# ------------------------------------- the two documents, end to end

def test_the_committed_claims_files_parse_and_bind():
    """Both claims files must parse, name real specs, and waive only
    tags those specs contain — a waiver for a tag no spec has is a
    typo that would silently excuse nothing."""
    for path in (ORIG_CLAIMS, CUR_CLAIMS):
        c = load_claims(None, None, path)
        assert c.present, path
        tags = {t for s in c.list("specs") for t in spec_rows(s)}
        assert len(tags) == 24, (path, len(tags))
        for key in ("artifact-waiver", "row-covered-by"):
            for tag, _why in c.pair(key):
                assert tag in tags, (path, key, tag)
    print("claims: both committed blocks parse; all 24 rows resolve; "
          "every waiver names a real row")


def test_paragraph_and_fence_helpers():
    text = "a\nb\n\n```x\nnum 5\n```\n\nc\n"
    assert strip_fences(text).count("5") == 0
    assert [p for _s, p in paragraphs(text)] == ["a\nb", "```x\nnum 5\n```",
                                                 "c"]
    assert [s for s, _p in paragraphs(text)] == [1, 4, 8]
    print("helpers: fences blanked line-for-line, paragraphs located")


def main():
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
    print(f"\nALL SYNTH-LINT TESTS PASS ({len(fns)} tests): the claims "
          f"block is mandatory, the four kinds of mechanical vg3 defect "
          f"(wrong branch, dropped scope, omitted row/reading/limitation, "
          f"wrong-cell number) and the lost checkpoints each have a "
          f"pinned regression, and the scope table stays data")


if __name__ == "__main__":
    main()
