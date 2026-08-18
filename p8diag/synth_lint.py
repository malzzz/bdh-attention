"""Pre-commit lint for a SYNTHESIS document (a verdict, a result record).

The vg3 verdict needed three adversarial audit passes to become citable.
Twelve real defects came out of those passes; exactly one of them
("U and FF converge on episode length" survived a wave that refuted the
U half) needed judgement. The other eleven were **divergences between a
document and artifacts already on disk**, and this script is what they
specify:

  1. NUMBER PROVENANCE   every numeric literal in the document is
                         resolved against the committed measurement
                         files, and the ones that resolve to a DIFFERENT
                         cell than the surrounding text names are named
                         (two FF figures were quoted from seed 981 when
                         the gate cell is seed 983).
  2. BRANCH FIDELITY     the pre-registered classifier instruments are
                         RE-RUN and compared to what the document
                         declares (U took R8's closure language on a
                         wave that routed to R8b; PAR routed a LOW
                         diagnostic to R3b, which is reachable only from
                         HIGH). A branch the instrument computes and the
                         document never declares is a finding too — that
                         is how "the PAR Arm-A reading was never
                         computed" and "U's R10(a) was dropped" surface.
  3. ROW COVERAGE        every row tag in the covered specs appears in
                         the document, or is declared out of scope
                         (three FF rows were simply absent).
  4. LIMITATION COVERAGE every DISCLOSED limitation filed in
                         §A3C2.8 / §A4C2.7 / §A5C2.9 is mentioned or
                         declared deferred (13 of 17 were unrepresented).
  5. ARTIFACT COMPLETE   every row tag has a checkpoint locally or in a
                         mirror, or an explicit waiver. This is the
                         check whose absence lost six checkpoints, and
                         it runs STANDALONE as a pre-teardown gate:
                             synth_lint.py --check artifacts \\
                                 --spec p8ops/specs/vg3_ff.json
                         with no document at all.
  6. SCOPE PHRASES       a data-driven clause-id -> required-phrase table
                         (p8diag/scope_clauses.json), seeded with §A4.7
                         clause 1: the economics closure may not be
                         stated without "at the §A3 protocol recipe".

It CLASSIFIES and REPORTS. Every check is independently selectable,
every check contributes independently to the exit status, and a check
that cannot run says so instead of passing.

THE CLAIMS BLOCK. Branch fidelity is not attempted on prose. The
document must carry a fenced ```synth-claims block of `key: value`
lines declaring the branches it takes; a document with no claims block
FAILS the lint. (`--claims PATH` supplies one out of band, which is how
a document written before this convention gets linted at all.) Keys:

  specs:            comma list of p8ops/specs/*.json the doc covers
  measurements:     optional comma list of globs for check 1
  branch.<k>:       a declared branch or statistic, compared to the
                    instrument. Nested keys are dotted, e.g.
                    `branch.u.family`, `branch.par.arm_b.G.par_rp_s0`
  cell:             `<phrase> = <cell id>` — text near a number that
                    mentions <phrase> is claiming cell <cell id>
  out-of-scope:     row tags deliberately not discussed
  row-covered-by:   `<tag> = <phrase>` — the tag is discussed under
                    <phrase>, which must itself appear in the document
  limitation-deferred: `§A3C2.8 L1` … deliberately deferred limitations
  artifact-waiver:  `<tag> = <reason>` — a knowingly absent checkpoint
  number-waiver:    `<literal> = <reason>` — a number with no
                    measurement file (an arithmetic combination, an
                    operator estimate) — the reason is printed, so a
                    waiver is a disclosure and not a silencer

Usage:
  PYTHONPATH=. python p8diag/synth_lint.py --doc results/p8/vg3_verdict.md
  PYTHONPATH=. python p8diag/synth_lint.py --doc D --claims C --out R.json
  PYTHONPATH=. python p8diag/synth_lint.py --check artifacts --spec S.json
  PYTHONPATH=. python p8diag/synth_lint.py --self-test
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CHECKS = ("numbers", "branches", "rows", "limitations", "artifacts",
          "scope")

PREREG = "results/p8/prereg/task_designs.md"
SCOPE_TABLE = "p8diag/scope_clauses.json"
DIAG_DIR = "results/p8/diag"
MIRRORS = ("~/bdh-mirror", "/mnt/lacie/bdh-mirror")
LIMITATION_SECTIONS = ("§A3C2.8", "§A4C2.7", "§A5C2.9")

DEFAULT_MEASUREMENTS = ("results/p8/*.jsonl", "results/p8/*.json",
                        "results/p8/*/*.jsonl", "results/p8/*/*.json",
                        "results/p8/*/*/*.jsonl", "results/p8/*/*/*.json",
                        "results/p8/bench/*.txt")

# A measurement file bigger than this is a per-episode dump, not a
# result table; indexing it costs minutes and resolves nothing a verdict
# quotes. Skipped files are NAMED in the record (never silently).
MAX_INDEX_MB = 4.0

# §A5C2.4 / §A5C2.2 bars, and §A5C.3's routing off them.
PAR_HIGH, PAR_LOW = 0.9, 0.6
PAR_RAMP_END = 18000
# p7/gates.py CRIT_BAR / CRIT_CONSEC, the phase-wide criterion.
CRIT_BAR, CRIT_CONSEC = 0.9, 2
U_FIRE_KEYS = ("gate_u_latest", "gate_u_retain", "gate_u_decor")


def rel(p: str) -> str:
    try:
        return os.path.relpath(p, ROOT)
    except ValueError:
        return p


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


# --------------------------------------------------------------- findings

class Report:
    """Findings, bucketed by check. `fail` decides the exit status;
    `triage` is reported just as loudly but does not gate a commit —
    the distinction is stated per finding, never inferred."""

    def __init__(self):
        self.items: list[dict] = []

    def add(self, check: str, level: str, code: str, msg: str, **extra):
        assert level in ("fail", "triage", "ok")
        self.items.append(dict(check=check, level=level, code=code,
                               msg=msg, **extra))

    def of(self, check: str, level: str | None = None):
        return [i for i in self.items
                if i["check"] == check and (level is None
                                            or i["level"] == level)]

    def failed(self, checks) -> list:
        return sorted({i["check"] for i in self.items
                       if i["level"] == "fail" and i["check"] in checks})


# ----------------------------------------------------------------- claims

CLAIMS_FENCE = re.compile(r"^```synth-claims\s*$(.*?)^```\s*$",
                          re.M | re.S)


class Claims:
    def __init__(self, text: str | None, source: str):
        self.source = source
        self.present = text is not None
        self.raw: list[tuple[str, str]] = []
        self.branch: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.pairs: dict[str, list[tuple[str, str]]] = {}
        if text is None:
            return
        for ln in text.splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            if ":" not in ln:
                raise SystemExit(f"{source}: claims line is not "
                                 f"`key: value`: {ln!r}")
            k, v = ln.split(":", 1)
            k, v = k.strip(), v.strip()
            self.raw.append((k, v))
            if k.startswith("branch."):
                self.branch[k[len("branch."):]] = v
            elif k in ("cell", "row-covered-by", "artifact-waiver",
                       "number-waiver", "family"):
                if "=" not in v:
                    raise SystemExit(f"{source}: `{k}` needs "
                                     f"`<lhs> = <rhs>`: {v!r}")
                a, b = v.split("=", 1)
                self.pairs.setdefault(k, []).append((a.strip(), b.strip()))
            else:
                self.lists.setdefault(k, []).extend(
                    [x.strip() for x in v.split(",") if x.strip()])

    def list(self, key) -> list[str]:
        return self.lists.get(key, [])

    def pair(self, key) -> list[tuple[str, str]]:
        return self.pairs.get(key, [])


def load_claims(doc_text: str | None, doc_path: str | None,
                claims_path: str | None) -> Claims:
    if claims_path:
        with open(_abs(claims_path)) as f:
            return Claims(f.read(), rel(_abs(claims_path)))
    if doc_text is None:
        return Claims(None, "(no document)")
    m = CLAIMS_FENCE.search(doc_text)
    return Claims(m.group(1) if m else None,
                  rel(doc_path) if doc_path else "(document)")


# ------------------------------------------------------------ document io

FENCE = re.compile(r"^```.*?^```\s*$", re.M | re.S)


def strip_fences(text: str) -> str:
    """Blank out fenced blocks (the claims block above all) while
    preserving line numbers, so no number in the machine-readable block
    is mistaken for a claim the prose makes."""
    return FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def paragraphs(text: str):
    """(start_line, text) per blank-line-separated block. Markdown table
    rows are their own paragraph in prose terms but sit in one block;
    that is the right granularity for the cell check, which asks what
    the SURROUNDING text names."""
    out, buf, start = [], [], 1
    for i, ln in enumerate(text.splitlines(), 1):
        if ln.strip():
            if not buf:
                start = i
            buf.append(ln)
        elif buf:
            out.append((start, "\n".join(buf)))
            buf = []
    if buf:
        out.append((start, "\n".join(buf)))
    return out


# --------------------------------------------------- 1. number provenance

# Masked before extraction: things that look like numbers and are not
# measurements. Each is replaced by same-length filler so offsets hold.
MASKS = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),                  # dates
    re.compile(r"§[A-Z]?\d[\w.]*"),                        # §A3C2.8, §7.4
    re.compile(r"\b[A-Za-z]+\d+[a-z]?\b"),                 # R8b L3 k7 w5 x256
    re.compile(r"\b[0-9a-f]{7,40}\b(?![.\d])"),            # commit shas
    re.compile(r"\bAmendments? [\d/]+"),
    re.compile(r"\b\w+=\d+(?:\.\d+)?"),                    # n=256, it=20000
    re.compile(r"\b\d+/\d+\b"),                            # 3/4, 22/25 ratios
    re.compile(r"\b(?:seed|cell|cells)[- ]\d{3,4}\b"),     # cell IDENTIFIERS,
    re.compile(r"\b(?:seed|cell)s?\s+\d{3,4}\b"),          # not measurements
)

# The trailing guard must reject a further decimal group ("2.13.0" is a
# version, not a measurement) WITHOUT rejecting a sentence-ending period
# — an earlier `(?![\w.])` silently dropped every figure that ended a
# sentence, which is where a verdict puts its conclusions.
NUM = re.compile(r"(?<![\w.§+-])(\d{1,3}(?: \d{3})+|\d+(?:\.\d+)?)"
                 r"(?!\w|\.\d)")


def mask(text: str) -> str:
    for rx in MASKS:
        text = rx.sub(lambda m: " " * len(m.group(0)), text)
    return text


SEED_MARK = re.compile(r"\b(?:seed|cell)s?[- ](\d{3,4})\b")
# Attribution scopes, innermost first: a parenthetical is its own scope
# (that is where a corrections paragraph puts the SUPERSEDED figure and
# the cell it came from), then the clause, then the paragraph.
PAREN = re.compile(r"\(([^()]*)\)")
CLAUSE_SPLIT = re.compile(r"(?:[.;!?]\s+|\n| — |\|)")
# A number inside quotation marks is a QUOTATION of another document —
# in a corrections section, usually of the very claim being withdrawn.
# The lint checks what a document ASSERTS, so a quoted number is
# resolved but never cell-checked, and is counted separately so the
# quotation marks cannot be used to smuggle an assertion past check 1.
QUOTED = re.compile(r"[\"“][^\"”\n]{0,400}[\"”]")


# Prose here is hard-wrapped at ~72 columns, so a sentence and the
# scope that qualifies it routinely sit on different lines. Soft wraps
# are joined ONE CHARACTER FOR ONE (newline -> space) so every offset
# and every line number computed from the original text still holds; a
# newline before a list marker, a table row or a heading is structure
# and is kept.
SOFT_WRAP = re.compile(r"\n(?=[^-|#\n])")


def unwrap(para: str) -> str:
    return SOFT_WRAP.sub(" ", para)


def _scopes(para: str):
    """(start, end, text) spans of the paragraph, innermost first."""
    spans = [(m.start(1), m.end(1), m.group(1))
             for m in PAREN.finditer(para)]
    flat = PAREN.sub(lambda m: " " * len(m.group(0)), para)
    pos = 0
    for piece in CLAUSE_SPLIT.split(flat):
        spans.append((pos, pos + len(piece), piece))
        pos += len(piece)
        while pos < len(flat) and CLAUSE_SPLIT.match(flat, pos):
            pos = CLAUSE_SPLIT.match(flat, pos).end()
    spans.append((0, len(para), flat))
    return spans


def doc_numbers(text: str, cells=()):
    """Every numeric literal the prose asserts, with the cell the
    surrounding text attributes it to. Fenced blocks are excluded;
    ratios, section ids, dates, `key=value` settings, cell identifiers
    and identifier-embedded digits are masked.

    The attribution walks OUTWARD from the number — parenthetical, then
    clause, then paragraph — and stops at the first scope that names a
    cell. A scope naming two cells is AMBIGUOUS and attributes none: a
    corrections paragraph legitimately holds both the superseded figure
    and its cell and the corrected figure and its cell, and guessing
    between them would manufacture findings."""
    out = []
    for start, raw in paragraphs(strip_fences(text)):
        para = unwrap(raw)
        spans = _scopes(para)
        quotes = [(q.start(), q.end()) for q in QUOTED.finditer(para)]
        masked = mask(para)
        for m in NUM.finditer(masked):
            lit = m.group(1)
            quoted = any(a <= m.start(1) < b for a, b in quotes)
            cell, ambig = None, False
            for a, b, txt in ([] if quoted else spans):
                if not (a <= m.start(1) < b):
                    continue
                found = set(SEED_MARK.findall(txt))
                for phrase, cid in cells:
                    if phrase.lower() in txt.lower():
                        found.add(cid)
                if len(found) == 1:
                    cell = found.pop()
                    break
                if len(found) > 1:
                    ambig = True
                    break
            out.append({"literal": lit,
                        "value": float(lit.replace(" ", "")),
                        "pct": para[m.end(1):m.end(1) + 1] == "%",
                        "line": start + raw[:m.start(1)].count("\n"),
                        "cell": cell, "ambiguous": ambig,
                        "quoted": quoted})
    return out


def _cell_of(line: str, running: str | None) -> str | None:
    m = SEED_MARK.search(line)
    return m.group(1) if m else running


def index_measurements(globs, max_mb=MAX_INDEX_MB):
    """value-string -> {(file, cell): (locator, hits)}.

    Every numeric leaf of every committed measurement file, keyed at 0-6
    decimal places so a document that quotes 0.3086 finds a file holding
    0.30859375. `cell` is the seed/cell the site sits under — the nearest
    preceding (or same-line) `seed NNN` / `cell NNN` marker in a text
    table, or the enclosing record's own `seed` field in json. That field
    is what makes a wrong-cell quotation visible."""
    idx: dict[str, dict] = {}
    files, skipped = [], []
    for g in globs:
        for p in glob.glob(os.path.join(ROOT, g), recursive=True):
            if os.path.isfile(p):
                files.append(p)
    for p in sorted(set(files)):
        if os.path.getsize(p) > max_mb * 1e6:
            skipped.append(rel(p))
            continue
        try:
            if p.endswith(".txt"):
                _index_text(p, idx)
            else:
                _index_json(p, idx)
        except (ValueError, UnicodeDecodeError) as e:
            skipped.append(f"{rel(p)} ({type(e).__name__})")
    return idx, sorted(set(rel(f) for f in files)), sorted(set(skipped))


def _put(idx, val, path, cell, locator):
    if val != val or val in (float("inf"), float("-inf")):
        return
    for k in range(0, 7):
        key = f"{val:.{k}f}"
        slot = idx.setdefault(key, {})
        ck = (rel(path), cell)
        if ck in slot:
            slot[ck] = (slot[ck][0], slot[ck][1] + 1)
        else:
            slot[ck] = (locator, 1)


TXT_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.]|\d)")


def _index_text(path, idx):
    running = None
    with open(path, errors="replace") as f:
        for ln_no, ln in enumerate(f, 1):
            running = _cell_of(ln, running)
            for m in TXT_NUM.finditer(ln):
                _put(idx, float(m.group(1)), path, running,
                     f"line {ln_no}")


# A list longer than this is a per-unit dump (per-episode scores, a
# permutation null, a share histogram). A verdict quotes a reduction,
# never element 316 of a 512-long array, and indexing those arrays makes
# every four-decimal number in the phase "resolve" somewhere — which
# would turn check 1 into exactly the false clean bill it exists to
# prevent. Their LENGTH is still indexed by the enclosing scalar keys.
BULK_LIST = 24


def _cell_field(obj, cell):
    v = obj.get("seed", obj.get("cell"))
    if isinstance(v, int) and 100 <= v <= 9999:
        return str(v)
    if isinstance(v, str) and v.isdigit():
        return v
    return cell


def _walk(obj, path, idx, file, cell, key):
    if isinstance(obj, dict):
        cell = _cell_field(obj, cell)
        for k, v in obj.items():
            _walk(v, path, idx, file, cell, f"{key}.{k}" if key else k)
    elif isinstance(obj, list):
        if len(obj) > BULK_LIST:
            return
        for i, v in enumerate(obj):
            _walk(v, path, idx, file, cell, f"{key}[{i}]")
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        _put(idx, float(obj), file, cell, key or "(root)")


def _index_json(path, idx):
    with open(path, errors="replace") as f:
        raw = f.read()
    if path.endswith(".jsonl"):
        for ln in raw.splitlines():
            ln = ln.strip()
            if ln:
                _walk(json.loads(ln), path, idx, path, None, "")
    else:
        _walk(json.loads(raw), path, idx, path, None, "")


def _sites(idx, lit: str, value: float, pct: bool):
    """Every site a document literal can be read off, at the precision
    the document wrote it and (for a percentage) at its fraction."""
    dec = len(lit.split(".")[1]) if "." in lit else 0
    keys = [f"{value:.{dec}f}"]
    if pct:
        keys.append(f"{value / 100:.{dec + 2}f}")
    hits = {}
    for k in keys:
        for ck, (loc, n) in idx.get(k, {}).items():
            hits.setdefault(ck, (loc, n))
    return hits


def check_numbers(rep, doc, claims, idx, index_files, skipped):
    waived = {a for a, _ in claims.pair("number-waiver")}
    nums = doc_numbers(doc, claims.pair("cell"))
    resolved = mismatch = unresolved = ambiguous = quoted = 0
    for n in nums:
        if n["literal"] in waived:
            continue
        hits = _sites(idx, n["literal"], n["value"], n["pct"])
        if not hits:
            unresolved += 1
            kind = ("count" if n["value"].is_integer() and n["value"] < 1000
                    else "figure")
            rep.add("numbers", "triage", f"UNRESOLVED_{kind.upper()}",
                    f"line {n['line']}: {n['literal']} resolves to no "
                    f"committed measurement file",
                    literal=n["literal"], line=n["line"])
            continue
        want = n["cell"]
        found = {c for (_f, c) in hits}
        if want and want not in found and found - {None}:
            mismatch += 1
            where = _show(hits)
            rep.add("numbers", "fail", "CELL_MISMATCH",
                    f"line {n['line']}: {n['literal']} — the surrounding "
                    f"text names cell {want}, but the number resolves "
                    f"only under cell(s) "
                    f"{sorted(c for c in found if c)}: {where}",
                    literal=n["literal"], line=n["line"],
                    doc_cell=want, file_cells=sorted(c for c in found if c),
                    sites=where)
            continue
        resolved += 1
        quoted += n["quoted"]
        if n["ambiguous"]:
            ambiguous += 1
            rep.add("numbers", "triage", "AMBIGUOUS_CELL",
                    f"line {n['line']}: {n['literal']} resolves, but its "
                    f"clause names more than one cell, so no wrong-cell "
                    f"check is possible — split the clause or waive it",
                    literal=n["literal"], line=n["line"])
    rep.add("numbers", "ok", "SUMMARY",
            f"{len(nums)} numeric literals: {resolved} resolved, "
            f"{mismatch} wrong-cell, {unresolved} unresolved, "
            f"{ambiguous} cell-ambiguous, {quoted} quoted from another "
            f"document ({len(waived)} waived) over {len(index_files)} "
            f"measurement files ({len(skipped)} skipped)",
            total=len(nums), resolved=resolved, mismatch=mismatch,
            unresolved=unresolved, ambiguous=ambiguous, quoted=quoted,
            files=len(index_files), skipped=skipped)


def _show(hits, k=4):
    """The most informative sites first: one that carries a cell tells
    the reader which cell the number really came from."""
    ordered = sorted(hits.items(), key=lambda kv: (kv[0][1] is None,
                                                   kv[0][0]))
    return [f"{f}:{loc} (cell {c})" for (f, c), (loc, _n) in ordered[:k]]


# ----------------------------------------------------- specs, rows, jsonl

def spec_rows(spec_path: str) -> list[str]:
    with open(_abs(spec_path)) as f:
        d = json.load(f)
    return [r["tag"] for r in d.get("runs", []) if "tag" in r]


def row_jsonl(tag: str) -> str | None:
    """The row's own run record. Tags are prefix-free only up to the
    dot, so the glob carries it: `ff_cur_s0.` never matches `_s1`."""
    hits = []
    for d in ("results/p8", "results/p8/fleet"):
        hits += glob.glob(os.path.join(ROOT, d, f"{tag}.*.jsonl"))
    if not hits:
        return None
    return max(hits, key=os.path.getsize)


def read_jsonl(path):
    recs = []
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                recs.append(json.loads(ln))
    head = next((r for r in recs if r.get("header")), {})
    gates = [r for r in recs if "it" in r]
    return head, gates


def _crit_passes(gates, key="gate_par") -> bool:
    run = 0
    for g in gates:
        run = run + 1 if g.get(key, 0.0) >= CRIT_BAR else 0
        if run >= CRIT_CONSEC:
            return True
    return False


def _median4(xs) -> float:
    """§A5C2.2: a median over an even count is the mean of the two
    middle values. Binding wherever "median of the final four" appears."""
    s = sorted(xs[-4:])
    return (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2 if len(s) % 2 == 0 \
        else s[len(s) // 2]


# --------------------------------------------------- 2. branch instruments

def instrument_u(tags) -> dict:
    """§A3C2.2 R1 (release) and §A3C2.5 R8b (drift), from p8diag/u_drift,
    plus §A3C.3/§A3C2.4's R10 on the lever-free replicate and the cached
    §A3.7 R2 load-sweep classes."""
    from p8diag.u_drift import (U_KEYS, linf_keyblind, primary_table,
                                qb_hull, r1_streak, read_run,
                                R1_CONSEC)
    from p8diag.u_loadsweep import MARGIN
    tab, _counts = primary_table()
    H = qb_hull(tab)
    out, released, drifting = {}, 0, 0
    for tag in tags:
        p = row_jsonl(tag)
        if not p:
            continue
        _h, cap, gates = read_run(p)
        if not gates:
            continue
        reads = [(g["gate_u_latest"], g["gate_u_retain"]) for g in gates]
        _filed, corrected = r1_streak(reads, H)
        back = [g for g in gates if g["it"] >= cap // 2]
        means = [sum(g[k] for g in back) / len(back) for k in U_KEYS]
        d, _near = linf_keyblind(means, tab)
        rel_ = corrected >= R1_CONSEC
        released += rel_
        drifting += d > MARGIN
        out[f"u.r1_released.{tag}"] = "yes" if rel_ else "no"
        out[f"u.r8b_linf.{tag}"] = f"{d:.4f}"
        out[f"u.drifting.{tag}"] = "yes" if d > MARGIN else "no"
        if tag == "u_diag_base_s2":
            fired = _crit_fire_u(gates)
            out["u.r10"] = ("R10(b)" if (rel_ or fired) else "R10(a)")
    out["u.released"] = str(released)
    out["u.drifting_rows"] = str(drifting)
    out["u.family"] = ("R1-release" if released
                       else "R8b" if drifting else "R8")
    for p in sorted(glob.glob(os.path.join(ROOT, DIAG_DIR,
                                           "u_loadsweep_*.json"))):
        with open(p) as f:
            d = json.load(f)
        out[f"u.loadsweep.{d['tag']}"] = d["class"]
    return out


def _crit_fire_u(gates) -> bool:
    """§A3.7 R2: all three umix keys >= 0.9 at two consecutive reads."""
    run = 0
    for g in gates:
        ok = all(g.get(k, 0.0) >= CRIT_BAR for k in U_FIRE_KEYS)
        run = run + 1 if ok else 0
        if run >= CRIT_CONSEC:
            return True
    return False


def instrument_ff(tags) -> dict:
    """§A4C.1's S1-end classifier (p8diag/ff_s1end) plus §A4.7 clauses
    1-4's economics arm, read off the criterion the same way the trainer
    scores it."""
    from p8diag.ff_s1end import (MARGIN, PILOT_MARK, classify, envelopes,
                                 read_row, terminal_signature)
    from p7.data_tasks import FF_S1_END
    qb, bound, _w = envelopes()
    lo, hi = round(qb + MARGIN, 2), round(bound + MARGIN, 2)
    out, arm, b16, b64 = {}, [], [0, 0], [0, 0]
    for tag in tags:
        p = row_jsonl(tag)
        if not p:
            continue
        _h, gates = read_jsonl(p)
        passed = _crit_passes(gates, "gate_ff")
        if "econ90_b16" in tag:
            b16[0] += 1
            b16[1] += passed
        elif "econ90_b64" in tag:
            b64[0] += 1
            b64[1] += passed
        if not any("gate_ff_s1" in g for g in gates):
            continue
        r = read_row(p, FF_S1_END)
        band = classify(r["level"], r["rise"], lo, hi)
        k = ("PASS" if r["passed_before"] else
             "PASS-LATE" if r["passed_after"] else band)
        out[f"ff.s1end.{tag}"] = k
        out[f"ff.terminal.{tag}"] = terminal_signature(r["term_value"],
                                                       r["term_unset"])
        if PILOT_MARK not in tag:
            arm.append(k)
    if arm:
        order = ["F0", "F1", "F2", "PASS-LATE", "PASS"]
        out["ff.arm_class"] = max(arm, key=order.index)
    if b16[0] and b64[0]:
        out["ff.econ"] = _ff_econ(b16, b64)
        out["ff.econ_passes"] = (f"{b16[1]}/{b16[0]} B16, "
                                 f"{b64[1]}/{b64[0]} B64")
    return out


def _ff_econ(b16, b64) -> str:
    """§A4.7 economics arm, clauses 1-4, evaluated in the filed order."""
    if b16[1] == b16[0] == 2:
        return "clause3-calibrated-b16"
    if b16[1] == 1 or b64[1] == 1:
        return "clause4-third-seed"
    if b16[1] == 0 and b64[1] == b64[0] == 2:
        return "clause2-calibrated-b64"
    if b16[1] == 0 and b64[1] == 0:
        return "clause1-closed-at-protocol-recipe"
    return "unrouted"


def instrument_par(tags) -> dict:
    """§A5C2.4's G (Arm B) and §A5C2.2's M34 / MED34 / M1516p partition
    (Arm A), both scoped by §A5C2.1 to CONTROL rows."""
    out, arm_a, G = {}, {}, {}
    for tag in tags:
        p = row_jsonl(tag)
        if not p:
            continue
        head, gates = read_jsonl(p)
        args = head.get("args") or {}
        control = args.get("model") == "gptrope"
        out[f"par.criterion.{tag}"] = ("PASS" if _crit_passes(gates)
                                       else "censored")
        crit = [g["gate_par"] for g in gates if "gate_par" in g]
        if crit:
            out[f"par.final.{tag}"] = f"{crit[-1]:.4f}"
        if not control:
            continue
        runs = [g["gate_par_run"] for g in gates if "gate_par_run" in g]
        if runs and args.get("par_running_frac"):
            g_ = _median4(runs)
            G[tag] = g_
            out[f"par.arm_b.G.{tag}"] = f"{g_:.4f}"
            out[f"par.arm_b.Gmax.{tag}"] = f"{max(runs):.4f}"
            # §A5C2.4 reports the final read beside G and forbids it
            # deciding; naming it separately is what makes "the 0.535
            # quoted was one row's final read" a mechanical finding.
            out[f"par.arm_b.final.{tag}"] = f"{runs[-1]:.4f}"
        k3 = [g for g in gates if "gate_par_k3" in g]
        if k3 and args.get("par_curriculum"):
            m34 = [min(g["gate_par_k3"], g["gate_par_k4"]) for g in k3]
            m1516 = [min(g["gate_par_k15"], g["gate_par_k16"]) for g in k3]
            post = [m for g, m in zip(k3, m1516)
                    if g["it"] >= PAR_RAMP_END]
            case = _par_case(max(m34), _median4(m34),
                             max(post) if post else 0.0)
            arm_a[tag] = case
            out[f"par.arm_a.{tag}"] = case
            out[f"par.arm_a.M34.{tag}"] = f"{max(m34):.4f}"
            out[f"par.arm_a.MED34.{tag}"] = f"{_median4(m34):.4f}"
            out[f"par.arm_a.M1516p.{tag}"] = \
                f"{(max(post) if post else 0.0):.4f}"
    if len(G) >= 2:
        vs = list(G.values())
        lvl = ("HIGH" if all(v >= PAR_HIGH for v in vs) else
               "LOW" if all(v <= PAR_LOW for v in vs) else "MIDDLE")
        out["par.arm_b.level"] = lvl
        out["par.arm_b.route"] = {
            "HIGH": "R3-or-R3b", "LOW": "R4-arm-b-lever",
            "MIDDLE": "R4b-raise-running_frac"}[lvl]
    if arm_a:
        cases = set(arm_a.values())
        out["par.arm_a.case"] = (list(cases)[0] if len(cases) == 1
                                 else "SPLIT")
        out["par.arm_a.lever"] = (_par_lever(list(cases)[0])
                                  if len(cases) == 1 else "no-lever-this-"
                                  "iteration (§A5C2.2 split seeds)")
    return out


def _par_case(m34: float, med34: float, m1516p: float) -> str:
    """§A5C2.2's branch list, evaluated IN ORDER — disjoint by ordering,
    exhaustive by the (v) catch-all."""
    if m34 < 0.60:
        return "(i)"
    if m34 >= 0.90 and med34 < 0.80:
        return "(ii)"
    if m34 >= 0.90 and med34 >= 0.80 and m1516p <= 0.75:
        return "(iii)"
    if 0.60 <= m34 < 0.90:
        return "(iv)"
    return "(v)"


def _par_lever(case: str) -> str:
    return {"(i)": "R5-double-the-warm", "(ii)": "slow-the-ramp",
            "(iii)": "hand-to-arm-b", "(iv)": "slow-the-ramp",
            "(v)": "no-lever-fires (§A5C2.2(v) amendment route)"}[case]


# §A5C2.4's distinction, generalised: some instrument outputs DECIDE a
# branch and some are "reported beside it but not deciding". A deciding
# key the document never declares is a failure (that is how the dropped
# PAR Arm-A reading and U's dropped R10(a) surface); a reported-only key
# it never quotes is triage, not a defect.
REPORTED_ONLY = ("u.r8b_linf.", "ff.econ_passes", "par.arm_b.Gmax.",
                 "par.arm_b.final.", "par.final.")


def deciding(key: str) -> bool:
    return not any(key.startswith(p) for p in REPORTED_ONLY)


FAMILY_INSTRUMENT = {"u": instrument_u, "ff": instrument_ff,
                     "par": instrument_par}
FAMILY_OF_SPEC = {"vg3_u": "u", "vg3_ff": "ff", "vg3_par": "par",
                  "par_seed_rate": "par", "cii_confirmatory": "cii"}


def families(claims, specs) -> dict:
    """spec -> family, defaulting off the spec basename and overridable
    with a `family: <spec> = <name>` claim."""
    fam = {}
    for s in specs:
        base = os.path.splitext(os.path.basename(s))[0]
        fam[s] = FAMILY_OF_SPEC.get(base, base)
    for a, b in claims.pair("family"):
        fam[a] = b
    return fam


def check_branches(rep, claims, specs):
    if not claims.present:
        rep.add("branches", "fail", "NO_CLAIMS_BLOCK",
                "the document declares no ```synth-claims block, so no "
                "branch it takes can be checked against its instrument. "
                "A synthesis document must declare its branches.")
        return {}
    fam = families(claims, specs)
    by_family: dict[str, list[str]] = {}
    for s in specs:
        by_family.setdefault(fam[s], []).extend(spec_rows(s))
    computed = {}
    for f, tags in sorted(by_family.items()):
        run = FAMILY_INSTRUMENT.get(f)
        if run is None:
            rep.add("branches", "triage", "NO_INSTRUMENT",
                    f"family {f!r} ({len(tags)} rows) has no pre-registered "
                    f"classifier instrument in p8diag/ — its claims are "
                    f"unchecked")
            continue
        computed.update(run(tags))
    declared = claims.branch
    for k, want in sorted(declared.items()):
        if k not in computed:
            rep.add("branches", "triage", "UNCHECKABLE_CLAIM",
                    f"branch.{k} = {want!r} is declared but no instrument "
                    f"computes it", key=k, declared=want)
            continue
        got = computed[k]
        if _same(want, got):
            rep.add("branches", "ok", "AGREES",
                    f"branch.{k} = {got}", key=k)
        else:
            rep.add("branches", "fail", "BRANCH_MISMATCH",
                    f"branch.{k}: the document declares {want!r}, the "
                    f"instrument computes {got!r}",
                    key=k, declared=want, computed=got)
    for k, got in sorted(computed.items()):
        if k in declared:
            continue
        if deciding(k):
            rep.add("branches", "fail", "UNDECLARED_BRANCH",
                    f"the instrument computes branch.{k} = {got!r}, a "
                    f"DECIDING key, and the document declares nothing "
                    f"for it", key=k, computed=got)
        else:
            rep.add("branches", "triage", "UNDECLARED_STATISTIC",
                    f"branch.{k} = {got!r} is computed and not quoted "
                    f"(reported-not-deciding, so not a defect)",
                    key=k, computed=got)
    return computed


def _same(want: str, got: str) -> bool:
    if want.strip() == got.strip():
        return True
    try:                       # a declared statistic, at its own precision
        w = float(want)
        g = float(got)
        dec = len(want.split(".")[1]) if "." in want else 0
        return abs(round(g, dec) - w) < 10 ** -(dec + 3)
    except ValueError:
        return False


# ------------------------------------------------------- 3. row coverage

def check_rows(rep, doc, claims, specs):
    oos = set(claims.list("out-of-scope"))
    covered = dict(claims.pair("row-covered-by"))
    seen = missing = 0
    for s in specs:
        for tag in spec_rows(s):
            if tag in doc:
                seen += 1
            elif tag in oos:
                seen += 1
                rep.add("rows", "ok", "OUT_OF_SCOPE",
                        f"{tag}: declared out of scope", tag=tag)
            elif tag in covered:
                phrase = covered[tag]
                if phrase in doc:
                    seen += 1
                    rep.add("rows", "ok", "COVERED_BY",
                            f"{tag}: covered by {phrase!r}", tag=tag)
                else:
                    missing += 1
                    rep.add("rows", "fail", "COVER_PHRASE_ABSENT",
                            f"{tag} is declared covered by {phrase!r}, "
                            f"which does not appear in the document",
                            tag=tag, phrase=phrase)
            else:
                missing += 1
                rep.add("rows", "fail", "ROW_ABSENT",
                        f"{tag} ({rel(_abs(s))}) appears nowhere in the "
                        f"document and is not declared out of scope",
                        tag=tag, spec=rel(_abs(s)))
    rep.add("rows", "ok", "SUMMARY",
            f"{seen} of {seen + missing} spec rows accounted for",
            covered=seen, missing=missing)


# ------------------------------------------------ 4. limitation coverage

LIM_HEAD = re.compile(r"^### (§A\dC2\.\d+) OPEN LIMITATIONS[^\n]*$", re.M)
LIM_ITEM = re.compile(r"\*\*(L\d+) — ([^*]+?)\*\*")


def prereg_limitations(prereg_path=PREREG):
    """The DISCLOSED limitations, from the §A3C2.8 / §A4C2.7 / §A5C2.9
    tables. Each is `(§section, Ln, title)`; the section heading is the
    anchor and the run ends at the next heading."""
    with open(_abs(prereg_path)) as f:
        text = f.read()
    out = []
    for m in LIM_HEAD.finditer(text):
        sec = m.group(1)
        if sec not in LIMITATION_SECTIONS:
            continue
        tail = text[m.end():]
        nxt = re.search(r"^#{1,3} ", tail, re.M)
        body = tail[:nxt.start()] if nxt else tail
        for lm in LIM_ITEM.finditer(body):
            out.append((sec, lm.group(1),
                        " ".join(lm.group(2).split())))
    return out


def check_limitations(rep, doc, claims, prereg_path=PREREG):
    lims = prereg_limitations(prereg_path)
    if not lims:
        rep.add("limitations", "fail", "NO_LIMITATIONS_PARSED",
                f"no DISCLOSED limitation parsed from {prereg_path} — "
                f"the check cannot run and is not passing")
        return
    deferred = set(claims.list("limitation-deferred"))
    named = 0
    for sec, ln, title in lims:
        ident = f"{sec} {ln}"
        pats = (ident, f"{sec}'s {ln}", f"{ln} of {sec}")
        if any(p in doc for p in pats):
            named += 1
        elif ident in deferred:
            named += 1
            rep.add("limitations", "ok", "DEFERRED",
                    f"{ident} declared deliberately deferred", lim=ident)
        else:
            rep.add("limitations", "fail", "LIMITATION_UNREPRESENTED",
                    f"{ident} ({title}) is neither mentioned in the "
                    f"document nor declared deferred",
                    lim=ident, title=title)
    rep.add("limitations", "ok", "SUMMARY",
            f"{named} of {len(lims)} DISCLOSED limitations represented",
            total=len(lims), represented=named)


# ---------------------------------------------- 5. artifact completeness

def _ckpt_roots():
    roots = [os.path.join(ROOT, "results/p8"),
             os.path.join(ROOT, "results/p8/fleet")]
    for m in MIRRORS:
        m = os.path.expanduser(m)
        roots += [os.path.join(m, "p8"), os.path.join(m, "p8/fleet")]
    return roots


def _ckpt_where(tag: str) -> list[str]:
    out = []
    for r in _ckpt_roots():
        for pre in ("ckpt_", "full_"):
            p = os.path.join(r, f"{pre}{tag}.pt")
            if os.path.exists(p):
                out.append(p)
    return out


def check_artifacts(rep, claims, specs):
    waived = dict(claims.pair("artifact-waiver"))
    ok = lost = 0
    for s in specs:
        for tag in spec_rows(s):
            where = _ckpt_where(tag)
            if where:
                ok += 1
                continue
            if tag in waived:
                ok += 1
                rep.add("artifacts", "ok", "WAIVED",
                        f"{tag}: no checkpoint anywhere — waived: "
                        f"{waived[tag]}", tag=tag, reason=waived[tag])
            else:
                lost += 1
                rep.add("artifacts", "fail", "CHECKPOINT_MISSING",
                        f"{tag}: no ckpt_/full_ .pt on local disk, in "
                        f"~/bdh-mirror or on the LaCie, and no waiver",
                        tag=tag, spec=rel(_abs(s)),
                        searched=[rel(r) for r in _ckpt_roots()])
    rep.add("artifacts", "ok", "SUMMARY",
            f"{ok} of {ok + lost} row checkpoints present or waived",
            present=ok, missing=lost)


# ---------------------------------------------------- 6. scope phrases

def load_scope_table(path=SCOPE_TABLE):
    with open(_abs(path)) as f:
        return json.load(f)


def check_scope(rep, doc, claims, path=SCOPE_TABLE):
    """A clause's `window` says where its scope has to be: "paragraph"
    (the default — the scope travels with the sentence, because a reader
    quoting that paragraph must carry it) or "document" (the scope is a
    standing statement the document has to make once)."""
    table = load_scope_table(path)
    text = unwrap(strip_fences(doc))
    paras = [(s, unwrap(p)) for s, p in paragraphs(strip_fences(doc))]
    checked = 0
    for cl in table["clauses"]:
        rx = re.compile("|".join(cl["assertion_patterns"]),
                        re.I | re.S)
        req = [re.compile(p, re.I) for p in cl["required_phrases"]]
        doc_wide = cl.get("window", "paragraph") == "document"
        for start, para in paras:
            m = rx.search(para)
            if not m:
                continue
            checked += 1
            hay = text if doc_wide else para
            if all(not r.search(hay) for r in req):
                where = ("anywhere in the document" if doc_wide
                         else "in the same paragraph")
                rep.add("scope", "fail", "SCOPE_PHRASE_MISSING",
                        f"line {start}: {cl['id']} — the assertion "
                        f"{' '.join(m.group(0).split())!r} is stated "
                        f"without the scope "
                        f"{cl['required_phrases']} that "
                        f"{cl['source']} attaches ({where}): "
                        f"{cl['note']}",
                        clause=cl["id"], line=start,
                        assertion=m.group(0), window=cl.get("window",
                                                            "paragraph"),
                        required=cl["required_phrases"])
                if doc_wide:
                    break
            else:
                rep.add("scope", "ok", "SCOPED",
                        f"line {start}: {cl['id']} asserted with its "
                        f"required scope", clause=cl["id"], line=start)
                if doc_wide:
                    break
    rep.add("scope", "ok", "SUMMARY",
            f"{len(table['clauses'])} clauses in {rel(_abs(path))}, "
            f"{checked} assertion site(s) found in the document",
            clauses=len(table["clauses"]), sites=checked)
    _ = claims


# ------------------------------------------------------------- self-test

def self_test():
    """Every claim this script makes about its own mechanics, pinned
    against the committed artifacts. Run by test_synth_lint.py too."""
    from p8diag.test_synth_lint import main as run_tests
    run_tests()


# ------------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--doc", default=None,
                    help="the synthesis document to lint")
    ap.add_argument("--claims", default=None,
                    help="external claims block (retrofit); otherwise "
                         "the doc's own ```synth-claims fence")
    ap.add_argument("--spec", nargs="*", default=[],
                    help="spec json(s); overrides the claims `specs:` "
                         "line and lets --check artifacts run alone")
    ap.add_argument("--check", default="all",
                    help=f"comma list of {','.join(CHECKS)} (default all)")
    ap.add_argument("--prereg", default=PREREG)
    ap.add_argument("--scope-table", default=SCOPE_TABLE)
    ap.add_argument("--max-index-mb", type=float, default=MAX_INDEX_MB)
    ap.add_argument("--fail-unresolved", action="store_true",
                    help="escalate unresolved numbers from triage to a "
                         "failure (a stricter pre-commit posture)")
    ap.add_argument("--out", default=None, help="json record path")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    want = set(CHECKS if args.check == "all"
               else [c.strip() for c in args.check.split(",")])
    bad = want - set(CHECKS)
    if bad:
        ap.error(f"unknown check(s) {sorted(bad)}; known: {CHECKS}")

    doc = None
    if args.doc:
        with open(_abs(args.doc)) as f:
            doc = f.read()
    if doc is None and want - {"artifacts"}:
        ap.error("--doc is required for every check except artifacts")

    claims = load_claims(doc, args.doc, args.claims)
    specs = args.spec or claims.list("specs")
    rep = Report()

    print(f"# synthesis lint  doc={rel(_abs(args.doc)) if args.doc else '-'}"
          f"  claims={claims.source if claims.present else 'ABSENT'}")
    print(f"# checks {sorted(want)}  specs {[rel(_abs(s)) for s in specs]}")
    print()

    needs_specs = {"rows", "artifacts", "branches"} & want
    if needs_specs and not specs:
        for c in sorted(needs_specs):
            rep.add(c, "fail", "NO_SPECS",
                    f"{c} has no row list: declare the covered specs in "
                    f"the claims block (`specs:`) or pass --spec. The "
                    f"check does not pass by being unable to run.")

    computed = {}
    if "numbers" in want:
        globs = claims.list("measurements") or list(DEFAULT_MEASUREMENTS)
        idx, files, skipped = index_measurements(globs, args.max_index_mb)
        check_numbers(rep, doc, claims, idx, files, skipped)
    if "branches" in want and specs:
        computed = check_branches(rep, claims, specs)
    if "rows" in want and specs:
        check_rows(rep, doc, claims, specs)
    if "limitations" in want:
        check_limitations(rep, doc, claims, args.prereg)
    if "artifacts" in want and specs:
        check_artifacts(rep, claims, specs)
    if "scope" in want:
        check_scope(rep, doc, claims, args.scope_table)

    if args.fail_unresolved:
        for i in rep.items:
            if i["code"].startswith("UNRESOLVED_"):
                i["level"] = "fail"

    for c in CHECKS:
        if c not in want:
            continue
        items = rep.of(c)
        fails = [i for i in items if i["level"] == "fail"]
        tri = [i for i in items if i["level"] == "triage"]
        summ = next((i for i in items if i["code"] == "SUMMARY"), None)
        state = "FAIL" if fails else ("TRIAGE" if tri else "PASS")
        print(f"## {c.upper():<12s} {state}"
              + (f"   {summ['msg']}" if summ else ""))
        for i in fails:
            print(f"   FAIL  [{i['code']}] {i['msg']}")
        for i in tri:
            print(f"   ....  [{i['code']}] {i['msg']}")
        oks = [i for i in items
               if i["level"] == "ok" and i["code"] != "SUMMARY"]
        for i in oks:
            print(f"   ok    [{i['code']}] {i['msg']}")
        print()

    failed = rep.failed(want)
    print(f"RESULT: {'FAIL' if failed else 'PASS'}"
          + (f" — checks failing: {failed}" if failed else
             " — every enabled check clean")
          + f"   ({len(rep.of('numbers', 'triage'))} numbers in triage)")
    rec = {"tool": "synth_lint",
           "doc": rel(_abs(args.doc)) if args.doc else None,
           "claims": claims.source, "claims_present": claims.present,
           "checks": sorted(want), "specs": [rel(_abs(s)) for s in specs],
           "failed_checks": failed, "computed_branches": computed,
           "findings": rep.items}
    if args.out:
        os.makedirs(os.path.dirname(_abs(args.out)) or ".", exist_ok=True)
        with open(_abs(args.out), "w") as f:
            json.dump(rec, f, indent=1)
        print(f"wrote {rel(_abs(args.out))}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
