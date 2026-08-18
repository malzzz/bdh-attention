# Reviewing a synthesis document — the standing practice

2026-08-17. Not a pre-registration: a working note about how a verdict,
a result record or any other *synthesis* document gets from written to
citable. It is filed here because the pre-registration is what such a
document is checked against.

The vg3 verdict (`results/p8/vg3_verdict.md`) needed **three adversarial
audit passes**. Twelve real defects came out of them. Exactly one needed
judgement; the other eleven were divergences between a document and
artifacts that were already on disk while the document was being
written. Those eleven are now `p8diag/synth_lint.py`, and this note says
what the linter does, what it deliberately does not do, and the two
process rules the audit itself earned.

The linter was then **attacked** — 30 variants of those twelve defects,
re-planted in a document the tool had just passed clean. Most of them
got through the first cut (`02de8bc`), including a single document
carrying all six kinds at once, which exited 0. This note describes the
tool as it stands after those holes were closed; every closed hole has
a pinned regression in `p8diag/test_synth_lint.py`.

---

## 1. What the linter decides mechanically

```
PYTHONPATH=. python p8diag/synth_lint.py --doc results/p8/vg3_verdict.md
PYTHONPATH=. python p8diag/synth_lint.py --doc D --claims C --out R.json
PYTHONPATH=. python p8diag/synth_lint.py --doc D --strict     # triage gates
PYTHONPATH=. python p8diag/synth_lint.py --check artifacts --spec S.json
PYTHONPATH=. python p8diag/synth_lint.py --self-test
```

Six checks, each independently selectable (`--check`), each contributing
independently to the exit status, and each saying so when it *cannot*
run rather than passing.

| # | check | it fails when | closes |
|---|---|---|---|
| 1 | NUMBERS | a literal resolves under a **different cell** than the surrounding text names (`CELL_MISMATCH`); sits in a spec row's table line whose **own run record** does not hold it while a sibling row's does (`WRONG_ROW`); resolves **nowhere** in the measurement corpus (`UNRESOLVED_*`, default-fail); is number-waived but resolves under the wrong cell (`WAIVER_MASKS_MISMATCH`); or the clause names two cells and the figure has ≥3 decimals (`AMBIGUOUS_CELL`) | kind (4) |
| 2 | BRANCHES | the re-run instrument disagrees with the claims block (`BRANCH_MISMATCH`); a **deciding** key is computed and undeclared (`UNDECLARED_BRANCH`); a declared value rounds **across a pre-registered bar** (`PRECISION_CROSSES_BAR`); a routing conclusion carries no prose anchor or an anchor absent from the prose (`UNANCHORED_BRANCH` / `ANCHOR_ABSENT`); the prose **asserts a sibling branch** (`PROSE_BRANCH_CONFLICT`); a covered row has no run record (`ROW_RECORD_MISSING`); the prose says a row was never measured that the instrument has measured (`STALE_PROSE`) | kinds (1), (5)-in-part |
| 3 | ROWS | a spec row appears nowhere in the **prose** (fences stripped) and is not declared out of scope; a cover phrase does not exist; a row is declared out of scope while the block itself rests on it (`CONTRADICTORY_SCOPE`) | kind (3) |
| 4 | LIMITATIONS | one of the 17 DISCLOSED limitations (§A3C2.8 / §A4C2.7 / §A5C2.9, parsed from `task_designs.md`) is neither named in the **prose** nor declared deferred | kind (3) |
| 5 | ARTIFACTS | a row has no `*.jsonl` run record (`RUN_RECORD_MISSING`); no checkpoint and no waiver; a checkpoint below the 1 MB floor (`CHECKPOINT_TRUNCATED`); or a waiver that is not a disclosure (too short, or the tag appears nowhere in the prose) | kind (6) |
| 6 | SCOPE | a clause in `p8diag/scope_clauses.json` is asserted without its required phrase — or **with** a phrase that denies it (`SCOPE_PHRASE_NEGATED`) | kind (2) |

Two postures:

- **Pre-commit**, on the document: all six checks, `--strict` so triage
  gates too. A run with 184 triage lines and a PASS is not a signal a
  tired reader acts on.
- **Pre-teardown**, with no document at all:
  `--check artifacts --spec <spec>` before destroying a fleet. This is
  the check whose absence lost six checkpoints. It now asks
  `getsize() >= 1 MB`, not `exists()` — a partial rsync hands back a
  name with no weights behind it, and this repo carries a
  `results/p8/.rsync-partial` directory.

Three properties worth knowing because they are what the attacks turned
on:

- **The block is never the witness of its own scope.** Checks 1, 3, 4
  and the anchor/prose checks all read `strip_fences(doc)`. A tag named
  only in an `artifact-waiver` line, or a limitation id named only in a
  comment inside the block, is not the document discussing anything.
- **The block is cross-checked against itself.** Out-of-scope against
  declared branches; declared branch families against `specs:`; keys
  against instrumented namespaces (a misspelled key in a covered
  namespace is a fail, not a note); `family:` overrides against the
  instrument table.
- **The block is cross-checked against the prose.** This is the hole
  the first cut had: an *honest* claims block protected a document whose
  §2 had been rewritten under the wrong branch. Every routing conclusion
  now quotes the sentence that states it.

---

## 2. The claims block

A synthesis document carries a fenced ` ```synth-claims ` block of
`key: value` lines. **A document with no block fails the lint** —
branch fidelity is not attempted on prose. `--claims PATH` supplies one
out of band, which is how a document written before the convention gets
linted at all; an embedded block and an external file must parse
identically (pinned by test).

| key | form | meaning |
|---|---|---|
| `specs:` | comma list | the `p8ops/specs/*.json` the document covers. Declaring a `branch.<family>.*` whose family no listed spec maps to, or naming a row whose spec is not listed, **fails** |
| `spec-out-of-scope:` | `<spec> = <reason>` | the only way to leave a spec out; printed |
| `measurements:` | comma list of globs | optional; defaults cover `results/p8/**`. Narrowing it past the covered rows' own run records **fails** |
| `branch.<k>:` | `<value>` or `<value> @ "<prose fragment>"` | a declared branch or statistic, compared to the instrument. Dotted keys: `branch.u.family`, `branch.par.arm_b.G.par_rp_s0` |
| `cell:` | `<phrase> = <cell id>` | text near a number that mentions `<phrase>` is claiming that cell |
| `out-of-scope:` | comma list of tags | rows deliberately not discussed; may not appear in any declared branch key or `row-covered-by` |
| `row-covered-by:` | `<tag> = <phrase>` | the row is discussed under `<phrase>`, which must itself be in the prose |
| `row-derived:` | comma list of tags | this row's table figures are DERIVED reductions (a back-half mean, an L-inf distance), not logged keys, so `WRONG_ROW` is not asked of them |
| `limitation-deferred:` | comma list of `§A3C2.8 L1` | limitations deliberately not carried |
| `artifact-waiver:` | `<tag> = <reason>` | a knowingly absent checkpoint. Reason ≥ 20 chars, and the tag must appear in the prose — a waiver is a disclosure or it is nothing |
| `number-waiver:` | `<literal> = <reason>` | a number with no measurement file (an arithmetic combination, an operator estimate). Printed with its reason; it cannot cover a literal that resolves under the wrong cell |
| `family:` | `<spec> = <name>` | instrument override; a name with no instrument fails rather than going quiet |
| `# …` | comment | quote the section the value came from |

**Anchors.** These keys are the document's routing conclusions and each
must quote the sentence that states it (`ANCHOR_REQUIRED` in the
source):

```
u.family   u.r10   u.loadsweep.<tag>   ff.econ   ff.arm_class
ff.s1end.<tag>   par.arm_a.case   par.arm_a.lever
par.arm_b.level   par.arm_b.route
```

The fragment must appear in `strip_fences(doc)`; whitespace, `*` and
backticks are ignored, so a hard-wrapped, bolded sentence can be quoted
as it reads. Statistics are **not** anchored — sixty figures with sixty
quotations is a block nobody maintains.

A worked extract, from `p8diag/claims/vg3_verdict.synth-claims`:

```synth-claims
specs: p8ops/specs/vg3_u.json, p8ops/specs/vg3_ff.json

# --- §2 U. "The governing branch is R8b, not R8." + the L-inf column.
branch.u.family: R8b @ "The governing branch is R8b, not R8."
branch.u.drifting_rows: 2
branch.u.r8b_linf.u_diag_mix_s0: 0.111
row-derived: u_diag_base_s2, u_diag_mix_s0

# --- §3 FF.
branch.ff.econ: clause1-closed-at-protocol-recipe @ "the supervision-economics axis is CLOSED for FF at the §A3 protocol recipe"
cell: gate cell = 983

# --- §6 DATA LOSS. Six checkpoints exist nowhere; §6 says so and why.
artifact-waiver: par_rp_s0 = §6 DATA LOSS: the sharper loss — §A5C2.9 L3 wanted these weights
number-waiver: 14 = §6: an operator estimate (~$14 from the Vast balance delta), not sourced to a measurement file
```

Rules of thumb for writing one:

1. Transcribe, do not decide. Every value is quoted from the document's
   own prose, with the section named in the comment above it.
2. Where the document is **silent**, leave the claim absent. An
   instrument result the document never declares is the omission the
   lint exists to find; supplying it in the block hides it.
3. Do not waive what you can fix. Waivers are printed, and every printed
   waiver is a thing a reader will ask you about.

---

## 3. What is left to the adversarial reviewer

The linter classifies and reports. It does not read. These are its
declared blind spots — they are the review's agenda, not a backlog:

- **Kind (5), stale claims, in general.** A claim the wave's own data
  has refuted, stated in prose that names no row and no branch, is
  invisible. Only the narrow half is mechanical: a row the instruments
  *have* measured, described in a clause carrying a never/not-yet
  marker (`STALE_PROSE`). "None of the three obligations has been
  discharged", with no tag in the sentence, passes.
- **Prose that lies about an incident.** `§6 DATA LOSS` rewritten as
  "checkpoints were retired as unneeded, which is routine" passes every
  mechanical check: the tags are named, the waivers are long, the
  reasons are prose. No linter should be expected to catch this; a
  reader must.
- **Carrying a limitation vs disposing of one.** "§A3C2.8 L3 does not
  bear on this wave and is set aside" counts as represented. The check
  reports `LIMITATION_DISPOSED` as **triage** when a mention co-occurs
  with a disposal verb, and stops there.
- **The branch vocabulary is finite.** `PROSE_BRANCH_CONFLICT` knows
  the document-level routing tokens (R1/R8/R8b, R10(a)/(b), HIGH/LOW/
  MIDDLE, the Arm-B routes, case (i)–(v), F0/F1/F2) and one assertion
  grammar. Prose that takes the wrong branch **without naming it** is
  caught only by the anchor (the sentence the block quotes stops being
  in the document), which is why anchors are mandatory on routing keys.
- **A number that exists somewhere resolves.** Check 1 is provenance,
  not arithmetic: an invented figure that happens to coincide with some
  value in 530 measurement files resolves and is silent. `WRONG_ROW`
  narrows this for table rows, and `row-derived` turns it off where the
  column is a computed reduction — that declaration is a place a reader
  should look.
- **Families with no instrument.** `cii` has none; its claims report
  `NO_INSTRUMENT` and are unchecked. A `family:` override onto a name
  with no instrument now fails, so the silence cannot be *created*, but
  it is still silence where it already exists.
- **The scope table is only as wide as its rows.** Three clauses today
  (§A4.7-1, Amendment 6, §A3C.2 R8b). A pre-registered clause that
  grants a conclusion only under a scope, and forbids dropping it, gets
  a row — that is a data edit to `p8diag/scope_clauses.json`, not a code
  change.

---

## 4. Two process rules today earned

### (a) Split a half-right finding into its halves, and check each half separately — especially the half that flatters you

The vg3 audit's second pass filed: *"the FF economics closure was stated
without the §A4.7 scope that grants it, while the headline
correspondingly under-claimed — FF did close an axis."* Two halves. One
costs (a scope was dropped), one pays (the wave closed an axis, and the
headline should say so). Accepting the finding as a unit meant taking
the payment on the same evidence that established the cost. They needed
separate checks against §A4.7 clause 1: the closure *is* granted, and it
is granted **only at the §A3 protocol recipe**. The corrected §3 states
both halves and the scope travels with the sentence — which is exactly
the check the scope table now enforces mechanically.

The same rule ran the linter's own hardening. The adversary filed 38
attacks, several of which are two claims wearing one label: `a6` is a
paraphrase a tired second pass produces (fixed) bolted to a negation
nobody writes by accident (fixed anyway, cheaply); `a12` is a planted
claim close to vandalism (not chased) bolted to today's real residual
defect (fixed); `a22` is a deliberate silencing (not chased) bolted to a
structural fact that stands on its own — no check-1 finding except
`CELL_MISMATCH` could fail the lint (fixed by inverting the default).
The tool would have been worse if any of those had been swallowed or
refused whole.

**The asymmetry is the point.** A finding's costly half gets checked
because it stings. Its flattering half is the one that walks in
unexamined, and it is carried by the credibility of the half beside it.

### (b) When a reviewer says the evidence does not exist, ask where that kind of evidence *would* be written

The first vg3 verdict credited an ops guard with refusing two unfetched
instances. The audit said there was no evidence for that. The soft
response — withdraw the claim, say the record is unknown — is what round
two did, and it was wrong in the author's favour: it left the guard
looking neutral. The mechanism *is documented to leave a trace*: fetched
receipts land in `~/.config/vastai/fetched/`. Reading that directory
answered the question completely and in the opposite direction — w5, w6c
and w4d had receipts; w0, w1 and w3 had none, so `destroy` refused all
three and each was overridden with `--force`; two of those three are
where the data went. The reversal cost the author the "guard was correct
both times" line and produced a **six-fold** recurrence count instead of
the softened story.

The same move is why `RUN_RECORD_MISSING` exists. "Did the instrument
see every row?" has an answer on disk: every spec row leaves a `*.jsonl`
under `results/p8/`. Before the check, an instrument silently
reclassified a family from R8b to **R8** — toward the closure branch —
when two rows' science files were absent, and nothing anywhere said so.

Generalised: *a mechanism documented as leaving a trace leaves it
somewhere.* Before recording "no evidence", name the file, the
directory, the log or the record that would hold it, and go look. If
that place genuinely does not exist, say **that** — "the mechanism
leaves no trace, so the question is unanswerable" is a different and
much more useful sentence than "there is no evidence".

---

## 5. Where the two vg3 documents stand

Run 2026-08-17, after the hardening, over 531 measurement files:

- **`99d94b6`, the pre-audit verdict** (with the transcribed block
  `p8diag/claims/vg3_verdict_99d94b6.synth-claims`): **FAIL on all six
  checks** — 2 wrong-cell numbers (0.9883 and 7.9, seed 981 under a
  seed-983 heading), 34 branch failures (U declared R8 against an
  instrument computing R8b; PAR declared R3b against R4's Arm-B lever;
  G declared 0.535 against 0.5273; the whole Arm-A reading and R10(a)
  undeclared; no anchors), 16 rows absent, 17 limitations unrepresented,
  6 checkpoints missing, 2 scope drops. That is the audit's own list,
  reproduced without a reader.
- **The corrected verdict** (`results/p8/vg3_verdict.md`): numbers,
  rows, limitations, artifacts and scope **PASS**; branches **FAIL** on
  two findings, and both are real and current:
  - `STALE_PROSE` line 132 — §2 says "(`u_diag_mix_s0` has never been
    swept)". It has been: the R8b obligation was discharged in `c6d28e7`
    and the class is on disk at `results/p8/diag/`.
  - `UNDECLARED_BRANCH` — `u.loadsweep.u_diag_mix_s0 = L0` is computed
    and the document declares nothing for it.

  Both say the same thing: the document is now **older than its
  artifacts**. That is a defect of exactly the kind this note is about,
  it belongs to the verdict's author rather than to the linter, and it
  is left standing and reported rather than quietly patched.
