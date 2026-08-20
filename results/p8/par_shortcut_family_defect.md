# DEFECT — the committed PAR shortcut family is incomplete, and the shrink wave's launch gate should have blocked

**The audited closed-form shortcut family enumerates suffix windows and
omits their prefix mirrors. Adding one omitted member raises the
criterion-level ceiling at `k_hi` = 8 from the committed **0.5117** to
**0.6138** — above the shrink wave's own **0.55** launch-block. The wave
was launched on a number that was too low because the family was
incomplete.**

**No capability conclusion changes** — the criterion bar is 0.9 and
passing rows reach 1.0000, still clear of the enlarged family — but a
pre-launch gate that was reported as PASS was in fact a FAIL, and that
must be on the record.

Found by an adversarial pass over an unrelated design
(`preexposure-design-attack`, measurement-validity lens), then reproduced
independently before acceptance.

---

## 1. The defect

`results/p8/bench/par_curriculum_shortcuts.py::det_readouts` builds every
window member as a **suffix**:

```python
for w in WINDOWS:
    out[f"parity(window-{w})"] = sum(1 for i in pos
                                     if i >= PAR_BODY - w) % 2
```

There is no `i < w` member. The mirror is not exotic: with
`PAR_BODY = 384` and `PAR_BAND = 96`, the last marker is constrained to
the final 96 positions, so counting markers in the **prefix** `[0, 288)`
returns `k` minus the band count — and since the band usually holds
exactly one marker, `parity(prefix-288) XOR 1` approximates `parity(k)`
directly. It is the obvious complement of a member already in the family.

## 2. Measured, n = 4096 fresh draws per cell

Per-pair ceilings, best over prefix windows `{96, 192, 288}` and both
orientations:

| pair | committed audit | enlarged family | |
|---|---:|---:|---|
| {3,4} | 0.5000 | **0.7061** | exceeds |
| {7,8} | 0.5117 | **0.6138** | exceeds |
| {9,10} | never audited | 0.5803 | — |
| {11,12} | never audited | 0.5564 | — |
| {13,14} | never audited | 0.5491 | — |
| {15,16} | 0.5117 | **0.5410** | exceeds |

Criterion-level (min over all four gate cells, which is what `gate_par`
is):

| law | cells | committed | enlarged | launch-block 0.55 |
|---|---|---:|---:|---|
| `k_hi` = 8 | (3,4,7,8) | 0.5117 | **0.6138** | **FAILS** |
| `k_hi` = 16 | (7,8,15,16) | 0.5117 | 0.5410 | passes |

The ceiling **decreases** with k, which is the opposite of the intuition
that far-out-of-range cells are safer — the prefix trick works best where
the band holds a larger share of the markers.

## 3. What this invalidates, and what it does not

**Invalidated: the shrink wave's pre-launch gate.**
`results/p8/prereg/par_shrink.md` §2(a) reports "Shrink-cell family max
**0.5117** … below the 0.55 launch-block used by the RP arm. **PASS — not
launch-blocked.**" Under the enlarged family that reads **0.6138 —
BLOCKED**. The wave should not have launched under its own rule.

**Not invalidated: every capability conclusion in the wave.** The
criterion is 0.9 at two consecutive gates and passing rows reach 1.0000,
against an enlarged family max of 0.6138. The margin narrows from 0.39 to
0.29 and remains decisive. Specifically:

- `par_shrink_s5`'s control pass is still not a shortcut. My verification
  in `par_shrink_verdict.md` §2 quoted 0.5117; the correct number is
  0.6138 and the conclusion is unchanged.
- The BDH 3/4-vs-0/6 confirmatory comparison at `k_hi` = 16 used a
  criterion whose enlarged ceiling is 0.5410, still far below 0.9.
- The pre-exposure finding (`results/p9/par_preexposure.md`) is
  unaffected in direction — rows score 0.000 pre-exposure and ~1.000
  after — but its §5 non-licence quoting 0.5117 is corrected here.

**Newly exposed: three pairs the probe design wanted to read have no
audit at all.** {9,10}, {11,12}, {13,14} were never in the committed
audit and, per the same reviewer, have no committed eval-pool sha in
`PAR_CELLS`. Any future reading of those cells needs both first.

## 4. Why the gate did not catch it

The launch-block is `max over the family`, so an incomplete family can
only ever produce a ceiling that is **too low** — the failure mode is
silent and always in the permissive direction. The audit was re-run and
re-fit for the shrunk law (`par_shrink_shortcuts.py`), which increased
confidence without touching the actual gap: refitting a family does not
find a member the family never had.

This is the same class as the FF finding already on record — *the
criterion bar sitting inside its own audited bounded family* — one level
down: **the bounded family itself was not bounded.**

## 5. Remedy

1. Add prefix windows (both orientations) to `det_readouts` and
   `fit_features`, and print a per-pair ceiling for **every** pair any
   gate reads, not the three currently printed.
2. Re-run the audit and restate the ceilings in the prereg and verdicts
   that quote 0.5117, as corrections rather than edits.
3. Before any cell in {9,10}, {11,12}, {13,14} is read: audit it and pin
   its eval pool in `PAR_CELLS` / `PAR_POOL_SHAS`.
4. Treat "is this family closed?" as an explicit, recurring question. The
   family has now been extended by every audit round that looked at it,
   which is the pattern `P9_REFRAME.md` §3 assumption 17 already names.

---

## 6. Epistemic status change — this is now a project-wide rule

The coordinator's ruling, and it should bind beyond PAR:

> **A max-over-family shortcut audit is monotonically optimistic.** Every
> omitted member can only *raise* the true ceiling, so "we searched and
> the max was below threshold" can never establish completeness. The
> asymmetry is structural, not a matter of searching harder.

Therefore, unless an upper bound can be **derived** over a formally
specified shortcut class:

- **Finding a strong shortcut FALSIFIES a task design.** That direction
  is sound and the audit remains valuable for it.
- **Failing to find one CANNOT CERTIFY a task design.** No amount of
  enumeration licenses "the result cannot be produced by a shortcut."

**Restated reading for every result that clears an audited ceiling** —
including the PAR passes at 1.000 against the enlarged 0.6138:

> *None of the audited shortcut mechanisms explains this result.*

and **not**

> ~~*This result cannot be produced by a shortcut.*~~

The prefix complement is the case for the rule rather than an exception
to it: it was not an exotic adversarial construction, it was the **mirror
of a member already enumerated**, and it survived every audit round —
including one I re-ran and re-fit specifically for the shrunk law and
reported as strengthening confidence.

This supersedes the certification language wherever it appears in the PAR
records, and `P9_REFRAME.md` §3 assumption 17 is upgraded from *untested
assumption* to *established defect*.
