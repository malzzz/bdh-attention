# Semantic obligation ledger — Q-0x

Obligations mined **spec-down** from the frozen pre-registration
(`q0x_freeze_and_protocol.md`), then anchored into code. This is the audit
target: a falsifier gets ONE obligation plus its anchors, never "review
the repo".

**Every obligation carries the same fields:** claim, anchors, must-agree-with,
expected equivalence, adversarial cases, status.

**Status vocabulary** (Trail-of-Bits alignment): `full_match`,
`partial_match`, `mismatch`, `missing`, `stronger`, `weaker`.
`weaker` is the category prose review keeps missing — code that looks
stricter than it is.

> **Standing rule, added because it was violated.** Every obligation about
> a *validity flag* must carry a paired obligation that **the flag's own
> predicate is correct**. `O-08` exists because I asked a reviewer "is the
> `extrapolated` flag respected?", it correctly answered yes, I wired the
> flag through — and neither of us asked whether the flag *meant* what it
> said. It did not. Obligations inherit the blind spots of whoever mines
> them.

---

## A. Protocol obligations (spec-down)

**O-01 · reporting completeness.** Every provenance statistic reports the
survival curve, p10–p90, survival at the pre-registered horizons
{2,8,32,128,256}, distribution-free intervals, and RMST.
*Anchors:* `q0x_survival.py::summarise`. *Must agree with:*
`q0x_freeze_and_protocol.md` §2. *Equivalence:* exact.
*Adversarial:* a horizon silently dropped; curve discarded before
serialisation (this happened — fixed).

**O-02 · censoring, not concatenation.** Documents are never concatenated
for transport; a write that has not crossed threshold when its own
document ends is right-censored at the window edge.
*Anchors:* `q0x_capture.py` (per-doc storage, `concatenated: False`),
`q0x_geometry.py::transport`. *Must agree with:* §3. *Equivalence:* exact.
*Adversarial:* transport index running past the document end; censoring
time not equal to the true window.

**O-03 · the decision rule.** Primary = RMST(384) ratio; `important` iff
the 95 % CI lies wholly above 2.0; `small` iff wholly inside [0.80, 1.25];
`unresolved` otherwise.
*Anchors:* `q0x_geometry.py` (`TAU`, `IMPORTANT`, `EQUIV_LO/HI`, verdict
block). *Must agree with:* §8, §9. *Equivalence:* exact.
*Adversarial:* boundary handling (`>=` vs `>`); a doc quoting the
superseded RMST(512).

**O-04 · unit of analysis.** Every reported interval resamples whole
documents. *Anchors:* `q0x_survival.py::_cluster_map/_resample`,
`q0x_geometry.py` (`clusters=`). *Must agree with:* §9.
*Equivalence:* exact. *Adversarial:* any reported interval built without
`clusters=`; the independent unit not actually independent.

**O-05 · sample size derived, not asserted.** *Anchors:*
`q0x_cluster_power.py`. *Must agree with:* §1. *Equivalence:* exact.
*Adversarial:* a power claim whose DGP has a different sampling unit than
the experiment; a null arm with no independent variation.

**O-06 · effect-relative uncertainty.** No provenance statistic is
reportable until its uncertainty is small relative to the effect it must
distinguish. *Must agree with:* §1. *Equivalence:* conditional.

## B. Measurement-fidelity obligations (code-up)

**O-07 · one definition per pre-registered constant.** Every constant
(0.5, 384, 2.0, [0.80,1.25], horizons, starts, quantiles) has exactly one
definition, and every code path and every prose restatement agrees.
*Anchors:* `q0x_survival.py:66` (`RMST_TAU`), `q0x_geometry.py:70-76`,
`q0x_cluster_power.py:51-56`. *Status:* **mismatch — `RMST_TAU = 512`
survives the §9 amendment to 384.**

**O-08 · a validity flag's predicate is correct.** `rmst`'s
`extrapolated` is true iff the returned area actually depends on the
flat-tail assumption — i.e. iff `tau > last observed time` **and**
`S(last) > 0`. *Anchors:* `q0x_survival.py:120-139`.
*Status:* **mismatch — the predicate omits the `S(last) > 0` conjunct, so
it fires on exact values.**

**O-09 · duplicate implementations agree on value AND on flag.**
`rmst` vs `rmst_fast`; `kaplan_meier` vs `km`; `transport` vs the two
legacy `half_life`s. *Status:* **weaker — `rmst_fast` returns a bare
float and the equality assertion only ever compared values.**

**O-10 · reported numbers are artifact-traceable.** Every number in a
`results/p9/*.md` resolves to a key in a committed artifact, produced by
committed code. *Adversarial:* a figure computed in an ad-hoc script that
the shipped path cannot regenerate. *Status:* **mismatch — the
`[8.04, 10.15]` sensitivity figure cannot be produced by shipped code;
`ratio_bootstrap` takes no `flag` argument.**

**O-11 · a counterfactual arm alters exactly the named property.**
`isotropic` must remove key *geometry* and nothing else.
*Status:* **mismatch — it also destroys GQA key sharing. The model has 16
linear key heads serving 48 value heads (verified: 48 identical key-head
pairs, 16 groups of 3), and the isotropic arm draws 48 independent random
key heads.**

**O-12 · the capture reproduces the model's own operators.** Keys are
normalised exactly as the kernel does. *Anchors:* `q0x_capture.py`
(`M.l2norm`). *Status:* `full_match` (fixed; re-captured).

**O-13 · the v-independence lemma.** `M_t = u_t v_sᵀ`, so the norm ratio
does not depend on `v`. *Status:* `full_match` (independently verified).

**O-14 · the independent unit is genuinely independent.** Document
clusters must not share content. *Status:* **partial_match — 35 parquet
rows resolve to 33 distinct articles; two pairs are paragraphs of the same
article.**

## C. Claim-lifecycle obligations

**O-15 · no unstamped restatement of a withdrawn claim** anywhere in a
non-frozen document. *Status:* **mismatch — `q0x_estimator_rebuild.md`
was never patched; it still headlines "768 per arm" and says in the
present tense that the decision statistic is the RMST(512) ratio.**

**O-16 · frozen paths are never modified** (`results/p7/`,
`P8_DESIGN.md`). *Status:* `full_match`.

**O-17 · a pre-registration amendment is committed before the run it
governs.** *Status:* **mismatch — §9 and its results are in the same
commit; ordering is provable only from the session transcript.**

## D. EXPLICITLY OUT OF SCOPE

Recorded so the ledger is not mistaken for complete coverage. **These are
the classes that produced the most damaging findings so far, and no
mechanical obligation can catch them:**

- **Estimand validity** — whether the statistic answers the scientific
  question. The single worst error to date (the RMST ratio is not a
  lifetime multiplier) is invisible to every obligation above, because the
  code is correct and only its *interpretation* is wrong.
- **Sampling-frame representativeness** — 4 layers of 64, one corpus, one
  checkpoint.
- **Threshold-choice validity** — 0.5 is pre-registered, and
  pre-registering an instrument assumption does not make it right.

Anything in this section needs a reasoning attack, not a falsifier.
