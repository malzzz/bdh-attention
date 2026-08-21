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

---

# Part II — obligations added by attacking the ledger

Six adversarial lenses were run against Part I, each required to produce a
**worked example already in this repo** that no Part I obligation would
catch. 38 were returned; deduplicated to 26 below (four lenses
independently re-used the ids O-18…O-23, and the arm-randomness defect was
found three times). Status is as of 2026-08-20 after the Tier-1 re-run.

**Legend** — `CLOSED` fixed and verified · `OPEN` real and unaddressed ·
`SCOPE` disclosed limitation, not mechanically checkable.

## P2-A · Analysis-introduced randomness

| id | obligation | status |
|---|---|---|
| **A1** | An arm's own random draw is a variance component: re-drawn inside the resampling loop, or its spread reported. *(was M-01/MO-02/O-23)* | **CLOSED** — 16 isotropic realisations resampled per replicate |
| **A2** | Randomisation is drawn at or **below** the unit the interval treats as independent. A draw above the clustering unit is invisible to a cluster bootstrap by construction. *(M-02)* | **CLOSED** — per-unit permutations |
| **A3** | A counterfactual arm alters exactly the named property; where a cheaper *exact* removal exists, prefer it to a random draw. | **CLOSED** — `nogeom` (β=0) added |

## P2-B · Validity flags and decision fidelity

| id | obligation | status |
|---|---|---|
| **B1** | When a flag's predicate is found defective, every number published **from** it is re-derived and withdrawn if it does not survive. *(O-18/fixed-claims)* | **CLOSED** — 244/244 false positives, both prose claims withdrawn |
| **B2** | A flag must be capable of a **true positive** in the shipped design. A flag with zero sensitivity is decoration. *(O-22/fixed-claims)* | **OPEN** — at τ=384 with STARTS, a true positive needs a censored unit below 384, but censoring is only ever assigned at the window edge (≥447). `extrapolated` **can never fire truly here.** |
| **B3** | Every pre-registered rule has an implementation in the shipped decision path and serialises its verdict. A rule living only in prose is a post-hoc reading. *(M-03)* | **CLOSED 2026-08-20** — implemented (`DESIGN.secondary_verdict`), serialised, lint L8 re-derives it. It disagrees with the primary on 4 cells |
| **B4** | No conclusion via a rule other than the pre-registered one — in particular the "different from 1.0?" test the protocol bans by name. *(O-20/fixed-claims)* | **OPEN** |
| **B5** | A free parameter the prereg left unspecified but the rule requires is fixed and committed **before** data. *(M-05)* | **OPEN** — §8 says "the geometry-removed arm" and names none; `PRIMARY_ARM` was chosen in the runner |

## P2-C · Interval validity

| id | obligation | status |
|---|---|---|
| **C1** | Coverage is validated for the procedure **actually used**, in its own dependence structure — not by proxy. *(M-06/MO-05)* | **CLOSED for the ratio procedure** — `q0x_coverage.py` measures 90.7–94.7 % vs nominal 95 %. **γ intervals remain uncalibrated** |
| **C2** | A quantified coverage deficit in the validation is carried into the results document. *(MO-05)* | **CLOSED** — carried into `q0x_geometry.md` §11 and the headline |
| **C3** | Effect homogeneity across pooled strata is checked before a pooled statistic is called *the* effect. *(MO-01)* | **CLOSED** — envelope `stratified`; every primary verdict is heterogeneous but strata agree on verdict |
| **C4** | A quantile is flagged when estimable in only some contributing strata. *(MO-06)* | **CLOSED** — envelope `quantile_estimability`; 5 cells flagged, incl. L28 isotropic p90 |
| **C5** | A scalar contrast is reported as *the* effect only if constant across the distribution (quantile-ratio + hazard constancy). *(MO-04)* | **OPEN as a check** — established once by hand (§6); not mechanised |
| **C6** | Every instrument constant exposed as a flag is swept for **every** arm whose verdict is quoted. *(MO-03)* | **CLOSED** — envelope sweeps every arm; 15 of 20 cells verdict-unstable |
| **C7** | Every interval belongs to a declared analysis family; a contrast absent from the prereg is labelled exploratory. *(MO-07)* | **CLOSED** — envelope `family`, from the arm registry; lint L7 enforces |

## P2-D · Artifact provenance

| id | obligation | status |
|---|---|---|
| **D1** | Every consumer of a regenerated capture is re-derived before it is quoted; `fixed` may be claimed only when every consumer has re-run. *(O-18/O-19 provenance)* | **OPEN** — `q0x_cluster_power.json` predates the `l2norm` capture fix and was never regenerated |
| **D2** | Every intermediate binary records the identity of the code and config that produced it (digest, git rev, timestamp, full argv). *(O-19 provenance)* | **OPEN** — `q0x_streams.pt` records none |
| **D3** | An artifact records every runtime parameter that can change its numbers — seed, B, code revision. *(M-04)* | **PARTIAL** — `protocol_sha` added; seed and `boot` still absent |
| **D4** | A "re-ran and it reproduced" claim is a **single-variable** comparison, with both artifacts retained. *(O-20 provenance)* | **OPEN** |
| **D5** | A superseded capture is retired from every path that still names it. *(O-22 provenance)* | **CLOSED** — moved to `results/p9/superseded/` with a README |
| **D6** | Every analysis script emits a machine-readable artifact containing the numbers its document quotes. *(O-23 provenance)* | **CLOSED** — all three PAR scripts emit artifacts reproducing their published numbers |
| **D7** | A downstream artifact never drops an input identity an upstream stage recorded. *(X-05)* | **OPEN** — the runner drops `parquet` from the streams payload |

## P2-E · Claim lifecycle

| id | obligation | status |
|---|---|---|
| **E1** | Executable code is a claim site: docstrings, comments and printed strings are swept on withdrawal exactly as markdown is. *(OM-L1)* | **OPEN** — `p9/e0c_alignment_causal.py:3-5` still asserts withdrawn findings in the present tense |
| **E2** | A committed JSON artifact carries its own withdrawal state. *(OM-L2)* | **OPEN** — `e0c_alignment_causal.json` still ships `"verdict": "alignment_causal"` and the withdrawn magnitudes |
| **E3** | A withdrawal is discharged **per claim site**, not per document — title and abstract included. *(OM-L5)* | **OPEN** — `e0a_key_alignment.md` was declared stamped but its falsified headline survives unstamped |
| **E4** | Commit citations used as evidence anchors are stamped or resolved through an errata map. *(OM-L3)* | **OPEN** |
| **E5** | The pre-registration is **append-only**: no committed diff may delete or rewrite an existing line. *(OM-L4/O-21)* | **VIOLATED — by me.** Commit `81e5cf1` rewrote §5 of `q0x_freeze_and_protocol.md` in place, deleting three lines. Corrections must be appended, never substituted. |
| **E6** | A withdrawal is propagated to the repo-scoped **agent memory store**, which is auto-injected into every future session and is the highest-traffic surviving copy. *(OM-L7)* | **OPEN and high-traffic** — `memory/e0-provenance-numbers.md` still reads "Standing numbers … half-life 1.3–12.7 tokens, median 6.5, essentially uniform across all 48 GDN layers", which Q-0x falsified (observed medians 27/2/17/1, ~27× spread) |
| **E7** | A withdrawal enumerates the **design decisions** taken in reliance on the withdrawn finding and re-derives or re-justifies each. *(OM-L6)* | **SCOPE** — not mechanically checkable |

## P2-F · Cross-repo and execution contract

| id | obligation | status |
|---|---|---|
| **F1** | Every capture records its execution contract: device placement, library versions, TF32/bf16 reduction settings, resolved kernel path. *(X-01)* | **OPEN** — the sibling repo measured that batch geometry and call scheduling move GDN numerics; bdh-attention imports the caveat and adopts no remedy |
| **F2** | A corpus-**exhaustion** claim is verified against every split, and the split it was computed over is named. *(X-02)* | **OPEN — and the claim is wrong as written.** Frozen prereg §9 says "wikitext-2-raw contains exactly 35 documents … the WHOLE corpus". Verified: that is the **train split only**. validation adds 0, test adds **2** more documents / 2 more articles. **The ceiling is 37 documents / 35 articles, not 35 / 33.** |
| **F3** | A model is identity-bound (repo + revision or digests), not path-bound, and any published revision is verified against the bytes. *(X-03)* | **OPEN** — `e0_provenance.md:31` publishes a revision transcribed from the sibling repo and verified nowhere here |
| **F4** | The interpreter that produced an artifact is the one the repo mandates, or the divergence is recorded **in the artifact**. *(X-04)* | **OPEN** — `CLAUDE.md` mandates the bdh-poc venv; the Qwen captures require the qua-moe venv for `pyarrow`, recorded only in prose |
| **F5** | A reported n is stated in units **distinct along the axis the contrast manipulates**; a config-level replication factor is divided out. *(X-06)* | **OPEN** — 6,720 counts 48 value heads, but only **16 distinct key heads** exist; the contrast manipulates keys |

---

## Operational finding — the harness itself

During the ledger attack one agent reported that "an external process
overwrote bytes in my scratchpad, replacing my simulation output with a
fabricated line". **It was not fabrication.** The workflow gives every
concurrent agent the *same* scratchpad directory with no namespacing (217
files, no per-agent subdirs), and two agents both wrote `cover.log`; the
file now contains their interleaved output mid-line. The agent's *handling*
was correct — it discarded the value and re-ran to stdout — but its
diagnosis was wrong.

**The defect is real and is mine:** concurrent agents can silently clobber
one another's evidence files. Any future harness must namespace scratch
output per agent. Recorded because an evidence-integrity bug in the
instrument that audits the instruments is worth more than most findings.

---

## Status refresh, 2026-08-20 (end of session)

Ten Part-II items were discharged after the table above was written; their
rows are updated in place. **The remaining open set, split by what it
actually needs:**

**Needs COMPUTE (a run):**
- **γ interval coverage** — C1 is discharged for the *ratio* procedure only.
  γ's own intervals have never been calibrated, and the ratio procedure
  under-covers, so γ's are likely optimistic too. ~15 min CPU.
- **C5 mechanised** — quantile-ratio / hazard constancy as a lint check
  rather than a one-off hand computation. Minutes.
- **Sampling frame** — 4 of 64 layers is the largest standing scope limit
  and the only one compute can fix. 48 GDN layers captured 2026-08-20.

**Needs WRITING only:** B2, B4, B5, D1–D4, D7, E1–E4, F1, F3–F5.

**Cannot be fixed:** **E5** — the append-only violation at `81e5cf1` is in
history. Recorded, not reversible.

**Not a Q-0x item at all, and the real Phase-8 debt:** the PAR shortcut
family. **0.5410 is the WRONG gate for the state graph** — it is the max
over the *final-stage* cells only, while the state graph reads six cells
including {3,4} at **0.7061**. The state-graph headline rests on a τ margin
(0.7061 < the lowest threshold used, 0.80), not on a certification.
`k_hi = 8` **fails** its own launch gate (0.6138 > 0.55).
The 2×2's "11/12 vs 1/12" **pools both laws**, so half of that contrast
sits on a design that failed its own launch gate. No re-measurement fixes
that — it needs the claim restricted to k16, or a redesigned task.
