# Failure ledger — adjudicated

Each class in `failure_ledger.md` was sent to an independent reviewer
(`gpt-5.6-sol`, `model_reasoning_effort=ultra`, read-only sandbox) with
the claim, the exact implementing code, the strongest known objection, and
a standing instruction to **treat the markdown as advocacy and verify from
executable code and artifacts**. Adjudications below are mine, with the
verification I ran to settle each.

**Not one class came back clean, and two of them corrected *my own
ledger*.** Reviewer verdicts: 4 PARTIAL, 2 OBJECTION_REAL, 0 UNFOUNDED.

| item | class | reviewer | adjudication |
|---|---|---|---|
| F1 unit of analysis | B | PARTIAL | **upheld in part; my objection overstated** |
| F2 pseudoreplication wording | C | — | upheld, patched |
| F3 estimator edge cases | D | PARTIAL | **2 real bugs, both immaterial — verified** |
| F4 algebraic reduction | A? | PARTIAL | **lemma VINDICATED; 1 real fidelity gap, fixed** |
| F5 threshold / estimand | B | OBJECTION_REAL | **upheld — the estimand was wrong** |
| F6 state-graph support | C | PARTIAL | **core result STRENGTHENED; wording overreached** |
| F7 corpus ceiling | C | — | **refuted by my own power run** |
| F8 prereg chronology | E | — | upheld — git cannot prove it |
| F9 orphans | E | OBJECTION_REAL | **worse than I found: 7 docs, not 3** |

---

## F4 — the load-bearing lemma HOLDS

**Reviewer vindicated the algebra.** `γ_t = exp(g_t)` and `β_t` are
**scalars per (time, head)**, so the gate multiplies on the left and the
`v` factorisation survives; later writes are separate additive `B_j` terms
that do not enter the homogeneous transport of `B_s`; head duplication is
GQA, not mixing; RMSNorm and the output projection occur *after* state
readout and are outside the measurement; the chunked kernel is
column-separable in the value axis. `M_t = u_t v_sᵀ` is exact for every
operator on the path, for any non-zero write.

**But it found a real fidelity gap, and it was bigger than I'd have
guessed.** The model calls `l2norm(key)` **inside** the hooked function
(`use_qk_l2norm_in_kernel=True`), so the hook sees the **raw** key — and
my hook then applied a *different formula in a different precision*:
`F.normalize(x.float())` = `x/max(‖x‖,ε)` in fp32, versus the kernel's
`x·rsqrt(‖x‖²+ε)` in **bf16**.

Measured directly on a 5-document re-capture storing both:

| layer | per-vector relative difference (med / p99 / max) | RMST(384) model-exact vs hook |
|---|---|---|
| 0 | 2.1e-3 / 4.9e-3 / 7.1e-3 | 60.349 vs 60.341 |
| 57 | 2.1e-3 / 5.0e-3 / 6.8e-3 | 6.137 vs 6.139 |

So the keys really do differ at the **bf16 epsilon scale (~2e-3)**, not
1e-7 — but the effect on the reported quantity is **< 0.02 %**, and the
medians are identical. **Fixed anyway**: the capture now calls
`M.l2norm` exactly as the kernel does, and the whole measurement was
re-captured and re-run on faithful keys rather than carrying a caveat.

*Also noted:* Q-0x checks `‖βk‖ > 0` where the old code checked
`‖M_0‖ > 0`; since `v` is no longer captured a zero-`v` write cannot be
excluded. Class D, unobservable here, disclosed.

## F1 — upheld in part; my own objection was overstated

**Upheld:** the power derivation and the experiment do not share a
sampling unit (`make_sampler` draws iid lifetimes; `n_for_margin`
resamples without `clusters`). "n ≥ 768 is powered" licenses nothing about
this design. The reviewer added a point I had missed: **validate §6
encodes no target power level at all** — 768 was a grid point read off a
table by eye.

**My objection was wrong on its second half.** I wrote that `important` on
L28/L57 was "unverified at cluster level". False: `q0x_geometry.py:240`
reads `ci_cluster`, so **all four labels were cluster-level decisions from
the start**. Withdrawn.

**Also:** what I called `design_effect` is a CI **width** ratio, not
Kish's variance design effect. Renamed `ci_width_inflation` in code and
docs.

**Resolved by measurement** — `p9/q0x_cluster_power.py`, non-parametric,
resampling whole observed documents so the real heads × starts dependence
is carried intact, with a known true ratio imposed by AFT scaling and
re-censoring at each unit's own window (150 studies × 400 inner
replicates):


> **⚠ THE NULL ROW IS A TAUTOLOGY — WITHDRAWN 2026-08-20.** At `c = 1.0`
> `scaled_arm` returns `ceil(1.0 x t) = t`, so arm B is **bit-identical**
> to arm A: every replicate gives a ratio of exactly 1.0, the CI collapses
> to [1, 1], and "small 100 %" is arithmetic, not power. The deeper defect
> is that arm B is a *deterministic monotone map* of arm A at every `c`, so
> the simulation carries **zero unit-level replay scatter** — and AFT
> scaling is precisely the scalar-multiplier model that §6 shows the real
> intervention does not obey. **The claim "35 clusters are ample and
> equivalence is reachable" is therefore NOT SUPPORTED and is withdrawn.**
> A correct null needs two *independent* draws (e.g. two isotropic arms),
> which have a true ratio of 1.0 with realistic scatter. What survives:
> understated variance means real intervals are *wider*, so `unresolved`
> at a true 2.0x is if anything reinforced.

| true ratio | L0 | L1 | L28 | L57 |
|---|---|---|---|---|
| 1.00× | ~~small 100 %~~ tautology | ~~small 100 %~~ | ~~small 100 %~~ | ~~small 100 %~~ |
| 1.25× | small 100 % | small 100 % | small 100 % | unresolved 100 % |
| 2.00× | unresolved 100 % | unresolved 100 % | unresolved 100 % | unresolved 100 % |
| 3.00× | **important 100 %** | important 68 % | **important 100 %** | **important 100 %** |
| 9.00× | **important 100 %** | **important 100 %** | **important 100 %** | **important 100 %** |

~~**This refutes F7.**~~ **The refutation is itself withdrawn** — the null
row is a tautology (box above), so F7 (whether shallow equivalence is
attainable) is **reopened and unresolved**. And
the observed L0 = 1.99× / L1 = 2.00× `unresolved` is now interpretable:
a true 2.00× returns `unresolved` **100 % of the time by construction**,
because 2.0 is exactly the decision boundary. **L0/L1 are not
underpowered — they are sitting on the threshold.** L1 at a true 3.0× is
the one genuinely weak cell (68 %).

## F5 — upheld. The estimand, not just the threshold, was wrong

The reviewer's decisive computation: a scalar time multiplier requires
every within-layer quantile ratio to be equal. They are not.

| layer | isotropic/observed at p50 / p75 / p90 | PH coefficient across h=2…256 |
|---|---|---|
| 0 | 4.63 / 2.28 / 1.69 | .925 → .393 |
| 1 | 1.00 / 3.84 / 2.69 | .970 → .563 |
| 28 | 3.82 / 5.33 / 4.55 | .692 → .392 |
| 57 | 10.00 / 20.50 / 15.77 | .210 → .459 |

Proportional hazards fails too — the coefficient varies 1.72–2.36× within
layers. Censoring cannot explain it: every quoted quantile lands before
the 447-step minimum window. **So the RMST ratios are valid truncated-area
contrasts and are NOT characteristic-lifetime multipliers.** They must not
stand alone without quantiles and curves.

Two implementation consequences, both fixed: the runner **discarded the KM
curves** before serialising (making this very question unanswerable from
the artifact), and `summarise` was called **without `clusters`**, so every
per-arm quantile and survival interval in the JSON was iid and
overconfident. Re-run with curves kept and clusters passed.

Recomputing the pre-registered **secondary** endpoint with proper cluster
intervals leaves its verdicts unchanged: L0 (+32.8 pp [+30.7, +34.7] at
h=128), L28 and L57 exclude ±15 pp; L1 does not ([+13.4, +15.6]).

## F3 — two real bugs, both verified immaterial

The reviewer **could not execute** (the sandbox blocked Python) and said
so plainly rather than implying it had run tests. Its read-only findings:

- **Core KM is correct** on every edge case I was worried about —
  all-censored, singleton, zero times, heavy ties, ties mixing events and
  censorings (deaths-before-censorings convention correct), unsorted
  input. The `reduceat` rewrite is sound.
- **Bug 1:** `km_quantile`'s `+1e-12` tolerance can return a value where
  the quantile is strictly inestimable. Requires a contrived `q`; none of
  the five pre-registered quantiles hits it. Documented, not changed —
  removing the tolerance introduces the opposite error.
- **Bug 2 — and my fix for it was wrong in a more interesting way than
  the bug.** `summarise` did discard RMST's `extrapolated` flag, and I
  wired the flag through. **Neither the reviewer nor I asked whether the
  flag was correct. It was not.** The predicate fired whenever the last
  observation fell below τ, omitting the `S(last) > 0` conjunct, so it
  also fired when the curve had already reached zero and the area was
  exact. In this design censored units are assigned `times = window`
  (≥ 447 > τ = 384), so a replicate could only be flagged by containing
  **no** censored units — which forces S(last) = 0 and a zero tail.
  **Extrapolation was structurally impossible; 244 of 244 flagged
  replicates were false positives.** My quoted
  "[8.05, 10.27] → [8.04, 10.15]" was therefore a selection-biased
  subsample, not a robustness check. Fixed by making the flag a property
  of the tail term actually added; `frac_flagged` is now 0.0 everywhere.
  **This is why the ledger's standing rule exists: an obligation about a
  validity flag must be paired with one about the flag's own predicate.**

## F6 — the core result is STRONGER than I stated; the wording overreached

The reviewer executed the analysis and reconstructed row attribution.

**Pseudoreplication does not explain the result.** Mixed-parity occupancy
by trajectory at τ=0.90: BDH rows 71.9 / 82.5 / 61.9 / 67.8 / 78.9 / 61.7 %;
transformer rows **0, 0, 0, 0, 0, 0**. Equal-row BDH means are
72.7 / 70.8 / 69.1 % across the three thresholds. It separates **6/6 rows
from 0/6 rows at every threshold**, and survives truncating every
trajectory to a common 63 gates. The rows are matched on
`seed_init`/`seed_data`, `par_k_hi=16`, recipe, curriculum, cap and gate
cadence, and every retained row logs identical state coordinates.

**Two overreaches, both mine.** (1) The **"strict subset" claim is
literally false** at τ=0.90 and 0.95 — transformer-only states exist in
the artifacts (`{3}` at τ=.90, `{8}` at τ=.95). My own table disclosed the
transient; my headline and commit message then asserted "SUBSET" anyway.
That is an internal contradiction, not a rounding of language. (2) **14 of
the 24 BDH-only states occur in only one or two rows**, so the *count* is
fragile even though the occupancy contrast is not.

Adopted wording: *"Across the observed trajectories, transformer empirical
state support is almost entirely contained within BDH support;
mixed-parity competent states occur at 0/582 transformer gates and 68–72 %
of BDH gates at all three thresholds, separating 6/6 BDH rows from 0/6
transformer rows."* Uncertainty quoted at row level.

## F8 — upheld: git cannot prove the chronology

The §9 amendment and the results it governs are in the **same commit**
(`71a4411`). Ordering is provable only from the session transcript —
§9 appended `2026-08-20T10:57:47Z`, capture launched `10:58:44Z`,
measurement `11:01:16Z`. **A reviewer auditing git alone cannot verify
it.** Recorded in the protocol; future amendments commit before running.

## F9 — worse than I found: 7 documents

I found 3 orphans of the falsified layer ordering. The sweep found
contradictions in **seven** non-frozen documents, including two classes I
missed entirely:

- **`q02b_order_and_instability.md` says "order sensitivity is NOT
  established"** — but Q-0x's powered joint-shuffle arm gives
  1.02/1.19/1.75/2.14 with CIs excluding 1.0 on layers 1, 28 and 57.
  **q02b's null was itself underpowered at n=48**, and a conclusion I had
  been treating as settled is reversed.
- **`pc1_falsification_brief.md`** — the package intended for external
  adversarial review — still says "Use the Q-02 numbers" and calls Q-02
  "the decisive arm".
- Plus `e0_provenance.md` and `e0a_key_alignment.md` (the "9.6× spread,
  median 6.5 tokens, 1.3–12.7" claims, contradicted by rebuilt medians
  spanning 27×), `q02_counterfactual_replay.md`,
  `q0x_freeze_and_protocol.md` (§1 "Q-0x is FROZEN", §5 "magnitudes are
  not pinned"), and `P9_REFRAME.md` §§ around lines 1001–1126.

Nothing in `results/p7/` or `P8_DESIGN.md` requires change; both are
frozen and were correctly excluded.
