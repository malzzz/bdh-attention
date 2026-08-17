# 8E.2 — monosemanticity / WriteSAE battery: results

**Date**: 2026-08-16 · **Track**: P8_DESIGN §7 8E.2 (restored by
rev_residue R4) · **Pre-registration**:
`results/p8/prereg/battery_8e2.md`, committed at `abec9355` **before the
instrument was written or run**. Every bar, reading-order row, control
and ceiling quoted below is from that document, not from these results.

**Status: CORRECTED TWICE — v1 `b8e09a1`/`3e73a0c`, correction 1
`2434c20`/`cc3d93f` (2026-08-16), correction 2 (2026-08-17, this
version).** v1 over-claimed the causal leg; correction 1 fixed that and
introduced three faults of its own — an unsupported *mechanism* for its
new leading finding, a re-ranking that displaced the pre-registered
headline, and two places where it under-claimed what the data licenses.
§0 states what was wrong at each step, what was re-measured, and what
still stands. Everything added by either correction pass is an
**unregistered lane** and is labelled as such wherever it appears; no
pre-registered bar was moved, and no pre-registered clause was rescored.

**Co-residency, recorded per the standing instruction**: a process from an
unrelated repository (`qwen38-qua-moe`) and another wave's `cii_recall.py`
shared this GPU during the run, and other waves shared it during the
correction pass. **8E.2 therefore makes no timing, throughput or cost
claim of any kind**, and none may be added by amendment. Every endpoint
below is an EM, a rate, a purity or a CI — all co-residency-invariant.

---

## 0. Correction notice — what `b8e09a1` claimed and why it was too strong

`b8e09a1`'s subject line is pushed history and cannot be rewritten. It
read:

> *8E.2 closes NEGATIVE: ≤512 synapse addresses carry no measurable part
> of a REC binding (delta 0.000 of a 0.37–0.46 ceiling; flip 0.000,
> Wilson upper 0.002) on both acquired mult-128 raw checkpoints*

**That headline is withdrawn.** Three defects, all found by adversarial
verification of the committed files and all re-measured here:

1. **The M3 and M7 bars were not attainable at the pre-registered set
   sizes by any procedure that ranks addresses independently.** A
   *fact-oracle* — addresses ranked by the share of the probed fact's own
   read contribution they carry, which is the ordering a perfect
   *independent ranking* would nominate (a privileged-information
   upper-bound estimate, not a combinatorial supremum — see §6A.2 and the
   measured counter-example in §6A.5) — reaches Δ/Ceiling of only
   **0.048** (i1) and **0.004** (i2) at m = 32, and **0.148 / 0.056** at
   m = 512, against M3's bar of ≥ 0.50 with a CI lower bound above 0.25.
   It first reaches 0.50 at **m = 16 384** (i1) and **m = 8 192**
   (i2) — 256× to 512× the bar's registered set size (§6A). A negative
   produced against an unattainable bar does not license *"these
   addresses carry no part of the binding"*; it licenses *"at m ≤ 512
   this instrument cannot resolve the question, because the binding's
   read mass is spread over far more than 512 addresses"*. That is a
   measured statement about how a REC binding is stored, not a retreat.
   Correction 1 made it the record's headline; **correction 2 puts it back
   where the pre-registered reading order puts it** — §1.2, immediately
   after the registered headline, labelled as the major unregistered
   finding (§0.1 item 2).
2. **The headline dropped the selection qualifier.** It is universally
   quantified over address sets of size ≤ 512; the battery tested only
   *purity-selected*, matched-random, shuffled-feature and paper-raw
   sets. §11 of the first version kept the qualifier; the subject line
   and §1 did not.
3. **"The instrument had power and used it" (old §6) is deleted.** The
   sentence was an inference from the *whole-fact* interventions
   (`delfact_l`, `tp_full`) to the *row-zeroing* intervention that
   produced every headline zero, and those are different operators on
   different objects. The battery contained **no positive control** for
   `p8e2/causal.py::with_rows` at all: its self-test checked only that
   rows are cleared in `S`, never that clearing them reaches the readout.

**What survives, and is unchanged.** The registered-lane M1 failure and
the N4 degeneracy (§4); the family breakdown (§5); the C3
uncontrolled-vs-controlled dissociation, whose discriminating legs are
all discovery-side (§7); every committed number in §2, §4, §5, §6, §7.
Re-running the causal conditions in the correction pass reproduced the
committed `ctrl_m*` and `abl_m*` EMs **exactly** on all three arms, and
reproduced `noop` and `abl_m32` **episode by episode**
(1 972/1 972, 1 963/1 963, 2 000/2 000 —
`n3reg.json:per_episode_reproduction_of_committed`).

**What correction 1 added** (all unregistered, all with their own
measurement files): the missing positive control and the reachability
curve (§6A, `power_curve.json`, `power_{arm}_c{0..19}.json`); the N3
control as pre-registered (§9, `n3reg.json`); the N2 matched-random sets
written into the committed causal JSONs (§13); a corrected V-1 inference
(§3.1); and four limitations that were not stated (§10.8–§10.11).

### 0.1 Second correction (2026-08-17) — what correction 1 got wrong

Correction 1 was itself checked by an independent referee, which returned
*fix_required*. Five things, all closed here; none of them moves a
pre-registered clause, and the first three change what this record
**says**, not what it measured.

1. **A mechanism its own lane contradicts, withdrawn.** Correction 1
   offered the probed fact's small share of the level read (5.7 % / 9.8 %)
   as *"the structural reason"* for the unreachability. The oracle curve
   refutes that as an explanation: at m = 8 192 the oracle has captured
   0.982 of the fact's own contribution and reaches only +0.317 of
   ceiling, while m = 16 384 — whose extra 8 192 addresses carry under
   2 % more of that contribution — reaches +0.765. Captured mass does not
   predict the endpoint. **The mechanism is not established**; the finding
   is the measured curve. §6A.2 now says so and lists what is ruled out
   as an explanation, including two new measurements (§6A.4).
2. **The pre-registered headline restored.** Prereg §12 row 3 — the row
   that fired — designates the **C3 dissociation** as the headline when
   the paper-method lane simultaneously reports "concept synapses", and it
   does. v1 led with the ≤ 512 negative and correction 1 led with the
   unregistered reachability lane; both displaced it. §1.1 is now the
   registered headline, §1.2 the reachability finding as the major
   *unregistered* result it is, §1.3 the purity-search negative. The two
   re-rankings are logged as a deviation (§9).
3. **The prereg amendment's universal form is caveated by a further
   append.** Amendment A1.1 states *"could not have been met … by ANY
   selection procedure"* without the upper-bound-estimate caveat this
   record and `p8e2/power.py` carry. Since the prereg binds future
   readings, **Amendment A2** appends the caveat into the amendment text
   itself — with a *measured* counter-example (§6A.5).
4. **Two under-claims repaired.** (a) The oracle lane licenses, in its own
   right, a stronger statement than "the purity-selected sets did
   nothing" — §11 now states it. (b) The one control this lane was
   missing, a **matched-size random control at large m**, had not been
   run. It has now been run on all three arms and committed
   (§6A.4, `randbig.json`): it is what turns the large-m end of the curve
   from "you eventually lesioned the level" into a statement about *which*
   addresses.
5. **Five numeric/reporting minors**: four CI cells per subject arm and one
   positive-control cell in §6A disagreed with `power_curve.json` and are
   corrected against it (no bar-critical row moved); *"underperforms the
   reachable maximum at every m"* is restated with the m from which it
   holds; `verdict.json`'s unmarked withdrawn V-1 inference is disclosed
   in §13 (the file itself is deliberately left unedited); the rendered
   report's misquotation of the deleted sentence is fixed; and the s0
   arm's non-monotonicity is named as what it is — a live counter-example
   to the oracle-as-upper-bound framing (§6A.5).

---

## 1. Verdict

Three findings. **§1.1 is the headline the pre-registered reading order
designates**, and it leads for that reason, not because it is the most
interesting one here — following the registered order when a later
finding feels more striking is the whole point of having registered it.
§1.2 is the major *unregistered* finding and §1.3 the purity-search
negative, scoped by §1.2. The reading order (§12 of the prereg) is
applied mechanically in `p8e2/analyze.py::reading_order`; the first
matching row is the verdict of the *registered* claim. The ordering
history of this record — v1 and correction 1 both led with something
else — is logged as a deviation in §9.

| lane | row | verdict |
|---|---|---|
| **π_ctx over the full declared budget — the pre-registered lane** | **3** | **NULL — no monosemantic structure above the search budget** |
| π_ctx restricted to eligible units — unregistered refinement (§10) | 5 | **INSTRUMENT INFLATION** — the untrained model clears the same bar |
| z-statistic — unregistered addition | — | **VOID** (its own null is numerically unbounded; §10) |

### 1.1 Headline, per reading-order row 3 — the uncontrolled method reports thousands of "concept synapses" where the controlled one reports none

Row 3 fired (M1 fails in the pre-registered lane) and its registered
instruction is explicit: *"Report the max-statistic null distribution, the
untrained arm (N5) and the paper-method lane (C3) side by side. If the C3
lane simultaneously reports 'concept synapses', **that dissociation is the
headline**."* The C3 lane does report them (§7):

> On the same activations, at the same levels, on both acquired mult-128
> raw-norm F3 checkpoints: the paper's own method — post-hoc raw
> selectivity, no null, no eligibility filter, no intervention — reports
> **5 324–14 275 units at π_raw ≥ 0.9 per level (ℓ = 1–5)**, including
> hundreds nominated for specific KEY and VAL bindings, with top-1 raw
> purity of **1.000** for the 20 frozen KEY concepts at ℓ = 1–3. Run
> through the identical method, **one label shuffle reproduces 18–25 % of
> that yield at ℓ = 1–3 on i1 and 20 % at ℓ = 1 and ℓ = 3 on i2**
> (1 064–1 803 units; the exception is i2 at ℓ = 2, where the shuffle
> yields 62), and the method offers no way to tell which. Under the
> max-statistic null at the declared budget of **2.07 × 10⁸ tests** the
> FWER-0.05 threshold is **1.0** — *none* of them
> survives. Restricted to units that fire on ≥ 1 % of positions with
> AUC ≥ 0.90, **every** survivor is a TOKEN or ROLE detector: at ℓ\* = 5,
> 907 (i1) / 903 (i2) CMUs, **zero** on KEY, **zero** on VAL, **zero** on
> IS_PROBED_FACT. An **untrained** model at the same config clears the
> same eligible-lane bar (181 CMUs, 9 concepts).

That is the dissociation, and it is the durable contribution of this
battery: the evidence class the claim rests on is reproduced in
substantial part by chance at the same search budget, and what survives a
null is surface-token and role structure. Its four legs are checked
against the correction passes in §7: legs 1, 2 and 4 are **discovery-side**
and use no causal bar at all, so nothing in §6A touches them; only leg 3
(the paper-set ablation) needed re-scoping, and it keeps its comparative
form. One qualification in the paper's favour is recorded there too:
training does create real high-purity structure, more than the untrained
arm has — role, token and position structure. And the N5 comparison is at
a ~3× different sparsity operating point (§5), which weakens the
INSTRUMENT INFLATION reading of leg 4 without touching legs 1–3.

### 1.2 Major unregistered finding — a REC binding's read mass is distributed over ≫ 512 addresses at ℓ\*

Measured, not inferred (§6A, unregistered lane — it scores no registered
clause and is reported second for that reason, not because it is weaker):

> On both acquired mult-128 raw-norm F3 checkpoints, at ℓ\* = 5, the
> **best-case** address set — ranked by an oracle that is handed the
> probed fact's own writes — needs **m ≈ 8 192–16 384 of the level's
> 32 768 addresses** to remove half of what deleting the whole fact's
> writes at that level removes. At the bar's registered size m = 32 the
> oracle reaches **0.048** (i1) and **0.004** (i2) of that ceiling; at
> m = 512 it reaches **0.148** and **0.056**. A **uniformly random set of
> the same size** moves the ratio by at most **+0.0055** anywhere on that
> range up to m = 16 384 — half the level — so the curve measures *which*
> addresses are removed, not how many (§6A.4).

**The mechanism is not established, and this record does not offer one.**
Correction 1 attributed the floor to the probed fact's small share of the
level read (5.7 % / 9.8 %); its own lane contradicts that (§6A.2), as it
does every other single-number summary of the removed set tested here.
What is licensed is the curve itself.

Consequences, stated plainly:

- **M3 (Δ/Ceiling ≥ 0.50, CI lower > 0.25) and M7 (flip ≥ 0.20 and
  ≥ 0.25 × Transplant) were unreachable at m ≤ 512 on these checkpoints
  by any procedure that ranks addresses independently** — including one
  handed the answer. The estimate is a privileged-information
  upper-bound **estimate, not a combinatorial supremum**: a cleverer
  *set* of the same size is not formally excluded, and on the V-1 arm one
  is not merely conceivable but **measured** (§6A.5). The bars were
  calibrated in prereg §10 against the measured per-*level* ceiling but
  never against the measured per-*address* write footprint — the same
  rev_residue R9 error class the prereg set out to avoid, one level down.
- The M3 ratio's numerator (row zeroing) and denominator (whole-fact
  write subtraction) are **different operators**. Zeroing *every* row of
  ℓ\* reaches only **0.817** (i1) / **0.692** (i2) of the ceiling, so the
  bar's ratio has no route to 1.0 at any m (§10.11). (Zeroing rows also
  deletes every other fact's writes at those addresses, and LayerNorm can
  partly compensate a uniform loss of read mass — a plausible account of
  the gap, not one this battery tested.)

### 1.3 Subordinate finding — the purity search, correctly scoped

**C1 fails, on both checkpoints, in the same way** — and the failure is
now reported at the resolution the instrument actually has:

- **M3 fails**: Δ_targeted / Ceiling_{ℓ\*} = **0.000**, bootstrap 95% CI
  **[0.000, 0.000]**, against a *measured* Ceiling_{ℓ\*} of **0.370**
  (i1) / **0.460** (i2). **Scope**: at m = 32 the reachable maximum was
  0.048 / 0.004, so this failure discriminates only between "the
  purity-selected set does nothing" and "it does at most a few percent of
  the ceiling". It does **not** license a claim about what 32 addresses
  can carry.
- **M7 fails**: flip **0.000**, Wilson 95% **[0.0000, 0.0019]** on
  n = 1 972 (i1) and **[0.0000, 0.0020]** on n = 1 963 (i2), against a
  measured Transplant_{ℓ\*} of **0.549** / **0.408**. **Scope**: the
  oracle flip at m = 32 is 0.005 / 0.000 — the endpoint's own floor.
- **M5 (beats matched-random) fails**: gap 0.000, CI [−0.001, 0.000].
- M4 and M6 pass **vacuously** — the intervention changes nothing
  anywhere, so it is trivially specific and the shuffled-feature null is
  trivially dead.
- **M8** holds *for the negative*: both checkpoints agree exactly.

The sharpest single statement the data supports, with its scope attached:

> Ablating the 32 most concept-selective synapse addresses at ℓ\* returns
> the **identical answer on 1 972 / 1 972 episodes** (i1) and
> **1 963 / 1 963** (i2) as the depth-preserving control — the same
> episode-by-episode outcome, not merely the same rate; at m = 512 the
> agreement is 1 970/1 972 and 1 961/1 963. At those set sizes a
> fact-oracle moves EM by 0.018 / 0.002 (m = 32) and 0.055 / 0.026
> (m = 512), so what this rules out is that the purity search found
> anything *even at the few-percent scale the set size permits*.

**And the statement the oracle lane licenses in its own right** — stronger
than "the purity-selected sets did nothing", and the reason the negative
is worth reporting at all:

> At ℓ\* = 5 on these two checkpoints, **no set of ≤ 512 addresses
> obtained by ranking addresses independently on *any* statistic — a
> fact-privileged oracle handed the probed fact's own writes included —
> removes more than 0.148 (i1) / 0.056 (i2) of the level ceiling, or
> flips more than 0.130 / 0.023.** The purity-selected sets are one point
> inside that bound, at 0.000.

Scope on that sentence, carried with it wherever it is quoted: it is a
bound over **independently ranked** sets, not a search over all
≤ 512-subsets, and the oracle that anchors it is a
privileged-information estimate — §6A.5 exhibits a same-size set that
beats the oracle on the V-1 arm, so the bound's form matters.

Reading-order row 3's own gloss ("the strongest negative available")
needs the qualification in §10: in the pre-registered lane **nothing
could have passed**, because the threshold itself came out degenerate.
The causal leg is a real measurement of a real intervention (§6A.1 is its
positive control) at a resolution §6A quantifies.

---

## 2. Preconditions (§5 O1–O4) — the reference frame

All four ran on **unmodified P7 code**. Each ships its own file.

### O1 — behavioural reference · `results/p8/8e2/battery_m128_i{1,2}.json`

| endpoint | m128_i1 | m128_i2 | `bdh128d_f3_s0` (V-1 control) |
|---|---|---|---|
| K1 EM | 0.890 | 0.785 | 1.000 |
| K2 EM | 1.000 | 0.960 | 0.535 |
| **K4 EM** | **0.985** | **0.945** | **0.245** |
| K6 EM | 0.775 | 0.715 | 0.200 |
| K8 EM | 0.660 | 0.510 | 0.145 |
| per-probe EM | 0.960 | 0.935 | 0.247 |
| all4_track_rate | 0.850 | 0.780 | 0.000 |
| **query_blind_rate** | **0.000** | **0.000** | **0.980** |
| wrongkey_stored_leak | 0.790 | 0.795 | 1.000 |
| state full / reset / nofact | 0.950 / 0 / 0 | 0.945 / 0 / 0 | 0.220 / 0 / 0 |

(V-1 column from the frozen `results/p7/battery_bdh128d_f3_s0.json`, read
only.) The subjects do query-conditioned selection; the V-1 control does
not. That contrast is what R4 said the battery had to wait for — and, per
§3.1, it is also the contrast the V-1 *gate* should have been reading.

**Raw-128 activation census** (the number the prereg needed and the record
did not have — the only mult-128 census on file was a *denom* checkpoint):
x density per level, i1 `[0.205, 0.199, 0.202, 0.212, 0.251, 0.440]`,
i2 `[0.201, 0.203, 0.206, 0.208, 0.229, 0.328]`; gate density i1
`[0.0084, 0.0072, 0.0076, 0.0089, 0.0167, 0.0234]`. Raw-128 is **denser**
than denom-128 (`bdh128d_f3_s0`: x 0.103–0.202). Measured over all
ctx-eligible corpus positions rather than the probe's last token, the
density is 0.119–0.184 (`disc_i1_l*.json:x_density_ctx`).

**This census was in hand before the causal leg ran, and §10 did not use
it.** At 0.12–0.44 density, 4 096 addresses per head and 8 heads, the
number of addresses carrying any of the fact's write at ℓ\* is in the
thousands; a 32-address bar was already implausible from this table
alone. §6A measures it directly.

### O2 — surgery reference and the per-level ceiling · `surgery_m128_i{1,2}_k{2,4}.json`

K = 4, n = 100, every condition identity-gated:

| condition | i1 | i2 |
|---|---|---|
| noop | 0.98 | 0.97 |
| del_fact (all levels) | **0.000** | **0.000** |
| del_filler (matched) | 0.98 | 0.97 |
| transplant | 0.95 | 1.00 |
| keep_static_only | 0.09 | 0.27 |
| keep_rot_only | 0.91 | 0.78 |
| del_fact_L0 … L5 | 0.92 / 0.66 / 0.63 / 0.75 / 0.51 / 0.50 | 0.92 / 0.72 / 0.62 / 0.71 / 0.55 / 0.47 |

### O3 — exactness · `o3_exactness_{i1,i2,s0}.json`

`ledger_identity_check` on 25 held-out episodes per arm: max relative
error **4.51e-06** (i1), **4.27e-06** (i2), **4.26e-06** (s0), against the
1e-3 gate. Passes on raw-128 and on denom-128.

### O4 — level registration · `o4_level.json`

Computed and written **before any selectivity statistic existed**, from a
different measurement (O2's K=4 profile), exactly as §5 O4 requires:

| ℓ | 0 | 1 | 2 | 3 | 4 | **5** |
|---|---|---|---|---|---|---|
| Ceiling_ℓ (pooled) | 0.055 | 0.285 | 0.350 | 0.245 | 0.445 | **0.490** |

**ℓ\* = 5.** Every ℓ ≥ 1 clears the 0.10 in-scope floor, so reading-order
row 2 ("no testable level") does not fire. See §10.10: the O4 rule and
the selectivity search are **unaligned**, and ℓ\* = 5 is the level where
the discovery lane found the *least* key-selective structure.

---

## 3. Instrument-validity gates (§9)

| gate | requirement | result | discriminating? |
|---|---|---|---|
| **V-1** capability linkage | the query-blind `bdh128d_f3_s0` **must fail** M3 and M7 | **passes as scored**: M3 ratio 0.000, flip 0.000, on n = 2 000 (`causal_s0_c*.json`) | **NO — see §3.1** |
| **V-2** pipeline correctness | π_ctx for KEY at ℓ = 0 must sit at chance (1/62 = 0.0161) | **passes**: max over eligible units **0.0241**, median **0.01613**, vs a null p95 of 0.257 (i1) / 0.327 (i2); at chance on all four arms | yes |
| **V-3** exactness | ledger ≤ 1e-3; every surgical condition identity-gated per episode | **passes**: O3 above; per-episode gate drops **28/2 000** (i1), **37/2 000** (i2), **0/2 000** (s0) | yes |

V-2 is the strongest available confirmation that the pipeline measures
what it claims: at ℓ = 0, `x_sparse` is an exact function of the token id
(proved in `p8e2/test_8e2.py::test_level0_theorem`, max deviation < 1e-5),
so KEY purity must be at chance *as a theorem*. It came out at 0.01613 —
1/62 to four figures — while **TOKEN purity at the same level is 1.000**.
That is the token-identity ceiling, present exactly where §7.3 predicted.

### 3.1 V-1 as scored is non-informative — and the contrast that does the work

**Correction.** The first version of this record inferred *"All three
instrument-validity gates pass, so the result stands."* **That inference
does not follow.** V-1 requires the query-blind checkpoint to *fail* M3
and M7. It fails them (0.000 / 0.000) — but so does **every arm**,
including both acquired subjects, and (per §6A) so would an oracle
address set at m ≤ 512 on the subjects. A battery in which no targeted
intervention of that size moves anything passes V-1 **automatically**, so
the gate as scored cannot distinguish *"the battery measures
selection-supporting structure"* from *"the battery measures nothing"*.

The discriminating contrasts exist in the data. They are behavioural and
whole-fact, not m ≤ 32:

| contrast | m128_i1 | m128_i2 | `bdh128d_f3_s0` |
|---|---|---|---|
| **K4 EM** (O1) | 0.985 | 0.945 | **0.245** |
| **query_blind_rate** (O1) | 0.000 | 0.000 | **0.980** |
| all4_track_rate (O1) | 0.850 | 0.780 | **0.000** |
| noop EM on corpus E (§6) | 0.961 | 0.941 | **0.268** |
| **whole-fact transplant at ℓ\*** (§6) | **0.549** | **0.408** | **0.002** |
| Ceiling_{ℓ\*} (§6) | 0.370 | 0.460 | 0.268 |

The subjects' answers are redirected by moving the probed fact's writes;
the query-blind checkpoint's are not (0.002, i.e. chance for a specific
nonce out of 400 is 0.0025). *That* is the capability linkage V-1 was
written to certify, and it holds. A future battery should score V-1 on a
condition the subjects **pass** and the control **fails**, not on one
everything fails.

A second, sharper contrast comes out of the correction pass and is
reported because it cuts against the easy reading of §1.2 (§6A.3): on
`bdh128d_f3_s0` the fact-oracle **does** reach the M3 bar at m = 512
(Δ/Ceiling 0.622) and 0.910 at m = 2 048, while the acquired subjects
reach 0.148 / 0.056 at the same m. The distributedness in §1.2 is
therefore **not** a generic property of this architecture or of this
instrument — it is a property of these acquired checkpoints, measured
against a checkpoint where the same instrument resolves the question
easily. **Confound, stated**: `bdh128d_f3_s0` differs from the subjects
in norm (denom vs raw) *and* in acquisition, so this contrast shows the
floor is not universal; it does not attribute the difference to
acquisition.

---

## 4. The N4 null — what the declared search budget does to the paper's statistic

Budget: 196 608 unit-sites × 1 051 concepts = **2.066 × 10⁸ tests**, over a
1 000-episode discovery corpus (250 708 tokens, 241 708 ctx-eligible),
200 label shuffles preserving every per-concept marginal.

| lane | N4 threshold = 95th pct of the max statistic | max over 200 draws | median |
|---|---|---|---|
| **π_ctx, all 196 608 unit-sites (pre-registered)** | **1.0000** | 1.0000 | **1.0000** |
| π_ctx, eligible units only (fire ≥ 1%) — i1 | 0.7929 | 0.8467 | 0.6894 |
| π_ctx, eligible units only — i2 | 0.8542 | 0.9191 | 0.7020 |
| π_ctx, eligible units only — untrained (N5) | 0.6830 | 0.7163 | 0.6326 |

**The pre-registered statistic is saturated.** At 2.07e8 tests the maximum
purity reachable under pure label noise is 1.0 in the median shuffle — so
no observed value can exceed the FWER-0.05 threshold, and M1 is
unfalsifiable in that lane. This is a first-class result: it is the direct,
quantitative answer to P7_RESEARCH §3.4's *"no baseline given the same
search budget"*. Given the same search budget, the paper's statistic has
**zero** discriminating power.

Per-family thresholds (i1, eligible lane, 95th pct / Bonferroni-over-7):
TOKEN 0.102/0.111, KEY 0.257/0.296, VAL 0.499/0.626, ROLE 0.645/0.705,
POSITION 0.358/0.383, RECENCY 0.371/0.384, IS_PROBED_FACT 0.793/0.844.

---

## 5. M1 / M2 — what clears, and what it is

`disc_{arm}_l{0..5}.json` and `.npz`; counts in
`verdict.json:arms.*.M1M2`.

| clause | i1 | i2 | verdict |
|---|---|---|---|
| **M1**, pre-registered lane | 0 units | 0 units | **fails** |
| **M1**, eligible lane | 6 598 CMUs at ℓ ≥ 1, 55 concepts | 8 298 CMUs, 48 concepts | passes (bar: ≥ 20 units, ≥ 5 concepts) |
| **M2** as written (π_ctx ≥ 0.50 × π_raw) | 1.00 of CMUs | 1.00 of CMUs | passes |

**But the family breakdown settles what those CMUs are.** A CMU is a unit
clearing the threshold with AUC ≥ 0.90 and firing rate ≥ 1%. On both
trained checkpoints, at every level, **100 % of CMUs win on a TOKEN or a
ROLE concept. Zero win on KEY, zero on VAL, zero on IS_PROBED_FACT.**

| level | i1 CMUs (families) | i2 CMUs (families) |
|---|---|---|
| 0 | 186 (TOKEN 186) | 275 (TOKEN 272, ROLE 3) |
| 1 | 765 (TOKEN 765) | 1 305 (TOKEN 1 300, ROLE 5) |
| 2 | 1 340 (TOKEN 1 231, ROLE 109) | 1 714 (TOKEN 1 617, ROLE 97) |
| 3 | 1 483 (TOKEN 1 168, ROLE 315) | 2 437 (TOKEN 2 091, ROLE 346) |
| 4 | 2 103 (TOKEN 1 434, ROLE 669) | 1 939 (TOKEN 913, ROLE 1 026) |
| **5 = ℓ\*** | 907 (ROLE 476, TOKEN 431) | 903 (ROLE 580, TOKEN 323) |

**At ℓ\* not one of the 20 frozen KEY concepts has a CMU at all.** The
single most KEY-selective eligible address at ℓ\*, over all 20 concepts,
reaches π_ctx of only 0.065–0.392 (i1, median 0.145) and 0.054–0.528 (i2,
median 0.161) — below even the family-restricted KEY threshold (0.257 /
0.327), let alone the global one. The causal leg was nevertheless run on
these sets, so the strongest available candidate got a fair test — at the
level the O4 rule picked, which is also the level with the weakest
candidates (§10.10).

**N5 (untrained arm)** clears the same bar: 181 CMUs at ℓ ≥ 1 spanning
9 concepts, at its own identically-constructed threshold — which is why the
eligible lane reads row 5, INSTRUMENT INFLATION, rather than row 4 or 6.
Its CMUs are also exclusively ROLE and TOKEN.

> **Caveat on the row-5 reading, stated where the reading is drawn.** The
> N5 arm is **not sparsity-matched** to the subjects. Its x-density over
> ctx-eligible positions is 0.500–0.501 at every level with 32 768/32 768
> units eligible, against 0.119–0.184 and 18 490–21 209 eligible units on
> i1 (`disc_untr_l*.json` vs `disc_i1_l*.json:x_density_ctx`). Its
> eligible-lane null p95 is correspondingly lower (0.683 vs 0.793/0.854),
> so "an untrained model clears the same bar" is a comparison at a
> **~3× different operating point**, not at a matched one. The
> INSTRUMENT INFLATION reading is therefore weaker than the first version
> of this record implied: it says the *threshold construction* survives a
> change of operating point badly, which is still a defect, but it is not
> a like-for-like demonstration. A density-matched untrained arm is
> follow-on work (§12).

---

## 6. The causal leg (§8 I1–I4, §9 N2/N3/N7)

20 frozen concepts × 100 episodes on corpus **E** (disjoint from the
discovery corpus D by the `disc` predicate — 1 229 vs 1 260 pairings, zero
shared), unit sets found on D, ~48 conditions per episode, every condition
exact write algebra on a per-episode ledger.
Files: `causal_{i1,i2,s0}_c{0..19}.json` (which now also carry the 20 N2
matched-random unit sets per concept — §13).

**N2 is now auditable from the committed files** (it was not before: only
the scalar `matched_random_relaxed` shipped). Over all 400 stored draws
per arm, against the m = 32 target set: per-head allocation matches
**exactly 400/400** on both subjects; the norm-decile histogram matches
exactly on 380/400 (i1) and 342/400 (i2) and the firing-rate-decile
histogram on 382/400 and 346/400 — the mismatches are exactly the
declared relaxation cases, where a (head, norm-decile, rate-decile) cell
had too few eligible units and the draw fell back to the same head
(`matched_random_relaxed`: 20 of 12 800 slots on i1, all in *shield*; 60
on i2, in *wheel*, *cat*, *shield*; 0 on s0). No draw overlaps the target
set on any arm.

| condition | i1 (n = 1 972) | i2 (n = 1 963) | s0 / V-1 (n = 2 000) |
|---|---|---|---|
| noop | 0.961 | 0.941 | 0.268 |
| **N3 depth-preserving control (m = 32)** | **0.962** | **0.941** | **0.268** |
| **I1 ablation (m = 32)** | **0.962** | **0.941** | **0.268** |
| matched-random mean (R = 20) | 0.962 | 0.941 | 0.267 |
| N7 shuffled-feature harvest | 0.960 | 0.941 | 0.267 |
| C3 paper-method set (top-32 by π_raw) | 0.961 | 0.941 | 0.267 |
| I2 read-path ablation | 0.962 | 0.941 | 0.268 |
| concept-absent ablation (M4) | 0.961 | 0.941 | 0.267 |
| **delete the fact's writes at ℓ\* (Ceiling)** | **0.592** | **0.481** | 0.000 |
| delete the fact's writes at all levels | 0.001 | 0.000 | 0.000 |
| **whole-fact transplant at ℓ\* (Transplant)** | **0.549** | **0.408** | 0.002 |
| **I3 targeted transplant (m = 32)** | **0.000** | **0.000** | 0.000 |
| I4 activation clamp on the steered read | 0.000 | 0.000 | 0.000 |
| donor-only baseline | 0.000 | 0.000 | 0.000 |

### m-curve (§9 N11) — flat everywhere it was measured

| m | 1 | 4 | 16 | **32** | 128 | 512 |
|---|---|---|---|---|---|---|
| Δ = EM(ctrl) − EM(abl), i1 | 0.000 | −0.001 | 0.000 | **0.000** | +0.001 | −0.000 |
| Δ, i2 | 0.000 | 0.000 | 0.000 | **0.000** | +0.001 | 0.000 |
| flip rate, both | 0.000 | 0.000 | 0.000 | **0.000** | 0.000 | 0.000 |

The curve stops at m = 512 because the prereg's sweep does (§7.2). §6A
continues it to the whole level with oracle sets, which is where it turns
out to move.

### The bar, clause by clause

| clause | bar | i1 | i2 | | reachable at m ≤ 32? |
|---|---|---|---|---|---|
| M1 | ≥ 20 units, ≥ 5 concepts, ℓ ≥ 1 | 0 (registered lane) | 0 | **fail** | n/a (discovery-side) |
| M2 | π_ctx ≥ 0.50 × π_raw | 1.00 | 1.00 | pass as written; see §5 | n/a |
| **M3** | Δ/Ceiling ≥ 0.50, CI lower > 0.25 | **0.000, CI [0.000, 0.000]** (Ceiling 0.370, CI [0.348, 0.392]) | **0.000, CI [0.000, 0.000]** (Ceiling 0.460, CI [0.437, 0.485]) | **fail** | **NO** — oracle max 0.048 / 0.004 (§6A) |
| M4 | \|ΔEM\| ≤ 0.05, CI upper < 0.10 | 0.000, CI [0.000, 0.000] | 0.000 | pass (vacuously) | vacuous |
| **M5** | Δ_targeted − Δ_random ≥ 0.10 and > 95th pct of R = 20 | **−0.000**, random p95 = 0.001 | **0.000**, random p95 = 0.000 | **fail** | **NO** — needs Δ ≥ 0.10 EM, oracle gives 0.018 / 0.002 |
| M6 | Δ_shuffled ≤ 0.05 and 0 units above threshold | 0.002, CI [0.000, 0.003]; perm-0 max 0.688 < 0.793 | 0.000; perm-0 0.727 < 0.854 | pass | vacuous |
| **M7** | flip ≥ 0.20 and ≥ 0.25 × Transplant, CI excludes 0.05, donor-only ≤ 0.02 | **0.000**, Wilson [0.0000, 0.0019]; Transplant 0.549; donor-only 0.000 | **0.000**, Wilson [0.0000, 0.0020]; Transplant 0.408 | **fail** | **NO** — oracle flip 0.005 / 0.000 (§6A) |
| M8 | every clause on both checkpoints, no tuning | — | — | holds, for the negative | — |
| STRONG | ratio ≥ 0.80, flip ≥ 0.50 × Transplant at m ≤ 8 | not reached | not reached | — | **NO** at any m for i2 (max 0.692) |

**What the causal leg does and does not establish.** It establishes that
the sets the selectivity search nominates, and every control set of the
same size, produce the *identical* answer on essentially every episode —
a real measurement of a real intervention (§6A.1). It does **not**
establish that ≤ 512 addresses cannot carry a binding, because at those
sizes the endpoint's reachable maximum is 0.048 / 0.004 of the ceiling
(§6A.2). The first version of this record said "the instrument had power
and used it"; the correct statement is that the instrument had power
**against whole-fact interventions**, which is where the 0.370–0.549
numbers come from, and had almost none against 32-address interventions,
which is where the zeros come from.

---

## 6A. Reachability, the positive control, and the size control — UNREGISTERED lanes, added by the correction passes

Files: `power_{i1,i2,s0}_c{0..19}.json`, `power_curve.json` (P1/P2,
correction 1); `randbig_{arm}_c{0..19}.json`, `padset_{arm}_c{0..19}.json`,
`randbig.json` (P3/P4, correction 2). Code: `p8e2/power.py`,
`p8e2/run_power.py power|randbig|padset`, `p8e2/analyze_power.py`,
`p8e2/analyze_rand.py`. Tests:
`p8e2/test_8e2.py::test_row_ops_positive_control`,
`::test_probe_read_capture`, `::test_power_shares`; and, for the P3/P4
lanes and their aggregator, `::test_randbig_lane`, `::test_padset_lane`,
`::test_stage_episode_streams`, `::test_analyze_rand_aggregate`,
`::test_analyze_rand_leaves_power_curve` (added 2026-08-17: the correction
pass's own instrument code had shipped untested).

**These lanes are not pre-registered and score no pre-registered
clause.** Each ran on **exactly the episodes the causal leg ran on** — it
replays the causal driver's own RNG stream, and its per-episode `noop`
array is element-wise identical to the committed one (P2 and P3 both:
1 972/1 972 on i1, 1 963/1 963 on i2, 2 000/2 000 on s0 —
`randbig.json:*.per_episode_noop_identity_vs_committed_causal`), so every
comparison below is within-episode. P3 draws its random ADDRESS sets from
a separate RNG stream so the episode stream is bit-identical to P2's.

### 6A.1 P1 — the positive control the battery was missing

Every headline zero in §6 (`abl_m*`, `tp_m*`, `rand*`, `shuf_abl`,
`paper_abl`, `absent_abl`) comes from one function,
`p8e2/causal.py::with_rows(mode='zero')`. The committed self-test
(`test_row_ops`) checked only that it clears rows **in `S`**. Nothing in
the committed evidence excluded a silently inert intervention. It is
**not inert**:

| check | i1 | i2 | s0 |
|---|---|---|---|
| EM with the whole level (32 768 addresses) zeroed | **0.961 → 0.660** | **0.941 → 0.623** | 0.268 → 0.245 |
| smallest m on the grid at which a read-optimal set moves EM | 2 048 | 2 048 | 16 |
| smallest m at which a fact-oracle set's Δ has a CI excluding 0 | **16** | **128** | 4 |
| committed mean gold logit, m = 32 ablation − noop | **+3.0e-03** | −5.1e-06 | −1.6e-04 |
| committed mean gold logit, m = 512 ablation − noop | −3.8e-03 | −5.0e-03 | −1.4e-03 |
| committed mean gold logit, `delfact_l` − noop | **−8.12** | **−6.82** | **−3.05** |

The last three rows are read off the **committed** `causal_*.json`
`gold_logit` fields, i.e. they were already in the record: the m = 32
ablation perturbs the gold logit at the 1e-6…1e-3 level and the whole-fact
deletion moves it by 3–8 nats.
(The i2 m = 32 cell read −1.0e-05 in correction 1; its measurement file,
`power_curve.json:arms.i2.positive_control.committed_gold_logit_shift.abl_m32`,
says **−5.1e-06**. Corrected here; the row's purpose — the perturbation is
at the 1e-6…1e-3 level — is unaffected.) The zeros in §6 are therefore real
measurements of an intervention that is genuinely tiny, not a broken code
path.

Three CPU self-tests now enforce this permanently: the empty set is a
bit-identical no-op; zeroing the whole level moves the logits materially;
zeroing the single highest-read-mass address moves them by a strictly
nonzero amount.

### 6A.2 P2 — the reachability curve

Addresses at ℓ\* are ranked by an **oracle** given the probed fact's own
writes: `score(h,n) = ‖ q_last[h,n] · dS_fact[h,n,:] ‖`, the share of the
fact's contribution to the level's state read that the address carries.
Δ and Ceiling are both measured against `noop` (at m ≤ 512 the N3 control
and `noop` differ by ≤ 0.001; `noop` is used so the reference stays fixed
as m grows to the whole level, where a permutation control is no longer a
small perturbation). CI = 10 000-resample bootstrap **clustered by
concept** (n = 20), as prereg §11 requires for ratios.

**m128_i1** — Ceiling 0.369, Transplant 0.549, n = 1 972. (The probed
fact's whole write contribution is **5.7 %** of the ℓ\* state read. That
number is reported because it is measured, **not** as an explanation of
the curve — see the mechanism note below.)

| m | oracle captures | EM(abl) | **Δ/Ceiling** | 95 % CI | oracle flip |
|---|---|---|---|---|---|
| 1 | 0.023 | 0.960 | +0.003 | [+0.000, +0.007] | 0.000 |
| 4 | 0.052 | 0.960 | +0.003 | [−0.003, +0.008] | 0.000 |
| 16 | 0.109 | 0.949 | +0.034 | [+0.022, +0.049] | 0.001 |
| **32** | 0.151 | 0.944 | **+0.048** | [+0.032, +0.070] | **0.005** |
| 128 | 0.267 | 0.930 | +0.087 | [+0.065, +0.110] | 0.027 |
| **512** | 0.453 | 0.907 | **+0.148** | [+0.130, +0.167] | **0.130** |
| 2 048 | 0.744 | 0.895 | +0.181 | [+0.156, +0.206] | 0.356 |
| 8 192 | 0.982 | 0.844 | +0.317 | [+0.268, +0.371] | 0.523 |
| 16 384 | 1.000 | 0.679 | **+0.765** | [+0.693, +0.839] | 0.547 |
| 32 768 (all) | 1.000 | 0.660 | +0.817 | [+0.746, +0.890] | 0.549 |

**m128_i2** — Ceiling 0.460, Transplant 0.408, n = 1 963. (Probed fact's
whole write contribution: **9.8 %** of the ℓ\* state read.)

| m | oracle captures | EM(abl) | **Δ/Ceiling** | 95 % CI | oracle flip |
|---|---|---|---|---|---|
| 1 | 0.023 | 0.942 | −0.002 | [−0.005, +0.000] | 0.000 |
| 4 | 0.046 | 0.943 | −0.004 | [−0.009, −0.001] | 0.000 |
| 16 | 0.087 | 0.941 | +0.000 | [−0.007, +0.006] | 0.000 |
| **32** | 0.117 | 0.939 | **+0.004** | [−0.006, +0.013] | **0.000** |
| 128 | 0.212 | 0.934 | +0.016 | [+0.004, +0.027] | 0.001 |
| **512** | 0.399 | 0.915 | **+0.056** | [+0.041, +0.073] | **0.023** |
| 2 048 | 0.756 | 0.878 | +0.137 | [+0.112, +0.164] | 0.170 |
| 8 192 | 0.991 | 0.697 | **+0.530** | [+0.486, +0.575] | 0.388 |
| 16 384 | 1.000 | 0.629 | +0.680 | [+0.626, +0.733] | 0.408 |
| 32 768 (all) | 1.000 | 0.623 | +0.692 | [+0.637, +0.747] | 0.409 |

**The m an oracle needs to reach a given fraction of the ceiling** (the
headline number this lane exists to produce):

| fraction of Ceiling_{ℓ\*} | m128_i1 | m128_i2 |
|---|---|---|
| **0.25** | **8 192** | **8 192** |
| **0.50** (the M3 bar) | **16 384** | **8 192** |
| **0.80** | 32 768 (the whole level) | **never** — max 0.692 |

For M7: an oracle donor-row transplant first reaches the 0.20 absolute
bar at m = 2 048 (i1) / 8 192 (i2), and the 0.25 × Transplant bar at
m = 2 048 on both.

**The V-1 arm, `bdh128d_f3_s0`, for comparison** (Ceiling 0.268 from a
noop of 0.268, n = 2 000; its probed fact is **24.5 %** of the ℓ\* state
read — 2.5–4× the subjects' share):

| m | 32 | 128 | **512** | 2 048 | 8 192 | 32 768 |
|---|---|---|---|---|---|---|
| oracle captures | 0.138 | 0.433 | 0.774 | 0.959 | 1.000 | 1.000 |
| **Δ/Ceiling** | +0.077 | +0.232 | **+0.622** | **+0.910** | +0.228 | +0.082 |

It reaches 0.25 and 0.50 of its ceiling at **m = 512** and 0.80 at
m = 2 048 — the bar the subjects cannot reach below m = 8 192. **Its curve
is non-monotone above m = 2 048, and that is not only an artifact to
explain away**: a strict superset with more captured mass produces a
4× smaller effect, which makes the arm a live counter-example to reading
the oracle as an upper bound at all. §6A.5 turns it into a *measured*
one. §3.1 draws the acquisition inference and states the norm/acquisition
confound.

A **read-mass oracle** (rank by `|q|·‖S[n,:]‖`, the most damaging
ablation of the level's *total* read) is reported alongside in
`power_curve.json`. It removes 66.5 % / 74.4 % of the level's state read
at m = 512 with ΔEM = −0.0005 / −0.0015 (i.e. the ablation very slightly
*raises* EM; quoted signed rather than as "0.000" because the sign is
real and the direction is conservative against the finding), and
91.8 % / 92.1 % at m = 2 048 with
Δ/Ceiling of only 0.030 / 0.024. **Removing read *mass* is not the same
as removing the *binding*** — that dissociation is measured. The usual
account of it (LayerNorm renormalizes a uniform loss of scale, so what
matters is the direction the fact's own writes contribute) is a
**hypothesis this lane does not test**, and §6A.4 shows it does not
survive as a general rule either: a random half of the level, which
removes 50.3 % / 50.5 % of the total read *and* 50.4 % / 50.7 % of the
fact's own contribution, moves the ratio by +0.0055 / −0.0011.

### 6A.2.1 The mechanism is NOT established — and correction 1's was wrong

Correction 1 wrote that the probed fact's 5.7 % / 9.8 % share of the
level read *"is the structural reason: the binding is not stored at a few
addresses to be found"*. **That explanation is withdrawn.** Its own lane
refutes it, four ways:

| what would have to predict the endpoint | what the data shows |
|---|---|
| the fact's share of the level read (5.7 % / 9.8 %) | s0's share is 24.5 % and its curve is *non-monotone*, peaking at 0.910 and falling to 0.082; the share orders the arms but not the curves |
| how much of the fact's own contribution the set captures | i1 m = 8 192 captures 0.982 → **+0.317**; m = 16 384 captures 1.000 — the extra 8 192 addresses carry **< 2 %** more — → **+0.765**. i2: 0.991 → +0.530 vs 1.000 → +0.680 |
| the same, at matched capture across set types | a random 16 384-set captures **0.504** of the fact's contribution and moves **+0.0055**; the oracle's 512-set captures **0.453** and moves **+0.1484** (§6A.4) |
| how much of the level's total read the set removes | the read oracle removes 66.5 % / 74.4 % at m = 512 for ΔEM **−0.0005 / −0.0015**, and 91.8 % / 92.1 % at m = 2 048 for 0.030 / 0.024 |
| set size | three **equal-size** 16 384-address sets on i1: oracle top half **+0.7651**, uniform random half **+0.0055**, oracle *bottom* half **−0.0014** (§6A.4) |

One positive structural fact does survive, and it is the reason no
additive summary works: **the endpoint composes superadditively along the
oracle's own ranking.** On i1, ablating ranks [0, 8 192) gives +0.317 and
ablating ranks [8 192, 16 384) **alone** gives −0.001 — yet ablating
their union gives +0.765. On i2, +0.530 and −0.001 give +0.680. EM is a
thresholded readout (an argmax over an answer set), so effects need not
add; what this rules out is any account in which the set's removed
*mass* — of the fact, or of the level — is the operative variable.

**So the finding of §1.2 is the measured curve, not an explanation of
it.** Two accounts consistent with the shape are named and left untested
here: a thresholded readout that only flips once the surviving read is
degraded past some margin, and LayerNorm renormalization of scale losses.
Distinguishing them needs a logit-margin lane, not an EM lane (§12).

**Caveat, carried with every number in this section.** These oracles are
**privileged-information upper-bound estimates, not combinatorial
suprema**. They use per-episode quantities no discovery procedure can see
(the probed fact's own write set; the actual probe query at ℓ\*), and
they rank addresses independently rather than searching subsets, so a
cleverer *set* of the same size is not formally excluded — and on the V-1
arm one is exhibited (§6A.5). What is excluded is any procedure that
ranks addresses **independently** by a statistic weaker than the truth —
which is every procedure the battery ran, and every procedure the paper's
evidence class describes.

### 6A.3 What the curve does and does not say

- It **does** say the M3/M7 bars were unattainable at m ≤ 512 on these
  two checkpoints **by any independent ranking**, so §1.3's negative is
  scoped to "the purity search found nothing even at the few-percent
  scale the set size permits".
- It **does not** rescue the purity search. At m = 32 the oracle moves
  EM by 0.018 (i1) / 0.002 (i2) and the purity-selected set moves it by
  exactly 0.000; at m = 512, 0.055 / 0.026 versus 0.000. **Restated with
  its range** (correction 1 said "at every m it was run at", which is not
  supported at small m on i2): the purity search underperforms the
  reachable maximum at **every m where the reachable maximum is itself
  distinguishable from zero — m ≥ 16 on i1 and m ≥ 128 on i2**
  (`power_curve.json:*.fact_oracle.ratio_ci`). Below that the oracle's own
  effect is not distinguishable from the purity set's 0.000, and on i2 at
  m = 4 it is *negative* (−0.004 [−0.009, −0.001]).
- It **does not** generalise to other levels, other norms, other
  families, or other set-selection rules (§11), and the s0 contrast in
  §3.1 shows the floor is not a property of the architecture.
- It **does not** establish a mechanism (§6A.2.1).

### 6A.4 P3 — the matched-size RANDOM control (second correction pass)

Files: `randbig_{i1,i2,s0}_c{0..19}.json`, `randbig.json`. Code:
`p8e2/run_power.py randbig`, `p8e2/analyze_rand.py`.

Without this control the large-m end of §6A.2 is readable as *"you
eventually lesioned the level"*. It is the direct check on that reading —
one more condition per episode, on episodes already scored, no new corpus
and no training — and it was not run by correction 1; it is run here. In each
episode of the causal leg — same RNG stream, `noop` element-wise
identical to the committed causal leg on all three arms (1 972/1 972,
1 963/1 963, 2 000/2 000) — a **uniformly random** m-subset of the
level's 32 768 addresses and the **fact-oracle's own top m** are ablated
at the same m, so the pair differs only in *which* addresses are removed.
Random address sets come from a separate RNG stream, so the episode
stream is bit-identical to P2's; the oracle column below reproduces the
committed P2 numbers to four decimals in a fresh process.

**Δ/Ceiling, random vs oracle at matched size** (concept-clustered
bootstrap CI, n = 20):

| arm | m | random Δ/C | 95 % CI | random captures | random removes of level read | oracle Δ/C |
|---|---|---|---|---|---|---|
| i1 | 512 | **+0.0000** | [+0.0000, +0.0000] | 0.022 | 0.019 | **+0.1484** |
| i1 | 2 048 | +0.0055 | [+0.0013, +0.0110] | 0.070 | 0.067 | +0.1813 |
| i1 | 8 192 | +0.0027 | [−0.0055, +0.0113] | 0.256 | 0.254 | +0.3173 |
| i1 | **16 384** | **+0.0055** | [−0.0085, +0.0194] | **0.504** | **0.503** | **+0.7651** |
| i2 | 512 | −0.0011 | [−0.0058, +0.0034] | 0.025 | 0.023 | +0.0565 |
| i2 | 2 048 | −0.0011 | [−0.0034, +0.0000] | 0.074 | 0.072 | +0.1373 |
| i2 | 8 192 | −0.0033 | [−0.0095, +0.0034] | 0.260 | 0.257 | +0.5305 |
| i2 | **16 384** | **−0.0011** | [−0.0078, +0.0066] | **0.507** | **0.505** | **+0.6800** |
| s0 | 512 | +0.0019 | [−0.0123, +0.0157] | 0.020 | 0.026 | +0.6224 |
| s0 | 16 384 | +0.0150 | [−0.0225, +0.0502] | 0.504 | 0.510 | +0.1794 |

(Random and oracle are quoted to four decimals here because the random
column sits within a hundredth of zero and three-decimal rounding of it
invites exactly the arithmetic slip §0.1 item 5 is about; the oracle
column reproduces `power_curve.json` to that precision.)

**Oracle rank bands, ablated alone** (same episodes; the band
[8 192, 16 384) is exactly the set whose *addition* to the top 8 192
lifts i1 from +0.317 to +0.765):

| arm | band | size | captures | removes of level read | Δ/Ceiling | 95 % CI |
|---|---|---|---|---|---|---|
| i1 | ranks [8 192, 16 384) | 8 192 | 0.023 | 0.025 | **−0.0014** | [−0.0055, +0.0029] |
| i1 | ranks [16 384, 32 768) | 16 384 | 0.000 | 0.005 | −0.0014 | [−0.0041, +0.0000] |
| i2 | ranks [8 192, 16 384) | 8 192 | 0.018 | 0.040 | −0.0011 | [−0.0057, +0.0034] |
| i2 | ranks [16 384, 32 768) | 16 384 | 0.000 | 0.010 | +0.0000 | [−0.0034, +0.0033] |
| s0 | ranks [8 192, 16 384) | 8 192 | 0.000 | 0.001 | +0.0000 | [+0.0000, +0.0000] |

**What this licenses.** Three sets of **16 384 addresses each** — half the
level — on i1: the oracle's top half moves **+0.7651** of ceiling, a
uniformly random half **+0.0055**, the oracle's *bottom* half **−0.0014**.
The large-m rise is therefore about *which* addresses are removed, at
matched size; the reachability curve is not a lesion-size curve. It also
kills the "captured mass" account (§6A.2.1): the random half captures
0.504 of the fact's own read contribution — more than the oracle's
m = 512 set, which captures 0.453 and moves +0.1484, twenty-seven times
as much.

**Disagreement with the referee that proposed this control, from my own
run.** It reported random sets moving EM by *exactly* 0.000 at
m = 512, 2 048, 8 192 and 16 384 on i1, from two concepts (n = 198). Over
all 20 frozen concepts (n = 1 972) exactly 0.000 holds only at m = 512;
at m = 2 048 the random effect is +0.0055 of ceiling with a CI excluding
zero (ΔEM = +0.002, i.e. 4 episodes of 1 972), and +0.0027 / +0.0055 with
CIs including zero at 8 192 / 16 384. The conclusion is unchanged and the
correct statement is the bounded one: **a random set moves the ratio by at
most +0.0055 (i1), between −0.0011 and −0.0033 (i2) and at most +0.0150
(s0) anywhere up to half the level**, against oracle values up to
+0.7651.

### 6A.5 P4 — the oracle is not a supremum, and here is a set that beats it

Files: `padset_{i1,i2,s0}_c{0..19}.json`, `randbig.json`
(`P4_oracle_is_not_a_supremum`). Code: `p8e2/run_power.py padset`.

The caveat above ("a cleverer *set* of the same size is not formally
excluded") was stated in correction 1 as a formal reservation. On the V-1
arm it is a fact. Because s0's curve is non-monotone, a same-size
competitor is constructible **from the oracle's own ranking**: take its
top 2 048 and pad to 8 192 with 6 144 addresses out of its inert tail
(ranks 16 384–22 528, which ablated alone move nothing — §6A.4). Effects
do not add (§6A.2.1), so whether the construction works is an empirical
question. It was measured, in the same episodes:

| arm | set (size 8 192) | Δ/Ceiling | 95 % CI | beats the oracle's top 8 192? |
|---|---|---|---|---|
| **s0** | fact-oracle top 8 192 | +0.228 | [+0.123, +0.330] | — |
| **s0** | **top 2 048 + 6 144 tail** | **+0.910** | [+0.888, +0.932] | **YES, by +0.682** |
| i1 | fact-oracle top 8 192 | +0.317 | [+0.268, +0.371] | — |
| i1 | top 2 048 + 6 144 tail | +0.176 | [+0.151, +0.200] | no (−0.141) |
| i2 | fact-oracle top 8 192 | +0.530 | [+0.486, +0.575] | — |
| i2 | top 2 048 + 6 144 tail | +0.135 | [+0.109, +0.163] | no (−0.395) |

So on s0 the fact-oracle's top-m is **demonstrably not** the best m-set,
by a wide margin, at m = 8 192. Stated exactly, because the arithmetic
matters: on s0 the padded set is **episode-identical to the oracle's own
top 2 048** — the 6 144 padding addresses are completely inert, and
`randbig.json:P4_oracle_is_not_a_supremum.arms.s0` shows `orc_m2048` and
`pad_m8192` agreeing on every field to full precision. So what P4
exhibits on s0 is the top-2 048 effect *preserved* at size 8 192, not a
distinct set that finds more of the binding. That is still a genuine
counter-example to the supremum framing — a same-size set beating the
oracle's same-size set is exactly what "not a supremum" means, and it is
only possible because the curve is non-monotone — but it is not evidence
that some cleverer set locates the binding better. On the two subjects the same construction
does not beat the oracle — but "does not beat it in the one construction
we tried" is not a supremum either. **Consequence for the blocker
statement**: the m ≤ 512 unreachability claim of §1.2 must be read as a
bound over *independently ranked* sets, which is how §11 and prereg
Amendment **A2** now state it. On the subjects at m ≤ 512 the curve is
monotone and no counter-example is known; on s0 at m ≥ 8 192 one is
measured.

---

## 7. C3 — the paper's own method against the controlled one (reported in every row)

The paper's method as described: post-hoc raw selectivity, no null, no
eligibility filter, no intervention. Run as its own lane on the same
activations (`disc_*_l*.json:real.pi_raw_*`, `.npz:topraw_*`).

**Units with π_raw ≥ 0.9 for some concept — real vs one label shuffle
through the identical method:**

| level | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| i1 real | 608 | 5 800 | 6 828 | 9 993 | 14 275 | 8 938 |
| i1 shuffled | 0 | **1 064** | **1 672** | **1 803** | 228 | 1 |
| i2 real | 218 | 5 324 | 8 248 | 7 710 | 13 596 | 11 988 |
| i2 shuffled | 0 | **1 067** | 62 | **1 571** | 1 175 | 1 |

At ℓ = 1–3 the uncontrolled method's yield is **18–25 % reproduced by pure
chance** on i1 and 20 % at ℓ = 1 and ℓ = 3 on i2 (the one cell where the
shuffle nearly dies is i2 at ℓ = 2, 62 of 8 248), and the method offers no
way to tell which. Among i1's 5 800 level-1
"concept synapses" it reports 301 KEY-concept and 267 VAL-concept
synapses; at level 2, 576 KEY and 490 VAL. Top-1 raw purity for the 20
frozen KEY concepts hits **1.000** at levels 1–3 on both checkpoints.

**Then the controlled lane answers each of those claims:**

1. Under the max-statistic null at the declared budget, the threshold is
   **1.0** — none of them survives.
2. Restricting to units that fire on ≥ 1 % of positions and demanding
   AUC ≥ 0.90, **every** survivor is a TOKEN or ROLE detector; the KEY and
   VAL winners do not survive.
3. Ablating the paper's own top-32 by raw purity changes EM by
   **0.000** on both checkpoints — *at a set size where the reachable
   maximum is 0.048 / 0.004 of the ceiling (§6A)*. **This leg is
   re-scoped by the correction pass**: it shows the paper's set is not
   better than the battery's own, not that 32 addresses cannot matter.
4. An **untrained** model at the same config through the same pipeline
   also clears the eligible-lane bar (181 CMUs, 9 concepts) — at a ~3×
   different sparsity operating point (§5 caveat).

**The dissociation survives the correction, and it is checked**: legs 1,
2 and 4 are **discovery-side** and do not use the causal bar at all, so
none of §6A's findings touches them; only leg 3 needed re-scoping. The
uncontrolled method says "thousands of concept synapses, including
hundreds for specific bindings". The controlled method says: a
chance-matched search finds as many; the survivors are surface-token and
role detectors; and ablating the sets it nominates moves the answer by
0.000 EM, where a same-size oracle moves it by 0.018 (i1) / 0.002 (i2).

One qualification, in the paper's favour and recorded: the trained
checkpoints' paper-lane yield is genuinely larger than the untrained arm's
(untr: 0/0/6/85/268/512 units ≥ 0.9, almost all POSITION). Training does
create real high-purity structure. It is role, token and position
structure — and ablating the ≤ 512-address sets it nominates moves the
answer by 0.000, below even the few-percent effect a same-size oracle
achieves (§6A.3).

---

## 8. C2 — the WriteSAE leg

Top-k SAE per head at ℓ\*, **M = 2N = 8192, k = 16** — the operating point
fixed in the prereg — trained on the write-side codes `x_sparse^{(5,h)}`
of a 400-episode discovery sub-corpus (102 209 tokens).
Files: `sae_{i1,i2,untr}.json`, `sae_causal_{i1,i2}.json`.

- Reconstruction is good: FVU per head **0.010–0.029** (i1),
  **0.017–0.029** (i2). The untrained control SAE reaches only 0.212–0.235,
  so the dictionary is genuinely fitting learned structure.
- Selectivity: real max π_ctx = 1.000 vs an eligible-lane null p95 of
  0.752 (i1) / 0.765 (i2) — the SAE features clear. **So does the
  untrained-model SAE** (real 1.000 vs null p95 0.720). N6's first
  trivial-readout control therefore **fires**: an M = 2N dictionary finds
  sparse directions whether or not there is anything to find.
- **Causally: ablating the 32 most concept-selective SAE features at ℓ\*
  costs 0.000 EM** (i1 0.938 → 0.938; i2 0.932 → 0.932), identical to 32
  random features, on **n = 30 episodes per concept × 20 concepts = 600
  episodes per checkpoint** (`--sae-nep 30`; the first version of this
  record quoted the rates without their n). **Same scope limit as §6A**:
  32 features of an 8 192-feature dictionary at k = 16 is a small
  intervention, and no reachability curve was measured in the SAE basis —
  so "the change of basis finds nothing the native address basis missed"
  is licensed only as *at this set size*, and the SAE leg inherits §1.2's
  limitation rather than escaping it.

**C2 is negative at the registered operating point.** The escalation
clause (§7.4: "run in full only if the native leg fails M1 or M3") is
triggered but was not exercised beyond the headline operating point —
recorded as unrun work in §12.

---

## 9. Deviations from the pre-registration

Stated as deviations, with direction of effect.

| § | registered | run | why / direction |
|---|---|---|---|
| 6.2 | discovery corpus **2 000** episodes | **1 000** (250 708 tokens; 241 708 ctx) | activation matrix is 16.8 GB/level at 1 000; a smaller corpus **raises** the null max, i.e. conservative against a positive claim. E-corpus episode counts unchanged (20 × 100). |
| 6.4 | AUC in a dedicated pass over ≤ 5 000 candidates | AUC on a shared 60 000-position ctx sub-sample, candidate pool = top-3 000 by π_ctx ∪ top-3 000 by z ∪ top-256 per frozen concept | tractability; the same sub-sample is used for every concept |
| 7.4 | SAE on the full discovery corpus | 400 episodes, 3 000 Adam steps/head | tractability; FVU ≤ 0.029 shows it converged |
| 8 | ~26 conditions/episode | ~48 (adds the m-curve at every m, the C3 paper-set ablation, and I4) | strictly more, not fewer |
| 11 | one N4 threshold | the registered one **plus** two unregistered lanes (eligible-restricted, z-standardised), reported alongside and never in place of it | the registered threshold came out degenerate (§4); §10 |
| **9 N3** | *"the same rows permuted across addresses within the same (ℓ, h)"* | **permutation among the m SELECTED addresses**, inside a head | **divergence, found by adversarial verification and re-run** — see below |
| **12 row 3** | *"If the C3 lane simultaneously reports 'concept synapses', **that dissociation is the headline**"* | v1 (`b8e09a1`) led with the ≤ 512-address negative; correction 1 (`2434c20`) led with the unregistered reachability lane; **both displaced the registered headline**, and correction 1 did not log it | **re-ranking of the record's own findings, not of any score.** No bar, CI or verdict changed at any point — reading-order row 3 was the mechanical verdict throughout (`verdict.json`), and the C3 lane was reported in full in §7 in every version. Corrected in this version: §1.1 is the registered headline, §1.2 the unregistered reachability finding, §1.3 the negative. Direction of effect: the earlier orderings promoted the *more novel* result over the *registered* one, which is the failure mode a pre-registered reading order exists to prevent |

**The N3 divergence, priced.** `causal.py::with_rows(mode='perm')`
permutes the removed rows among *the m selected addresses* rather than
across the head's whole address space. Consequences: at m = 1 the control
is literally the identity (the committed `gold_logit` for `ctrl_m1` is
**bit-identical** to `noop` on all three arms), and because the CMU rows
carry so little of the probe's read the control is a near-no-op at every
m — so the LayerNorm shock it was designed to absorb was never exercised
by the control **as run**.

The as-registered version was implemented
(`causal.py::with_row_swap` / `cross_addr_swap`: each selected row is
transposed with a row at a **different address of the same (ℓ, h)**,
which permutes S's rows and preserves the level's written mass and
row-norm multiset exactly, and is *not* the identity at m = 1) and
**re-run on the same episodes** (`p8e2/run_power.py n3reg`,
`n3reg.json`). **It changes nothing** — and the re-run also answers
*why* the as-run control was a near-no-op: the LN shock at m ≤ 512 is
itself negligible on these checkpoints, because the as-registered control
**does** exercise it (it moves m real rows to foreign addresses at every
m, including m = 1) and still moves nothing. The divergence is real and
immaterial.

| arm | m = 1 | 4 | 16 | **32** | 128 | 512 |
|---|---|---|---|---|---|---|
| Δ vs the control as run, i1 | 0.0000 | −0.0005 | 0.0000 | **0.0000** | +0.0005 | 0.0000 |
| Δ vs the control **as registered**, i1 | 0.0000 | 0.0000 | −0.0005 | **0.0000** | 0.0000 | +0.0010 |
| Δ vs the control as run, i2 | 0.0000 | 0.0000 | 0.0000 | **0.0000** | +0.0005 | 0.0000 |
| Δ vs the control **as registered**, i2 | 0.0000 | 0.0000 | 0.0000 | **0.0000** | +0.0005 | −0.0015 |

**The s0 arm, and a correction to the amendment.** The table above is i1
and i2, where every Δ is within ±0.0015. On the V-1 arm it is not: from
the same file, `n3reg.json:arms.s0`, Δ vs the control **as registered** is
**−0.0025** at m = 16 and at m = 512 (`ctrl_cross_address` 0.2650 vs
`ctrl_within_set` 0.2680 at m = 512, a 0.0030 gap). Prereg Amendment
A1.3 wrote *"It changes no number: all Δ within ±0.0015 … at every m"*
while naming s0 in the same sentence — the tolerance is exceeded on s0 by
its own committed file. Since the prereg is append-only, that is corrected
by a further append (**Amendment A2**), not by an edit. Nothing follows
for the subjects: the divergence remains immaterial on i1 and i2, where
both C1 and the reachability finding live, and the s0 gap is 0.003 EM on
an arm whose ceiling-referenced numbers are not used for any bar.

At m = 32 the two controls agree episode-by-episode on **1 972/1 972**
(i1), **1 963/1 963** (i2) and **1 996/2 000** (s0). The same re-run
reproduced the committed `ctrl_m*` and `abl_m*` EMs at every m on all
three arms — and reproduced the committed `noop` and `abl_m32`
**episode by episode**: 1 972/1 972, 1 963/1 963, 2 000/2 000
(`n3reg.json:per_episode_reproduction_of_committed`). That is an
independent bit-level reproduction of the committed causal leg's primary
condition, run four hours later from the same code path.

**Boundary cases the prereg leaves open, fixed here and recorded** (all in
`p8e2/corpora.py`, all fixed before any model was run):
IS_PROBED_FACT is a one-concept family, so a family-balanced purity over it
is identically 1; an internal complement concept (not part of the declared
1 051-test budget, never scored) supplies its denominator, making its
chance level 1/2. POSITION = absolute-position quartile; RECENCY = index of
the most recently seen fact (0–3) — with gaps randomised these are not
functions of one another. KEY at probe positions = the probed key; VAL is
not assigned at probe positions (the value is not present there; assigning
it would make VAL a synonym for "probe position").

---

## 10. Unregistered outcomes — named as such

The prereg is silent on each of these. They are reported, not resolved.
Items 8–11 were added by correction 1; items 12–13 by correction 2.

1. **The pre-registered max statistic is degenerate at the declared
   budget.** Its FWER-0.05 threshold is 1.0 in the median shuffle, so M1
   could not have passed for any observation. Reading-order row 3 fires,
   but its gloss ("nothing survives") must be read as "nothing *could*
   survive", which is a stronger statement about the statistic than about
   the model. The eligible-restricted lane is the repair — and it too
   fails its own trivial-readout control (row 5).
2. **M2's arithmetic does not discriminate.** π_ctx ≥ 0.50 × π_raw holds
   for 100 % of CMUs, because they were *selected* on π_ctx. What settles
   "is this token identity?" is N8's winning-family report, which says
   TOKEN or ROLE for every surviving unit on both checkpoints. The
   pre-registered M2 clause and the pre-registered N1/N8 controls give
   opposite readings; the controls are right and M2 as drafted is not a
   usable discriminator.
3. **The ≥ 1 % firing-rate eligibility criterion is not transportable to
   the SAE basis.** Top-16-of-8192 gives a mean feature density of
   16/8192 = 0.00195 by construction, so the criterion excludes 98.9 % of
   SAE features (725 of 65 536 eligible on i1, 653 on i2). Any future
   cross-basis comparison needs a density-matched criterion.
4. **The z-standardised lane (my own unregistered addition) is void.** Its
   null max runs to 10⁶–10⁷ because units whose within-family activation is
   numerically constant have an unresolvable variance. It is reported in
   `verdict.json` for completeness and carries no weight.
5. **The mult-128 raw level profile inverts R3's mult-32 denom profile.**
   R3 (`P7_RESULTS.md:228-230`) measured L0 as the *most* causally
   important level (0.41 EM drop) and L1–L3 as mild (~0.12). Here L0 is
   nearly inert (Ceiling 0.055) and the deep levels carry the binding
   (L4 0.445, L5 0.490). The prereg's §7.3 argument — "the level that is
   simultaneously most causally important and most trivially monosemantic
   is the trap" — turns out **not** to describe these checkpoints: at
   mult-128 raw the trivially-monosemantic level is also the causally
   *least* important one. The trap is real but it is at L1–L4, where TOKEN
   purity is still 1.000 and Ceiling is 0.245–0.445.
6. **The channel split also inverts.** R3 on `bdh32d_f3_s0`: static-only
   0.36, rotating-only 0.06. Here at K = 4: static-only 0.09 / 0.27,
   rotating-only 0.91 / 0.78. At mult-128 raw the read is carried by the
   rotating subspace. Descriptive, from O2, outside 8E.2's claim.
7. **Ceiling_{ℓ\*} measured against the N3 control (0.370 / 0.460) is
   smaller than O2's `noop`-referenced value (0.480 / 0.500)**, because the
   causal corpus is E (held-out, `disc`-complement) while O2 uses
   `pool="any"`. Both are reported; the bar used the N3-referenced one, as
   registered.
8. **The bars were calibrated against the per-level ceiling and never
   against the per-address write footprint.** §6A is the missing
   calibration. This is the single most consequential unregistered
   outcome, and any future battery must measure the reachability curve
   **before** setting a set-size bar, not after.
9. **The N5 untrained arm is not sparsity-matched** (x-density 0.500 vs
   0.119–0.184; all 32 768 units eligible vs 18 490–21 209), which is
   stated in §5 where the row-5 INSTRUMENT INFLATION reading is drawn.
10. **The O4 level rule and the selectivity search are structurally
    unaligned.** O4 fixes ℓ\* = argmax_{ℓ≥1} Ceiling_ℓ, from a different
    measurement — which is the right defence against level cherry-picking
    and is exactly what the prereg intended. But nothing in the prereg
    checks that the *causal* argmax and the *selectivity* argmax can
    coincide, and here they do not: at ℓ\* = 5 all 907 (i1) / 903 (i2)
    CMUs are ROLE or TOKEN, **zero are KEY or VAL**, and the most
    KEY-selective address reaches π_ctx of 0.065–0.392 (i1) against a
    KEY-family threshold of 0.257. A positive C1 had no route at ℓ\* = 5
    even before the set-size problem of §6A. The record's original phrase
    "the strongest available candidate got a fair test" is accurate about
    the *procedure* and misleading about the *prospects*; a future design
    should either report the causal leg at the selectivity argmax as a
    declared second lane, or register a rule that requires both.
11. **M3's ratio compares two different operators.** The numerator is row
    zeroing; the denominator is whole-fact write subtraction. Zeroing
    *every* row of ℓ\* reaches only 0.817 (i1) / 0.692 (i2) of the
    ceiling, so the ratio has no route to 1.0 at any set size, and the
    STRONG tier's 0.80 clause is unattainable on i2 at any m. A future
    bar should either use a same-operator ceiling (the maximum over row
    sets) or state the operator gap.
12. **No mechanism for the reachability curve is established** (§6A.2.1,
    added by the second correction pass). Correction 1 offered the probed
    fact's 5.7 % / 9.8 % share of the level read as *"the structural
    reason"*; its own lane refutes that, as it refutes captured-fact
    mass, removed level-read mass and set size as predictors of the
    endpoint. What survives is the curve, plus one structural fact: the
    endpoint composes **superadditively** along the oracle's ranking
    (i1: +0.317 for ranks [0, 8 192), −0.001 for ranks [8 192, 16 384)
    alone, +0.765 for their union). Distinguishing a thresholded-readout
    account from a renormalization account needs a logit-margin endpoint,
    which this battery does not have (§12.4).
13. **The oracle is not a supremum, and on one arm a same-size set beats
    it** (§6A.5). Built from the oracle's own ranking, a 8 192-address set
    on `bdh128d_f3_s0` reaches 0.910 of ceiling against the oracle's own
    top-8 192 at 0.228. Every "unreachable" statement in this record is
    therefore a bound over **independently ranked** sets, and prereg
    Amendment A2 carries that qualifier into the amendment text. On the
    subjects at m ≤ 512 the curve is monotone and the same construction
    does *not* beat the oracle, which is why the m ≤ 512 blocker stands
    in that form.

---

## 11. Scope — what n = 2 licenses, and what it does not

Licensed, and stated with the mandatory tags, **in the pre-registered
reading order**: the registered claim first, the unregistered lane second.

> **1 — REGISTERED (reading-order row 3), on both acquired mult-128
> raw-norm F3 checkpoints in this lineage (2 initializations at ONE data
> seed, REC family only): at a declared search budget of 2.07 × 10⁸ tests
> the paper's uncontrolled selectivity method reports 5 324–14 275
> "concept synapses" per level — 18–25 % of that yield at ℓ = 1–3 is
> reproduced by a single label shuffle through the identical method on
> i1, and 20 % at ℓ = 1 and ℓ = 3 on i2, the exception being i2 at
> ℓ = 2 where the shuffle yields 62 of 8 248 (0.75 %) —
> while the max-statistic threshold at FWER 0.05 is 1.0, so none of them
> survives; and every unit that survives the eligible-lane bar is a TOKEN
> or ROLE detector, with zero KEY, zero VAL and zero IS_PROBED_FACT
> winners at ℓ\* = 5.**
>
> **2 — UNREGISTERED lane, same checkpoints, ℓ\* = 5: a REC binding's
> read contribution at ℓ\* is distributed over far more than 512 of the
> level's 32 768 addresses. An oracle handed the probed fact's own writes
> needs m ≈ 8 192–16 384 addresses to remove half of what deleting the
> whole fact's writes at that level removes, and reaches only
> 0.048 / 0.004 of that ceiling at m = 32 and 0.148 / 0.056 at m = 512;
> a uniformly random set of the same size moves it by at most +0.0055
> anywhere up to half the level. No mechanism is claimed — the licensed
> object is the curve.**
>
> **3 — Subordinate to 2, and scoped by it: sets of ≤ 512 synapse
> addresses selected for concept purity on a held-out discovery split
> carry no part of a REC binding that this endpoint can measure at those
> set sizes — ablation costs 0.000 of a 0.370–0.460 level ceiling and
> directed transplant redirects the answer at a rate whose 95 % upper
> bound is 0.002, where the reachable maximum was itself 0.048 / 0.004
> (m = 32) and 0.148 / 0.056 (m = 512) of that ceiling. The purity search
> therefore also fell short of the reachable maximum at every m at which
> that maximum is itself distinguishable from zero (m ≥ 16 on i1, m ≥ 128
> on i2), which is the part of the negative that is about the search
> rather than about the endpoint.**
>
> **4 — The bound the oracle lane licenses in its own right, and the
> strongest form of the negative available: at ℓ\* = 5 on these two
> checkpoints, no set of ≤ 512 addresses obtained by ranking addresses
> INDEPENDENTLY on any statistic — a fact-privileged oracle handed the
> probed fact's own writes included — removes more than 0.148 (i1) /
> 0.056 (i2) of the level ceiling, or flips more than 0.130 / 0.023. The
> purity-selected sets sit inside that bound, at 0.000.** (Bound over
> independently ranked sets; not a search over ≤ 512-subsets — §6A.5
> exhibits a same-size set that beats the oracle on a *different* arm at
> a *larger* m.)

**Not** licensed, restated from §13 of the prereg so it cannot be quietly
assumed: any *rate* over checkpoints (n = 2 is not a denominator); any
per-checkpoint n = 1 outcome as a claim; any claim about mult-128 in
general, BDH in general, denom norm, other widths, other task families
(U/FF/PAR/LM — these checkpoints have **never seen U**; `recipe="f3"`,
`GATE_FAMILIES["f3"] = ("rec",)`), or natural text; any claim controlling
for the **data seed** — both checkpoints share `seed_data = 0`, so
data-stream-specific structure is *replicated, not controlled*; any speed,
throughput or cost claim (§ header).

**Also not licensed, added by the correction passes:**

- **"≤ 512 synapse addresses carry no part of a REC binding"** — the
  universally-quantified form. The battery tested purity-selected,
  matched-random, shuffled-feature and paper-raw sets; §6A adds two
  oracle rankings and a uniformly random one; none of that is a search
  over all 32-subsets.
- **Any statement that the causal leg had power at m ≤ 512.** It did not
  (§6A). Its power at the *whole-fact* interventions is 0.370–0.549 and
  is what the Ceiling and Transplant rows report.
- **Any generalisation of the distributedness finding beyond ℓ\* = 5 on
  these two checkpoints.** Other levels were not measured for
  reachability, and the s0 contrast (§3.1) shows the floor is not
  architectural.
- **Any statement of an unreachability result as a supremum over
  m-subsets** (added by correction 2). Every such statement here is a
  bound over independently ranked sets; §6A.5 measures a same-size set
  that beats the oracle on the V-1 arm.
- **Any mechanism for the reachability curve** (added by correction 2).
  The fact's share of the level read, the set's captured share of the
  fact's contribution, the set's share of the level's total read and the
  set's size have each been measured and each fails to predict the
  endpoint (§6A.2.1). "Distributed over ≫ 512 addresses" is a
  description of the curve, not an explanation of it.

A negative generalises no further than a positive would. What this rules
out is the ≤ 512-address, single-level, REC-binding, *purity-selected*
version of the concept-synapse claim on these two checkpoints — which is
the version the paper's evidence class asserts — **and it now also
reports that no independently ranked set of that size, oracle included,
could have carried it.** Why the curve has the shape it has is not
answered here.

---

## 12. Open issues (reported to the coordinator, not acted on)

1. **P8_DESIGN §9 still has no budget line for 8E.2** (prereg §16.1). The
   track is eval-only — no training, forwards only, on 2 checkpoints plus
   2 control arms — and the two correction passes added five more
   eval-only lanes over the same episodes. An append-only §A amendment is the
   coordinator's call. **No duration is quoted**: the GPU was shared
   throughout and §15 forbids a timing or cost claim, which binds the
   budget line too — the coordinator should price this track by its
   condition counts, not by a wall clock this record cannot attribute.
2. **`p7/battery.py` and `p7/surgery.py` needed no change** to run at
   mult-128 raw (prereg §16.5 asked this be reported either way). Both ran
   unmodified and produced sane numbers on raw and denom.
3. **The M2 clause, the N4 statistic and the M3/M7 set-size bars all need
   redrafting** before any future monosemanticity battery reuses them —
   see §10.1, §10.2, §10.8, §10.11 and the prereg's Amendment A1. A
   density-matched eligibility criterion (§10.3) is a precondition for a
   fair native-vs-SAE comparison, and a **density-matched untrained arm**
   (§10.9) is a precondition for reading INSTRUMENT INFLATION.
4. **Unrun, declared**: the §7.4 full SAE escalation (all M, all k, all
   ℓ ≥ 1) is triggered by C1's failure but was run only at the registered
   headline operating point; no reachability curve exists in the SAE basis
   (§8). The post-RoPE channel-pair activation lane (§6.1 secondary) was
   not needed and was not run. The reachability curve was not measured at
   ℓ ≠ 5, nor at the selectivity argmax (§10.10). **And the mechanism
   question §6A.2.1 opens is not answered**: EM is a thresholded readout,
   so a logit-margin endpoint (how far the gold logit's margin moves as a
   function of which addresses are removed) is the instrument that could
   separate a threshold account from a renormalization account. It is
   eval-only over these same episodes and is named here as follow-on, not
   run.
5. **`m128_i0`** (the censored run) was available as the optional
   acquisition-linkage arm and was **not** run; with C1 failing on both
   acquired checkpoints it could not have changed the verdict.
6. **The rendered report** (`results/p8/8e2_report.html`) carried the
   withdrawn headline and has been regenerated against this corrected
   record — twice, plus a third sync pass on 2026-08-17 that carried
   `d91bcd6`'s five fixes into it (§11's shuffle-yield figures, the three
   double-rounded CI endpoints, the signed read-oracle ΔEM, the s0 padset
   degeneracy and the TF32 repro flag). Correction 2 also fixed a
   misquotation in it: the report rendered the sentence deleted from old
   §6 as *"the instrument had ample power and used it"*, adding a word
   that was never in `b8e09a1` (*"**The instrument had power and used
   it.**"*). The record's §0 quoted it correctly throughout. Every version
   is published at the same artifact URL.

---

## 13. Files — every number above ships with its measurement file

| file | contents |
|---|---|
| `results/p8/prereg/battery_8e2.md` | the pre-registration (frozen, append-only; **Amendment A1** records the unreachable bars, **Amendment A2** carries the upper-bound-estimate caveat into A1's text and corrects A1.3's tolerance claim on the s0 arm) |
| `results/p8/8e2/battery_m128_i{1,2}.json` | O1 behavioural reference + raw-128 census |
| `results/p8/8e2/surgery_m128_i{1,2}_k{2,4}.json` | O2 surgery reference and level profile |
| `results/p8/8e2/o3_exactness_{i1,i2,s0}.json` | O3 ledger exactness (V-3) |
| `results/p8/8e2/o4_level.json` | O4 level registration (ℓ\* = 5) |
| `results/p8/8e2/disc_{i1,i2,untr,s0}_l{0..5}.json` | per-level real maxima, the 200-draw N4 null, densities, C3 raw-purity counts |
| `results/p8/8e2/disc_{arm}_l{lv}.npz` | per-unit purities, firing rates, AUCs, harvested unit sets (disk-only intermediates, not committed) |
| `results/p8/8e2/causal_{i1,i2,s0}_c{0..19}.json` | per-episode EM for every condition, per concept, with the unit sets used — **and, since the correction pass, the 20 N2 matched-random unit sets per concept** (`rand_sets`, regenerated from the run's own `random.Random(1000+ci)` stream and validated against the committed `matched_random_relaxed` scalar; `rand_sets_provenance` records this) |
| **`results/p8/8e2/power_{i1,i2,s0}_c{0..19}.json`** | **§6A: per-episode EM and share statistics for the oracle reachability curve and the P1 positive control (unregistered)** |
| **`results/p8/8e2/power_curve.json`** | **§6A aggregate: Δ/Ceiling vs m with concept-clustered CIs, the 0.25/0.50/0.80 crossings, the M7 reach, the positive-control block** |
| **`results/p8/8e2/n3reg_{i1,i2,s0}_c{0..19}.json`, `n3reg.json`** | **§9: the N3 control as pre-registered, re-run on the same episodes** |
| **`results/p8/8e2/randbig_{i1,i2,s0}_c{0..19}.json`** | **§6A.4: per-episode EM and share statistics for the matched-size RANDOM sets, the paired oracle sets, and the oracle rank bands (unregistered, correction 2)** |
| **`results/p8/8e2/padset_{i1,i2,s0}_c{0..19}.json`** | **§6A.5: per-episode EM for the same-size competitor set built from the oracle's own ranking (unregistered, correction 2)** |
| **`results/p8/8e2/randbig.json`** | **§6A.4 + §6A.5 aggregate: random-vs-oracle Δ/Ceiling at matched size with concept-clustered CIs, the band table, the per-episode `noop` identity against the committed causal leg, and the `P4_oracle_is_not_a_supremum` block** |
| `results/p8/8e2/sae_{i1,i2,untr}.json`, `sae_causal_{i1,i2}.json` | C2 WriteSAE and its N6 controls (n = 30 episodes/concept) |
| `results/p8/8e2/verdict.json` | thresholds, M1–M8, gates, mechanical reading-order verdict. **Disclosure**: this file is unchanged since `b8e09a1` and still records `gates.V1_query_blind_arm.pass = true` with a note mentioning only co-residency — i.e. it carries the V-1 inference §3.1 withdraws, unmarked. It was deliberately **not** edited: it is the mechanical output of the pre-registered scoring, and rewriting it after the fact would be retro-fitting. A tool that reads `verdict.json` alone will therefore miss §3.1; anything quoting the V-1 gate must read §3.1 with it |
| `results/p8/8e2/harness.log`, **`harness_correction.log`**, **`harness_correction2.log`** | `p7/test_harness.py` run before each commit (prereg §15); both correction-pass runs end `ALL HARNESS TESTS PASS`. They exercise another wave's in-flight `p7/` edits, not this track's: nothing under `p8e2/` is on the trainer's import path (`grep -rn p8e2 p7/*.py` is empty), so the harness is a courtesy check here, not a gate. The gate that does bind this track is `p8e2/test_8e2.py` (68/68 as of 2026-08-17; 40/40 when the correction-2 lanes were committed untested) |
| `p8e2/` | the instrument: `corpora.py`, `monosem.py`, `causal.py`, **`power.py`**, `writesae.py`, drivers (**`run_power.py`**, with the `randbig` and `padset` stages), `analyze.py`, **`analyze_power.py`**, **`analyze_rand.py`**, and the two self-test suites |
| `results/p8/8e2_report.html` | rendered report, published at <https://claude.ai/code/artifact/e7edd368-d5a0-491c-965c-6c5bab73e3ed> |

Reproduce: `bash p8e2/run_all.sh` (idempotent, one `flock` per command),
then `python p8e2/analyze.py` and `python p8e2/summarize.py`. The
correction-pass lanes: `p8e2/run_power.py power|n3reg|randbig|padset
--arm {i1,i2,s0}` (GPU, one `flock` per invocation),
`p8e2/run_power.py randsets` (CPU), then `python p8e2/analyze_power.py`
and `python p8e2/analyze_rand.py`. `analyze_rand.py` is deliberately
separate: it must not rewrite `power_curve.json`, whose committed values
the record and an independent referee have already checked.

**A reproducer calling the stage functions directly must set
`torch.backends.cuda.matmul.allow_tf32 = True`** — `run_power.py` sets it
inside `main()` (line ~559), so it is invisible to anyone who imports the
stages or re-implements the driver. Without it the ledger identity still
passes with a wide margin, so the omission does not silently corrupt a
run; it is recorded because "every number ships with what is needed to
re-take it" includes the flags.
Instrument self-tests: `p8e2/test_8e2.py` (**68** checks, incl. the
level-0 theorem, exact equivalence of the surgical probe read with
`BDH.forward`, the P1 positive control for `with_rows('zero')`, and — added
2026-08-17, after the correction-2 lanes were found to have shipped with no
coverage — the P3/P4 stages driven end to end on a tiny CPU model: that the
random address sets replay `np.random.default_rng(RAND_SEED + ci)` and
leave the episode stream bit-identical to a lane that draws no addresses,
that the random and oracle sets at each m are the same size and are scored
on the same episode state, that the padded set is the oracle's top-`PAD_HEAD`
padded from beyond its own top-`PAD_M` without duplicates, and that
`analyze_rand.py` pools episodes rather than concept means, bootstraps by
concept, and does not write `power_curve.json`) and `p8e2/test_pipeline.py`
(end-to-end on a tiny CPU model). Both must end `PASS`.
