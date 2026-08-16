# P8_DESIGN v1 — referee report: experimental methodology and statistics

Referee lens: design, power, confounds, bar calibration, multiplicity, censoring.
No claims about the theory's correctness, the architecture, or the implementation
except where they bear on whether a pre-registered comparison can be decided.

Sources verified: `P8_DESIGN.md` (v1), `P7_DESIGN.md` (§3, §6d), `P7_RESULTS.md`
(R1c–R1f, R2, R3, R4, R6, R7), and the P7 trainer itself (`p7/train.py`,
`p7/data.py`, `p7/modeling.py`). Every P7 number cited below was read from those
files, not from the design's summary of them. All power/error-rate figures are my
own computation and are reproducible from the arithmetic shown inline.

**Summary judgment.** The design is unusually disciplined in structure — a
pre-registered matrix, explicit stop rules, a certificate/reachability bracket
that genuinely addresses the Phase 1–6 confound. It is nonetheless not decidable
as written. Two of its three headline quantitative claims (B2 acquisition-speed,
B4 de-lottery) cannot reach significance at *any* outcome of the pre-registered
sample size; the acquisition lottery it inherits from P7 makes the unlock matrix
more likely than not to produce a spurious falsification; and it drops the single
instrument that saved Phase 7 (a positive control that gates the phase). The
encouraging finding is that the fix is cheap: at the design's own measured
velocity, a decidable version costs roughly 1.5× the planned 8B budget, not 10×.

---

## M1 — BLOCKER — No positive control for any of the four new task families

**Claim invalidated:** every "fail" cell in the unlock matrix, and Gate G3.

The unlock matrix contains twelve predicted *failures* (B0 across U/FF/PAR, B1a
PAR, B2 across U/FF/PAR, B3 PAR, and so on). Each is interpreted as evidence
about the state class placement. But P8 introduces four task families that have
never been trained in this repo — U, FF, PAR, and (in 8C.2) multi-hop over a new
VocabV4 — with no architecture-independent control establishing that any of them
is learnable under the F3 recipe at this scale by *anything*.

This is precisely the failure mode P7 was built to avoid and then walked into
twice anyway. `P7_DESIGN.md` §4 H1 made the transformer control gate the entire
phase ("If it does not, the phase halts... no BDH conclusion of any kind is
drawn"), and that gate fired: R1a records `ropegpt_s0` plateauing at K=4 = 0.19
with `query_blind_rate 1.000`, and R1b records the F2 control doing the same at
0.255 with `stored_mass 0.797`. Two recipes were discarded on control evidence
before any cross-architecture comparison was permitted. Had P7 lacked the
control, both failures would have been written up as facts about BDH.

P8 has no such instrument. If B0 *and* every mutation fails U at EM 0.4, the
design cannot distinguish "no arm in the ladder has the missing prime" (the
intended reading) from "the U task, its curriculum clause, or its mixture
proportion is uncalibrated" — the F1/F2 outcome. Gate G3 names this ambiguity
("the three-routes frame is wrong **or** the tasks are miscalibrated") but
supplies no measurement that could adjudicate it, so G3 as written cannot fire in
a decision-relevant way. 8C.2 is the worst instance: a new task (multi-hop) on a
new vocabulary (V4) with no control and no prior that either is learnable.

**Fix.** Add a `rope-gpt` control arm to every new task family — U, FF, PAR, and
8C.2's 2-hop — and gate each family on it exactly as H1 gated P7: if the control
does not clear the family's own pass bar within the cap, that family's row is
reported as a recipe result and drawn from no arm-level conclusion. At ~45 min
per transformer run (§9's own table), four control arms × 2 seeds is ~6 GPU-hours
— under a third of a GPU-day for the instrument that determines whether twelve
matrix cells mean anything. Add the corresponding halt language to G3.

---

## M2 — BLOCKER — B4's cold-acquisition bar is undefined at n=3 and unreachable at every n=3 outcome

**Claim invalidated:** "cold-acquisition success rate ↑ (de-lottery; ≥3/4 cold vs
P7's 1/4)" (§4 unlock matrix, B4 row).

Two independent problems, either fatal.

*Arithmetic.* §4 fixes 3 seeds per arm. "≥3/4" has no denominator in a 3-seed
arm. Read literally the bar is uncomputable; read charitably as "≥75%" it becomes
"3 of 3", i.e. a perfect run of the arm, which is a different and much harsher
test than the phrase suggests.

*Power.* The comparator, P7's cold-denom rate, is 1 of 4 (R1f: "Cold-within-24k
acquisition: raw 2/2, denom 1/4"). That single number carries a Wilson 95% CI of
**[0.046, 0.699]** — the baseline is compatible with anything from a 5% to a 70%
success rate. Against it:

| B4 outcome (n=3) | test | p (one-sided) |
|---|---|---|
| 3/3 vs P7's 1/4 | Fisher exact | **0.114** |
| 3/3 vs a fresh cold B0 at 1/3 | Fisher exact | 0.200 |
| 3/3 vs a fresh cold B0 at 0/3 | Fisher exact | 0.050 |
| 3/3 vs a fixed p₀ = 0.25 | binomial | 0.016 |
| 2/3 vs a fixed p₀ = 0.25 | binomial | 0.156 |

So the *best possible* result — B4 acquiring on all three seeds — does not reach
significance against the historical baseline (p = 0.114), and does not reach it
against a concurrently-run 3-seed B0 unless B0 posts a clean 0/3. Only by
treating 0.25 as a known constant rather than a 1-of-4 estimate does 3/3 clear
0.05, and treating it as a constant is exactly the move its CI forbids. Every
outcome other than 3/3 is uninformative by construction.

**Fix.** Detecting 0.25 → 0.75 at 80% power, α = 0.05 two-sided, requires
**n ≈ 8 per arm** (arcsine: h = 1.047, n = (1.96+0.84)²/h² = 7.2). Run **10 B4
seeds and 10 fresh cold B0 seeds** — the historical 1/4 cannot serve as the
comparator both because of its CI and because of M5. At §9's measured 20–25
min/run for mult-32, 20 runs is **~8 GPU-hours**, against a stated 8B budget of
15–25 GPU-hours. This is the cheapest cell in the whole design to make decidable
and it is currently the least decidable. State the bar as a two-proportion test
with its α and power, not as a bare ratio.

---

## M3 — BLOCKER — B2's "≥1.5× B0 median steps-to-criterion" has ~15% power and is undefined under its own predicted outcome

**Claim invalidated:** the B2 acquisition prediction, described in §4 as "our
addition, T-A3" — i.e. the one prediction in the matrix that is original to this
program rather than inherited from the theory pass.

*Variance.* P7's own denom mult-32 arm gives the within-arm spread directly
(R1f, single criterion-met convention): 15k, 34.5k, 40.5k, plus one never
acquiring. Max/min = **2.7×** among *identically configured* runs. On a log
scale the SD is **0.533**. The pre-registered effect, log(1.5) = 0.405, is
therefore d = **0.76** — smaller than the noise band the same arm already
exhibits. Power at 3 vs 3 seeds:

| seeds/arm | power to detect 1.5× | power to detect 2.5× |
|---|---|---|
| **3 (as designed)** | **0.15** | 0.56 |
| 5 | 0.23 | 0.78 |
| 8 | 0.33 | **0.93** |
| 27 | 0.80 | 1.00 |

An 85% chance of missing a real effect of exactly the pre-registered size. Worse,
the non-parametric ceiling binds independently of variance: at n₁ = n₂ = 3 the
smallest attainable one-sided rank-sum p is 1/C(6,3) = **0.05**, reached only
under perfect separation. The design cannot produce a result stronger than
"marginal" no matter what happens.

*Definedness.* The statistic is a **median of steps-to-criterion**, and B2 is
predicted to be the arm that acquires *slowest* — hence the arm most likely to
censor at the 24k cap. Using P7's cold denom rate (p_acquire = 0.25), the
probability that ≥2 of 3 seeds censor and the median is undefined is **0.844**.
Even granting warm extension its P7 rescue rate (3/4 denom arms reach criterion
with extension), that probability is still 0.156. The primary statistic is
undefined in the modal outcome of the experiment it is meant to decide.

**Fix.** Three changes, all cheap. (i) Replace the median with a **log-rank test
on time-to-criterion with right-censoring at the cap**, or restricted mean
survival time — censored runs then contribute information instead of destroying
the statistic. (ii) Raise the pre-registered effect to **≥2.5×** as the primary
bar (n = 8/arm → power 0.93) and demote 1.5× to a reported-but-exploratory
descriptive; or keep 1.5× and pay n ≈ 27, which at 25 min/run is ~11 GPU-h per
arm and still affordable, but the 2.5× route is the better buy. (iii) Exploit the
blocking already present: `p7/train.py:114,144` seeds init from `--seed` and the
data stream from `--seed + 1`, so B0 seed *s* and B2 seed *s* see the **same data
stream**. Pre-register a paired analysis on log-steps across matched seeds; this
removes the shared stream component of the 0.533 SD at zero compute cost. (See
also M17 — the coupling that makes pairing possible also prevents decomposing the
lottery, so state which you are buying.)

---

## M4 — BLOCKER — Outcome-selected warm extension biases the acquisition-speed comparison, in a direction that can invert arm ordering; censored runs' entry into the statistic is never specified

**Claims affected:** B2's acquisition bar, B4's de-lottery bar, and every
steps-based cross-arm statement in 8B.

§2.1 carries the P7 §6d protocol forward as "standard equipment": a censored run
is eligible for one warm restart iff its final gate_k4 > 0.3 and rising, and
steps are then reported as 24k + extension steps. §2.1 also says "censoring
reported per-arm". Nowhere does the design say **how a censored run enters a
steps-to-criterion comparison**. That omission is not cosmetic; the protocol has
a specific and severe bias.

Extension eligibility is a **selection on the outcome variable**. A run that ends
at gate 0.29 is censored and — under any ordinary reading — dropped from the
median. A run that ends at 0.31 is rescued, reaches criterion at 40.5k, and
enters the median as a very slow success. So an arm whose weak seeds land just
*above* threshold is penalised in the median relative to an arm whose weak seeds
land just *below* it and vanish. The bias runs opposite to the truth: being
closer to acquiring makes an arm look slower. P7's own denom column is generated
entirely by this mechanism — its two slowest entries (34.5k, 40.5k) are both
extension rescues while its fastest (15k) is the one cold success, so the "denom
median" is largely a statement about which runs qualified for rescue.

Two aggravating details, both from the record. First, the threshold has already
proven soft: R1f reading (5) discloses that norope-s1x was extended on a
final-gate of 0.281 by substituting max-of-last-4 = 0.3125 for the final value —
an eligibility rule bent once in P7 is not a rule that can silently anchor a
between-arm statistic in P8. Second, the two schedules are not commensurable:
`p7/train.py:154` decays lr to 0.1× base over the cap, and §6d restarts a fresh
24k cosine, so "34.5k steps" describes a full decay followed by an lr re-warm,
not 34.5k steps of one schedule. Summing them into a single ratio against cold
runs compares different optimisation trajectories.

**Fix.** For all arms carrying acquisition-speed claims, **abolish warm extension
and run one cosine to a 48k cap**. Steps-to-criterion is then single-schedule and
well defined, censoring occurs at one known point for every arm, and the log-rank
analysis of M3 handles it correctly. Retain warm extension only for arms whose
purpose is to obtain a converged checkpoint for eval (capability cells), and mark
those runs as ineligible for any speed statistic. If the 48k cap is unaffordable
for B1's chunked scan, pre-register a *separate* cap per arm and compare within
cap-matched pairs only — never across.

---

## M5 — BLOCKER — Reusing P7 runs as B0 is not "convention-identical" once the task mixture changes, and the mixture proportions are not actually pre-registered

**Claim affected:** every comparison whose denominator is B0, most directly M3's.

§4 specifies "All arms: mult 32, denom norm, F3 curriculum **+ the task mixtures
below**", and the U battery says update is "Trained jointly with REC (joint
mixture, fixed proportions, pre-registered)". The B0 row then says "P7 runs
reused where convention-identical". These cannot both hold. P7's F3 runs were
trained on a REC-only stream at recall_frac 0.75 with 25% LM filler
(`P7_DESIGN.md` §6c). A P8 arm trained on REC + U (+FF) sees strictly fewer REC
episodes per step. P7 established that this axis is not second-order: amendment
F2's supervision boost alone moved K=1 acquisition from ~15k to ~8k (R1b), and
the F1→F2→F3 arc moved the whole capability from unattainable to 7.5k. Halving
REC density plausibly shifts steps-to-criterion by a factor comparable to the
1.5× effect M3 is trying to measure. A P7-sourced B0 and a mixture-trained B2
differ in both the mutation and the training distribution.

Two further defects in the same clause. (a) "fixed proportions, pre-registered"
names no proportions — the document does not state them, so this element is not
in fact pre-registered, and §2.3's own rule ("a claim with no pre-stated bar is
not a claim") applies to the protocol as much as to the endpoints. (b) The P7
denom seed-1 tag is contaminated: R1f's disclosure records two runs under one
tag, with the 4090 twin having overwritten `ckpt_bdh32d_f3_s1.pt` so that "the
published s1 battery is genuine but no longer reproducible from artifacts".
Importing that tag imports an irreproducible baseline point into a load-bearing
comparison. (c) "≥1 fresh seed to control code drift" cannot do the job it is
given: with a per-seed acquisition rate near 0.25–0.75, a single fresh run's
outcome is almost uninformative about whether the code drifted.

**Fix.** Train B0 fresh under the exact P8 mixture, at the same seed count as the
arms it anchors (10 per M2/M3). Write the mixture proportions into §4 as numbers
before launch. Use P7 runs only as a *pure-REC reference row*, explicitly labelled
as a different training distribution, and never inside a cross-arm test. Drop the
s1 tag or re-run it.

---

## M6 — BLOCKER — The unlock matrix has no per-seed aggregation rule, and "deviation from any row falsifies" makes a spurious falsification the likely outcome

**Claim invalidated:** "deviation from any row falsifies the corresponding piece
of the class placement" (§4).

The pass bars are stated per-arm (U-sharp = EM_latest ≥ 0.9 with distractor
retention ≥ 0.9; FF ≥ 0.9; PAR ≥ 0.9 at k=64), but the design never says how
three seeds combine into one cell verdict — all three, the median, any one? The
choice dominates the result, because a seed that never acquires REC scores ~0.25
on everything downstream, and P7 documents that as a common event, not a rare
one.

Take the charitable reading, median of 3, and let *p* be the per-seed probability
that an arm with a genuinely working mutation acquires at all:

| per-seed acquire *p* | P(cell passes \| mutation works) | P(≥1 spurious "falsification" across 7 pass-predicted cells) | across 5 non-B0 arms |
|---|---|---|---|
| 0.75 (P7 denom, with extension) | 0.844 | **0.71** | 0.57 |
| 0.85 | 0.939 | 0.36 | 0.27 |
| 0.90 | 0.972 | 0.18 | 0.13 |

At the rate P7 actually observed, the design is **more likely than not** to
report at least one falsification of the class placement that is pure
acquisition lottery. Because seeds are shared within an arm, failures are
correlated across that arm's cells, so a single unlucky seed set knocks out a
whole row at once — which is worse, not better, since a row is exactly the unit
the falsification language attaches to. The stricter reading ("all 3 seeds ≥
0.9") is far worse: at p = 0.75 a working mutation passes a cell with probability
0.42.

There is also a threshold-noise layer beneath the lottery. At n = 200 eval
episodes, a hard EM ≥ 0.9 gate resolves a true 0.88 as pass 19% of the time and a
true 0.92 as fail 15% of the time; two arms genuinely 0.04 apart in EM land on
opposite sides of the gate routinely.

**Fix.** Four items, all pre-registrable in a paragraph. (i) State the
aggregation rule: I recommend **cell verdict = median of seeds, with a seed
excluded from capability cells if it failed REC acquisition, and the count of
excluded seeds reported per cell** — this separates "the mutation doesn't unlock
the capability" from "the run didn't train", which is the phase's entire
methodological point. (ii) Require the cell's **Wilson 95% CI to exclude the
bar**, not the point estimate to clear it. (iii) Designate in advance which
*specific* cells are load-bearing for each theoretical claim (the B0-U /
B1a-U contrast for the flip-flop prime; B1b-PAR for non-commutativity) and state
that only those cells can falsify; the remaining cells are exploratory. (iv)
Require any falsifying deviation to be **replicated on 3 additional fresh seeds**
before it enters a conclusion. This is the same discipline R1f's correction (1)
already forced on P7 retroactively; it is cheaper to pre-register it.

---

## M7 — MAJOR — B4's adaptive curriculum is driven by a gate computed on held-out pairings, putting the phase's co-primary endpoint inside the training loop

B4 is defined as "gap ramp advances on **gate_k4 ≥ 0.5** at current stage rather
than on a step schedule". `gate_k4` is not a neutral training signal. In
`p7/train.py:42–50`, `clean_gate` calls
`eval_episodes(seed + K, K, n, pool="heldout")` at n = 64 with a fixed eval seed
777 — it is measured on the **held-out pairing pool** (`crc32(key|val) % 10 == 0`,
`p7/data.py:53`), the same pool from which every reported battery number in the
phase is drawn. Under P7 this gate only triggered stopping, a mild selection.
Under B4 it becomes a controller: the training trajectory is a function of
held-out performance, and the held-out set stops being held out for that arm.

The practical magnitude is probably modest — the pool is large and the battery
draws 200 episodes at a different eval seed — but the protocol violation is not
modest, and B4's headline claim is *specifically* about acquisition measured on
that gate. Announcing a de-lottery result for the one arm that optimises against
the acquisition metric is an avoidable own goal, and it is the kind of thing an
external reader finds first.

A second, subtler problem: because F4 advances on the run's own trajectory, B4's
steps-to-criterion is a different random variable from B0's — the curriculum is
endogenous. B4's success-rate claim survives this; any B4 *speed* claim does not.

**Fix.** Add a third episode pool — a validation split drawn from *training*
pairings — and drive F4's stage advance from it. Keep `clean_gate` on held-out
for reporting only. State explicitly that B4 carries a success-rate claim and no
steps claim.

---

## M8 — MAJOR — Curriculum and architecture are confounded: the recipe is the largest known effect in the program, and the ladder never crosses it

Every 8B arm except B4 is trained under F3, a curriculum selected because it
worked on the B0 architecture — the third recipe attempt after two documented
failures. P7's central lesson, stated in its own results (R1c: "Query-conditioned
selection at 10M is **curriculum-bound, not capacity-bound**"; R1e: "Same
architecture, two qualitatively different read structures, selected by recipe
alone"), is that the recipe axis dominates the architecture axis for this task
family by a wide margin.

The design then runs a strictly one-factor-at-a-time ladder on the architecture
axis while holding the dominant factor at a value tuned for the baseline. If B1a
fails U or REC, "the delta rule doesn't help" and "the delta rule needs a
different gap schedule" are not separated. The design half-knows this — §0's
certificate/reachability bracket exists exactly to separate expressibility from
reachability — but reachability-under-*this*-curriculum is what the bracket
actually tests, and the warm-start dissection cannot tell you that a different
ramp would have found the basin cold.

The confound is sharpest around B4 itself: if F4 turns out to help, then every
other arm was evaluated under a recipe now known to be inferior, and the matrix's
fail cells inherit that handicap. B4 is currently a sibling of the architecture
arms rather than a factor crossed with them.

**Fix.** Cross the recipe with at least the two decisive mutations: run
{B0, B1a} × {F3, F4} — four cells, 4 extra runs per seed level. At mult-32 rates
that is a few GPU-hours. Pre-register the interaction as the quantity of
interest, and pre-register that a fail cell under F3 alone is reported as
"not acquired under F3", never as "the mutation does not unlock C".

---

## M9 — MAJOR — B2's parameter mismatch is +31.5%, and the promised "param-matched-B0" control is unspecified and cannot be built without moving the axis P7 showed to be decisive

§4 notes B2's parameter growth parenthetically ("~n·d", "report both raw and
param-matched-B0 comparisons"). From `p7/modeling.py:89–91` with D = 256, nh = 8,
mult = 32 → N = 1024/head, the untied encoder costs nh·D·N = **2,097,152
parameters** on a 6.65M model: **+31.5%**, not a rounding term.

Two problems. First, the param-matched B0 is named but never defined — no
mutation, no bar, no seed count. As written it is not a control, it is an
intention. Second, there is no clean way to build it: matching 8.75M by raising
mult from 32 to ~48 raises N/head from 1024 to ~1536, and R7 established that N
is the axis that moves the capacity physics hardest (write-key read at M = 32:
0.25 at N = 1024 vs 0.81 at N = 4096). A "param-matched" B0 is therefore a
capacity-mismatched B0; the control trades one confound for a worse one.

In fairness, the direction of the raw confound is mostly conservative: B2 has
*more* parameters and is predicted to be *slower* and to *fail* U/FF/PAR, so the
extra capacity works against the predictions rather than for them. That is worth
saying explicitly, and it is a better argument than an unbuildable control.

**Fix.** Either (a) drop the param-matched claim and pre-register the
conservative-direction argument above as the stated defence, or (b) build the
control that actually isolates parameter count from untying: a **B2′** arm with a
second encoder block of identical size whose output is summed into a still-tied
Q=K path. Same parameter count as B2, same optimiser surface, Q=K preserved. If
B2 is slower than B2′, untying caused it; if B2 ≈ B2′, the parameters did.

---

## M10 — MAJOR — Gate G2 is logically unsound and, if it fires, removes the only arm predicted to pass PAR

G2: "if B1a fails REC acquisition on all 3 seeds + warm extensions (erase breaks
binding), stop the B1b arm (no point extending a broken mechanism)".

B1a is β_t ∈ (0,1); B1b is β_t ∈ (0,2). B1b's parameterisation **strictly
contains** B1a's. Evidence that the restricted range fails is not evidence that
the wider range fails; if anything, an arm that cannot express negative
eigenvalues failing is weak evidence about one that can. The inference runs the
wrong way down a nesting relation.

The cost is concentrated. In the matrix, **B1b is the only arm predicted to pass
PAR** — B0, B1a, B2, B3 and B4 are all predicted to fail it. Firing G2 therefore
deletes the entire positive side of the non-commutativity test, leaving a PAR
column of five predicted failures and no arm that could confirm anything. A gate
whose worst case is "we retain only the cells that cannot confirm the hypothesis"
is mis-specified.

Compounding this, G2's trigger — "fails on all 3 seeds + warm extensions" — is a
plausible outcome even for a working mutation: at P7's denom rates, P(0 of 3
seeds acquire) is 0.42 at p = 0.25 and 0.016 at p = 0.75. The gate can fire on
lottery alone.

**Fix.** Re-specify G2 to require failure evidence from the arm being cut: run
≥1 B1b seed regardless of the B1a outcome, and stop B1b only if that seed also
fails. Better, since B1b ⊃ B1a, invert the ladder — run B1b first, and treat B1a
as the restriction test conditional on B1b showing signal.

---

## M11 — MAJOR — The PAR arm is underpowered at 2 seeds, and its k=64 bar confounds count extrapolation with length and context extrapolation

Four separate defects, any one of which makes the PAR column hard to read.

(a) **Seeds.** 2 per arm, against an acquisition process whose per-seed success
rate is documented at 0.25 (cold) to 0.75 (extended). A truly-working B1b posts
2/2 with probability 0.06–0.56; a 0/2 or 1/2 is the modal outcome and decides
nothing. PAR carries a class-placement claim on the thinnest sampling in the
design.

(b) **Count vs length.** Training at k ≤ 16 and evaluating to k = 64 changes the
marker count *and* the episode length simultaneously. A failure at k = 64 is
consistent with "cannot count modulo 2 past 16" and with "cannot handle longer
episodes", and the design has no length-matched control to separate them.

(c) **Context budget.** `p7/data.py:75` caps episodes at `MAX_EP_TOKENS = 460`
inside T = 512 windows. 64 marker occurrences plus any filler press against that
cap; if k = 64 episodes exceed the trained episode-length regime, the sweep also
confounds with position extrapolation under RoPE — the one axis P7 showed to be
strongly load-bearing for acquisition (R1d).

(d) **Internal tension with the design's own caveat.** T-C1 concedes that the
impossibility results are asymptotic with parity margins decaying ~1/k, and that
small-k instances of "forbidden" operations may be behaviorally fine. The bar
then demands EM ≥ 0.9 at k = 64 from B1b — i.e. a *high* bar at a k where the
design's own scoping note says margins are getting thin. If B1b posts 0.75 at
k = 64, the pre-registered verdict is "fail" while the honest reading is
"non-commutative tracking present, margin-limited". The bar and the caveat are
not consistent.

**Fix.** Raise PAR to 5 seeds on B0 and B1b at minimum (PAR runs are mult-32
class; 10 runs ≈ 4 GPU-h). Add the length-matched control: k = 16 embedded in a
k = 64-length episode. Verify episode token counts at k = 64 stay inside the
trained regime, or state the extrapolation explicitly. Replace the single 0.9
threshold with a **pre-registered curve criterion** — e.g. EM(k) ≥ 0.9 through
k = 32 and above the phase-shuffled null through k = 64 — which matches what T-C1
says the theory actually predicts.

---

## M12 — MAJOR — Every bar in the design is a point-estimate threshold with no test, no CI, and (for all of 8A) no stated n

§2.3 promises "Bars stated per-test below" and P7 reported Wilson CIs
throughout, but no P8 bar is expressed as an inferential statement. None of the
8A tests states an episode count at all. The resulting error rates are large
enough to change verdicts:

- **EM ≥ 0.9 at n = 200** (the U/FF/PAR pass bar): true 0.88 passes 19% of the
  time; true 0.92 fails 15% of the time; true 0.86 passes 5%.
- **8A.2's "EM(m=8 key) < EM(m=8 filler) − 0.10"** at n = 200/cell: under a true
  difference of exactly 0, the point estimate exceeds 0.10 with probability
  0.023 — acceptable — but under a true difference of 0.05 it *confirms* 16% of
  the time and under a true 0.15 it *fails to confirm* 16% of the time. A
  difference bar with no CI is a coin-flip in the band the experiment will
  actually land in.
- **8A.5's "Spearman ρ > 0.5 across keys"** is the worst case, for a reason the
  design does not appear to have considered: ρ is computed over per-key retention
  horizons, and each key's horizon must be estimated from that key's share of the
  eval episodes. With 62 KEY_NOUNS and a P7-standard n = 200, that is ~3 episodes
  per key — a per-key EM estimate with SE ≈ 0.29. Classical attenuation drags the
  observed ρ toward 0 regardless of the true relationship, so the bar is likely
  **unreachable at the phase's default eval size** and its failure would carry no
  information about T-A5. Reaching it needs on the order of 50 episodes per key
  per distance bin, i.e. several thousand episodes — affordable under §9's
  "eval-only, < 1 GPU-day", but only if it is budgeted deliberately.
- **8A.1's "monotone in r"** over 5 points is the mildest case: at n = 200/cell
  and a true step of 0.15 between adjacent r values, all four adjacent
  differences come out ordered 99.5% of the time; at a true step of 0.10 that
  drops to 0.91. Tolerable, but it should be a trend test (Spearman over r, or an
  isotonic fit) rather than a strict-ordering check on point estimates.

P7 supplies the precedent that should settle this: R6's H7 adjudication records
that the pre-registered wrong-key-leak bar of ≤ 0.10 "is failed by 3 of 4 BDH
arms *and both GPT controls* (0.27–0.77); the bar was mis-calibrated for this task
family". A bar set without calibration data failed everything including the
positive control. P8 sets at least seven new bars (0.9, 0.9, 0.6, 0.5, 0.3, 0.5,
0.10) on quantities with no prior measurement at all.

**Fix.** State n for every 8A test. Express every bar as "the Wilson/bootstrap 95%
CI excludes the bar value" rather than "the point estimate clears it". For the
handful of bars with no calibrating precedent, pre-register them as **provisional
and pilot-calibrated**: run the instrument on one existing checkpoint, publish the
pilot number, then fix the bar — this is what P7's H7 experience argues for, and
doing it before launch costs nothing. Size 8A.5's eval from the per-key
attenuation calculation, not from the default n.

---

## M13 — MAJOR — Several load-bearing readouts have no bar at all, violating §2.3's own rule

§2.3: "a claim with no pre-stated bar is not a claim." By that rule the following
are currently not claims:

- **The anti-write probe** (§4, "the single most mechanistically interesting
  readout of the sub-phase") — no bar, no n, and no decision rule mapping the
  three-way outcome (out-mass / anti-write / erase) onto any conclusion. It is
  described as producing "three different physics for the same behavior" with no
  statement of what measurement discriminates them.
- **The B2 secondary, reverse-leakage(B2) < reverse-leakage(B0)** — a bare strict
  inequality on two point estimates, which under a true null of no difference
  confirms 50% of the time. No margin, no test, no seed rule.
- **8D.1 restate-then-answer** — "does route 3 substitute behaviorally for route
  1 (B0+restate ≈ B1a on U-sharp), and at what token cost?" No definition of ≈,
  no token-cost bar, no seed count. §9 budgets 4 runs for it.
- **B5, the DeltaNet control** — the arm that tests "whether the BDH-isms earn
  their keep on this task family at all", with no row in the unlock matrix and no
  bar. This is potentially the most consequential arm in the ladder and it is
  currently an aside marked "(optional)".
- **Gate G3's "no arm separates from B0 on any battery"** — "separates" is
  undefined, and G3 halts 8D.2 on it.
- **8A.3's "asymmetry ≥ 0.3"** — the asymmetry statistic is never defined. The
  surrounding text contrasts "blindness vs silence", which are qualitative failure
  modes, not a scalar. Related: the bar requires some level ℓ* ≤ 3 whose ablation
  drops K4 EM by ≥ 0.5, but R3's existing level profile on a related instrument
  gives the largest single-level effect as 0.95 → 0.54, a drop of **0.41** — just
  under the bar. The threshold sits right where the existing data sits, on a
  different instrument, which makes the cell close to a coin flip on instrument
  details rather than on the hypothesis.

**Fix.** Write bars and seed/episode counts for each, or explicitly demote them in
the text to "exploratory, no claim will be drawn". For 8A.3, define the asymmetry
statistic algebraically and re-set the 0.5 threshold against R3's measured 0.41
after a one-checkpoint pilot. Promote B5 to a full arm with a row, or state why
the ladder can conclude anything without it.

---

## M14 — MAJOR — The 8A scorecard aggregates five heterogeneous, non-independent, differently-powered tests through an unweighted 3/5 gate, and two of the five are close to free passes

**8A.4 is a multiplicity free pass.** The bar is "≥1 ghost peak at a predicted
period with prominence exceeding the null's 95th percentile". Scanning k
candidate RoPE periods at a per-period 95th-percentile threshold gives a
family-wise false-confirmation rate of 1 − 0.95^k:

| candidate periods scanned | P(≥1 "confirmation" under the null) |
|---|---|
| 3 | 0.14 |
| 5 | 0.23 |
| 10 | **0.40** |
| 20 | **0.64** |

The design does not pre-register which periods are predicted, how many are
in-band over Δ ≤ 460, how prominence is defined, or how many phase-shuffled null
draws are used. With a RoPE frequency ladder there are easily ten in-band
candidates.

**8A.5 has an unnamed checkpoint set** — "in ≥2 of 3 checkpoints tested" does not
say which three. Choosing them after seeing results is a forking path, and the
usable pool is small and non-obvious: `bdh128d_f3_s0` is behaviorally query-blind
(R7: K4 0.245, blind 0.98), so a retention-horizon-vs-spectral-mass correlation is
not interpretable on it. The eligible set is roughly {bdh32d_f3_s0x,
bdh32d_f3_s2x, bdh32r_f3_s0, bdh32r_f3_s1} and should be named now.

**The gate itself.** The five tests differ enormously in power (M12: 8A.5 may be
unreachable, 8A.4 near-automatic) and are not independent — 8A.3 and 8A.5 share
checkpoints, 8A.1 and 8A.2 both probe the read/dilution mechanism. Counting them
equally toward a 3/5 threshold means the theory can bank ~1 confirmation from
multiplicity (8A.4), one from whichever of 8A.1/8A.2 goes its way given their
shared mechanism, and reach "design-guide" status on a single genuinely
independent result.

**Fix.** Pre-register the exact list of predicted RoPE periods, the prominence
definition, the null draw count, and a **Bonferroni or max-statistic correction
across the scanned periods** for 8A.4. Name 8A.5's three checkpoints in the
document. Either weight the scorecard by test independence, or — cleaner, and
consistent with G1 already being consequence-light — replace the 3/5 gate with a
per-test verdict table and drop the aggregate score, since §3 already concedes
"8B runs regardless".

---

## M15 — MAJOR — 8A.1 applies an off-distribution episode type to REC-only checkpoints with no competence control, which is the objection the design itself raises against T-C3

§1 rejects the theory's E2 anti-write probe on Phase-7 checkpoints with a sound
argument: "models never trained on updates can't have learned anti-writes". 8A.1
then runs the mass-war eval — bind A→B, later bind A→C, probe A — on exactly
those checkpoints. A repeated key with two different values is not a
configuration F3 training ever produced (`P7_DESIGN.md` §1: "Keys: distinct draws
from the 62 KEY_NOUNS"), so 8A.1's episodes are as off-distribution as E2's.

The defence is presumably that 8A.1 tests the *architecture's* ledger physics
rather than learned behavior, and that is fair in principle. But the bar is
stated on **EM_C**, a behavioral readout of a trained model. If the model is
simply confused by a duplicate key — emitting the prior, or the distractor, or
nothing — EM_C can sit near zero at every r and the "crossover in r ∈ [0.5, 2]"
bar fails for reasons that say nothing about T-A2. There is no control
establishing that these checkpoints handle duplicate-key episodes coherently at
all.

**Fix.** Add a competence precondition: on the same episodes with r → ∞ (C
written many times, B once) and r → 0, EM must approach 1.0 for C and B
respectively. Only if that precondition passes is the crossover bar interpretable;
if it fails, 8A.1 reports "instrument out of distribution" rather than a verdict
on T-A2. Alternatively, move 8A.1 wholesale into 8B where the U-trained
checkpoints make it in-distribution — which is exactly the relocation §1 already
performs for E2, and consistency argues for doing the same here.

---

## M16 — MINOR — The criterion gate injects 1–2.6k steps of pure noise into every steps-to-criterion number

The criterion is "gate_k4 ≥ 0.9 on two consecutive gates" at 500-step intervals
with n = 64 (`P7_DESIGN.md` §3; `p7/train.py:42,208-209`). At n = 64 the gate's
own sampling noise dominates near the threshold:

| true EM at the crossing | P(single gate ≥ 0.9) | expected gates to two-in-a-row | steps of pure gate noise |
|---|---|---|---|
| 0.90 | 0.539 | 5.3 | **~2650** |
| 0.92 | 0.750 | 3.1 | ~1550 |
| 0.95 | 0.960 | 2.1 | ~1060 |

On a 20k baseline, ~2.6k steps is a quarter of the 1.5× effect M3 is trying to
detect, added to every arm as independent noise. It is a modest but entirely
avoidable contribution to the variance that makes M3 underpowered.

**Fix.** Raise the criterion gate to n = 256 (cost is negligible — one extra
forward pass batch every 500 steps) or replace "two consecutive ≥ 0.9" with
"lower Wilson bound ≥ 0.9 on a single gate". Either roughly halves the induced
delay variance.

---

## M17 — MINOR — One seed flag controls both initialisation and the data stream, so the lottery cannot be decomposed

`p7/train.py:114` sets `torch.manual_seed(args.seed)` and line 144 constructs
`Streamer(args.seed + 1, ...)`. Init and data are therefore locked together. The
consequence for P8: the "acquisition lottery" that drives M2, M3 and M6 cannot be
attributed to initialisation or to the training stream, and the design's central
recipe question (B4: does an adaptive curriculum de-lottery acquisition?) would
be far better posed if it could be. If the lottery is init-driven, an adaptive
curriculum is unlikely to fix it and a restart-on-stall policy would; if it is
stream-driven, the curriculum is the right lever.

This is a genuine upside, not only a defect: the coupling means B0 seed *s* and
B2 seed *s* share a data stream, which is what makes M3's paired analysis
available. But the design should choose deliberately rather than inherit.

**Fix.** Split the flag into `--seed-init` and `--seed-data` (a two-line change).
Run a small 2×2 or 3×3 grid on B0 — 6–9 runs, ~3 GPU-h — to decompose the lottery
variance before committing 8B's seed budget. That measurement directly informs
how many seeds every other cell needs, so it should run first.

---

## M18 — MINOR — The planning base rate quoted in the lineage (5/6) mixes norms; the rate that applies to every 8B arm is 1/4 cold, 3/4 extended

The preamble describes F3 + warm extension as "a reliable acquisition recipe, 5/6
rope-BDH replications". R1f supports the 5/6 figure, but its composition matters:
it is 3/4 denom mult-32 plus 2/2 raw mult-32. §4 fixes **every** 8B arm at "mult
32, **denom** norm". The rate that governs P8's seed planning is therefore the
denom rate — **1/4 cold, 3/4 with extension** — not 5/6. R1f says as much
directly: "cold acquisition at fixed budget is a lottery for denom."

A related denominator note: R1f's "6 completed rope-BDH training runs" excludes
`bdh128d_f3_s0`, which is also a completed rope-BDH F3 run and did not acquire
(R7). That exclusion is defensible on mult grounds, but it means the headline
ratio is the most favourable available slice, and importing it as a planning
prior inflates the assumed per-seed success rate by roughly a factor of three at
the cold rate. Several of the power problems above (M2, M3, M6) are downstream of
planning against 5/6 rather than 1/4.

**Fix.** State the operative per-seed acquisition prior in §4 as 0.25 cold / 0.75
extended for the mult-32 denom configuration, cite R1f for it, and derive the
seed counts from that number.

---

## M19 — MINOR — 8C.1's plateau bar is a seven-fold conjunction of threshold tests and is fragile in exactly the regime it is meant to detect

The bar is "plateau = K4 EM ≥ 0.9 at **every** L in the trained range on ≥2
seeds", with L sampled from {4..10} — seven depths, each a hard n = 200
threshold, conjoined, then required on 2 of 3 seeds:

| true EM at every depth | P(one seed clears all 7) | P(≥2 of 3 seeds) |
|---|---|---|
| 0.91 | 0.074 | **0.016** |
| 0.93 | 0.708 | 0.794 |
| 0.95 | 0.996 | 1.000 |

A model that has genuinely achieved a plateau at a true 0.91 across all depths —
which is exactly the interesting outcome, a real flattening of R4's dome — is
recorded as a failure 98% of the time. The bar only functions if the plateau
happens to land above ~0.93 everywhere.

**Fix.** Replace the conjunction with an aggregate: **mean K4 EM across L ∈
{4..10} ≥ 0.9 with a lower Wilson bound ≥ 0.85 at the worst depth**, or state the
bar as a contrast against R4's measured dome (the quantity of interest is
flattening relative to L=6, not an absolute level at each L). R4's own numbers
argue for the contrast form: it reports L=4 spanning 0.00–0.51 and L=8 spanning
0.35–0.97 *across arms*, so between-checkpoint variability at the dome shoulders
is already larger than the effect the bar tries to threshold.

---

## Minimum decidable design

Consolidating M2, M3, M6, M11 and M18 against §9's measured velocity (mult-32 F3:
16.5–19.5 it/s, 20–25 min per 24k run; transformer control ~45 min):

| element | as designed | minimum decidable | added runs | added GPU-h |
|---|---|---|---|---|
| Lottery decomposition (M17) | absent | 3×3 init×data grid on B0, run first | 9 | ~4 |
| Positive controls, U/FF/PAR/2-hop (M1) | absent | rope-gpt × 4 families × 2 seeds | 8 | ~6 |
| B0 baseline (M5) | P7 reuse + 1 fresh | 10 fresh seeds under the P8 mixture | 10 | ~4 |
| B4 de-lottery (M2) | 3 seeds vs P7's 1/4 | 10 seeds vs the 10 fresh B0 | 10 | ~4 |
| B2 acquisition speed (M3) | 3 seeds, 1.5×, median | 8 seeds, ≥2.5× primary, log-rank on censored times, paired on seed | 5 | ~2 |
| B1a / B1b / B3 unlock cells (M6) | 3 seeds | 5 seeds each | 6 | ~3–8 (B1 scan cost) |
| PAR (M11) | 2 seeds, k=64 threshold | 5 seeds on B0+B1b, length-matched control, curve criterion | 6 | ~3 |
| Curriculum × mutation (M8) | not crossed | {B0,B1a} × {F3,F4} | 4–8 | ~3 |
| Cap / extension (M4) | 24k + warm ext | single 48k cosine for speed-claim arms | — | ~2× on those arms |

Rough total: **~60 additional mult-32-class runs, ~30–40 GPU-hours**, against
§9's stated 8B estimate of 15–25 GPU-hours. The decidable design costs on the
order of 1.5–2× the planned 8B budget. Given that §9 already contemplates cloud
spend for 8D.2 and that these are 25-minute runs, the current sample sizes are
not a budget constraint — they are a choice, and it is the wrong one. The single
highest-value change is the lottery decomposition (M17), because it should run
first and it tells you how many seeds everything else actually needs.

## Ordering note

Two items should be settled before any 8B run launches, because they change the
run list rather than the analysis: the lottery decomposition (M17) and the
positive controls (M1). Two more should be settled before any 8A run, because
they are unfixable after the fact: pre-registering 8A.4's period list and
correction, and naming 8A.5's checkpoints (M14).
