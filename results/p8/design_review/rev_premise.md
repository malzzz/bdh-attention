# P8_DESIGN v1 — adversarial review, PREMISE lens

Referee: premise/framing/allocation. Reviewing `P8_DESIGN.md` v1 against
`P7_RESEARCH.md` and `/data/repos/bdh-investigation/ANALYSIS.md`.

**Assumption I am asked to make, and do make throughout:** every experiment in
this design executes flawlessly and returns exactly the predicted numbers. The
question is then whether the program has learned anything that moves it toward
"a competent BDH/BDH-CQ-like model." I argue it has not learned much, because
the design is aimed at the least uncertain of the five things standing between
this architecture and competence.

I do not raise statistics, power, implementation, or ops issues — other referees
own those.

---

## Verdict

Rank the plausible bottlenecks on a competent BDH-family model, by expected
effect size at this program's scale:

1. **Data and objective.** Eight phases in, this program has never trained on
   natural text. `n1/data.py` and `p7/data.py` are templated synthetic episodes
   with a 20-sentence filler pool. Every claim in the lineage — including P7's
   central one — is scoped to that distribution.
2. **Optimization / acquisition reliability.** P7's own headline: the capability
   was always expressible; the blocker was the loss landscape; cold acquisition
   is a *lottery* (1/4 for denom); BDH needs 1.5–4.6× the control's steps with
   ~2× seed variance.
3. **Scale regime.** The paper's bet is n/d = 128. P8 runs everything at 32 —
   the exact scope violation `P7_RESEARCH.md` §3.1 identifies as the original
   program's founding sin.
4. **Readout richness / hybridization.** The theory's own impossibilities are
   explicitly *readout-relative* (ANALYSIS §3: "information-complete for n ≥ T").
   A better readout, per-layer state, or a few interleaved softmax layers are
   live routes to the same capabilities.
5. **Which state-transition prime is added.**

P8_DESIGN spends roughly 70% of its training compute on #5, one arm on #2,
nothing on #1, #3, or #4. The three-routes frame is not wrong, it is *narrow*:
it inherits the theory pass's automata-taxonomy lens wholesale, and that lens
was built to characterize the released kernel — not to answer "how do I train a
good model." The theory's coda ("whether the missing prime gets added to the
state, or outsourced to depth or emission") is a fine closing sentence for a
theory document. Adopting it verbatim as the central question of an empirical
phase is the error.

Below, P1–P4 are BLOCKERs (the design cannot answer its own central question as
written); P5–P12 are MAJOR; P13–P14 MINOR.

Credit where due, so my priors are visible: the **certificate/dissection
bracket** in §0 is the best idea in this document and should survive every
revision — it is the correct institutional response to "weight-expressible ≠
training-reachable" and I would not touch it. The per-arm pre-registered unlock
matrix is real discipline. G2 is a real gate. §2's standing commitments are
strong (with one omission, P7).

---

## P1 — BLOCKER — The three routes are not exhaustive, and the two most likely paths to a competent BDH-like model are missing

**Claim.** "Add the prime to the state / outsource to depth / outsource to
emission" is presented as a trichotomy ("There are exactly three routes"). It is
not. At least three further routes exist, two of which are more likely than
Route 1 to produce a competent model:

- **Route 4 — hybridize.** Interleave a small number of softmax-attention layers
  with BDH layers. This is how essentially every deployed linear-attention system
  actually reaches competence (Jamba, Samba, the Mamba-hybrid line; the
  consistent finding is that a small attention fraction recovers most of the
  recall/state gap at a fraction of the cost). A "competent bdh-like model" that
  is 90% BDH layers and 10% attention is a *complete answer to the user's stated
  goal*, and the design cannot produce it because it never considers it.
- **Route 5 — enrich the readout, not the transition.** The theory is explicit
  that its impossibilities are readout-relative, and that the state is
  information-complete for n ≥ T. The read path is currently one ReLU layer
  (`u_t = ReLU(E_v · LN(a_t))`) on a scale-erased quantity. Per-layer σ_ℓ instead
  of shared state is flagged as *open* in ANALYSIS §7 and would change the
  cascade/TC⁰ argument. Neither appears anywhere in P8.
- **Route 6 — the architecture's own untested knobs.** Graph-BDH's trainable
  synapse graph G_s (which the paper claims is *strictly more expressive at equal
  parameters*, and which BDH-GPU freezes to all-ones) and the per-synapse decay
  u(i,j). Testing the BDH paper's own unreplicated expressivity claim is more
  on-mission for a program whose stated purpose is understanding BDH than
  importing DeltaNet is.

**Why this is a BLOCKER and not a wishlist.** The design's decision output —
"which mutation should a competent BDH-family model carry" — is a *selection over
a candidate set*. A selection procedure that omits the leading candidates
produces a winner that is only a local winner, and the design's language
("winning variant", G4's "requires an 8B winner") will export it as global.

**Concrete alternative.** Add one Route-4 arm to 8B: `B6 = BDH layers with every
k-th level replaced by a softmax-attention level` (weight sharing makes this
cheap and the P7 harness already has both blocks). Run it on the same battery.
If B6 matches B1a on U/FF at lower cost and no acquisition penalty, the phase's
honest conclusion is "don't add the prime, hybridize" — and that is a *more
valuable* result for the stated goal than any row of the current matrix. Move
Route 5/6 to a named "deferred with reasons" list rather than leaving them
invisible; the current §8 "what we deliberately do not do" lists only three items
and none of them are these.

---

## P2 — BLOCKER — The design mis-identifies its own predecessor's finding: P7 named optimization as the blocker, and P8 gives optimization one row

**Claim.** `P7_RESEARCH.md` §5 could not be clearer:

> "What stood between the architecture and this capability was never capacity or
> mechanism at 10M — it was the loss landscape... Query-conditioned selection at
> this scale is **curriculum-bound, not architecture-bound**."

and §5.6:

> "*Acquisition, not converged competence, separates the architectures*: BDH
> needs ~1.5–4.6× the control's steps to criterion with ~2× seed variance (and
> cold-acquisition failures at fixed budget); at K≤4 converged behavior is near
> parity."

That is a finding with a direct implication: *the thing that would stop you
training a competent BDH is that SGD finds its basins unreliably and slowly.*
At LM scale you cannot hand-design a distance curriculum for every capability
you want; either acquisition is reliable or the architecture is not trainable at
competitive cost. P8 responds to this by allocating **one arm** (B4, the F4
adaptive curriculum) with a single soft bar ("cold-acquisition success rate ↑;
≥3/4 cold vs P7's 1/4"), buried as a row in a matrix about primes.

**Why the current framing is a category error.** Adding a flip-flop to a machine
whose problem is that it converges 4× slower than the baseline is optimizing the
wrong term. Worse: B1a/B1b/B3 all *change the loss landscape* (delta-erase makes
the state's dependence on parameters non-linear-in-writes; gating adds a
saturating scalar path). The unlock matrix's acquisition column predicts "≤ B0
steps (erase manages interference)" for B1a with no mechanism argument — and if
the mutation instead *worsens* acquisition, the design has no way to trade that
off against an unlock (see P12).

**Concrete alternative.** Promote acquisition to a co-equal sub-phase, sized like
8B, on the axes that a 20-minute run can actually sweep:
- the basin event itself — is it detectable online (a gate_k4 derivative, a
  code-density inflection) early enough to trigger a restart-on-failure policy?
  A reliable "detect and restart" recipe is worth more than any prime;
- init scale, LN placement, and the no-bias constraint (ANALYSIS §2.3 argues
  every selective rule needs *compiled inhibition* against the bulk read — a
  plausible, testable, architectural cause of the slow basin);
- optimizer and width-transfer (μP-style), which is a prerequisite for #3/scale
  anyway;
- **whether curriculum is even needed off-distribution** — see P5.

This is not a nice-to-have. It is the phase that follows from Phase 7.

---

## P3 — BLOCKER — The three routes are never evaluated on a common battery, so the design cannot answer its own central question

**Claim.** Read the batteries per route:

| Route | Sub-phase | Batteries actually run |
|---|---|---|
| 1 (state prime) | 8B | REC, U, FF, PAR |
| 2 (depth) | 8C | REC only (8C.1), multi-hop recall (8C.2) |
| 3 (emission) | 8D.1 | U only ("B0+restate ≈ B1a on U-sharp") |

The central question is "which of the three routes converts the machine into a
competent one." Route 2 is never tested on the capabilities the routes are
supposed to supply. 8C asks whether the *depth dome flattens on recall* — an
interesting question about the R4 result, but not a test of Route 2 as a route.
Route 3 is tested on one of the three items. There is no common yardstick, so no
comparison is possible even in principle, no matter how the runs come out.

This is doubly damaging because Route 2 is where the theory pass locates *its own
sharpest open question*: whether BDH's softmax-free block hosts the
Merrill–Sabharwal log-depth constructions, which would give **all regular
languages at zero parameter cost** at Θ(log T) unrolls. If that is true, Route 2
strictly dominates Route 1 — you would not add a prime, you would add unrolls —
and the entire 8B allocation is misplaced. The design excludes the constructive
half of that question as division of labor (§8, reasonable) but then also fails
to run its empirical half.

**Concrete alternative.** Define one battery — {U, FF, PAR, REC-as-acquisition-
control} — and run all three routes against it:
- Route 1: as designed.
- Route 2: train B0 with L sampled per batch on the **U/FF/PAR mixture**, and
  evaluate with eval-L swept well past the trained range, including L scaling
  with k. Bar: does FF/PAR EM at k=64 rise monotonically with eval-L? That is the
  direct test of "outsource the prime to depth," and it is ~6 GPU-hours.
- Route 3: restate-then-answer on all three, not just U. PAR-with-CoT is the
  known-positive here (emitting a running parity token makes parity trivial for
  *any* autoregressive model), which makes it a **task-validity control** for the
  whole PAR battery — see P7.

---

## P4 — BLOCKER — "Competence" is the phase's dependent variable and is never operationalized

**Claim.** The central question is "which architectural primes and training
recipes convert the demonstrated machine into a **competent** one." No experiment
in the design measures competence, and the word is never defined. Every endpoint
in 8B/8C is exact-match on a synthetic task constructed to isolate one primitive.
The only place competence could appear is 8D.2, which the design explicitly marks
"decision point, **not a pre-committed run**."

This makes the claim chain break at a link no experiment touches. Written out:

- **L1** Mutation M is expressible in the mutated architecture. → *tested*
  (certificates; and near-certain).
- **L2** SGD reaches it at 10M on U/FF/PAR. → *tested* (8B).
- **L3** The unlock is not an artifact of tasks built so the mutation is the
  shortest path. → **untested.** And P7's lesson #1 is the mirror image of this
  exact failure: "the recipe never demanded the claimed capability... both
  architectures learned exactly what the loss demanded and no more." Here the
  recipe demands precisely what the mutation supplies. A delta-rule arm winning a
  task that requires erasure is close to tautological.
- **L4** That capability is a *bottleneck* on natural-language competence. →
  **untested, and this is the weakest link in the chain.** The published evidence
  runs the wrong way for state-tracking specifically: DeltaNet/DeltaProduct-class
  wins on parity and S₅ have not translated into proportional LM gains, whereas
  *recall* capacity (the Zoology/MQAR axis) does track LM quality on
  recall-intensive tasks. Note that recall is the axis P7 already worked, and U
  (in-context fact revision) is plausibly on it — but PAR is not.
- **L5** The unlock survives n≫d, depth, real data, and throughput at scale. →
  **untested** (everything at mult 32; 8D.2 uncommitted; B1's 2–4× step cost
  never scored).

Of five links the design tests the two carrying the least uncertainty. Answering
the brief's question 3 directly: *if 8B finds delta-erase unlocks sharp updates
at 10M on synthetic tasks, it licenses almost nothing about training a competent
model*, because L3 and L4 are unaddressed and L4 has contrary prior evidence.

**Concrete alternative.** Pre-register the competence endpoint **now**, before any
run, as part of the same document that pre-registers the bars. Something like:
a competent BDH-family model at this program's scale is one that, at matched
parameters and tokens against a transformer control, (i) is within X bits/byte on
held-out natural text, (ii) exceeds it on at least one of {in-context recall under
natural distractors, in-context fact update, state-editability}, and (iii)
acquires reliably across seeds without a hand-designed curriculum. Then every 8B
arm gets scored on whether it plausibly moves (i)–(iii), and the ones that cannot
be connected to any of them get cut. This single act would reorganize the phase.

---

## P5 — MAJOR — LM-scale is gated behind everything, on an ops constraint that does not actually bind; it should be an early parallel track

**Claim.** 8D.2 sits behind G4 ("requires an 8B winner AND power-mapping done or
cloud budget approved. LM-scale never launches on the current local power
situation alone"). But §2.5 states cloud instances are *exempt* from the power
constraint, and the project has no budget ceiling. So the ops constraint does not
bind the decision; it is being used to justify a *scientific sequencing* choice
that should be argued on its own merits — and on its merits it is wrong.

**Cost reality.** A mult-32 synthetic run is ~20 min. A 30M byte-level LM run on a
TinyStories-class corpus is single-digit GPU-hours; a BDH + matched-transformer
pair is ~1 GPU-day. The *entire 8B block* is estimated at 15–25 GPU-hours. The LM
probe is the same order of magnitude as one sub-phase. Gating it behind all of
them is not conservatism, it is deferring the only experiment that can invalidate
the premise until after the money is spent.

**Feasibility is better than the design assumes.** The lineage already has a
byte-level LM path (`n1/data.py` streams bytes; N1 trained three byte-level
checkpoints), and `p7/train.py` already exposes `--model {bdh,gptrope}`. The
delta is a data-loader swap, not new modeling. Paying that infrastructure cost
*early* also amortizes it across every remaining phase — infrastructure that
gates all future work should be built while it is cheap to iterate on, not when
it sits on the critical path of a decision.

**Steelman of the design's position, and why it loses.** The honest case for
waiting is that at 30M on TinyStories nothing separates the arms, so you burn a
day and learn nothing, while the microscope gives clean mechanistic answers. But
separating arms is not the probe's job. Its job is to check that the microscope's
coordinate system exists in the telescope's field at all: **does the query-blind
basin and the cold-acquisition lottery reproduce on natural text?** Natural text
contains an enormous amount of short-range induction structure — it may supply
the distance curriculum for free, in which case P7's curriculum finding is a
property of templated synthetic episodes and Phase 8's "training recipes" half
changes shape entirely. Either answer is decisive, and neither depends on arms
separating.

**Concrete alternative.** Launch **8Z** now, in parallel with 8A, on B0 only:
byte-level BDH mult-32 + matched gptrope, ~30M, TinyStories-class corpus, no
curriculum. Endpoints: bits/byte; the standard in-context-learning score
(loss at token ~500 minus loss at token ~50) as an induction-emergence readout;
an in-context recall probe over natural distractors; and seed variance of the
loss trajectory (the acquisition-lottery check). Rewrite G4 to gate only the
*expensive comparative* LM run, not the calibration run.

---

## P6 — MAJOR — B5 is backwards: "do the BDH-isms earn their keep" is the decision-relevant question and is marked optional

**Claim.** The stated goal is a competent *BDH-like* model. If the BDH-isms
(Q=K, positive sparse codes, LN-everywhere/no-bias, weight-shared depth, no
value/output projection) do not earn their keep against generic linear attention
at matched parameters, then 8B's fine-grained matrix is stamp-collecting on an
architecture nobody should build. B5 is the only arm that speaks to this, and it
is parenthesized as "(optional)" and specified as a single lump ("drops Q=K,
positivity, gating entirely") — which, if it wins or loses, tells you nothing
about *which* ism was responsible.

**Concrete alternative.** Make it primary and make it a factorial, not a lump.
The isms are individually removable and the design already has one of them as an
arm (B2 = untie Q/K):
- Q=K vs untied (B2, present)
- ReLU-positive codes vs signed/SiLU feature map
- multiplicative gate vs additive
- weight-shared depth vs per-level weights
- shared σ vs per-layer σ_ℓ

A half-fraction over these at 1–2 seeds is ~10–16 runs, comparable to the PAR
battery it would displace, and it directly answers "what should a competent
BDH-like model keep." Note the payoff asymmetry: each ism that turns out
*not* to earn its keep is a permanent simplification exported to every future
phase, whereas each unlock-matrix row that comes out as predicted teaches nothing
new (P11).

---

## P7 — MAJOR — No positive control anywhere in Phase 8, in violation of the program's own standing rule

**Claim.** `P7_RESEARCH.md` §4 anti-goals: *"no claim without its
mechanism-specific kill-control; **no negative without a passing positive
control**."* P8 §2 restates the standing commitments and this one is not carried
forward. There is no transformer arm in 8B, 8C, or 8D. B0 is the *negative*
control (predicted to fail U, FF, PAR).

Consequence: every negative in the unlock matrix is uninterpretable. If B1a fails
FF, the design cannot distinguish "delta-erase does not buy the flip-flop" from
"our FF task is malformed, or unlearnable at 10M in 24k steps, or the curriculum
clause is wrong." That is precisely the failure mode Phase 6 diagnosed —
instruments trusted before being calibrated — reappearing at the task level.

Each battery item needs its own positive control, and they are different:
- **U, FF**: a transformer should ace both. `--model gptrope` is already a flag;
  ~45 min/run. If gptrope fails FF, the task is broken, full stop.
- **PAR @ k=64**: a fixed-depth transformer *also* fails this, so gptrope is a
  negative control here; the positive control is Route 3 (CoT/restate), which
  makes parity trivial for any autoregressive model. Another reason to run the
  common battery of P3.

**Concrete alternative.** Add gptrope arms on REC/U/FF as task-validity gates, run
*before* the B1/B3 arms, treated exactly like P7's preflight instrument
calibration. Cost: ~3 runs, ~2.5 GPU-hours. This is the cheapest BLOCKER-adjacent
fix in the document.

---

## P8 — MAJOR — Route 1 destroys the property the design itself calls BDH's most distinctive asset, and the design never notices

**Claim.** §7 (capstone) argues the exact-surgery property is "this
architecture's most distinctive systems-level answer to 'why build BDH at all'":
because S is linear in writes, individual bindings can be deleted, transplanted,
and split *exactly*. Phase 7 demonstrated it (0.98 transplant, 0.000 donor-only
floor).

Route 1 breaks it. Under delta-rule erase,

S_T = Σ_t β_t v_t k_tᵀ · Π_{s>t} (I − β_s k_s k_sᵀ)

so removing write t requires knowing every subsequent projector — and worse, the
writes you want to *keep* were computed against a state that contained the write
you are removing (v_t − S_{t−1}k_t is history-dependent). Exact deletion becomes a
replay, not a subtraction. The auditable ledger is gone.

Input-gated decay does **not** break it: S_T = Σ_t (Π_{s>t} γ_s) w_t, so with a
per-step scalar log (one float per head per step) deletion of write t is still
exact. Untying Q/K does not break it either.

So there is a preservation ordering, derivable at zero compute:

**B0 = B2 > B3 (exact given a scalar log) ≫ B1a/B1b (requires replay).**

This is a real, unnoticed reason to prefer B3 over B1a that has nothing to do with
the unlock matrix — and it means the phase could end by recommending a mutation
that invalidates its own capstone demo.

**Concrete alternative.** Add **surgery preservation as a scored column of the
unlock matrix**, on every arm. The instruments already exist (`p7/surgery.py`,
`p7/ledger.py`) so the marginal cost is eval-only. Then state the tradeoff
explicitly in §0: Route 1 buys automata-theoretic primes and sells the auditable
ledger; Route 2 and Route 3 buy primes while *keeping* it (depth and emission
leave the state additive). Framed that way, Routes 2 and 3 look considerably
better than the current allocation implies — which is exactly the kind of
reordering a premise review is for.

---

## P9 — MAJOR — 8A's scorecard and gate G1 are decoration; no run, arm, or bar depends on them

**Claim.** G1: "theory scorecard < 3/5 → 8B's unlock matrix is demoted from 'test
of the class placement' to 'exploratory ablation'; **arms unchanged**, claims
language pre-committed to weaken." Nothing about the experiment changes. No run
is added, cut, or reordered; no bar moves. The only output is an adjective in the
write-up. That is not a decision gate, and the design half-admits it ("8B runs
regardless"). The 3/5 threshold is additionally arbitrary — five heterogeneous
tests with wildly different information content, aggregated by majority vote.

But two of the five tests *are* load-bearing, and burying them in a scorecard
obscures it:
- **8A.1 (mass-war update eval) is not a theory test — it is 8B's required
  baseline.** It measures what B0 actually does on updates, which is the null
  against which B1a's "sharp update" is scored. Without it the U-battery has no
  reference point. It must run regardless of any theory verdict.
- **8A.3 (level-role decomposition)** is the measurement that gives 8C's
  variable-R results their interpretation.

**Concrete alternative.** Dissolve the scorecard. Rename 8A "baseline
characterization for 8B/8C," keep 8A.1 and 8A.3 as prerequisites with their bars
intact, delete G1 (or replace it with a gate that actually changes a run). Report
the theory-confirmation tests, if run at all, as an appendix — they are findings
about the theory, not inputs to the phase.

---

## P10 — MAJOR — Running the whole ladder at mult 32 repeats the scope violation this program identified as its own founding error

**Claim.** `P7_RESEARCH.md` §3.1, on Phases 1–5: *"The repo has been studying a
starved, modified variant of the architecture... So 'BDH can't X' claims from
this repo were about (starved n) × (wrong norm) × (shortcut-admitting recipe) —
three scope violations deep."* P8 §4 sets all arms to mult 32. Every conclusion
of the phase will therefore be scoped to n/d = 32 — a quarter of the paper's
actual bet — and P7's R7 gives specific reason to think the regime matters:
storage scaled strongly with n (0.81 vs 0.25 retrieval at M=32) while *selection
acquisition did not follow*. That is a scale-dependent dissociation sitting
directly on top of everything 8B measures.

At ~103 min/run for mult-128, replicating B0 and the winner at 3 seeds is ~10
GPU-hours. There is no budget constraint. The design's own §9 table makes the
cost visible and then does not act on it.

**Concrete alternative.** Add a pre-committed clause: no 8B result is exported
past "scoped to mult 32" until B0 and the winning arm replicate at mult 128
(≥2 seeds). Budget it now, ~10–15 GPU-hours, rather than leaving it as a Phase-9
candidate the way mult-128 was left as a Phase-8 candidate.

---

## P11 — MAJOR — Much of the unlock matrix has published answers; the genuinely novel content is the BDH-interaction, which is not foregrounded

**Claim.** The matrix's predictions are largely settled results in the
linear-attention literature that the design itself gestures at ("reference
implementations exist, e.g. fla"; "GLA-style"). In particular B1b — delta rule
with β ∈ (0,2), predicted to pass parity via negative eigenvalues — is a
restatement of the published negative-eigenvalue result for linear RNNs (Grazzi
et al., *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*),
right down to the β range. B1a-passes-FF and B3-is-leaky are similarly the
expected behavior of DeltaNet and GLA respectively. *(arXiv IDs from memory —
2411.12537, 2406.06484, 2312.06635 — worth verifying, but the substance does not
depend on the IDs.)* Confirming them inside BDH at 10M is a replication, not a
finding.

The *novel* question is the interaction, and the theory pass already handed it
over: ANALYSIS §2.1(v), **erasure-by-lookalike** — "an eraser must produce the
*same code* as the original writer, and ReLU(E·) maps antipodal residuals to
disjoint supports." Whether a delta rule can even function when its keys are
constrained to a positive cone with disjoint antipodal supports, under Q=K and
scale-erasing LN, is genuinely open and genuinely BDH-specific. That is the
question 8B should be built around, and it is nowhere in the arm descriptions.

**Concrete alternative.** Reframe 8B's headline from "does the prime unlock the
capability" (known) to "**is the prime compatible with the BDH-isms, and what
does it cost them**" — with the cost axes made explicit as scored columns:
acquisition steps, surgery preservation (P8), throughput (P12), and REC
regression. Cut B1b from 3 seeds to a 1-seed confirmation; it exists solely to
hit a parity target whose competence relevance is unargued (P14) and whose
outcome is published.

---

## P12 — MAJOR — There is no decision rule for a positive result; G3 only handles the null

**Claim.** G3 fires if *no* arm separates from B0. The far more likely outcome is
that several arms separate, since the mutations are known to work. The design
then has no procedure. "Winner" appears in G4 with no definition. What happens
when B1a passes U and FF but costs 2–4× throughput, degrades REC acquisition, and
destroys surgery, while B3 passes U leakily at no cost and keeps surgery? Nothing
in the document adjudicates that, and *that adjudication is the entire output of
the phase*. Relatedly, B1's 2–4× step cost — a first-order competence
consideration at scale — appears only as a budget footnote in §9, never as an
endpoint.

**Concrete alternative.** Pre-register the selection function alongside the bars,
e.g.: an arm is a candidate for scale iff (unlock on ≥2 of {U, FF} at the stated
bars) AND (REC acquisition ≤ 1.25× B0 median steps) AND (no REC regression beyond
the stated tolerance); among candidates, rank by (throughput × surgery
preservation × acquisition reliability); ties break toward the arm that preserves
the ledger. Write the numbers down before the runs. Pre-registering bars for
*measurements* while leaving the *decision* unspecified concedes the degree of
freedom that actually matters.

---

## P13 — MINOR (high value, low cost) — The "training recipes" half of the central question is nearly untested, including the program's most exportable claim

**Claim.** The central question names "architectural primes **and training
recipes**." The design's entire recipe content is F3 (inherited) plus F4 (one
arm, one bar). Meanwhile P7's most transferable finding is a *principle*, not a
schedule: make the target capability the locally cheapest solution first. Whether
that principle generalizes beyond recall is never tested, and it is the claim
most likely to survive into a real training run.

**Concrete alternative.** One cheap experiment: take a capability that is *not*
recall — FF is the natural choice — and compare (a) flat training on the FF task
against (b) an analogous "locally cheapest first" curriculum (short SET/RESET
distances first, ramping). 2 arms × 2 seeds ≈ 4 runs ≈ 1.5 GPU-hours. If the
principle transfers, the program has a general training recipe, which is half its
stated goal. If it does not, the P7 curriculum result is a recall-specific trick
and should be described as one.

---

## P14 — MINOR — PAR @ k=64 has the weakest competence link of any battery item and is run on every arm

**Claim.** Parity is the diagnostic that separates automata classes, which is why
the theory wants it. Its connection to "a competent model" is close to nil, and
the published record on state-tracking-to-LM transfer is the weakest of any axis
in this design (see P4/L4). Meanwhile it is specified as "separate runs (different
task family), 2 seeds per arm" across 6 arms = 12 runs, one of the largest single
allocations in 8B, to establish a taxonomy fact.

U (in-context fact revision) and FF (instruction override / scratch state) are
*directly* competence-relevant; PAR is not.

**Concrete alternative.** Keep PAR as a 3-arm diagnostic (B0, B1b, and the Route-3
CoT positive control), 1 seed, and reallocate the ~8 freed runs to the isms
factorial (P6) or 8Z (P5).

---

## The single highest-information experiment not in the design

**8Z — the natural-text calibration run, launched now, in parallel with 8A.**

Byte-level BDH mult-32 (B0, unmutated) plus a matched `gptrope` control, ~30M
params, on a TinyStories-class corpus, no curriculum, 2–3 seeds each. Endpoints:
bits/byte; in-context-learning score (loss at token ~500 minus loss at token ~50)
as the induction-emergence readout; an in-context recall probe over natural
distractors; and cross-seed variance of the loss trajectory as the
acquisition-lottery check. Roughly 1 GPU-day for the set, on infrastructure that
is a data-loader swap away.

It dominates everything else on the missing list because it is the only
experiment that can *invalidate the premise of the phase in either direction*:

- If induction and in-context binding emerge on natural text without a curriculum,
  P7's curriculum finding is a property of templated synthetic episodes, "training
  recipes" ceases to be a live half of the central question, and 8B's F3-based
  batteries are measuring an artifact of the task family.
- If the acquisition lottery and the query-blind basin reproduce on natural text,
  then P2 is confirmed empirically, optimization is *the* problem, and the prime
  ladder should be deprioritized on the spot.
- If BDH's bits/byte is uncompetitive with the matched transformer at equal
  tokens, no unlock in 8B matters and the phase should pivot to Route 4 (hybrid).

Every branch changes what Phase 8 should do. Nothing in the current design has
that property. And it is the experiment that makes "competent" mean something,
which is the deficiency behind P4.

Runners-up, in order: the isms factorial (P6); the curriculum-generality test
(P13); the Route-2-on-the-common-battery run (P3).

---

## What I would cut, by information per GPU-hour (lowest first)

1. **8A.4 (ghost-lag scan)** — confirms an aliasing prediction; changes no
   training decision in any branch. Pure theory confirmation; belongs in
   bdh-investigation.
2. **8A.5 (spectral placement vs retention)** — same, and P7's own amendment
   already confirmed the direction qualitatively (the s0x static-channel
   consolidation, 0.36 → 1.00). Sharpening a confirmed correlation buys nothing.
3. **B1b at 3 seeds × all batteries** — a published result (P11); cut to a 1-seed
   confirmation.
4. **PAR on all 6 arms × 2 seeds** — cut to 3 arms × 1 seed (P14).
5. **8A.2 (self-match dilution)** — genuinely interesting, but it is a
   correlational diagnostic of the same Q=K property that B2 tests *causally,
   with training*. If B2 runs, 8A.2 is redundant.
6. **The §7 capstone, as scheduled** — it is a deliverable, not an experiment, and
   it is at risk from the phase's own preferred route (P8). Keep the *measurement*
   (surgery preservation per arm) as a scored endpoint; defer the demo until an
   arm has been selected and is known to preserve the property.

That recovers roughly 12–18 runs plus a meaningful chunk of eval engineering —
close to the full cost of 8Z, the gptrope controls, and the isms factorial
combined. The phase does not need more compute; it needs the compute pointed
somewhere else.

---

## Restructured phase, for concreteness

- **Track A (parallel, launch immediately): 8Z**, the natural-text calibration
  run — B0 + gptrope, no curriculum. Premise check, infrastructure amortization.
- **Track B (parallel): 8A′**, renamed baseline characterization — 8A.1 and 8A.3
  only, plus the gptrope task-validity gates on REC/U/FF. No scorecard, no G1.
- **Track C: acquisition/optimization sub-phase** (P2), sized as a peer of 8B.
- **Track D: 8B′**, reframed as *compatibility and cost* rather than unlock —
  B0, B1a, B2, B3, B4, plus B5 promoted to the isms factorial and B6 added as the
  hybrid arm. Scored columns: unlock, acquisition, **surgery preservation**,
  throughput, REC regression. Common battery shared with Track E.
- **Track E: Routes 2 and 3 on the same common battery** (P3), including the
  CoT-parity positive control.
- **Gate**: pre-registered selection function (P12), then mult-128 replication of
  B0 + winner (P10), then the comparative LM run.

The certificate/dissection bracket, the standing commitments in §2, G2, and the
pre-registration discipline carry over unchanged. They are the parts of this
document that are working.
