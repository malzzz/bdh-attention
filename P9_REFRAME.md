# P9 — Reframe: three tracks, one basis error

**Status.** This is a *synthesis and design* document opening Phase 9. It
contains no new measurements. Every number in it is quoted from a
committed artifact in one of three repositories, and every claim carries
the scope clause its source carried. Nothing here licenses a capability
claim, and nothing here amends `P8_DESIGN.md` — Phase 8's
pre-registration is closed as of `bcd3dda` on branch `fable-phase8`.

Its purpose is the one the coordinator set: read the three sibling
research tracks as three sides of one problem, find what survives, name
the assumptions all three share, and see whether challenging those
assumptions opens directions that none of the tracks could reach alone.

---

## 0. Method, and what is wrong with it

Three repositories were read end to end:

| Track | Repo | Question | Terminal state |
|---|---|---|---|
| **A** | `bdh-attention` | Is BDH-style Hebbian plastic memory a working memory, and does the architecture earn its place? | Phase 8 closed; one licensed positive (8Z), one sub-bar separation (C-ii), one null with a large unregistered finding (8E.2) |
| **B** | `qwen38-qua-moe` | Can dense Qwen3.8-27B FFNs be carved into MoE experts? | Five terminal nulls across four branch eras; verdict "retain the FFNs dense" |
| **C** | `qwen38-smol` | What is the smallest still-competent dense descendant usable as a research organism? | Depth genealogy falsified; width branch ended in a consumed parent assay |

The reading was done twice and independently: once by me directly
(all four `qua-moe` notebooks, both `smol` notebooks, `CHRONOLOGY.md`,
the Phase-8 endgame documents), and once by a 25-agent panel — sixteen
readers partitioned across the three tracks, three assumption miners,
three reframe proposers, and adversarial verifiers with file access
checking each proposal's premises against the repositories.

**Three defects in that process, stated up front because they bound what
follows.**

1. **The panel is incomplete.** Three of six proposer lenses
   (factorization, unification, contrarian) and five of eight verifiers
   never ran — the run hit a usage-credit limit near the end. The
   contrarian lens, whose brief was to attack the program's own strongest
   convictions, is exactly the one whose absence should make a reader
   discount this document's confidence.
2. **Every verification that did run came back `weakened`.** Not one of
   the three verified proposals survived intact; each lost or had to
   rewrite a load-bearing premise. Two of the corrections were serious
   enough to change conclusions (§4.3, §6.1). The reasonable inference is
   that the *unverified* proposals contain errors at a similar rate, and
   they are marked as such below.
3. **The three tracks are not three independent draws.** One researcher,
   one agent culture, one methodology: pre-registration with frozen
   numeric bars, fail-closed pipelines, hash-bound artifacts, adversarial
   audit rounds. When all three tracks "converge" on a finding, that is
   partly a shared prior speaking. This is the single biggest hazard in
   any cross-track synthesis and it is why §3 — the *shared* assumptions —
   matters more than any agreement between the tracks.

---

## 1. What survives

Sorted by how much scrutiny each claim has actually taken. Scope clauses
are part of the claim, not a hedge attached to it.

### 1.1 Durable

**A1. BDH beats a matched transformer on bits-per-byte at 30M, and the
instrument is tighter than the effect.** Byte-level TinyStoriesV2, 30.4M
params both arms (±0.14 % non-embedding), identical schedule, 3 seeds
each: 0.5705/0.5709/0.5707 bpb versus 0.6129/0.6157/0.6111 — ~7 % ahead,
BDH seed spread ±0.0002 against the control's ±0.0023, BDH ahead at every
logged checkpoint of every pairing. *Scope:* one corpus, one un-tuned
shared schedule, per-parameter-per-token. Per FLOP the control wins —
BDH pays ~5.9× wall-clock per step.

**A2. In-context bindings are compact and portable in the write basis.**
Deleting the probed fact's ~7 writes: EM 0.95 → 0.000 (matched filler
deletion: 0.94). Transplanting those same writes into a fresh
filler-only state: 0.98, donor-only floor 0.000.

**A3. The same binding is diffuse in the address basis.** At ℓ\* = 5 a
fact-privileged oracle needs m ≈ 8,192–16,384 of the level's 32,768
addresses to reach half the whole-fact ablation ceiling; at the
registered m = 32 it reaches 0.048 / 0.004. A uniformly random set of the
same size moves the ratio by ≤ 0.0055 anywhere up to m = 16,384.

**A4. Post-hoc unit selectivity does not survive its own null.** The
paper method reports 5,324–14,275 "concept synapses" per level; one label
shuffle reproduces 18–25 % of that yield; at the declared budget of
2.07 × 10⁸ tests the FWER-0.05 threshold is 1.0, so none survives. What
does survive an eligibility filter is entirely TOKEN and ROLE structure —
zero KEY, zero VAL — and an *untrained* model clears the same bar.

**B1. A validation-selected fixed route beats every learned router on the
carve it was fit to.** Fixed `[3,5,6,7]`: 0.32657 nMSE. Learned routers:
0.33507 (unconstrained utility), 0.34679 (traffic-regularized), 0.40333
(source joint-DOT). Per-token oracle: 0.31690. The fixed route sits
0.00967 above an oracle that no router approached. The track's own words:
"structured pruning/shared execution, not MoE specialization."

**B2. Every frozen-carving family fails, and the failure is structural,
not a routing failure.** Equal shards at 50 % activity (18 candidates,
all fail `O ≤ 0.08`); shared-core + routed units at 75 % (best restricted
oracle 0.13408 — *worse* than individual-channel structured pruning at
0.12545); dense-retention contextual blocks at width 32 (0.08495 at 75 %,
where quality and a ≥1.15× bandwidth ceiling never intersect); adaptation
(0.080914, a 1.14 % miss, which then *regresses* under more repeats);
new replicated expert parameters (held-out U 0.157676). Five independent
attacks, five terminal nulls.

**B3. At BF16, the execution contract is part of model identity.** Batch
8×128 versus 1×128 on the same 4,096 tokens flips 344 learned routes
while expert-load total variation moves 0.214 %. Mathematically
equivalent call schedules produce tokenwise KL 0.115976 against a 1 × 10⁻⁵
ceiling — a failure four orders of magnitude past the gate. The
"more precise" mitigation flag is non-monotone: 91.6 % better tokenwise,
7.43× worse on an aligned schedule.

**C1. Depth importance is context-conditioned, and converges to two
different architectures.** Two wording variants of the same corpus
produce stable, reproducible, *different* eight-macroblock rankings
(A: {2,3,5,6,7,9,10,11}; B: {1,4,5,6,9,10,13,14}), overlapping only in
{5,6,9,10}. Sample-size escalation C1 → C2 → C4 drove within-partition
Spearman to 0.99 with mask overlap 1.0 while cross-partition agreement
*fell* (0.403 → 0.312 → 0.344). More data sharpened the disagreement.

**C2. Distributional preservation does not imply behavioral
preservation.** The KL-screen winner `partition_b` (70/70 balanced domain
halves, 26.4 % margin) scored 14/32 on a teacher-valid marker-free
forced-choice panel — against a ≥24 gate, worse than both comparators in
both folds, with one fold collapsing to 4/16. Deleting only the six-block
core still gives 17/32 and reasoning 0/4. Track C's own diagnosis: "a
topology can preserve much distributional mass while reversing those
answer logits."

**C3. Zero-recovery width descendants are behaviorally collapsed but
distributionally ordered.** Both 15.873B children — activation-ranked and
matched-random — answer one constant label on all 32 balanced records
(16/32 by construction, 32/32 mutual agreement), while activation beats
random by q05 0.582 nats of conditional loss. Graded task information
survives where the decision has fully collapsed.

### 1.2 Real but narrowly scoped

- **C-ii (A).** Natural-distractor recall, 5 v 5: complete rank
  separation, min(BDH) 0.8796 > max(gptrope) 0.8746, exact one-sided
  p = 0.00397 — and the pre-registered bar is **not met** (reading O5).
  Separation without magnitude.
- **Curriculum unlocks binding in both architectures (A, P7).** K=4 EM
  0.905–0.970 held-out in 3 of 4 completed rope-BDH runs; the same
  distance curriculum is what moves the transformer too. This is a
  recipe result, not an architecture result.
- **Storage scales, learned selection does not (A, P7).** Write-key
  retrieval 0.81 at N=4096 versus 0.25 at M=32, while the model stays
  behaviorally query-blind.

### 1.3 Dead, or narrower than it is usually restated

- **"The memory stores and retrieves; it is just not consumed."** The
  storage half is *falsified*: the median-rank-1 retrieval diagnostic ran
  at `kv_budget=None`, i.e. full attention with the facts never evicted.
  Under the real 512-token budget it is median rank 24–26 of 227, at the
  non-target null. Only "consumption is zero" survives
  (`ADVERSARIAL_REVIEW.md`). The surviving dissociation in this program is
  **storage versus selection** (P7/F2: stored_mass 0.797 with
  query_blind_rate 0.99), not storage versus consumption. I flag this
  because the retired framing is quotable, memorable, and still in
  circulation — a panel proposal leaned on it this week.
- **"Seed-fragile transport" (Phase 5).** Answered three suppressive
  harness defects, not the model; corrected, both seeds are 200/200.
- **"D shows BDH transports where attention cannot."** D compared a
  converged BDH against an unconverged transformer at a fixed step
  budget. A plain RoPE transformer reaches EM 1.000 by step 6000.
- **"Carving is dead."** What is established is: dead *at layer 31, on
  WikiText at length 128, under frozen weights or ≤ 204,800 repeated
  presentations of one 8,192-token shard, with zero fresh-data training
  and zero recovery.* Every one of B's five stops is budget-terminal, and
  each names an unrun escape.

---

## 2. Three threads that run through all three tracks

**T1 — Post-hoc anatomy failed everywhere it was attempted; the only
internal object that survived adversarial scrutiny is one that is
*recorded*, not *discovered*.**

Track B searched for expert anatomy at four granularities (8 units, 544
native blocks, individual channels, new trained experts) and found none
that beats a fixed mask. Track C searched for depth anatomy and found
that the answer depends on the wording of the probe. Track A searched for
unit-level concept anatomy and found that the evidence class is
substantially reproduced by label shuffles. Against that, A2 stands out:
delete these seven writes and the binding dies; move those same seven
writes and it lives. That object was never *found* by a search over the
model — it was *read off a ledger the architecture keeps by construction*.

**T2 — Exact conditional structure behaves like a gauge; aggregate
function is what is physical.**

Batch geometry flips 344 routes while aggregate load moves 0.2 % (B).
Conditional block masks agree 2.7–42 % across geometries while aggregate
nMSE moves ~1e-4 (B). Prompt wording flips the depth ranking while
within-wording rankings converge to Spearman 0.99 (C). Label shuffles
reproduce a fifth of the unit selectivity (A). Four different tracks-worth
of instruments, one pattern: *the identity of the selected units is not
invariant under transformations that leave the function intact.* Any
Phase 9 claim about which units matter has to be stated on a
gauge-invariant object, or it is a claim about the coordinate system.

**T3 — Where a wall was diagnosed as capacity or architecture, it has
repeatedly turned out to be recipe.**

Track A has done this four times and documented each: N1's "closed across
three regimes" (uncalibrated control); D's "seed-fragile" (harness bugs);
the K=2 "capacity cliff" (a distance curriculum unlocks it in *both*
architectures); P7's mult-128 "width failure" (a protocol artifact).
Tracks B and C then issued capacity-flavored terminal nulls under exactly
the conditions A proved manufacture basin artifacts: B's optimization
budget was epochs over one repeated 8,192-token shard — and its
near-miss *regressed* under more repeats, the textbook over-adaptation
signature — while C never ran a single gradient step of recovery in the
entire track. Neither track's stop rule is wrong about what it measured.
Both are routinely restated as facts about the model.

---

## 3. The assumptions all three tracks share

Thirty-nine were mined; these are the ones that are load-bearing, held by
at least two tracks, and never tested by any of them.

1. **Bulk distributional fidelity is the currency of capability.**
   B gates five phases on `nMSE ≤ 0.08`, a threshold never derived from
   any behavioral consequence; C selects masks by activation energy and
   boundary KL; A adjudicates by exact match. All three tracks
   independently generated evidence that capability rides on thin
   margin structure that bulk metrics barely weight — and none replaced
   its currency. The double dissociation already exists in the record, in
   both directions: a layer at 5× the fidelity gate composes to 95.8 %
   top-1 agreement (B), and a KL-screen champion scores 14/32
   behaviorally (C). On C's own 16 macroblocks, KL versus signed
   target-NLL rank correlation is −0.097, +0.112, +0.250 across three
   sample sizes — essentially zero, measured, and filed as a gate failure
   rather than read as a statement about the currency.
2. **Unit importance is independent and additive.** Every ranking-based
   selection in B and C carries an interaction term that each track
   separately measured to be larger than the effect it sought. C's width
   null cannot distinguish "activation ranking is weak" from "any
   independent ranking is doomed here" — opposite research directions.
3. **Frozen-weight screening orders candidates the way post-recovery
   ranking would.** This is the load-bearing premise of both B and C, and
   track A's own history is the standing counterexample. It has never
   been tested once, in any track, at any budget.
4. **A structure that cannot be found post hoc does not exist.** No track
   asked whether conditional structure is *creatable* by a training
   recipe rather than *discoverable* in frozen weights — even though A's
   central finding is that capabilities can be basin-locked under every
   tested recipe yet curriculum-reachable.
5. **Stored parameter count is the capacity currency.** "Matched params"
   licenses A's cross-architecture comparison; parameter mass is B's and
   C's compression objective. BDH's recurrent state is not counted on
   either side of the 8Z comparison, and C's actual bottleneck —
   research velocity — is bytes-per-token, which it computed and then
   never gated on.
6. **One substrate licenses a general claim.** B adjudicated an entire
   program on layer 31 with WikiText at length 128 — on a hybrid model
   whose 48 recurrent layers exist precisely to carry state past the
   local window. C's behavioral truth is 32-record, 48-token
   forced-choice panels. A's competence arena is TinyStories bytes.
7. **Adversarial review by the same collective is sufficient external
   validity.** The frozen-bar convention, the single-substrate
   convention, and the fixed-horizon convention each survived dozens of
   internal adversarial passes in all three tracks — because every
   auditor inherits the author's premises.
8. **The 27B's Gated DeltaNet layers are compression plumbing, not a
   memory-science subject.** Track A's entire question — is a fast-weight
   linear-attention state a learnable content-addressable working memory?
   — has a production-trained instance sitting on the same disk (48 of
   the 27B's 64 layers), and no track-A instrument was ever pointed at it.
9. **The 100M–2B middle scale is nobody's problem.** A stops at ~30M; B
   and C start at 27B by inheritance. The only public BDH positive
   (BDH-CQ) is at 150M, and native Qwen3.5 0.8B/2B/4B checkpoints run the
   exact same code path C already exports through.

---

## 4. The reframe

### 4.1 The claim

Across three tracks, sixty-odd experiments and eight terminal stops, the
program has been asking **"where is the structure in this trained
model?"** and getting, with remarkable consistency, the answer **"that
depends on your coordinate system."**

The reframe is to stop treating that as a negative result about models
and start treating it as a positive result about **bases**:

> Capability has no privileged decomposition in the *unit* basis —
> channels, blocks, experts, macroblocks, addresses — because nothing in
> dense training makes one exist there. It does have a compact
> decomposition in the *event* basis — which write, at which step, from
> which token — but only for architectures whose update rule keeps that
> basis recoverable. Track A's one surviving structural object lives in
> the event basis. Tracks B and C spent their entire campaigns searching
> the unit basis of models whose update rules destroy the event basis.

This is not a metaphor; it is an algebraic property, and it is already
derived in this repository — in a design-review document, as an objection
to a proposed Phase-8 mutation, and never generalized.

### 4.2 The algebra that makes it concrete

> **SUPERSEDED IN PART by Amendment 1 (§9).** The ordering below is wrong
> as stated: it asserts an impossibility where the true statement is a
> cost. The text is preserved unedited because Amendment 1 is only
> legible against it. Read §9 before citing anything in this subsection.

From `results/p8/design_review/rev_premise.md` (P8, MAJOR):

- **Pure Hebbian accumulation** (BDH as shipped): `S` is *linear in
  writes*. Individual bindings can be deleted, transplanted and split
  **exactly**. This is what produces A2's 0.98 transplant and 0.000
  donor floor.
- **Input-gated decay** preserves it: `S_T = Σ_t (Π_{s>t} γ_s) w_t`, so
  with a per-step scalar log — one float per head per step — deletion of
  write *t* is still exact.
- **The delta rule destroys it**:
  `S_T = Σ_t β_t v_t k_tᵀ · Π_{s>t}(I − β_s k_s k_sᵀ)`. Removing write
  *t* requires every subsequent projector, and the writes you want to
  *keep* were computed against a state that contained the write you are
  removing. Exact deletion becomes a replay, not a subtraction. **The
  auditable ledger is gone.**

So there is a preservation ordering over memory-update rules, derivable
at zero compute: **pure Hebbian ≥ input-gated decay (exact given a scalar
log) ≫ delta-rule (requires replay).**

Qwen3.8-27B's 48 Gated DeltaNet layers are decay *and* delta projector.
They land in the broken class. Track B could not have found an auditable
memory in that model no matter how good its instruments were, and track C
could not have built a "mechanism passport" out of one.

### 4.3 What this immediately kills, and what it opens

**Kills.** The obvious cross-track experiment — "port A's delete /
transplant / sham write-set surgery to the 27B's DeltaNet states" — is
**not merely unrun, it is ill-posed.** A verifier caught this against my
own repository's algebra, and it is the single most valuable correction
the panel produced. At 27B you cannot form the event basis, so a
"GDN-delete" arm degenerates into "replay without the fact," which is a
context ablation, not surgery. What survives is coarse whole-state and
per-layer twin splicing — HS-1's machinery — carrying over A's *control
philosophy* (matched-filler deletion, donor-only floors, a mandatory
identity/no-op gate) rather than its instrument.

**Opens.** Four things, in increasing order of ambition.

1. **Auditability becomes a scored architectural property, not a
   discovered one.** Phase 8's own design review noticed that the phase
   might "end by recommending a mutation that invalidates its own
   capstone demo" — and filed it as a scoring column. It is bigger than
   that. If exact-surgery is the property that makes an architecture
   *interpretable by construction*, then the industry's choice (delta
   rule everywhere, because it is a better memory) and the interpretable
   choice (Hebbian or gated-decay, because it keeps a ledger) are in
   measurable tension, and nobody has measured the exchange rate.
2. **The MoE question changes shape.** "Can we find experts in a dense
   model?" has three notebooks of nulls. "What training rule makes
   conditional structure *recorded* rather than *latent*?" has none, and
   B's own instruments — exact coalition enumeration, fixed-route
   headroom, ARI stability, geometry sensitivity — are exactly the
   battery for measuring whether a *born-routed* model has the property
   the carved ones lacked.
3. **C's "mechanism passport" gets an analytic component.** C invented
   the right criterion — select a research organism by whether
   interventions transfer, not by whether it talks — and had no way to
   validate it without building descendants. Write-linearity gives a
   zero-compute, checkable *necessary* condition for one whole
   intervention class.
4. **The gauge problem gets a discipline.** Every structural claim should
   name its gauge group — numerics and batch geometry (B measured it),
   prompt wording (C measured it), label permutation and position (A
   measured it) — and show invariance before it is licensed. All three
   tracks paid for the absence of this rule in quarantined artifacts,
   consumed panels, and suppressed results.

### 4.4 The honest counter-case

The reframe is a *hypothesis about why the nulls happened*, and it can be
wrong in at least three ways worth stating:

- **The unit basis may be fine and the search may just be underpowered.**
  Independent-ranking selection with dominant interaction terms is a bad
  search, not a proof of absence. Assumption 2 above is the cheap test
  and it has not been run.
- **Auditability may be worth nothing behaviorally.** Nothing in the
  corpus shows an exactly-auditable memory *performing* better than a
  delta-rule one. The industry picked the delta rule for a reason and A's
  own comparison (8Z, ~7 % bpb) is against a *softmax transformer*, not
  against a gated-delta hybrid — the design point that actually shipped.
- **"Event basis" may not scale.** A2 is a 25M-parameter, synthetic-task
  result with ~7 writes per binding. Whether a ledger stays legible when
  a binding is a million writes deep in a pretrained model is exactly the
  unrun question, and the honest answer is that no one knows.

---

## 5. Four secondary reframes, each cheap to test

**R1 — Margin currency.** Replace bulk-fidelity selection with
displacement of task-decisive logit-margin directions. Both halves of the
mass/margin double dissociation are already measured in different repos;
the constructive test (a margin-ranked mask beating a KL-ranked mask
behaviorally *while losing on KL*) has never been run. **Verifier
correction:** the proposal's stated falsifier — "kill it if margin and KL
rankings agree at Spearman ≥ 0.9" — cannot fire, because the KL ranking
does not reproduce *itself* at 0.9 (cross-partition Spearman 0.31–0.40).
It must be re-specified against measured same-currency split-half
reliability, budgeted into the same run.

**R2 — Recipe versus capacity, adjudicated once.** B's near-miss
(0.080914 against a 0.08 gate, regressing under repetition) is the
cleanest test case the portfolio has: rerun the identical scope on a
64–128× larger *fresh* paired-capture stream at matched optimizer steps.
Either the fresh stream crosses — and B's terminal nulls were data
ceilings — or it plateaus, and the capacity reading is strengthened.
One 4090, one to two days.

**R3 — Recovery-response as a screening currency.** C's entire selection
science is ordered by a screen whose monotonicity with post-recovery
competence has never been observed even once. Both 15.873B children exist
as audited checkpoints. Identical LoRA doses at 2M/8M/20M fresh tokens,
measure whether the raw ordering is preserved, amplified, or *inverted*.
A's wave-2 data makes inversion a live prediction, not a hedge.

**R4 — The acquisition precursor lane.** Every stuck verdict in track A
terminates in "censored ≠ cannot," because the only observable is binary
first-passage under a fixed cap. Log three continuous mid-training
quantities instead — gold-token logit margin, a graded query-conditioning
divergence, and (new, and with no transformer analogue) direct write-key
retrieval on `S` through the real update rule. A rising precursor means
buy steps; a flat one means basin. This is the instrument that would have
resolved the PAR control side of the phase's headline inversion.

---

## 6. The Phase 9 program

Ordered by information per dollar. Costs are from the tracks' own
measured rates (8D.1's 54-run fleet wave cost ≈ $8; the 27B runs at
≈ 5 s/forward CPU-offloaded on the local box).

### 6.1 Tier 1 — cheap, decisive, and re-adjudicates existing verdicts

**E1. Point track A's instruments at the 27B's Gated DeltaNet layers.**
Eval-only, no training. Run the frozen U/FF/PAR/C-ii episodes through
Qwen3.5-0.8B and the offloaded 27B with A's existing gate readers. Three
outcomes, all informative: pretrained models ace the families (the
from-scratch 10M controls are the anomaly, and PAR's inversion reads very
differently); they also fail (the families are structurally strange,
vindicating the instrument-skeptical readings); or they split by family
(localizing which control failures are scale artifacts). *This is the
single highest-leverage untouched cell in the portfolio and it costs an
afternoon on hardware already owned.* **Correction carried:** the
follow-on state-surgery arm must be coarse (whole-state and per-layer
twin splices, donor-sham floors, identity no-op gate at one frozen
schedule) — §4.3, not write-level deletion.

**E2. The damage transfer function.** Hook-injected graded damage on the
frozen 27B: {nMSE 0.02, 0.08, 0.16, 0.33} × {isotropic noise, replayed
carve residual, margin-projected component} × {1 layer, 8 layers, all
FFN}. Endpoints: forced-choice accuracy, answer-margin shift, held-out
NLL, degeneracy rate. Output is the behavioral price of local error — the
law that five terminal nulls silently assumed. ~2.6k forwards ≈ 3.5 hours
offloaded. *Unverified proposal; premises checked by me, falsifier
plausible.*

**E3. Re-analysis, zero GPU cost.** Stratify B's *already-captured*
per-token oracle utilities by token regime (code-like, numeric, rare
versus common prose). B's headline — "no conditional specialization" —
was measured within one regime, and conditional computation in real MoEs
specializes *between* regimes. If headroom concentrates in minority
regimes, the entire MoE-ification null is a corpus artifact and reopens
for the price of a script.

### 6.2 Tier 2 — the reframe's own tests

**E4. Born-routed control.** Train a small MoE and a BDH at 8Z scale
(30M, byte-level, matched params) and run *B's* battery on them: exact
coalition enumeration, fixed-route versus per-token oracle headroom, ARI
stability across seeds, mask agreement across batch geometries. The
question B could never ask of a dense model: **does conditional headroom
exist at all in a model that trained with routing?** If yes, carving
failed because dense SGD superposes and headroom is a training-time
property. If no — if a fixed route wins even in a born-routed model —
then conditional routing at this scale is substantially load-balancing
theater, which is a frontier-grade negative either way.

**E5. The auditability exchange rate.** At 30M, matched params and
recipe, train three memory-update rules — pure Hebbian (ledger exact),
input-gated decay (ledger exact given a scalar log), delta-rule (ledger
requires replay) — and score both axes: bits-per-byte and binding
competence *and* surgery fidelity (delete/transplant/sham against
donor-only floors). This is the exchange rate nobody has measured, it is
directly derivable from §4.2, and it turns Phase 8's design-review
objection into a phase question. **Prediction on record before running:**
the delta rule wins on bpb and loses the ledger — and the interesting
result is the size of the gap, not its sign.

**E6. R2 and R3 as specified in §5** — the recipe-versus-capacity rerun
and the recovery-response ordering test. Together they adjudicate the
methodological premise of two entire tracks for a few GPU-days.

### 6.3 Tier 3 — the connective tissue

**E7. Distill the 27B into three small students.** B built the
teacher-capture machinery (schema-2 same-forward paired X/Y with
numerical-policy provenance); C designed the phenotype tape; A has the
small-model training and evaluation science. Nobody ever composed them.
Three architecture arms — byte-BDH, gptrope, and a 3:1 GDN/attention
miniature of the parent's own macroblock — at 30–150M on 1–5B tokens,
then A's full battery. This answers three stranded questions at once:
does a competent teacher's signal dissolve A's acquisition lottery; is
C's "smallest useful organism" reachable by distillation into a fresh
topology rather than by surgery; and does BDH's bpb edge survive a real
teacher.

**E8. Populate the middle scale.** One ~150M BDH at the only scale with a
published positive (BDH-CQ), under the F3 curriculum, on the fleet. A few
hundred dollars at measured wave pricing.

---

## 7. What I would need to see to abandon this

- E4 shows a born-routed 30M model *also* has no conditional headroom
  against its best fixed route → the basis story is wrong; conditional
  computation is weaker than everyone assumes, and that is the finding.
- E2 shows behavioral damage tracks scalar nMSE with a cliff at ~0.08 and
  near-linear compounding → the bulk-fidelity currency was fine, B's gate
  was right, and §3.1 collapses.
- E5 shows exact auditability costs nothing and buys nothing → §4 is a
  curiosity, and the program should return to capability science.
- E1 shows pretrained models fail A's task families the way the 10M
  controls do → the families are the problem, and several Phase-8
  verdicts need restating before anything else is built on them.

---

## 8. Standing statements carried into Phase 9

1. Phase 8 is closed at `bcd3dda`. `P8_DESIGN.md` is frozen; its one
   named unrun lever (R4(i)'s shrink-the-task axis, k_hi 16 → 8, cells
   {3,4,7,8}) remains the cheapest unfinished experiment of that phase
   and is *not* superseded by this document.
2. No claim in §1 is restated in Phase 9 without its scope clause.
3. Every structural claim made in Phase 9 names its gauge group and shows
   invariance, or is filed as coordinate-dependent.
4. Terminal stops are labelled *budget-terminal* or *evidence-terminal*
   in the verdict sentence itself, with the cheapest named escape priced.
5. Cross-track agreement is not treated as independent replication.

---

## Provenance

Sources read in full: `qwen38-qua-moe/RESEARCH_NOTEBOOK{,2,3,4}.md`,
`RESEARCH_HANDOFF.md`; `qwen38-smol/RESEARCH_NOTEBOOK.md`,
`LAB_NOTEBOOK.md`; `bdh-attention/CHRONOLOGY.md`, `P8_DESIGN.md`,
`results/p8/{8e2_monosemanticity,8z_replication,cii_confirmatory,vg4_verdict}.md`,
`results/p8/design_review/rev_premise.md`, `ADVERSARIAL_REVIEW.md`.

Panel: 25 completed agents (16 readers, 3 assumption miners, 3 proposers,
3 adversarial verifiers); 8 agents lost to a usage-credit limit
(3 proposer lenses, 5 verifiers). Raw journal:
`~/.claude/projects/-data-repos-bdh-attention/…/workflows/wf_e7551a78-27d/journal.jsonl`.

All three verified proposals returned `weakened`; their corrections are
carried inline at §1.3, §4.3, §5-R1 and §6.1 rather than being smoothed
away.

---

## 9. Amendment 1 — provenance is a cost, not a property

*Appended 2026-08-20 after coordinator review. Supersedes §4.2's ordering
and narrows §2's use of the word "gauge". Nothing above is edited; the
original text stands so this amendment is checkable against it.*

### 9.1 What was wrong

**§4.2 claimed the delta rule destroys the event basis. It does not.**
For a fixed input trajectory the recurrence is affine in the state, so
variation-of-constants gives an *exact* event decomposition for every rule
in the family:

```
S_t = A_t S_{t-1} + B_t
S_T = (Π_{j=1..T} A_j) S_0  +  Σ_i B_i (Π_{j>i} A_j)
```

Each event `i` still contributes a separately identifiable term. It is not
preserved *unchanged* the way a Hebbian write is — later updates
**transport** it through their projectors — but it has not ceased to exist.
The correct axis is therefore not auditability yes/no but
**provenance-transport complexity**:

| rule | event contribution at time T | transport |
|---|---|---|
| pure Hebbian | `w_i` | identity |
| input-gated decay | `w_i · Π_{j>i} γ_j` | scalar |
| delta rule | `B_i · Π_{j>i} A_j` | operator-valued |
| (conjecture) nonlinear state | no closed form | replay only |

The error was collapsing two distinct clauses of `rev_premise.md` into
one. Clause (a), "removing write *t* requires every subsequent
projector," is a **cost** claim and is true. Clause (b), "the writes you
keep were computed against a state containing the one you are removing,"
is a **counterfactual-fidelity** claim — and §9.3 shows it does not bite
where §4.2 assumed it did.

### 9.2 The real operator, read off the installed source

`transformers/models/qwen3_5/modeling_qwen3_5.py:364-374` gives, per head,
with `S ∈ R^{d_k × d_v}`:

```
S_t = g_t · (I − β_t k_t k_tᵀ) · S_{t-1}  +  β_t k_t v_tᵀ
```

so `A_t = g_t (I − β_t k_t k_tᵀ)` and `B_t = β_t k_t v_tᵀ`, with:

- `β_t = sigmoid(b)` (line 497) ⇒ **β_t ∈ (0,1) strictly**;
- `g_t = exp(−exp(A_log)·softplus(a + dt_bias))` (line 499) ⇒ **g_t ∈ (0,1)
  strictly**;
- `k_t` L2-normalised (lines 344-345) ⇒ `‖k_t‖ = 1`.

Therefore `A_t` has eigenvalue `g_t(1 − β_t)` along `k_t` and `g_t` on its
orthogonal complement. **Both are strictly positive: `A_t` is invertible
at every step, for every input, by construction of the parameterisation.**
The singular full-overwrite case `β = 1` — the only case that would have
justified §4.2 — is not reachable by this architecture. The claim was not
merely too strong; the model cannot instantiate the case it needed.

What replaces it is two *continuous, measurable* provenance-loss channels:

1. **Attenuation.** Event `i`'s contribution is scaled by `Π_{j>i} g_j`,
   which decays geometrically. Provenance is lost when this falls under
   the representation's noise floor — a BF16 fact, not an algebraic one.
2. **Ill-conditioning.** Inverting the transport costs a factor
   `1/(1 − β_j)` per step along aligned key directions. `A_t` stays
   invertible while `κ` grows; recoverable-in-principle and
   recoverable-in-BF16 separate at a measurable point.

Both are computable from one hooked forward pass. **The empirical
distribution of `β_t` and `g_t` in the trained 27B is now the cheapest
experiment in the entire program** — it decides which regime the
production model actually occupies before anything is built.

### 9.3 A correction that cuts the other way

Within a single GDN layer, `k_t`, `v_t`, `β_t`, `g_t` are computed from
that layer's *input* `x_t`, which is produced by layers below and is
**independent of `S` inside this layer**. So with the layer's inputs held
fixed, `A_t` and `B_t` do not depend on the state trajectory at all, and
transported deletion equals counterfactual replay *exactly*, in exact
arithmetic. Clause (b) does not bite at the single-layer level.

It bites at the whole-model level, where deleting event `i` changes that
layer's output at position `i`, which changes later layers' inputs, which
re-derives their `A`, `B`. That gives a clean two-rung ladder for the
proposed experiment: the single-layer arm is a **numerics** test of §9.2's
two channels, and the full-model arm is the scientific one — its
transport-minus-replay gap is exactly the network re-derivation term. This
is the same shape as track B's CE-1 finding, where most composed drift
arrived through altered prefix representations rather than the local
lesion.

### 9.4 Storage: the compression *is* the discarded provenance

Reconstructing the decomposition requires logging `(g_t, β_t, k_t)` per
head per step: `1 + 1 + 128 = 130` floats. Qwen3.8's GDN state is
`[48, 128, 128]` = 786,432 floats, fixed. The log reaches the size of the
state at

```
786,432 / (48 × 130) ≈ 126 tokens
```

and exceeds it linearly thereafter — 16× the state at 2k context. A
provenance-complete GDN is an `O(T)` memory whose per-step cost is roughly
half a KV entry (`k` and one scalar pair, versus `k` and `v`).

**Conjecture (PC-1).** *A recurrent state's `O(1)` advantage over
attention is bought, to within a small constant, precisely by discarding
event provenance; retaining it re-derives the KV cache.* Falsified by
exhibiting a compressed state whose exact event decomposition is
recoverable from `o(T)` side information.

### 9.5 Attention already has an event basis

§4's strong form — that BDH is where event identity survives — is
**false**, and this repository refutes it: Phase 2 deleted and replaced
attention K/V, which is a fully explicit, separately addressable,
uncompressed per-token ledger. The taxonomy is a spectrum in
storage-versus-transport, not a property some architectures have:

| substrate | ledger | storage | transport cost |
|---|---|---|---|
| attention K/V | explicit, uncompressed | `O(T)` | none |
| Hebbian / BDH | compressed, additively separable | `O(1)` | identity |
| gated decay | compressed | `O(1)` | scalar |
| Gated DeltaNet | compressed | `O(1)` | operator-valued |
| learned parameter anatomy | none — the events are gradient steps, not forward-pass events | — | undefined |

The last row is the one that matters for tracks B and C, and it is the
part of §4 that survives intact: their failures were searches for an
episode-event decomposition in a substrate that has no episode events in
it at all.

### 9.6 "Gauge" was compression by equivocation

§2's Thread Two grouped four distinct phenomena. They share a practical
consequence — your selected set is not reproducible — but they have
different remedies, which is why the conflation is not harmless:

| phenomenon | what it is | remedy |
|---|---|---|
| expert-label permutation | a true symmetry; the model is identical | quotient it out (B already did: ARI) |
| batch/numerics flipping routes | ill-conditioning at near-degenerate ties | report tie margins; claim sets, not ranks |
| A/B wording → different depth masks | **contextual dependence — signal, not noise** | model it; do not average over it |
| concept synapses failing nulls | wrong unit, or underpowered assay | change the unit; power the search |

The defensible statement is the coordinator's: *across several tested
coarse unit decompositions, we failed to recover a context- and
assay-invariant anatomy.* That no such anatomy exists, or that dense
training cannot create one, is **not** established.

**And row three was mis-filed.** Track C's C1/C2/C4 result — two wordings
converging to two *stable* architectures, within-wording Spearman → 0.99
with mask overlap 1.0, cross-wording flat at ~0.31–0.34 — is filed in that
repo as a gate failure and was filed here as a nuisance. Read the other
way it is a **positive**: reproducible, context-conditioned allocation of
depth. That is conditional computation, in the substrate track B was
looking for it in, already measured, on committed artifacts. Re-reading it
costs nothing and it belongs in Tier 1.

### 9.7 What this does to the program

- **E5 (auditability exchange rate) is re-specified.** Not "does the
  architecture keep a ledger" but "what does provenance transport cost,
  and what does paying it buy?" Axes: memory quality, compression,
  interference correction, exact counterfactual editability, attribution,
  and the storage/compute of provenance itself. The delta rule plausibly
  buys better functional memory *by* making the naive additive ledger
  expensive — which makes BDH and DeltaNet two points on one tradeoff
  rather than a right and a wrong answer.
- **New E0, ahead of everything.** One hooked forward pass over the frozen
  27B: the empirical joint distribution of `β_t` and `g_t` across GDN
  layers and token regimes, and the induced `Π g` attenuation and
  `Π 1/(1−β)` conditioning profiles versus event age. Near-zero cost, and
  it decides whether the ledger in the production model is cheaply
  recoverable or numerically gone.
- **New E0b — the coordinator's reconstruction test.** On one frozen
  teacher-forced trajectory: extract `A_t`, `B_t`; rebuild `S_T` from the
  transported sum; check against the real cache; delete event `i`'s
  transported contribution and compare against an explicit replay omitting
  that update; repeat across events and layers; then contrast the
  resulting deletion operator with the BDH write-set intervention. Run it
  at both rungs of §9.3. If the single-layer arm fails, the failure is
  numerical and §9.2 says where to look.
- **§4.3's kill stands, for a different reason.** Porting BDH write-set
  surgery to the 27B is still not a like-for-like transfer — but because
  the event basis there is *moving and possibly ill-conditioned*, not
  because it is absent. That is a better reason and a testable one.

### 9.8 Standing statement

The Basis Error is **demoted from thesis to hypothesis**, and the
surviving generalisation is narrower and stranger than the one §4 argued:

> Causal provenance has been treated as free. It is not. Architectures
> differ in what it costs to say which events built the current state, and
> that cost has never been an experimental variable in this program.

No Phase-9 ontology is adopted on the strength of this document. The
missing adversarial passes — three proposer lenses and five verifiers lost
to a usage limit, the contrarian lens among them — are outstanding
obligations, not optional extras, and §0's warning about correlated
evidence applies to Amendment 1 exactly as it applied to §4.

---

## 10. Amendment 2 — E0 has run, and it corrects Amendment 1

*Appended 2026-08-20. Full record: `results/p9/e0_provenance.md`;
artifact `results/p9/e0_gdn_provenance.json`; runner
`p9/e0_gdn_provenance.py`, committed at `2e1c3cc` before the result
existed.*

**§9.2 asserted that `β_t ∈ (0,1)` strictly, so `A_t` is invertible "at
every step, for every input, by construction", and that the singular
`β = 1` case "is not reachable by this parameterisation." That is true in
ℝ and false in BF16, which is the arithmetic the model runs in.**

The largest BF16 value below 1.0 is `0.99609375` and the round-to-nearest
midpoint to 1.0 is `0.998046875`, whose logit is `ln(511) = 6.2364`;
measured, BF16 `sigmoid` first returns exactly 1.0 at **b = 6.2344**. The
rounding happens in the projection *before* the kernel's cast to FP32, so
the cast does not undo it. *(Amendment 2 first said "b ≳ 8" — corrected
by the coordinator 2026-08-20; the threshold is lower, i.e. saturation is
easier to reach than stated. The measured incidence is unaffected. CUDA
path queued as Q-01.)* At `β = 1` with `‖k‖ = 1`, `A_t = I − k kᵀ` has minimum
eigenvalue 0 and **rank 127 of 128** — an exact rank-1 annihilation.

Measured over 9,437,184 head-steps (8 documents): **β reaches exactly 1.0 in
33 of 48 layers**, and **0.895 %** of head-steps sit above 0.99.

> **SUPERSEDED at full frame** — 35 documents, 41,287,680 head-steps:
> β = 1.0 on **39 of 48** layers at **0.0869 %**; β > 0.99 on **48 of 48**
> at **0.886 %** (`q0x_annihilation.md`).

So the sequence of claims runs: §4.2 said the ledger is destroyed;
§9.2 said it cannot be; **E0 says it is destroyed on a small, countable
fraction of events and attenuated on the rest.** Both earlier positions
were too clean. The surviving statement is the one Amendment 1 reached
for and could not yet support with numbers:

> Provenance is a **cost**, and the cost is now in units — a per-layer
> half-life, an annihilation rate, and a conditioning exponent, all
> measurable in 24 seconds on one idle GPU.

Two further results, neither of which any track was positioned to find:

- **Retention spans 288× across layers** (half-life 1.5 → 431 tokens),
  climbing with depth and swinging back to aggressive overwrite in the
  deepest block. Retention is a *learned per-layer allocation*, not an
  architectural constant.
- **Position within the repeating `[GDN, GDN, GDN, attention]` macroblock
  predicts retention**: the first GDN layer after each attention layer
  holds ~3× longer than its two successors (median half-life 101 vs 34
  and 36 tokens), reproducibly across all 16 macroblocks.

**Consequences for the program.** E0b stops being speculative: run the
reconstruction on a long-half-life position-0 layer, use layer 1
(half-life 1.5 tokens) as the negative control, and expect failure
exactly on the β = 1.0 steps — which are now enumerable in advance rather
than discovered as an unexplained residual. PC-1 is unchanged but better
priced: a provenance-complete log is not merely KV-sized, it is KV-sized
**and lossy**.

**Scope.** One corpus, one length, one precision policy; no behavioural
claim; no architecture comparison; the conditioning exponent is an upper
bound. §6 of the E0 record states these in full and they travel with any
restatement.

---

## 11. Amendment 3 — E0a corrects E0, and the chain is the point

*Appended 2026-08-20. Record: `results/p9/e0a_key_alignment.md`.*

E0 flagged one number as an unmeasured upper bound: the conditioning
figure assumed every later key aligns with the direction being recovered.
E0a measured that alignment and it inverted two of E0's own headlines
within the hour.

**Gated DeltaNet keys are not near-orthogonal.** Mean `cos²(k_t, k_{t+lag})`
is 0.22–0.33 against a random baseline of `1/128 = 0.0078` — a 28–42×
excess, up to 94× on one layer — and **flat in lag out to 256 tokens**. A
128-dimensional key head occupies a cone of about four effective
directions, with no decorrelation horizon inside the window.

Because `A_j` acts on the left of the stored write, the extra shrink
beyond the scalar decay is governed by exactly that `cos²`. Including it:

| | decay gate only (E0) | with the projector (E0a) |
|---|---:|---:|
| median half-life | 45.1 tokens | **6.5 tokens** |
| range over 48 layers | 1.5 – 431.0 | **1.3 – 12.7** |
| spread | 288× | **9.6×** |

**Killed:** "retention is a learned 288× per-layer allocation" (the
spread is 9.6×; the `g`/`cos²` correlation is only +0.090, so it is not
even a compensation mechanism), and "the first GDN layer after each
attention layer retains ~3× longer" (101/34/36 tokens by macroblock
position becomes 6.65/6.97/6.21 — the regularity was real in `g` and
absent in effective retention). E0 §4 called the second one "a
reproducible architectural regularity … exactly the kind of allocation
the provenance framing predicts." It was a choice of statistic.

**Survives:** the exact-annihilation result — β reaching exactly 1.0 on
**39 of 48 layers at 0.0869 %** of head-steps (~~33 of 48 on 0.895 %~~,
which welded two thresholds — SUPERSEDED) — is alignment-independent.
And the conditioning constraint did not disappear, it **moved**: the same
alignment that lowers the inversion bound raises the attenuation rate.
Attenuation, not invertibility, is what closes the ledger.

**Corrected standing statement.** The effective provenance horizon in
Qwen3.8's GDN layers is short. ~~**remarkably uniform — 1.3 to 12.7
tokens, median 6.5, with no macroblock structure.**~~ **The uniformity claim
is WITHDRAWN** — observed medians span ~27× across four layers
(`PHASE9_CLOSE.md` §2). The state is a
recency-weighted summary, not an addressable log. That is precisely what
an `O(1)` state buys with the provenance it discards, and it is the first
direct evidence for PC-1's premise rather than its arithmetic.

**On the chain itself.** §4.2 (destroyed) → §9.2 (cannot be destroyed) →
E0 (destroyed rarely, with dramatic per-layer structure) → E0a (destroyed
rarely, with almost no per-layer structure, and 7× faster than E0 said).
Four positions, each correcting the last, three of them mine. The
underlying claim — *provenance is a cost, not a property* — has survived
every correction while every quantitative dressing on it has been
replaced. That is the honest state: the frame is holding and the numbers
are not settled. Nothing in §6's program should be scheduled off E0's
numbers without E0b re-measuring them per-event rather than in
average-case.

---

## 12. Amendment 4 — Q-02 has run, and it corrects E0a in the direction of E0

*Appended 2026-08-20. Record: `results/p9/q02_counterfactual_replay.md`.*

The counterfactual replay ran on the real captured streams. Two findings,
and the second is larger than the first.

**The geometry effect is real and much smaller than the synthetic said.**
Removing the learned key geometry lengthens the median provenance horizon
by **1.0×–3.0×** (layers 0/1/28/57: 1.94, 1.00, 1.36, 3.00) against
E0c's synthetic prediction of 5.4×–10.1×. **On layer 1 it does nothing at
all** — all five geometry arms give 2.5 tokens, and the decay gate
accounts for the whole horizon. Verdict: *partial contributor*, not
*the* cause.

**E0a's headline is falsified.** Its standing statement — "short and
remarkably uniform, 1.3 to 12.7 tokens, median 6.5" — does not survive
measurement on real streams:

| layer | E0 decay-only | E0a closed form | Q-02 real |
|---|---:|---:|---:|
| 0 | 431.0 | 10.7 | **98.5** |
| 1 | 1.5 | 1.3 | **2.5** |
| 28 | 220.8 | — | **11.0** |
| 57 | 24.6 | — | **1.0** |

The real spread across four layers is ~**98×**, not 9.6×. E0a killed E0's
"288× spread" and replaced it with "uniform"; the truth is nearer E0's
original reading. **E0a was right that E0's numbers were wrong, and wrong
about which direction to move them.** Its closed form — mean β and mean
`cos²` compounded independently every step — over-corrected by ~9× on the
most retentive layer.

Two structures the medians hide: the geometry effect lives in the **tail**
(layer 57's mean moves 2.2 → 27.7, a 12.6× against a 3× median), and the
`shuffled` arm — which preserves every static property and destroys only
temporal order — **differs from observed with a layer-dependent sign**
(layer 0: 98.5 → 71.5, shuffling hurts; layer 57: 1.0 → 2.0, it helps).
Static geometry is not a sufficient description of the key stream.

**Standing statement, fifth revision.** Provenance remains a cost with
units. The decay gate does most of the work; learned key geometry
contributes a modest, layer-dependent, tail-weighted amount; temporal
organisation matters in a way no static summary captures. The
"recency-weighted summary, not an addressable log" reading survives for
the fast layers and **fails for layer 0**, whose real horizon is ~98
tokens.

**The chain now reads:** §4.2 destroyed → §9.2 impossible → E0
rare-with-structure → E0a structure-killed-and-7×-faster → **Q-02
E0a-over-corrected, spread reinstated, geometry demoted to contributor**.
Five positions. The frame has survived all five; not one of its numbers
has.

---

## 13. Amendment 5 — the statistic was unstable, and part of the correction chain was noise

*Appended 2026-08-20. Record: `results/p9/q02b_order_and_instability.md`.*

The coordinator's order-sensitivity sweep was run and returned two
results. The second one is a methodological correction to this entire
thread.

**Order sensitivity is not established.** At n = 12 per arm, reversing the
operator sequence lengthened layer 57's horizon by 8.31×. At n = 48 the
same arm gives 1.00×. Q-02's `shuffled ≠ observed` finding does not
replicate. There is no temporal scale at which destroying order
detectably changes lineage transport in this measurement. (A confound in
Q-02's arm — it permuted `k` alone, leaving β and g in place, forming
operators the model never made — was also fixed; at adequate n the two
variants agree, so the pairing break was not the issue either.)

**The per-layer half-life is not a stable statistic at the sample sizes
this line has used.** Within one layer, per-write half-lives span
p05 = 1 to p95 = 258 tokens. Sub-sampling to n = 12 and recomputing the
median 400 times gives a 5th–95th range of **2 to 82** against a
full-sample median of 33.

| layer | Q-02 (n=24) | n=384 median | 95 % CI |
|---|---:|---:|---:|
| 0 | 98.5 | **33.0** | [19, 42] |
| 1 | 2.5 | 2.0 | [1, 2] |
| 28 | 11.0 | 19.0 | [15, 22] |
| 57 | 1.0 | 2.0 | [1, 2] |

**Layer 0's Q-02 value lies far outside the better interval.** So Q-02
established the *direction* of E0a's error and **not its magnitude**, and
its geometry ratios are withdrawn as point estimates.

**What survives.** *(Amendment 8: this ordering is FALSIFIED — see §16.
The true ordering is 0 > {1 ≈ 28} > 57.)* The layer *ordering* — 0 > 28 > {1, 57} — bootstraps
at P ≥ 0.968, so layers do genuinely differ in retention and E0a's
"remarkably uniform" is still wrong. The exact-annihilation result is
untouched, being a direct count over 9.4M samples rather than an estimate
of a tail-heavy quantity.

**The honest reading of the chain.** Five positions have been recorded on
this quantity, and **part of the movement between them was sampling noise
on a heavy-tailed statistic, not successive refinement.** The frame has
survived every position; so has the layer ordering; the point estimates
have not, and one of them was never identified at the n used. Every
future measurement on this quantity reports a bootstrap interval or is
not reportable, with n ≥ 300 per cell. *(Amendment 7: the "n ≥ 300" in
this sentence is withdrawn — see §15. It was arbitrary and too small; the
geometry question needs n ≥ 768.)*

---

## 14. Amendment 6 — the state graph, and Q-0x frozen

*Appended 2026-08-20. Records: `results/p9/par_state_graph.md`,
`results/p9/q0x_freeze_and_protocol.md`.*

**The PAR arc reaches its smallest sufficient statement.** Built as a
discrete behavioural state graph — nodes are competence vectors over the
logged cells, edges are observed gate-to-gate transitions, no vocabulary
imposed:

> Across 582 gates in six matched transformer rows at `k_hi` = 16, the
> fraction of time in a state where any odd cell and any even cell are
> simultaneously competent is **0.0 %** — at τ = 0.80, 0.90 **and** 0.95.
> BDH spends 68–72 % of its gates in such states.

The support difference is one-sided: **24 states BDH occupies that the
transformer never visits, versus 1 two-gate transient the other way.**
The transformer's behavioural repertoire is, up to that transient, a
**strict subset** of BDH's, and the states BDH adds are exactly the ones
a parity shortcut cannot occupy. Thresholding did not manufacture it —
in the largest BDH-exclusive state the minimum ON-cell score has
p05 = 0.938, median 0.977 — and raising τ *increases* the BDH-only count.

Everything the PAR thread now claims fits in one sentence with no
theoretical vocabulary in it: *under the same curriculum, the two
architectures traverse very different sets of jointly competent
behavioural states.* Why is open.

**Q-0x is frozen.** Not because the idea failed, but because the
estimator that produced E0 → E0a → E0c → Q-02 was operating where
ordinary sampling variation moves a reported median from 2 to 82. That
sequence must be reread partly as **instrument-development history**
rather than purely as discoveries about Qwen. The rebuild replaces
"n ≥ 300" — itself another magic constant — with *uncertainty small
relative to the effect the experiment must distinguish*, makes the
distribution the object (survival curves, quantiles, pre-registered
horizons, distribution-free intervals, restricted mean survival), turns
document boundaries from contamination into **censoring**, and asks the
geometry question **once** against a **pre-registered equivalence
region** so that a 1.36× cannot again be promoted for being merely
non-unity.

**Standing statement, sixth revision.** The frame survives; the
measurement of *how much* is suspended. What survives measurement:
exact annihilation (a direct count), the layer ordering (P ≥ 0.968), and
now the PAR state-graph support difference. What is withdrawn: every
provenance point estimate and every geometry ratio.

**The methodological yield of the last day, which may outlast the
architecture question:**

1. A max-over-family shortcut audit is monotonically optimistic — finding
   a shortcut falsifies a design, failing to find one cannot certify it.
2. Increasing sample size is not only increasing confidence; it can
   change the phenomenon you believe exists.
3. Formalising the interpretation before seeing the answer changed what
   the answer would have been, three times in one day.

---

## 15. Amendment 7 — the estimator exists, and Q-02 was never powered

*Appended 2026-08-20. Records: `results/p9/q0x_estimator_rebuild.md`,
`p9/q0x_survival.py`, `results/p9/q0x_freeze_and_protocol.md` §8.*

The freeze's unblocking condition is met. Building the estimator produced
one methodological correction and one result that reframes the whole Q-0x
sequence.

**The correction is to my own diagnosis.** I described the old rule —
imputing right-censored observations at their window edge — as pulling
*every* quantile down. That is wrong, and the validation caught it. The
naive **median is unbiased** while censoring stays under 50 %, which is
why the defect survived four experiments without being noticed. What it
destroys is the **mean**: every censored unit contributes its window
instead of its true larger value, both arms are capped by the *same*
window, and the ratio is compressed toward 1.0. Q-02 §4 quoted mean
ratios. Under heavy censoring a true 3.00× separation is recovered by
Kaplan-Meier at 3.00 ± 0.15 and by the old rule at **1.70 ± 0.06** —
precise, confident and wrong, which is the worst combination available.

**The result is that Q-02 could not have been informative.** Simulated
under the null at Q-02's actual sample size, n = 24, the 95 % interval on
the RMST ratio is **[0.51, 2.29]** at the live tau=384 ([0.47, 2.55] at the
withdrawn tau=512) — wider than the entire decision space either way,
containing both the equivalence region and the importance threshold. Its
reported 1.94× / 1.00× / 1.36× / 3.00× are all interior points of a band
that noise produces on its own. This is a stronger statement than
"withdrawn pending rebuild": **no outcome of that experiment, in either
direction, could have distinguished the hypotheses it was run to
distinguish.**

**And the rule I replaced it with was also wrong.** `q02b` proposed
n ≥ 300; the protocol withdrew that as another magic constant. The power
table says something sharper — at n = 300 the run returns its own primary
finding about 5 % of the time. It was not merely arbitrary. **It was
arbitrary and too small.** The floor is n ≥ 768 per arm, derived from the
effect the experiment must resolve, and the equivalence region
([0.80, 1.25] for "small", above 2.0 for "important") is now fixed in
writing before any data.

**Standing statement, seventh revision.** Unchanged in substance from the
sixth — exact annihilation, the layer ordering, and the PAR state-graph
support difference survive; every provenance point estimate and geometry
ratio stays withdrawn. What is new is that the withdrawal is now
*principled rather than precautionary*: we can say why the old numbers
were uninformative, and what it would take to replace them.

**The methodological yield, extended.** To the three principles in
Amendment 6, a fourth:

4. Ask what sample size the *decision* needs before running, not what
   sample size is convenient — and check the null. An experiment powered
   only to answer "is it different from 1.0?" will always eventually say
   yes, and cannot ever say "no, and we are sure".

---

## 16. Amendment 8 — the geometry question, answered

*Appended 2026-08-20. Records: `results/p9/q0x_geometry.md`,
`p9/q0x_capture.py`, `p9/q0x_geometry.py`.*

The rebuilt instrument was pointed at the question it was built for, once,
against thresholds fixed in writing beforehand.

> **Removing the learned key geometry is *important* in the deep layers —
> 3.18× [3.04, 3.32] on layer 28 and 9.04× [8.06, 10.26] on layer 57 — and
> *unresolved* on layers 0 and 1, which land on the 2.0 bar at 1.99× and
> 2.00×. It is *small* nowhere.**

**35 independent document clusters, yielding 6,720 within-document
survival observations per condition**, captured **separately**
— no concatenation, so a write that has not decayed when its own document
ends is right-censored rather than transported through operators the model
never applied to it. Every RMST is flagged `extrapolated: False`.

**Three Q-02 claims are corrected, and one of them is not a sample-size
error.** Layer 1 was reported null at 1.00×; its *median* really is
unmoved at 2 tokens in all five arms, but RMST doubles and p90 goes
127 → 342. **The median was the wrong statistic**, and no amount of extra
n would have revealed that. Separately, Q-02 concluded the cone model
overstated the effect by 3–7×; for layer 57 the synthetic predicted 5.8×
against a measured 9.04×, so it **understated** it. And the "layer-
dependent sign" of temporal order is falsified — shuffling never hurts;
the effect is monotone in depth (1.02× → 2.14×).

**A second surviving claim fell.** The freeze listed three claims as
surviving; the layer ordering was one. `q02b`'s `0 > 28 > {1, 57}` becomes
**`0 > {1 ≈ 28} > 57`**: L1 and L28 are tied (1.01× [0.94, 1.08]) and
layer 1 sits 6× above layer 57, not beside it. L0-highest and L57-lowest
survive.

**And the verdict is not stable to its own threshold.** "Gone" was defined
as norm below one half. At 0.25 layers 0 and 1 are *small*; at 0.75 all
four are *important*. **Three of four layers change verdict.** The
pre-registered verdict stands as written — that is the point of writing it
first — but it is a statement about the 0.5 criterion, and the honest
headline carries that clause. What survives the sweep: layer 57 important
at every threshold, and the ordering `57 > 28 > {0,1}` in effect size.

That instability is also a hypothesis. Effect size is monotone in the
threshold, so removing geometry **fattens the tail** rather than shifting
the distribution. A strict threshold measures deep decay, which the gate
dominates; a lenient one measures the first rapid loss, which the keys
dominate. If so, **E0's "the gate does the work" and E0a's "the geometry
does the work" were measuring different parts of one curve** and neither
was wrong. Untested, and named as the next experiment rather than claimed.

**Standing statement, eighth revision.** Provenance is a cost, and the
learned key geometry is now a *measured* contributor to that cost.
~~with a depth gradient — not the dominant term shallow, clearly important
deep.~~ **The depth gradient is WITHDRAWN** (near-circular; full frame is
important on 43 of 48, unresolved set not depth-ordered).
The frame is unchanged. What has changed is that a number in it is finally
supported by an instrument that was validated before it was used, at a
sample size derived from the question rather than from convenience.

**The methodological yield, extended once more:**

5. A pre-registered threshold is still an instrument assumption. Sweeping
   it does not revise the verdict — it establishes how far the verdict
   generalises, and that clause belongs in the headline, not the appendix.

---

## 17. Amendment 9 — the adversarial audit, and what it cost

*Appended 2026-08-20. Records: `results/p9/failure_ledger.md`,
`results/p9/failure_ledger_adjudicated.md`, `p9/q0x_cluster_power.py`.*

Every load-bearing claim was decomposed into a failure class and sent to
an independent reviewer (`gpt-5.6-sol`, max effort, read-only) with the claim,
the implementing code, and the strongest objection I could write against
it — under a standing instruction to treat my markdown as advocacy.
**Nothing came back clean. Four PARTIAL, two OBJECTION_REAL, zero
unfounded — and two of them corrected my own ledger.**

**The load-bearing lemma held.** `M_t = u_t v_sᵀ` is exact for every
operator on the path: `exp(g)` and `β` are scalars per (time, head), later
writes are separate additive terms, GQA is not head mixing, and the output
projection is downstream of the measurement. But the hook was capturing a
**differently normalised key** than the kernel uses —
`F.normalize(x.float())` versus `x·rsqrt(‖x‖²+ε)` in bf16, a ~2e-3
per-vector difference. Measured impact < 0.02 %; **fixed and fully
re-captured anyway**, and the re-run reproduced every figure to three
significant figures.

**The estimand was wrong, not merely fragile.** No single multiplicative
factor maps observed onto isotropic: within-layer quantile ratios differ
(layer 0: 4.63 / 2.28 / 1.69 at p50/p75/p90) and the proportional-hazards
coefficient varies 1.72–2.36× within a layer. **"How long does a write
survive" is not a scalar question here.** The threshold instability in
Amendment 8 was a *symptom* of that, not a separate problem. The RMST
ratios stand as truncated-area contrasts and must never be quoted as
half-life multipliers.

**The power claim was replaced, and the answer is better than feared.**
"n ≥ 768" was derived under an iid sampling unit and licensed nothing.
Redone non-parametrically by resampling whole documents: **35 clusters are
ample.** A true null returns `small` 100 % of the time on every layer, so
equivalence is reachable and corpus depth is *not* the limiting
constraint I claimed. *(Amendment 10: **withdrawn** — the null row that
licensed this is a tautology of `scaled_arm` at c=1.0. Reopened.)* And the shallow `unresolved` is not a power failure —
a true 2.00× returns `unresolved` 100 % of the time by construction,
because 2.0 is the boundary and L0/L1 measured 1.99× and 2.00×. **They sit
on the threshold.**

**The state-graph result got stronger and its wording got weaker.**
Row-level attribution separates **6/6 BDH rows from 0/6 transformer rows**
at every threshold and survives truncation to a common 63 gates — so
pseudoreplication does not explain it. But "strict subset" is a population
claim that is **not even literally true of the sample** (transformer-only
states exist at τ=0.90 and 0.95), and 14 of the 24 BDH-only states appear
in only one or two rows. Withdrawn in favour of *observed state support is
almost entirely contained*.

**And the retreat left more orphans than I found.** I found three; the
sweep found seven documents, including two classes I missed entirely:
`q02b`'s "order sensitivity is NOT established" — itself an underpowered
null, now reversed — and `pc1_falsification_brief.md`, the package meant
for outside review, still instructing readers to "use the Q-02 numbers".

**Standing statement, ninth revision.** The geometry finding survives:
important on **43 of 48 GDN layers**, unresolved on five sitting on the 2.0
bar and NOT depth-ordered, small nowhere, at threshold 0.5 — but as an area contrast over a distribution
whose *shape* the intervention changes, not as a lifetime multiplier.

**Methodological yield, extended:**

6. Decomposing a result into failure classes and handing a reviewer one
   class, its code, and its strongest objection produces dialogue.
   Handing over the whole repository produces an audit dump.
7. Write the objection you would least like to be true, then let the
   reviewer tell you it was *overstated*. Two of mine were.
