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
