# rev_theory — hostile theory-fidelity review of P8_DESIGN v1

Referee scope: do the design's predictions follow from the theory it cites
(`/data/repos/bdh-investigation/{ANALYSIS.md,NOTEBOOK.md,theory/formalization.md}`
plus the constructions in `constructions/` and `results/`), and do the
architectural mutations do what the design says they do. Ground truth for
architecture: `/data/repos/bdh-attention/p7/modeling.py` and
`/data/repos/bdh-investigation/papers/bdh_official.py`.

Verdict in one line: the *framing* is sound and the arm list is the right arm
list, but four of the six rows of the §4 unlock matrix rest on claims the cited
theory does not license, two of the five 8A tests as specified cannot fail, and
the single most load-bearing mutation (B1 delta erase) has an unaddressed
interaction with RoPE and with unnormalized keys that can silently invert its
predicted effect.

Findings are numbered T1–T22, severity-ordered within each block.

---

## BLOCKER

### T1 — The T-A2 falsifier is inverted: a sharp behavioral switch confirms the theory, it does not falsify it

**Where:** §3, 8A.1: *"A sharp latest-wins switch at r=1 falsifies T-A2 for trained
models"*; §1 T-A2: *"overwrite without erase is a **mass war** … graceful, never
sharp"*; §4 matrix B0/U cell: *"fail (graceful mass-war only)"*.

**Why it's wrong.** The theory's gracefulness claim is about the **state**, not
about behavior, and the theory explicitly supplies two routes to sharp behavior
inside the unmutated architecture:

1. ANALYSIS §4: *"**Payloads are exactly cancelable.** Values are signed; a
   later write of (same address, −payload) zeroes the stored payload exactly
   (measured: +2.7 → −0.000). In-context retraction is therefore *expressible*
   — as a learned anti-write behavior."* (`results/c7_impossibility.json`:
   `after_write [2.715, 2.036]` → `after_erase [-9.6e-10, 4.073]`.) A model
   that has learned anti-writes gives a **sharp** update with no architectural
   mutation at all.
2. NOTEBOOK Milestone 2: *"the readout u = ReLU(E_v LN(a)) is a
   one-hidden-layer network of arbitrary width n over the normalized read — a
   universal approximator on the sphere S^{d−1}. So single-level limits are NOT
   about the readout's function class."* Combined with T5 (*"'count(A) >
   count(B)' (majority) … ARE expressible in one level"*), the readout can
   threshold the **ratio** κ_C/κ_B and produce an arbitrarily sharp EM
   transition at whatever ratio it is tuned to. The state is graded; the
   decision boundary need not be.

So "sharp EM at r≈1" is fully consistent with T-A2, and is in fact one of the
two outcomes the design's own anti-write probe (§4, T-C3) is built to detect.
The design contradicts itself: 8A.1 calls the sharp outcome a falsification
while §4 calls the same outcome "the single most mechanistically interesting
readout of the sub-phase."

**Fix.**
- Make the **primary endpoint of 8A.1 a state-space quantity**, not EM: the
  projection ratio of the read mixture onto dir(B) vs dir(C) (the exact
  quantity `c4_overwrite.py` measures as `proj(r,C) − proj(r,B)`), measured at
  the probe position with `ledger.py`. T-A2 predicts this is monotone and
  ~mass-proportional. EM becomes secondary and its sharpness is **not**
  diagnostic.
- Restate the falsifier as one of: (i) the read-space mixture is *not*
  monotone in r; (ii) the crossover ratio r* is invariant to the number of
  prior competing writes (a true reset), whereas T4/C7b predicts the deficit
  grows with history; (iii) opposing-sign writes are found at the shared
  address (anti-writes), which falsifies "no retraction learned" — a different
  and weaker claim than falsifying the ledger theorem.

### T2 — B1a/B1b's β ranges do not correspond to the eigenvalue ranges Grazzi et al. require, because BDH's keys are unnormalized

**Where:** §4 arms table, B1a: *"β_t = σ(w·x_t) ∈ (0,1)"*; B1b: *"β_t ∈ (0,2)
(negative-eigenvalue regime)"*; matrix: B1a *"fail (β<1 cannot flip sign)"*,
B1b *"**pass** (negative eigenvalues)"*.

**Why it's wrong.** The scout report states the theorem correctly
(`research/reports/lit_linear.md` §2): *"DeltaNet's transition is
A(x)=I−φ(x)v(x)v(x)^T (eigenvalues {1−φ}∪{1}, φ∈[0,1], i.e. [0,1]); the fix
I−2φvv^T gives [−1,1]."* That eigenvalue arithmetic requires **‖v‖ = 1**.
DeltaNet L2-normalizes its keys precisely for this reason.

BDH's key is `k_t = R_t · ReLU(E h_t)` — nonnegative, sparse, and with **no
norm control anywhere** (LN is applied to `h`, never to `q`; see
`modeling.py:154-159` and `bdh_official.py:125`). The actual eigenvalue of the
transition along k is `1 − β‖k‖²`. Consequences:

- B1a with ‖k‖² > 1 is **already in the negative-eigenvalue regime**, so the
  B1a/B1b contrast — the entire licensing of the PAR column — can collapse.
- B1b with ‖k‖² > 2/β gives |1 − β‖k‖²| > 1: the state **diverges** along
  repeatedly-fired addresses. Template tokens ("the", "word", "for", "is" —
  4 of the 7 tokens in `fact_tokens`) fire on every fact, so this is the
  common case, not the tail.
- Conversely for ‖k‖² ≪ 1 (sparse codes at trained density 0.14–0.20, per the
  R7 numbers quoted in the ANALYSIS amendment), even β=2 gives eigenvalue ≈ 1:
  **no erase at all**, and B1a/B1b are both silently no-ops.

**Fix.** Normalize **inside the erase operator only**:
`S ← (I − β_t k̂_t k̂_tᵀ) S + k_t h_tᵀ` with `k̂ = k/‖k‖`. This gives exactly
Grazzi's spectrum ([0,1] for β∈(0,1), [−1,1] for β∈(0,2)) while leaving the
*read* kernel `⟨R_tq_t, R_sq_s⟩` unnormalized. Do **not** normalize the read:
that would convert the kernel from a weighted *count* to a cosine and destroy
the bag-of-directions / mass-war semantics of T1, T4 and T5, confounding the
arm with a second mutation. Pre-register logging of the ‖k_t‖ distribution per
arm; if it is not concentrated, report the realized eigenvalue histogram
alongside β.

### T3 — RoPE and the delta rule are in tension: the erase direction is position-rotated, so erase is partial (and can be *anti*-erase), and B1b's parity mechanism degenerates into rotation

**Where:** §4 B1a/B1b rows; §4 *"needs a chunked WY/DeltaNet-style scan"*.

**Why it matters.** BDH stores `ρ = Σ_s (R_s q_s) ⊗ h_s` (confirmed:
`modeling.py:136`, `S_prev + kᵀv` with `k = QR` the rotated code). A delta term
erases along the **current** rotated key `R_t q_t`. A prior write of the same
content code `q` at position s sits along `R_s q`. Their overlap is
`qᵀR_{s−t}q = Σ_i q(i)² cos(θ_i Δ)` — which is exactly the self-kernel K(Δ) of
[C3]: *"a code's kernel against its own past occurrences is Σ w_i cos(θ_iΔ)
with w_i = q(i)² ≥ 0 — a positive-definite function"*. Therefore:

- **Erase efficacy is K(Δ)/K(0) ≤ 1, not 1.** With β=1 the coefficient left on
  the old write is `1 − K(Δ)/K(0)`. Erase is near-complete only for
  coherent-band codes (θΔ ≪ 1); for codes with fast-band mass it is partial,
  oscillatory, and **at lags where K(Δ) < 0 the attempted erase amplifies the
  old write** (coefficient > 1). "Update makes the old binding stronger at
  certain bind→update distances" is a real, testable prediction that the
  design does not anticipate.
- **B1b's parity construction degenerates.** Grazzi's parity needs the *same*
  reflection applied repeatedly (lit_linear.md: *"Thm 3: … parity: scalar
  A∈{−1,1}"*). A product of reflections about *rotating* directions
  `H(R_{t_1}q)H(R_{t_2}q)` is a **rotation by twice the angle between them**,
  not the identity. So repeated markers accumulate a position-dependent phase
  rather than a content-parity bit — i.e. B1b would reproduce exactly the
  failure mode X5 already names: *"RoPE buys position-mod-m, never
  content-mod-m"*. The parity unlock survives **only** on the coherent band
  (θ_max·T ≪ 1), which at the program's context (T ≤ 460) is ~61% of pairs.

The good news: the design's fast-path note is correct — the WY/chunked form
survives RoPE, because the rotation is folded into the keys before the scan, so
off-the-shelf `fla` DeltaNet kernels with rotary applied to q/k are the right
reference. The problem is semantic, not computational.

**Fix.**
- Pre-register the coherent-band condition as part of the B1 prediction:
  "B1a/B1b unlock U/FF/PAR **conditional on** the trained key codes placing
  their mass at periods ≫ the bind→probe distance", and measure that mass
  (the same instrument as 8A.5). P7's s0x consolidation result (static-only
  carries 1.00) makes this likely but not free.
- Add the sharp diagnostic this hands you: **erase efficacy vs bind→update
  distance, predicted parameter-free by the measured K(Δ)**. If measured
  efficacy tracks `K(Δ)/K(0)`, the mechanism is confirmed at a level no
  behavioral EM can reach.
- Add an optional arm **B1c: delta on unrotated codes** (a second, RoPE-free
  delta state alongside the existing rotated additive state), which decouples
  the erase direction from position. This is the only formulation in which
  B1b's negative eigenvalues mean what Grazzi's theorem says they mean. Note
  the two frames (`ρ ← ρU + write` with unrotated keys vs. absolute-frame
  rotated keys) are algebraically identical, so the fix genuinely requires a
  second state, not a re-derivation.

### T4 — The B3/U matrix cell is internally contradictory against the design's own pass bar

**Where:** §4: *"'pass' bars: U-sharp = EM_latest ≥ 0.9 **with distractor
retention ≥ 0.9**"*; B3/U cell: *"**pass** but **collateral forgetting**:
distractor retention < B1a by ≥ 0.2"*.

If B1a passes (retention ≥ 0.9) and B3's retention is ≥ 0.2 below it, B3's
retention is ≤ 0.75 and B3 **fails** U by the design's own definition. The cell
predicts pass and fail simultaneously; no outcome can be scored against it.

**Fix.** Split U into two pre-registered endpoints reported separately —
`U_latest` (EM on the updated binding) and `U_retain` (EM on the untouched
distractor) — and give every arm a prediction on each. This also removes the
same ambiguity from B1a and B0.

### T5 — B3's "collateral forgetting" mechanism contradicts the theory's own LN scale-erasure result

**Where:** §4 B3/U cell: *"(scalar decay flushes bystanders)"*.

**Why it's wrong.** A scalar γ_t multiplies the **whole** state, so every write
made before the gate event is attenuated by the same factor. The read is
LayerNormed before the test (`modeling.py:184`, `bdh_official.py:132`), and
ANALYSIS §2.3 states the consequence exactly: *"**LN erases scale exactly**
[C2]: the read for counts (1,0) and (30,0) is identical to 5e-6."* For a
distractor D→E whose entire evidence predates the update block — which is the
episode structure the design specifies — the retrieved mixture is `γ · a`, and
`LN(γa) = LN(a)` identically. **Predicted collateral forgetting under the
stated episode design is zero**, not ≥ 0.2.

The residual real effect is different and weaker: attenuating pre-gate writes
while post-gate writes are untouched raises the *relative* crosstalk from the
later A→C writes, so what degrades is the distractor's signal-to-crosstalk
ratio, at a magnitude set by the code overlap `⟨q_D, q_A⟩` — which trained
sparse codes minimize (density 0.198→0.142 per R7).

**The symmetric catch, which the design also misses:** B1a's *"pass,
distractors retained"* is equally unlicensed. With Q=K and ReLU codes all keys
lie in the positive orthant, so `⟨k_A, k_D⟩ ≥ 0` and generically > 0 (ANALYSIS
§2.1: *"Erasure-by-lookalike: an eraser must produce the same code as the
original writer"*; §2.2: *"coherent crosstalk is a positive bias ∝ M with no
cancellation"*). The delta rule therefore performs **collateral erasure of the
distractor proportional to the code overlap**. Both arms' retention behavior is
governed by the same measured quantity, so the B1a-vs-B3 retention contrast —
the design's headline discriminator between them — is not a contrast between
mechanisms but a contrast in how each mechanism is scaled by code overlap.

**Fix.**
- Restate B3's mechanism as relative-crosstalk amplification, not flushing, and
  drop the unlicensed 0.2 bar.
- Make the distractor's evidence **straddle** the update block (write D→E both
  before and after the A→C rebind) in at least one U variant; that is the only
  configuration in which a scalar gate is visible at readout at all.
- Pre-register measurement of `⟨q_A, q_D⟩` (and of the read's signal/crosstalk
  ratio) per arm, and state the B1a/B3 retention predictions **as functions of
  that measured overlap**, with a matched-overlap control condition.

### T6 — 8A.4's ghost-lag scan cannot fail as specified, and a parameter-free version of the same test is available

**Where:** §3, 8A.4: *"Prediction: local maxima at RoPE periods present in-band.
Confirmed bar: ≥1 ghost peak at a predicted period with prominence exceeding
the null's 95th percentile."*

**Two problems.**

1. **Multiple comparisons make the bar vacuous.** With θ=2^16 the bank spans
   periods ~6.3 to ~4.1e5 tokens log-uniformly. The fraction of pairs with
   period ≤ 460 is `log(460/6.28)/log(4.1e5/6.28) = 0.39`. At the program's
   width (mult 32, n_head 8 → N=1024, 512 pairs) that is **~198 distinct
   in-band periods**, spaced ~2.2% apart. "≥1 peak at *a* predicted period"
   is satisfied by essentially any peak anywhere. This test is scored in the
   5-item scorecard that drives gate G1, so its unfalsifiability contaminates
   the gate.
2. **Scoping to band occupancy is missing, and the theory demands it.** For
   *self*-kernels (which is what "matched key codes" means), K(Δ) = Σ_i q(i)²
   cos(θ_iΔ) with nonnegative weights — a positive-definite function whose
   ripples survive only if the code's mass is *concentrated* at a period. A
   broadband code gives the log-decay envelope (−0.217/decade, ANALYSIS §3)
   with no visible ghosts. The theory's ghost claim [C6 debug] is sharpest for
   *cross-content* pairs (`K_{c,c'}(Δ) = rr' cos(θΔ − Δφ)`), which the design
   does not test. And the first self-ghost sits at Δ ≈ 6, buried under the
   Δ=1 recency peak that the same theory guarantees.

**Fix.** Replace the peak-hunt with the parameter-free version: measure `q` for
a key, compute the **predicted** kernel `K̂(Δ) = Σ_i q(i)² cos(θ_iΔ)` from the
measured code with no free parameters, and test the correlation between `K̂` and
the empirically measured attention kernel over Δ ∈ [2, 460]. Then, and only
then, test ghost prominence at the **argmax period of that key's own spectral
mass** — one pre-registered period per key, with prominence measured against
the local log-decay envelope rather than a global null. Also state what the
"phase-shuffled null" shuffles; the informative null here is a code-permuted
null (same total mass, destroyed band placement).

### T7 — 8A.3's level-ablation bar is confounded with the depth dome and will be met by any ablation

**Where:** §3, 8A.3: *"level-resolved state ablation — zero σ contributions
written at level ℓ only, all ℓ … Confirmed bar: some level ℓ* ≤ 3 whose state
ablation drops K4 EM by ≥ 0.5 while a matched late-level ablation produces a
qualitatively different failure … asymmetry ≥ 0.3."*

The design itself records (§5, 8C.1) that the R4 depth response is a **dome
peaked at the trained L=6, with collapse at L≤3 and L≥12**. Ablating a level's
memory tap is, to first order, a change in effective depth. The ≥0.5 EM-drop
bar will therefore be met by essentially *every* level ablation, for reasons
that have nothing to do with role decomposition. Worse, ANALYSIS §2.5 says the
role assignment is *"multiplexed through disjoint regions of code space,
selected by residual composition — an implicit program counter in the
residual"*: ablating level ℓ shifts what every downstream level does, so the
intervention is not a clean read of ℓ's role.

**Fix.** Add a **depth-preserving control ablation** — replace the level-ℓ read
with a norm-matched shuffled/mean read rather than zeroing it, so the level
still executes and the residual program counter still advances — and report
every ablation as a delta against that control at the same ℓ. Calibrate the
expected drop from the R4 dome first. Note also that sub-test (ii), *"decode
marker/adjacency information from post-level-1 residuals at value positions"*,
is the sound one and is the actual content of T6/C6 (*"level 1 = recency-driven
prev-token transcription into marker directions; level 2 = content match on the
markers"*); it should carry the claim, with the ablation as corroboration.

**One thing the design gets right here, contra a natural worry:** "σ
contributions written at level ℓ" **is** well-defined. BDH recomputes attention
from scratch at every level with that level's codes and that level's residual
as V, and the states are per-level and independent (`BDHState.S: list[...]`,
one entry per layer, `modeling.py:62-67`; same structure in
`bdh_official.py:122-131`). The state does not accumulate across levels, only
across tokens. What *is* ambiguous is whether the ablation zeroes the level-ℓ
read or the level-ℓ writes, and `LN(0)` is undefined — specify the
implementation.

---

## MAJOR

### T8 — B0's "fail U" is a reachability claim the theory is agnostic about, and the theory hands you an expressibility certificate against it

The matrix preamble says *"deviation from any row falsifies the corresponding
piece of the class placement"*. But the class placement forbids **erase in the
state**; it explicitly permits exact payload cancellation by anti-writes
(§4/X3) and permits ratio predicates in the readout (T5). So a B0 that passes U
falsifies nothing about the class placement — it demonstrates a learned
anti-write or a learned ratio threshold, both in-class.

The design's own §0 bracket ("every 'mutation M unlocks capability C' claim is
bracketed by an expressibility certificate") is applied to B1a and B3 but **not
to B0**, which is where it matters most.

**Fix.**
- **Build the B0 anti-write certificate** on the mirror before 8B launches. The
  theory supplies the mechanism: retrieve B at level ℓ (the read already
  contains it), assert −B into the residual at level ℓ+1, and write it at an
  address that overlaps the original — i.e. the same retrieve-then-speak
  two-phase structure as C6, used for erasure. If it builds, B0's U cell is a
  pure reachability prediction and the whole matrix's interpretation shifts.
- Make the **slope of EM_latest vs rebind count** the primary B0 discriminator,
  not the level at r=1. That is precisely what C7b measured
  (`c7_impossibility.json`: latest-wins margin −1.503 at m=2 → −3.814 at m=32),
  and it is the one signature a mass war has and a true reset does not.
  Predicted: negative slope for B0 and B3(scalar), ~zero for B1a/B1b.

### T9 — The blanket falsification claim over the unlock matrix is overreach; three of its cells are reachability or recipe claims

*"Predictions per arm (deviation from any row falsifies the corresponding piece
of the class placement…)"* covers a table whose right-hand column is
**Acquisition (REC)** — steps-to-criterion and cold-acquisition rate. The theory
is explicitly agnostic there: ANALYSIS §7 *"**Weight-expressible ≠
training-reachable.** Every positive construction here is an existence proof
about weights"*, and the design itself concedes this in T-C2. Specifically:
B2's *"≥1.5× B0 median steps-to-criterion"*, B4's entire row (a curriculum
mutation — the theory says nothing about curricula), and B1a's *"≤ B0 steps"*
are not class-placement tests. **Fix:** mark the matrix per-cell as
architectural (A) or reachability (R), and scope the falsification sentence to
the A cells.

### T10 — B3's scalar-per-head gate is not the gating Sarrof et al. require, and at n_head=8 it is not discriminable from B1a on the stated tasks

**Where:** §4 B3: *"input-gated decay: S ← γ_t S + write, γ_t = σ(u·x_t) scalar
per head"*; matrix: *"pass (leaky)"* on FF; ANALYSIS E1(b): *"make U input-gated
(→ star-free attainability; Sarrof)"*.

Sarrof's layer is `h_t = A(x_t) ∘ h_{t−1} + B(x_t)` — **elementwise/diagonal
and input-dependent** (`research/reports/lit_linear.md` §3). Thm 3.4's star-free
*attainability* direction runs through a Krohn–Rhodes flip-flop **cascade**, and
each flip-flop needs its own independently gateable cell. A scalar gate is the
degenerate all-cells-share-one-gate case: it buys exactly `n_head` independent
registers, and this program runs `n_head = 8` (`review/train2.py:73`).

Two consequences:
- *"B3 passes FF"* **is** licensed for a single-register flip-flop language
  (Sarrof Thm 3.1's L_FF has one register), but the design's FF and U tasks
  have 1–2 concurrent registers, so **B3 and B1a will look identical** and the
  arm contributes no information. The mechanism difference only appears above
  8 concurrent bindings.
- *"star-free attainability"* is **not** licensed by a scalar gate and should
  not be claimed for B3.

**Fix.** Either promote B3 to the per-address (GLA) form `γ_t = σ(U x_t) ∈ R^n`
— which is both what Sarrof/Mamba actually require and, in BDH, is
content-selective forgetting (the address index *is* the concept index), making
the collateral-forgetting contrast of T5 meaningful — or keep the scalar arm and
add **B3d** as the diagonal arm. Either way, raise the FF/U register count above
`n_head`, and pre-register the register-count sweep as the discriminating axis.

### T11 — B2's reverse-leakage diagnostic misattributes the mechanism; strict causality rules out the route it names

**Where:** §4: *"Secondary B2 diagnostic (asymmetric pointers): a reverse-read
probe (bind A→B, probe with B). B0's symmetric kernel predicts above-chance
reverse leakage; B2 can learn to suppress it."*

Kernel symmetry gives reverse **addressability**: if `q(A)` matches the write
key at B's position then `q(B)` matches the write key at A's position. But the
write at A's position carries **value = the residual at A** (`V` is the raw
residual — O4/O5, `bdh_official.py:130`), and by strict causality
(`tril(diagonal=-1)`) that residual cannot contain B, which has not occurred
yet. So the symmetric kernel **cannot** produce A-from-B leakage by the route
the design names.

The route that does exist is value-side: the write at (or just after) B's
position carries a residual that has absorbed the prev-token transcription — the
same C6 mechanism the design relies on elsewhere — and so contains A-content.
Untying Q/K does not touch that route; it changes which writes are *addressed*,
not what they *contain*. Additionally, ANALYSIS §2.1/T3 already grants B0
effective asymmetry via cross-content phase offsets (*"Only cross-content
affinity can be phase-shifted"*), so B0 is not the symmetric-kernel control the
diagnostic assumes.

**Fix.** Keep the reverse-read probe as a phenomenon measurement, drop the
causal attribution to Q=K, and pre-register the value-side mechanism instead:
measure whether reverse leakage tracks the strength of prev-token transcription
at the value position (which 8A.3(ii) already instruments). If a Q=K-specific
prediction is wanted, it must be about **query-side** confusability (does
probing with B retrieve *A-position* writes at all), measurable directly in
attention scores.

### T12 — B2's acquisition-slowdown direction is a coin flip under the theory, and the recall task's asymmetry cuts the other way

*"**≥1.5× B0 median steps-to-criterion** (loses the free prev-token mechanism —
our addition, T-A3)"*. Untying Q/K removes the **forcing** of recency-monotone
self-kernels, not their **availability**: with `k = ReLU(E_k h)` still
nonnegative and `E_k` initialized like `E`, the cross-kernel at init is
approximately the same recency-monotone shape, so the accelerant is degraded,
not removed. Meanwhile ANALYSIS E1(c) lists untying as *buying* asymmetric
pointers, and the F3 recall task is intrinsically asymmetric (key→value), so
untying could plausibly *speed* acquisition. The theory does not choose a
direction and does not supply a 1.5× magnitude.

**Fix.** Pre-register two-sided with a named mechanism for each direction, and
pre-register the mediating measurement: the init-time and trained kernel K(Δ)
shape for B2 vs B0 (does B2 lose the Δ=1 peak?). That measurement, not the step
count, is the T-A3 test.

### T13 — B1a's "≤ B0 steps (erase manages interference)" ignores a mechanism the theory predicts will *harm* acquisition

Template tokens dominate the stream: `fact_tokens` is `"the word for {key} is
{val} ."` — 7 tokens per fact, of which 4 are high-frequency template words
firing on every fact. With nonneg overlapping codes, β_t on those tokens erases
along the **bulk/common** direction on nearly every step. ANALYSIS §2.3(iii) says
that direction is load-bearing: *"a silent network amplifies its weakest
spurious fire to full volume — fire *strength* is meaningless downstream, only
composition survives — so **a bulk activity floor is not noise but the reference
scale thresholds need**"*, and §2.3(ii) *"Every selective rule needs compiled
inhibition against the bulk read direction"*. A delta rule that repeatedly
scrubs the bulk direction removes the reference scale the trained readout is
built against.

**Fix.** Two-sided pre-registration, plus the mediating measurement: bulk-read-
direction mass under B1a vs B0 across training, and the realized β_t
distribution stratified by token type (template vs key vs nonce vs filler). If
B1a fails REC, this distinguishes "erase breaks binding" (gate G2's stated
reading) from "erase destroyed the activity floor" — different fixes.

### T14 — Route 3 is mischaracterized: emission is not an input-dependent state edit

**Where:** §0 route 3 and §6, 8D.1: *"Emission is the one input-dependent state
edit the released architecture *does* have — writing to your own context is a
self-directed write."*

Every write in BDH is already input-dependent; what is input-**in**dependent is
the transition *matrix* (X5: *"the input acts on σ only by **translations**
(+= v kᵀ); the only non-translation action is the autonomous position clock
U"*). Emission adds tokens, hence adds writes; it **never erases**, so the
monotone address spine of §4 is untouched. Its actual power is the one the
ANALYSIS names precisely: *"the only nonlinear time-loop is autoregressive
emission (CoT)"* — it converts depth-bounded computation into serial
computation, with the literature's scoping that `O(log n)` CoT steps stay in
TC⁰ and polynomially many are needed (`lit_linear.md` §3, Merrill–Sabharwal).

This is not cosmetic: as an *appending* mechanism, restate-then-answer has to
**win the mass war**, not bypass it. That yields two predictions the design does
not state and should:
- restate-benefit **decays with rebind count** (each restatement adds one unit
  against a growing history), unlike a true erase; and
- restate-benefit **increases with restatement→probe proximity** (kernel
  weighting), so the same restatement placed far from the probe helps less.

**Fix.** Rewrite route 3's justification as above and add both predictions with
bars. 8D.1 currently has a *Question* and no pre-registered bar at all, which
violates the design's own §2.3 rule (*"a claim with no pre-stated bar is not a
claim"*).

### T15 — The three routes are not exhaustive: route 4 is "compile the prime into the readout", and it is the main threat to reading the matrix architecturally

The theory establishes that the readout `ReLU(E_v LN(a))` is universal over the
d-dim scale-free sketch (NOTEBOOK Milestone 2), that ratio/majority predicates
are one-shot expressible (T5), and that inhibition is compile-time (§4:
*"Negation … is compile-time"*). Together these give a fourth route: the model
can implement *behavioral* latest-wins as a **threshold on the mass ratio**
without any state edit. It is not a true reset — its margin degrades with
history exactly as C7b measured — but it passes bounded-load tasks, and the
design's own T-C1 concedes the regime (*"At our context lengths (≤460 tokens)
small-k instances of 'forbidden' operations may be behaviorally fine"*) without
drawing the consequence: **B0 can pass U and FF at low load while the class
placement is entirely correct.**

**Fix.** Make **load** the primary axis of every matrix cell rather than a
sweep-if-time secondary: rebind count for U, concurrent register count for FF,
k for PAR. Route 4 is identified by its load signature (graceful degradation
with a history-dependent crossover); routes 1–2 are identified by load
invariance. Report every cell as a slope, not a point. Add route 4 explicitly to
§0 — it is the null hypothesis the whole sub-phase is measured against.

### T16 — Gate G1's logic is a non-sequitur: nothing in 8A tests the class placement

*"Gate G1 (after 8A): theory scorecard < 3/5 → 8B's unlock matrix is demoted
from 'test of the class placement' to 'exploratory ablation'."*

The five 8A tests measure the ledger/mass-war (8A.1), the Q=K self-match
geometry (8A.2), level roles (8A.3), the RoPE clock bank (8A.4) and spectral
placement (8A.5). **None of them bears on the state-transition class
placement** — that claim is about what the transition semigroup can do, and it
is tested only by 8B. A 2/5 scorecard driven by, say, ghost lags and spectral
correlations says nothing about whether input-dependent erase unlocks the
flip-flop. Also the five are weighted equally despite carrying very unequal
theoretical load (8A.1 tests a theorem; 8A.4 tests a side-remark).

**Fix.** Either re-scope G1 to what 8A actually tests ("kernel-geometry and
ledger predictions") and let the unlock matrix stand on its own certificates,
or weight the scorecard by which formal claim each test bears on and say so.
Note 8A.1 is the one test with genuine cross-load onto 8B (it establishes
whether trained models anti-write), so it deserves separate gate status.

### T17 — 8A.2's dilution locus is one token off, and the address identity holds exactly only at level 0

*"insert m extra bare mentions of key A (outside binding templates) … each bare
A-write shares the probe's address and dilutes the read."*

Writes are `(RoPE'd code of the residual) ⊗ (residual)`, and the code is
`q = ReLU(E h)` — a function of the whole residual, not of the token id. At
level 0 `h_t = LN(embed(t))` exactly, so bare and template mentions of A produce
**identical** codes; at levels ≥ 1 the residual has absorbed context and they
diverge. Moreover, under the C6 mechanism the binding's retrieval address is the
A-**marker** formed by prev-token transcription — i.e. it is written at the
token *following* A, and carries *that* token's residual as its value. So the
diluting write in the design's manipulation is made by whatever token follows
the bare mention, and its value direction is that token's content.

The prediction's sign survives; its locus and its controls do not.

**Fix.** (i) Fix the token immediately following the bare mention and match it
across the key and filler conditions — otherwise the conditions differ in a
second way. (ii) Measure the level-resolved address overlap between the bare
mention's write and the binding's address (the 8A.3 instrument already gives
this) and report the dilution effect against it. (iii) Pre-register what a null
means: §2.3(ii) says the readout can compile inhibition against the bulk
direction, so *no* differential degradation is evidence of learned inhibition,
not evidence against self-match dilution — which makes the read-space
measurement (projection onto dir(A) vs dir(B) as a function of m), not EM, the
right primary.

### T18 — 8C.2's hop/depth arithmetic contradicts T-A4, which the design elsewhere cites

*"Train 2-hop recall at fixed L=8 vs variable-L; evaluate 3-hop (untrained depth
demand) at L up to 14."* T6/T-A4 says: *"With L shared levels, at most L−1
chained novel recalls per token."* At L=8 that is **7** chained recalls — 3-hop
is nowhere near the depth budget, so 3-hop is not an "untrained depth demand"
and increasing L to 14 should not help. If the fixed-L=8 arm fails 3-hop, the
theory says that is a *training* failure, and the experiment as designed cannot
distinguish it from a depth limit. The design also asserts a falsifier — *"Any
3-hop success at L too small for the round-count arithmetic falsifies T-A4's
accounting"* — without ever stating the arithmetic, so it is unfalsifiable as
written.

**Fix.** State the accounting explicitly (1 level for prev-token transcription
+ 1 per novel-symbol hop ⇒ k-hop needs L ≥ k+1; write down the number you are
committing to). Then design at the boundary: train at small L (e.g. L=4, which
affords 3 hops) and sweep hop count 1..6 against eval L ∈ {3..12}, predicting a
**diagonal** frontier at hops = L−1. That converts T-A4 from a vague claim into
a testable staircase, and it is the version that actually discriminates
variable-R from fixed-L.

---

## MINOR

### T19 — Delta rule × the `denom` normalizer is unspecified, and B1b can divide by zero

`denom` is the default norm (§2.1) and the read is `out = (q·S)/(q·z + eps)`
with `z = Σ_s k_s` (`modeling.py:131-138`). The design never says what the delta
rule does to `z`. If `z` is left un-erased, the erased read is merely scaled
down and LN restores it (harmless). If `z` is erased in the same delta fashion,
then under B1b's β∈(0,2) the accumulated `q·z` can pass through zero and change
sign, flipping the sign of the entire read. Pre-register the choice, and add a
guard/monitor on `q·z`.

### T20 — State orientation is transposed relative to both reference implementations

The design writes `S ← S + β_t(v_t − S k_t)k_tᵀ`, which requires `S ∈ R^{d×n}`.
Both the official code and `p7/modeling.py` keep `S ∈ R^{n×d}` with keys on the
left (`BDHState.S: [B, nh, N, D]`; `S_prev + kᵀv`; read `q @ S_prev`). In the
repo's convention the mutation is `S ← (I_n − β_t k̂_t k̂_tᵀ) S + k_t h_tᵀ`.
Worth stating explicitly, because it exposes a free win: the erase term
`k̂(k̂ᵀS_{t−1})` **is** the strictly-causal read `a_t` already computed by the
forward pass, so the mutation respects `tril(diagonal=-1)` by construction and
costs no extra read. (It does, correctly, break the single-chunk identity, since
writes now depend on reads — the design's fast-path note is right.)

### T21 — β and γ are per-level quantities under weight sharing; the design does not say so

Each level has its own state and its own residual, so `β_t = σ(w·x_t)` takes a
different value at every level with the same `w`. A binding's evidence is
distributed across levels (level 1 transcription, level 2 match), so an erase
learned at one level does not undo the other level's write. Pre-register that
the mutation applies at all levels with shared `w`, and add the per-level erase
readout to the anti-write probe.

### T22 — PAR's single-point bar contradicts the design's own T-C1, and conflates the state prime with readout dilution

T-C1 commits: *"All batteries sweep load; none test a single point."* The PAR
pass bar is stated only at k=64. Separately, a B1b PAR failure is ambiguous
between "negative eigenvalues did not help" and "the parity bit was diluted at
readout" — the parity slot has O(1) norm while the rest of the state keeps
accumulating (BDH has no global decay), and LN keeps only composition. **Fix:**
sweep k and report the curve; add a state-level parity probe (linear readout on
ρ) alongside EM, so the state-tracking claim is tested where the theory makes
it. T5's own corollary supplies a designed rescue arm worth including: *"Absolute
thresholds require a reference stream (a counter of '1 per token') stored
alongside"* — a PAR variant with a unary reference stream converts an
impossibility into a positive control.

---

## Unexploited predictions (things the theory gives you for free)

- **8A.1 × 8A.5 are one joint prediction, not two.** The crossover offset from
  r=1 is quantitatively set by the spectral placement of the key's code mass
  (log-decay −0.217/decade for full-bank codes; flat for coherent-band codes).
  `c4_overwrite.json` shows exactly this: slow placement flips at m2=8=m1,
  mixed placement flips at m2=6. Predicting the *measured* crossover from the
  *measured* band mass is a far stronger test than two independent weak bars —
  and it is nearly free, since both instruments are already built.
- **Erase efficacy vs distance is parameter-free** (see T3): predicted by the
  measured self-kernel K(Δ). This is the strongest available test of B1's
  mechanism and needs no new task.
- **The self-kernel itself is parameter-free** (see T6): `K(Δ)` is fully
  determined by the measured code with zero fitted parameters.
- **Note a scoping error inherited from the theory:** T3's drift-horizon
  corollary (*"relative frequency error ~0.3% … horizon of order 10²·p
  tokens"*) is computed for the official mult-128/n_head-4 width (N=8192). At
  this program's mult-32/n_head-8 (N=1024) the quantized-pair spacing is ~2.2%,
  so the coherence horizon is ~45·p, not ~10²·p. Any quantitative use of the
  clock-drift number in 8A.4/8A.5 must be recomputed at the arm's actual width,
  and the mult-128 arms will differ from the mult-32 arms by an 8× factor here.
- **ANALYSIS's own sharpest open question is the empirical face of 8C** and is
  excluded without comment: *"whether BDH's softmax-free block hosts those
  [Merrill–Sabharwal log-depth] constructions is the sharpest open question this
  analysis surfaces."* §8 excludes E3 as paper-math, but 8C.2's L-scaling *is*
  its trained shadow. At minimum, pre-register what "hops scale with L" vs
  "hops scale with log T" would each imply for that question.

## What checks out (stated so the negative findings are calibrated)

- **B2 → no unlock on U/FF/PAR** is correctly licensed. Untying Q/K leaves the
  transition input-independent (still `ρ ← ρU + write`), so X5's argument
  applies verbatim; untied ReLU codes keep the kernel entrywise-nonnegative, so
  no content-negative affinity is bought either. The mutation buys asymmetric
  pointers and nothing else, exactly as ANALYSIS E1(c) says.
- **B3 → fail PAR** is correctly licensed: a nonnegative scalar gate keeps the
  spectrum nonnegative, which is Grazzi Thm 1 / Sarrof Thm 3.2 territory.
- **B1a → fail PAR, B1b → pass PAR** is the right reading of Grazzi Thm 3/4 —
  subject to T2 (key normalization) and T3 (RoPE).
- **B1a → pass FF** is licensed: β→1 with a unit key is slot overwrite, which is
  the Krohn–Rhodes flip-flop prime, and Sarrof Thm 3.1 confirms two layers
  suffice for L_FF.
- **Level ablation is well-defined** (per-level independent states; see T7).
- **The chunked WY/DeltaNet path survives RoPE**, since the rotation folds into
  the keys before the scan.
- **The certificate/dissection bracket in §0** is the right methodological
  instrument and is the correct response to ANALYSIS §7. Its main defect is
  that it is not applied to the arm where it bites hardest (T8).
