# Adversarial review — phase band, not plasticity

Date: 2026-08-15. Subject: this repository at `1bd7e1a`. Method and scripts:
[`review/`](review/); measurements: [`results/review/`](results/review/).
Rendered version: <https://claude.ai/code/artifact/ef42fd5f-b113-4548-83b5-b6b335e29563>

**Summary.** The program's only positive result is real, reproduces exactly,
is *stronger* than reported, and holds on both seeds — and it is not memory. It
is a query-blind, distance-tuned positional read. A plain softmax transformer
reproduces it: with RoPE, by step 6000; and with the repository's own learned
absolute position embeddings, unchanged, given three times the step budget — at
which point it generalizes over distance *better* than BDH does. Three
independent harness defects sit under the published number, and all three
*suppress* it; the repository under-reported its own positive and then
downgraded a ladder rung on the strength of the suppression.

Nothing in the existing documents was edited. This file and the amendment
banners in `README.md` / `CHRONOLOGY.md` are the only changes; the original
claims stand as written so the genealogy stays legible.

---

## 1. The claim under attack

The repository asserts many negatives and exactly one positive, and that
positive carries the capability ladder:

> "At this scale/recipe the native plastic state transports the recency
> variable beyond the window while full attention cannot." — `N2_RESULTS.md`

Downstream of it: the README rung `persistent single association (transport)`,
the standing statement that consumption requires co-developed computation, and
the recommended next experiments. Attack plan: reproduce the number; determine
what physical quantity it measures; run the control the program never ran.

## 2. Reproduction — the reporting is honest

Re-running the committed `n2/eval_table.py` against the committed checkpoints
reproduces both published tables cell for cell.

| condition | published s0 | re-run s0 | published s1 | re-run s1 |
|---|---|---|---|---|
| bdh-full | 0.792 | 0.792 (19/24) | 0.042 | 0.042 (1/24) |
| bdh-reset | 0.000 | 0.000 (0/24) | 0.000 | 0.000 |
| bdh-nofact | 0.083 | 0.083 (2/24) | 0.042 | 0.042 |
| gpt-full | 0.042 | 0.042 (1/24) | 0.042 | 0.042 |
| gpt-win (W=128) | 0.083 | 0.083 (2/24) | 0.083 | 0.083 |

No transcription error, no cherry-picking, no inflation. Whatever is wrong is
wrong in the instrument, not in the reporting.

## 3. Three instrument defects, all suppressing

**(a) The query is read in the wrong positional frame.** `BDH.forward` derives
RoPE phases from a bare `arange(T)` with no offset argument
(`n1/modeling_bdh.py:187`). `eval_table.py:102` calls
`bdh(q_t, clone_state(state_full0))`, so the five query tokens are rotated as
if at absolute positions 0–4 while every key in the state carries phases
~129–151. Because BDH constrains Q=K, the read score depends only on that
phase difference, so this is not a harmless convention: it presents every
stored key at a relative offset never seen in training. Reading the query at
its true position is numerically identical to a single forward over the
concatenated sequence (max |Δlogit| ≈ 1e-5, rel 4e-7) and to the repo's own
unused `BDH.step(tok, state, pos)` API.

The defect is *load-bearing*: 0.792 is obtained only because `build_ep` always
places the fact at tokens 0–6, where the phase gap from a position-0 query
falls partway into the learned band.

**(b) Seed 1 was evaluated at twice its trained depth.** `n2/train.py:76`
hard-codes `BDHConfig(n_layer=6)` for BDH but line 134 saves `vars(args)`, and
commit `b481d6b` added `--n-layer` with default 12 wired to the GPT branch
only. Seed 1's checkpoint therefore records `n_layer: 12` while being a 6-level
model; `eval_table.py:77` reads it back. BDH shares parameters across levels,
so the state dict loads silently and the model simply runs twelve recurrent
iterations. Seed 0, trained before that commit, has no `n_layer` key.

**(c) The gate measures a different task than the design specifies.**
`gate_eval` passes the *entire* episode as context, and a recall episode ends
with `[query, answer]` per probe — so the model is asked to predict a token
already in its context, immediately after a verbatim copy of the query. It is
a copy task, not the held-out binding instrument `N2_DESIGN.md` pre-registers.
Empirically no model exploits it; the appended tokens push the fact-to-query
distance out of the learned band, so the gate **understates** BDH and leaves
the GPT arm unchanged:

| checkpoint | gate (leaked) | clean | delta |
|---|---|---|---|
| GPT 10M | 0.015 | 0.015 | +0.000 |
| BDH seed 0 | 0.595 | 1.000 | −0.405 |
| BDH seed 1 | 0.180 | 1.000 | −0.820 |
| GPT 22M wide | 0.025 | 0.025 | +0.000 |

### Corrected table (n = 200, position-correct read, correct depth)

| condition | seed 0 | 95% CI | seed 1 | 95% CI |
|---|---|---|---|---|
| **bdh-full** | **1.000** (200/200) | .981–1.000 | **1.000** (200/200) | .981–1.000 |
| bdh-reset | 0.025 | .011–.057 | 0.040 | .020–.077 |
| bdh-nofact | 0.000 | .000–.019 | 0.040 | .020–.077 |
| gpt-full | 0.010 | .003–.036 | 0.010 | .003–.036 |

**"Seed-fragile" is an artifact**, chiefly of (a). Correcting (b) alone leaves
seed 0 at 0.605 [.536–.670] against seed 1 at 0.345 [.283–.413] — disjoint
intervals. Both fixes together give 200/200 on each seed. Narrower than first
stated, though: this holds *at the trained distance*. Off the band the seeds
still separate (filler 1: 0.455 vs 0.185; filler 4: 0.190 vs 0.020).

## 4. What the positive actually is

**Not an association.** Bind `the word for dog is X`, ask `the word for cat is`:
both seeds answer **X** at 1.000 (n=200). Sweeping the queried noun across all
62 alternatives over fixed contexts changes the argmax **0 times in 2976
probes**. A non-noun, a template with no noun, and a bare `is` all return the
stored nonce.

**Not recency — band-pass.** The repo's central mechanistic statement is "the
K=1 algorithm is recency — emit the latest fact's value, ignore query
identity." Place two facts so the *first* sits at the trained distance and the
second is nearer: the model emits the first, older, farther value at 0.995
(s0) / 1.000 (s1). It is not primacy either — move the *newer* fact into the
band and it flips to that one at 0.995. Whichever fact sits at the trained
offset wins. Single-fact EM against distance: 0.070 at d≈63, 1.000 across
d≈120–157, 0.860 at d≈195, 0.015 at d≈234; the band survives pinning total
episode length at ~385 tokens, so it is distance, not length.

**The address is a relative RoPE phase.** Hold the context fixed and read the
query at a *counterfactual* absolute position. Accuracy is a strong function of
that position rather than of the actual distance:

| filler | EM at true position | best counterfactual | at pos0 |
|---|---|---|---|
| 4 (s0) | 0.281 | **1.000** | 110 |
| 14 (s0) | 1.000 | 1.000 | 150 |
| 30 (s0) | 0.000 | 0.72–0.91 | 130 |
| 45 (s0) | 0.031 | 0.562 | 160 |
| 4 (s1) | 0.031 | **1.000** | 100 |
| 30 (s1) | 0.000 | 0.938 | 130 |

Pushing the fact deeper moves the peak with it — value token at 5 / 100 / 196
gives peak centroids 143 / 234 / 320, a constant offset of 128–142. A genuine
relative address. And it is BDH-specific: shifting the GPT control's position
ids over the same range never exceeds 0.031.

**Out of band it falls back to a prior.** The model emits a nonce that is *not
in the context at all* (150/150 at 30 filler sentences), from a learned
unconditional distribution — precisely the "retreat from P(y|x,ctx) to the
easiest unconditional estimator" the repository identified as the K=2 collapse
signature. It is present at K=1, in the same model, whenever the read misses.
Nor is it token copying: held-out nonces score 0/200 at mean rank ~410.

So the mechanism is one thing, not three: *emit the nonce whose key lies in the
trained RoPE-phase band; if none does, emit a learned nonce prior.*

## 5. The control the program never ran

BDH addresses its state with RoPE, so a fixed-distance read is a phase-difference
match. The GPT control has learned *absolute* position embeddings and must
synthesize a relative offset. That difference was never controlled for. So:
the same 12-layer nanoGPT baseline, RoPE instead of `wpe`, everything else
byte-identical — same stream, seed, optimizer, cosine schedule, 12k steps.

| model | params | best gate | first ≥ 0.9 | last reading |
|---|---|---|---|---|
| model | params | best gate | first ≥ 0.9 | last reading |
|---|---|---|---|---|
| **GPT + RoPE** (this review) | 9.83M | **1.00** | **step 6000** | 1.00 @ 12k |
| BDH seed 0 (repo) | 6.65M | 0.875 | never | 0.625 @ 12k |
| BDH seed 1 (repo) | 6.65M | 0.875 | never | 0.375 @ 12k |
| GPT abs-pos, 12k (repo) | 9.96M | 0.125 | never | 0.125 @ 12k |
| GPT abs-pos, 36k (this review) | 9.96M | 0.219 | never | 0.219 @ 36k |

Clean binding EM (answer never in context), n = 200 per cell, final checkpoints:

| model | f=0 | f=2 | f=4 | f=8 | f=14 | f=20 | f=30 | wrong key |
|---|---|---|---|---|---|---|---|---|
| BDH seed 0 | 0.285 | 0.255 | 0.220 | 0.225 | **1.000** | 0.870 | 0.000 | **1.000** |
| BDH seed 1 | 0.270 | 0.090 | 0.020 | 0.245 | **1.000** | 0.890 | 0.015 | **1.000** |
| GPT + RoPE, 12k | 0.015 | 0.015 | 0.025 | 0.085 | **1.000** | 0.255 | 0.015 | **1.000** |
| **GPT abs-pos, 36k** | 0.065 | 0.515 | 0.815 | **0.995** | **1.000** | **1.000** | **0.840** | **1.000** |
| GPT abs-pos, 12k (repo) | 0.015 | 0.015 | 0.005 | 0.010 | 0.010 | 0.005 | 0.030 | 0.015 |
| GPT abs-pos wide 22M, 12k | 0.025 | 0.015 | 0.010 | 0.010 | 0.015 | 0.005 | 0.030 | 0.010 |

The RoPE transformer reaches 1.000 on both probe forms, wrong-key 1.000, with
the same band-pass collapse either side — in half the steps, at about a sixth of
the per-step cost, with no recurrent state, no Hebbian write and no plasticity of
any kind.

**And the repository's own control gets there too, given enough steps.** This
was meant to be the undertraining check and it came back the other way: at 36k
steps the *unmodified absolute-position transformer* scores 1.000 at the trained
distance, 0.995 at f=8 and 0.840 at f=30 — a **broader** distance profile than
either RoPE model — while remaining exactly as query-blind (wrong-key 1.000). It
too fails when the fact is adjacent (0.065 at f=0).

So the corrected reading, and it is a correction to this review's first draft
(which called the control "not undertrained, mis-encoded" on the strength of its
gate reading):

- Positional encoding governs **acquisition speed**, not achievable behaviour.
  RoPE gets the shortcut at step 6000; learned absolute embeddings need
  somewhere past 30k. Both end at the same query-blind positional read.
- The shipped 12k control was simply **undertrained for this task**. The
  repository's own caveat — that the D control was uncalibrated — was right, and
  the honest description of experiment D is a converged BDH against an
  unconverged transformer at a fixed step budget.
- The gate understated this one too: 0.219 on the gate for a model that scores
  1.000 on a clean probe. Fourth instance of the same instrument suppressing a
  real capability.

**So the experiment that produced the program's only positive was measuring
acquisition speed at a fixed step count, not a capability difference.** Nothing
in it requires a recurrent state, a Hebbian write, or plasticity — the repo's
own baseline architecture reaches the same behaviour, and generalizes over
distance better when it does.

One remaining control is negative: putting 100% of the loss on answer tokens
rather than the delivered ~1% does *not* accelerate it (0.031 at 12k). The
filler LM episodes are scaffolding, not merely dilution. That is a negative for
a fix this review proposed.

Caveat on the 36k run: the cosine schedule is stretched over 36k, so this is
"more steps with a correspondingly longer decay", not steps alone. It does not
change the direction — a converged absolute-position transformer solves the
task — but a step-matched LR-matched sweep would be the clean version.

## 6. Ledger

| claim | status | basis |
|---|---|---|
| The published D numbers are what the code produces | **holds** | Both tables reproduce bit-for-bit. |
| Information reaches the query through the recurrent state, not the local stream | **holds** | bdh-full 1.000 vs reset 0.025 / nofact 0.000 at n=200. The one contrast that survives untouched. |
| The transport primitive is seed-fragile at 10M | **reverses** | Both seeds 200/200 once frame and depth are corrected — at the trained distance; off-band they still differ. |
| The rung is a "persistent single association" | **falsified** | Wrong-key 1.000; 0/2976 argmax changes under a full key sweep. |
| The K=1 algorithm is recency | **falsified** | The fact at the trained offset wins regardless of order; band-pass, not monotone. |
| Full attention cannot transport beyond the window at 10–25M | **falsified** | Two ways. A RoPE transformer at 9.8M reaches 1.000 under the identical recipe by step 6000; and the repository's *own* absolute-position control reaches 1.000 — with a broader distance profile than any other arm — given 36k steps instead of 12k. Separately `gpt-win` is not a window control: the mask is applied per layer, giving 12 × 128 = 1536 tokens of receptive field against ~139-token contexts. |
| The D control failed for want of capacity or a mechanism | **falsified** | It failed for want of steps. The shipped 12k control scores 0.010–0.030 at every distance; the same architecture, seed and data at 36k scores 1.000. D compared a converged BDH against an unconverged transformer. |
| The D cross-architecture contrast is suggestive, not calibrated | **holds** | The repo's own caveat, understated: gpt-full is 0.010–0.030 at *every* distance including zero filler — the same prerequisite failure that invalidated N1. |
| Query-conditioned selection is the missing primitive | **holds** | Strengthened and mechanized: positional addressing is acquired *instead of* content addressing. |
| K=2 training collapses to unconditional P(y) | **reverses** | Real but not K=2-specific — it is the out-of-band fallback of the same K=1 mechanism. Separately, for k=2 the only derangement is the swap, so every K=2 episode is probe₁→fact₂: the task never required content addressing. |
| The memory stores and content-addresses incl. reformulated queries (Phase 2) | **falsified** | The rank-1 diagnostic ran at `kv_budget=None` (`run_e1_dev2.py:30`) — full attention, facts never evicted, where the model's own next-token rank for the target is already 1. Re-run under the 512-token budget: median rank 24–26 of 227, rank-1 1/16 and 0/16, against a non-target null of 25.0 / 26.5. One probe form (reform-cap) does retain real addressing (median 2, 8/16). |
| Consumption is zero on a frozen competent model (Phase 2) | **holds** | EM 0.000 is not in dispute. What falls is the "retrieval works, consumption doesn't" framing. |
| N1 is uncalibrated rather than a memory negative | **holds** | Correct — and the same standard applied to D would have reclassified it too. |
| Answer-only loss makes the binding target the loss (A3-2) | **holds** | Implemented as pre-registered in both clauses. Answers are 1.05% of loss-carrying tokens (~34/step) — which is what the design specifies. Token share ≠ signal share: the 13-sentence filler saturates at ~0.27 nats while answers are a 64-way choice at 1.29–4.18 nats, so answers carry 4.3–12.6% of the masked loss and 25–53% of gradient magnitude. *Recorded as a reversal in the first draft; the refutation pass corrected it.* Residue: an unswept co-objective, which A3-2 deferred sweeping. |
| The calibration lever is real: gate 0 → 1.0 by 3k steps | **reverses** | An unreported twin of that run sits in the repo (`results/n2/L1.log`, same config and seed, 4000 steps) at gate 0.0 across all nine evaluations. At step 3000 the two runs differ by 0.0001 in loss and by 0 vs 1.0 in capability. |
| Pre-registered bars were applied, not retrofitted | **holds** | Design documents genuinely precede results, and `N2_RESULTS.md` discloses verbatim that the follow-ons "were outside N2's pre-registered escalation budget." The stop rule *was* met and ten configurations followed, producing two ladder rungs (D and the positional localizer, which independently scores 1.000, 80/80 — better than the 0.75 reported). What is missing is downstream: README and CHRONOLOGY carry both rungs with no mention of protocol status. |
| The 10M scale floor honours Pathway's finding | **falsified** | The BDH paper gives 10M–1B as the range compared against GPT-2, not a floor; the word does not occur in it. `N2_RESULTS.md` then calls 25M "the original BDH floor" ten lines later. BDH-CQ states twice that its recipe is proprietary, so "the target IS the loss, no filler dilution" is asserted, not sourced. |
| The K=2 collapse and factorial analyses are reproducible | **falsified** | Both committed scripts fail on the committed checkpoints. `ckpt_gpt_k2_f0-0_s0.pt` was written by four runs (L2, L2b, posK2, symK2) and now holds a positional-mode model; `ckpt_gpt_k1_f0-0_s0.pt` predates a 697→705 vocabulary change. The numbers survive only as prose. |

Other verified defects: BDH is 6.65M not "10M" and was never param-matched to
the 9.96M control; the "25M-wide" pilot is 22.01M; N2 silently switched the BDH
stabilization arm from N1's selected `raw` to `denom`, undocumented — and that
is *not* a numerical no-op on trained weights (max |Δlogit| 22.1; EM 1.000 →
0.720 when swapped at eval).

## 7. What this says about BDH

**One real positive.** BDH's linear-attention state is a good store. Rotating
the query into the trained band restores exact recall at distances where the
model otherwise scores zero, so much of the information is still there after
~290 tokens of filler. For an unnormalized additive state at 6.65M that is a
favourable result, consistent with the Dragon Hatchling paper's claim that the
recurrent state is where working memory lives. It is not unlimited: the
best-position rescue decays (1.000 at filler 4 and 14, 0.72–0.91 at 30, 0.562
at 45), so post-fact interference erodes the state as well. The read-out is the
dominant failure at moderate distance, not the only one.

**Plasticity was never shown to be the active ingredient.** The operative
variable is the phase geometry of the Q=K read, not Hebbian accumulation — and
even that turns out to govern only how fast the shortcut is found. A softmax
transformer with RoPE and no state at all reproduces the behaviour at equal
accuracy in half the steps; the repository's own absolute-position baseline
reproduces it too, and generalizes over distance better, given three times the
budget. Weight-shared recurrent depth, ReLU sparse codes, multiplicative gating
and the unbounded additive state were not shown to contribute anything either
control lacks. The paper's claims about sparse positive monosemantic activations
were never probed here at all.

**The program's best idea survives its own evidence.** "The missing primitive is
query-conditioned selection among simultaneous bindings" is the most valuable
sentence in the repository. Under a recipe that holds the fact-to-query distance
nearly constant, both architectures learn a relative-position filter and never
learn content addressing — because the position filter is sufficient and
reachable and content addressing is neither. The K=2 cliff then follows: two
facts at two offsets cannot both be read by one band, and a system with no
query-conditioning has nowhere to go but the unconditional prior. The repo saw
the retreat and named it correctly; it mis-identified the shortcut retreated
*from*.

**Against BDH-CQ.** Their positives sit at 150M with task-specific supervision
and a trained iterative latent read loop, with the update rule proprietary.
Nothing here contradicts them and nothing approaches them. What this pass adds
is a caution in the other direction: a working-memory result at this scale can
be produced entirely by positional addressing, so demonstrating "novel binding
through S" requires ruling that out — which needs a task where the binding's
position is not predictive.

## 8. What would actually test the claim

1. **Randomize the distance.** The recipe samples filler from 12–16 sentences,
   so a phase-band read suffices. Sample it over a wide range per episode and
   the shortcut stops paying. One-line change; it invalidates or rescues every
   K=1 result in the program.
2. **Compare at convergence, not at a fixed step count, and match the
   positional encoding.** At 12k steps the shipped control has not acquired the
   task; at 36k it solves it outright. A fixed budget turns an acquisition-speed
   difference into an apparent capability difference. The RoPE control is now
   written and trained (`review/gpt_rope.py`).
3. **Make the held-out vocabulary emittable.** With `--nonce-n 64` the eval-pool
   nonce embeddings receive no gradient, so held-out evaluation is 0.000 by
   construction for every model. Hold out *pairings*, and hold out values only
   from a pool that still trains.
4. **Build a real window control.** `gpt-win` applies its mask per layer. A
   floor condition needs a model trained under the window.
5. **Score the emitted distribution, not just argmax equality.** The
   out-of-band prior fallback is invisible to exact-match and is the most
   informative thing the model does. It was discovered once, at K=2, and not
   recognized as general.

Housekeeping that gates all of it: put width, depth and mode in the checkpoint
filename (four runs currently share one path), and commit the eval output — the
program's only positive result exists nowhere under `results/`.

## 9. Method, and where this review was itself wrong

Nothing in the repository was modified. All re-measurements load committed
checkpoints; the control runs use `review/train2.py`, which differs from
`n2/train.py` only in the knobs under test. Sample sizes are stated per cell;
intervals are Wilson 95%.

The review was run as two adversarial workflows: a seven-area audit of the
evidential chain in which every finding was handed to an independent verifier
instructed to refute it, and a second pass in which **this review's own nine
empirical claims** were handed to hostile referees under the same instruction.

Four of the nine came back corrected, and the corrections are in the text
above rather than footnoted away:

- the A3-2 dilution reading was wrong, and is now recorded as holding;
- the stop-rule claim overstated D's uniqueness among post-stop results;
- "the information is recoverable at every distance" was too strong — the store
  degrades too;
- the seed-fragility reversal needed narrowing to the trained distance.

Two audit findings went the other way and were rejected on my own
measurements: that the `denom` read is a numerical no-op (it is not, on trained
weights), and that the gate leak inflates results (it suppresses them).

The honest summary: **the repository's reporting is accurate, its instruments
are not, and all three instrument defects ran against its own interest. Its only
positive result is stronger and more reproducible than it claimed, and is not
the phenomenon it named.**
