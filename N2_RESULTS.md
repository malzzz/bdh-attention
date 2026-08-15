# N2 results — stage-0 calibration: positive at K=1, calibrated negative at K=2

Date: 2026-08-15. Design: N2_DESIGN.md; adversarial context: ADVERSARIAL3.md.

## Stage 0 ladder (GPT ~10M, answer-only loss, 64-nonce vocab)

| stage | config | gate (held-out pairings) | verdict |
|---|---|---|---|
| L1 | K=1, no filler | 0 → **1.0** by step 3000 | PASS — calibration lever works (cf. N1's 0.0) |
| L2 | K=2, deranged, no filler | 0.0625 @ 6k steps | FAIL |
| L2 escalation (pre-declared, steps ×2) | +6k steps | 0.0625 (flat) | FAIL — not undertraining |

## Adversarial decomposition of the L2 failure

Diagnostic on the L2b checkpoint (same-format probes, train pool):
**in-order EM 0.042 vs deranged EM 0.042.** Order is irrelevant; the model
simply does not acquire two simultaneous arbitrary bindings at this
scale/recipe, while one binding is mastered to 1.0.

- **Mechanism**: ruled out as the blocker — full attention can in
  principle route two bindings; the failure is quantitative.
- **Curriculum step**: partially ruled out — doubling steps is flat;
  derangement is not the sticking point. (An intermediate K=2 in-order
  stage would not help, since in-order fails equally.)
- **Capacity/data**: the remaining explanation. A 10M-parameter
  full-attention transformer with ~70M tokens and target-is-loss still
  hits a K=1→K=2 cliff. BDH-CQ's demonstrated positives sit at 150M with
  vastly more task data; the original BDH language floor is 10M. Our
  control calibrates at the very bottom of that regime for one binding
  and not two.

## What this means for the program

1. The N1 insight generalizes: **the prerequisite is the experiment**.
   With the corrected recipe it passes for K=1 in 3k steps — the lever
   (target-is-loss + small vocab) is real and cheap.
2. The sharp four-way BDH table is still one calibrated control away.
   The control now needs either more capacity (~25M, the original BDH
   floor) or more data (×4 tokens at 10M) to hold K≥2 bindings — both
   are 4090-feasible (~0.5–2 h) but were outside N2's pre-registered
   escalation budget, so they are offered as options, not executed.
3. Independent of BDH: a full-attention transformer that learns one
   arbitrary nonce binding to 1.0 but two to ~0.04 at 10M/70M tokens is
   a clean data point on the ICL-capacity frontier of tiny models
   (worth a figure if this ever gets written up).

## Options for the next step (user decision)

- **A. 25M control recalibration** (D=384/L=12 or D=256/L=24): tests the
  capacity hypothesis directly; if the gate passes, proceed to stage-1
  BDH at matched scale.
- **B. ×4 tokens at 10M** (32k steps, same ladder): cheaper test of the
  data hypothesis.
- **C. Stop here**: the program has delivered its methodological payload
  (three regimes + calibration science); the BDH working-memory claim
  remains untested-but-unfalsified at feasible scale, and BDH-CQ's own
  positives require 150M + proprietary recipe.
- **D. Run BDH at 10M against the K=1-calibrated control**: valid only
  for the K=1 regime (bdh-full vs bdh-reset vs gpt-win at K=1) — a
  narrower but real test of whether native BDH state carries a single
  binding beyond a window the control also fails at. Cheap and
  pre-registered-adjacent; weakest version of the sharp table.

Recommendation: A (capacity is the parsimonious blocker; 5b and BDH-CQ
both point at scale/recipe), with D as a cheap parallel probe.

## Update 2026-08-15 (post-adversarial-pass 3): the K=2 cliff decomposed

### Factorial (trainK × evalK × target)

| cell | EM | per-fact-position |
|---|---|---|
| L1b evalK=1 | 1.000 | — |
| L1b evalK=2 deranged | 0.500 | first 0.0 / second 1.0 |
| L1b evalK=2 in-order | 0.375 | first 0.0 / second 0.75 |
| L2b evalK=1 | **0.000** | mode-nonce outputs |
| L2b evalK=2 | 0.000 | mode-nonce outputs |

The K=1 algorithm is **recency** (emit the latest fact's value, ignore
query identity). K=2 training does not extend it: SGD abandons binding
and collapses to a fixed unconditional nonce prior.

### Collapse analysis (analyze_collapse.py)

KL(post ‖ prior) over the nonce subset, post = with-facts answer
distribution, prior = no-fact distribution:

- L2b (collapsed): **0.095** — the model outputs P(y), ignoring x/ctx.
- L1b (binding alive): 0.37 — conditioning active.
- Collapse support ({ludi, lafeno, bidifo, …}) ∩ empirical frequency
  top-5 = **0** — learned attractors (early random winners reinforced),
  not data modes.

This is the mathematically neat failure: retreat from P(y|x,ctx) to the
easiest unconditional estimator once recency stops being predictive.
**Shortcut phase transition at K=2**: the K=1 task admits a degenerate
algorithm with no associative addressing; at K=2 that algorithm becomes
invalid and the optimizer does not smoothly extend it.

Consequence for interpretation: K=1 was never evidence of
content-addressed binding — only recency persistence. The BDH
working-memory claim (and BDH-CQ's demonstration-based reasoning)
requires strictly more than recency, so all prior zeros in the program
remain valid negatives; nothing was overclaimed by them.

### Localizers (K=2, 10M GPT)

| training mode | gate trajectory | verdict |
|---|---|---|
| positional ("first/second word") | 0 → 0.875 → 0.625–0.75 | **learnable** |
| symbolic (`alpha = reso` / `alpha ?`) | 0 → ≤0.125 | fails |
| content (English, deranged) | 0.0625 flat | fails |

Simultaneous multi-value **storage + positional selection is learnable**
at 10M; **query-conditioned (content) selection is the blocker**, and it
fails even with all linguistic nuisance removed (symbolic). The K=2
cliff is therefore an *addressing-acquisition* failure, not a storage or
capacity limit per se — sharpening the case for A (wide vs deep) as a
search for the emergence of query-conditioned selection.

### D status

L1f (filler 20–30 sentences) failed to calibrate the control (gate
≤0.125 @ 6k steps) — distance harder than expected. L1f2 (filler 12–16
sentences ≈ 130–170 tokens, just beyond W=128; 12k steps) running for
both GPT and BDH. D's question, per revised framing: *can BDH's
recurrent state preserve the recency variable beyond the local window?*
— persistent-state transport, explicitly not associative memory.

### D result (2026-08-15): first unambiguous positive, narrow

L1f2 final gates: BDH 0.625–0.875; GPT 0.125. Four-way table at
filler 14, n=24, seed 0:

| condition | EM |
|---|---|
| **bdh-full** | **0.792** (19/24) |
| bdh-reset | 0.000 |
| bdh-nofact | 0.083 |
| gpt-full | 0.042 |
| gpt-win | 0.083 |

The isolation is internal to BDH and clean: the information is in the
recurrent state (full ≫ reset ≫ nofact), not in the local stream. At
this scale/recipe the native plastic state transports the recency
variable beyond the window while full attention cannot (0.04). This is
**persistent-state transport** — the bottom rung of the capability
ladder (persistence ✓), explicitly *not* content-addressed associative
memory (K=2 content addressing fails per the localizers).

Caveats, honestly: (i) the full-attention control is uncalibrated at
this distance (0.04), so the cross-architecture contrast is suggestive,
not yet a calibrated comparison — the 25M-wide A-pilot (running) is the
control-recalibration; (ii) single seed, single table draw — BDH seed 1
running; (iii) the gate is noisy (n=8 episodes).

Relation to BDH-CQ: their 150M model's demonstration-based success
necessarily involves more than recency (multiple demonstrations,
query-conditioned transformation); our positive is the weaker primitive
their architecture also possesses at the bottom of its ladder. Final
capability ladder (after seed-1):

    persistent single association (transport)   ~  (seed0 0.79 / seed1 0.04)
    multiple simultaneous associations          ~  (positional 0.75, 1 seed)
    content addressing                          ✗  (K=2 content/symbolic)
    reformulation / updates / composition       ✗  (earlier regimes)

### d2 robustness (2026-08-15)

- **BDH seed 1**: gate trajectory 0.625–0.875 (final 0.375, noisy n=8) —
  same envelope as seed 0. Seed-1 four-way table at filler 14:
  bdh-full **0.042**, bdh-reset 0.000, bdh-nofact 0.042, gpt-full 0.042,
  gpt-win 0.083. The seed-0 table (0.792) does **not** replicate at the
  table level: the recency-transport primitive is **seed-fragile** at
  10M/this recipe (acquisition oscillates; a good gate draw does not
  guarantee table-level transport). Ladder rung downgraded:
  persistence ~ (one strong seed, one null seed), not ✓.
- **A-pilot, 25M-wide GPT (D=384/L=12), same recipe**: gate flat
  ≤0.125 through 12k steps — full attention does **not** calibrate at
  this filler distance even at 2.5× parameters. The cross-architecture
  contrast (BDH 10M 0.79 vs full-attn 10M 0.04 / 25M ≤0.12) therefore
  stays suggestive-only as a comparison, but it is itself a finding:
  the out-of-window recency transport that the plastic state provides is
  absent from full attention across the 10–25M range under this
  recipe. (BDH-CQ's positives live at 150M with a different objective;
  nothing here contradicts them.)
- Interpretation caution logged: the D positive is a property of the
  BDH state vs its own reset/nofact controls (clean isolation), not a
  calibrated BDH-vs-GPT victory.
