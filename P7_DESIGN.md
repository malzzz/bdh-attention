# P7 design — pre-registration (written before any Phase-7 training run)

Date: 2026-08-15. Author: Fable third pass. Reasoning: `P7_RESEARCH.md`.
Code: `p7/`. Results land in `results/p7/` and `P7_RESULTS.md`.

## 0. Question

Can BDH learn **content-addressed** in-context recall — key-conditioned,
distance-invariant, multi-fact — once positional shortcuts are structurally
removed; and do the paper's two load-bearing axes (n ≫ d neuronal dimension;
unnormalized Hebbian state) matter for it in the predicted direction?

## 1. Task family (F1: "randomized-geometry content recall")

Episode = `[gap₀] fact₁ [gap₁] fact₂ … fact_K [gap_K] probe → answer`.

- K ~ U{1..4} per training episode. Keys: distinct draws from the 62
  KEY_NOUNS. Values: distinct nonces from a 400-nonce pool, all trained.
- fact = `the word for <key> is <val> .`; probe (uniform over the K facts,
  **exactly one probe per episode**) = 50/50 `the word for <key> is` /
  `what is the word for <key> ? answer :`; answer = the single value token,
  the only loss-carrying token of the episode.
- gaps: each gap_i ~ U{0..8} filler sentences, and with p=0.25 gap_K is
  instead ~ U{8..30} (long-tail distances). Episode capped at 460 tokens
  (resample gaps if over). Fact→probe distance therefore varies ~5–380
  tokens, per fact, per episode; fact order is random wrt probed identity.
- Stream: 50% recall episodes / 50% LM filler episodes (full loss), packed
  into T=512 windows (B4: filler scaffolding retained).
- **Held-out pairings**: (key, val) pairs with `crc32(key|val) % 10 == 0`
  are excluded from training episode generation; eval runs a dedicated
  battery on exactly those pairs. All tokens trained; no dead vocab.
- Vocab v3 (`p7/data.py`): dedup'd templates + 62 keys + punct + 400
  nonces; every id reachable. New checkpoints only; no shims.

Why this forces content addressing: with K≥2, one uniformly-probed fact,
random order, and per-fact randomized distances, no positional, ordinal, or
recency statistic predicts the answer above 1/K. The 62-key sweep measures
query-conditioning directly.

## 2. Arms (all D=256, L=6 for BDH; T=512; identical data stream per seed)

| arm | model | why |
|---|---|---|
| `bdh32d` | BDH nh=8, mult=32, norm=denom (6.65M) | continuity with N2's object |
| `bdh32r` | BDH nh=8, mult=32, norm=**raw** (6.65M) | the paper's actual (unnormalized) architecture — first run on this family |
| `bdh128d` | BDH nh=8, mult=128, norm=denom (25.5M) | the paper's n≫d regime (n=32768), never trained in this repo |
| `bdh32d-norope` | bdh32d with freqs ≡ 0 | "pure Hebbian" reduction: is RoPE needed for content addressing at all? |
| `rope-gpt` | review/gpt_rope.py 12L (9.83M) | positive control & ceiling; **gates the phase** |
| `gpt-trunc` | rope-gpt, inputs truncated to last 64 tokens at data level | a floor that actually floors (dead claim #5) |

Seeds: seed 0 everywhere; seed 1 on `rope-gpt`, `bdh32d`, `bdh32r`, and any
arm whose seed-0 outcome is decisive for a claim. Stretch arms (only if
wall-clock allows, explicitly non-core): `bdh32d-qk` (separate encoder_q),
`bdh128r`.

## 3. Training protocol

AdamW lr 2e-3 (β .9/.95, wd 0.1), warmup 200, cosine fixed to the **cap**
(24k steps) for every arm regardless of early stop; batch 16 × 512; bf16
autocast; clip 1.0; answer-masked loss as in N2. Clean gate (context =
facts+filler+probe; the answer appears exactly once, inside the probed
fact — never in the probe, never teacher-forced after it; position-
correct concatenated forward) every 500 steps on n=64 held-out-pairing
episodes, K ∈ {1,4} reported separately. *(Wording corrected post-R6;
the original "answer never in context" phrase described the
no-teacher-forcing property, not literal context absence.)* **Criterion**: gate-EM(K=4) ≥ 0.9 on two consecutive
gates → train 2k more steps, then stop. Cap 24k = censored, labeled as
such, never "cannot". `bdh128d` may stop at 12k if clearly converged or
clearly plateaued (report which). Trainer must pass a config round-trip
test (build→save→reload→assert equality) before any run; filenames encode
`{model}_{mult}_{norm}_{mode}_{seed}`.

## 4. Pre-registered hypotheses and bars

- **H1 (learnability ceiling).** `rope-gpt` reaches criterion (gate ≥ 0.9
  at K=4) within 24k steps. If it does not, the phase halts and the recipe
  is redesigned — no BDH conclusion of any kind is drawn (C5 discipline).
  Predicted: passes (induction-head-class task).
- **H2 (BDH learnability).** At mult=32, BDH reaches K=1 criterion but
  falls short of K=4 criterion (predicted M*≈4/head with dense-ish codes ⇒
  marginal at 4). Bars: pass = gate ≥ 0.9; partial = ≥ 0.5; fail = < 0.5
  at cap with plateaued curve.
- **H3 (n-scaling).** `bdh128d` (4× N/head) exceeds `bdh32d` on eval
  capacity: K* (largest eval-K with clean EM ≥ 0.9 on held-out pairings)
  higher by ≥ 2, and EM(K=8) higher by ≥ 0.2. This is the paper's Claim-7
  direction. Flat K*(N) = the n-axis is inert at this scale (deflationary).
- **H4 (norm).** `bdh32r` (paper-faithful) does not beat `bdh32d`;
  predicted: trains less stably and content-addresses no better (the
  denominator is a stabilizing patch, not a capability loss). Reversal
  (raw ≫ denom) would be a genuine pro-paper surprise.
- **H5 (RoPE).** `bdh32d-norope` still learns content addressing (the
  quasi-static channels suffice by construction once distance is useless);
  its LM loss may degrade. If no-RoPE *fails* content addressing while
  stock BDH passes, position signal is load-bearing beyond the shortcut —
  against my prediction.
- **H6 (capacity physics).** Direct-write probe: retrieval margin vs M
  knees at M* ≈ N/a per head (a = measured active count); mult=128 knee ≥
  ~3× mult=32 knee at matched measured a; trained codes do **not** beat
  the isotropic-Gaussian null at matched (N, D, a) (deflationary
  prediction; a super-Gaussian result would vindicate sparse-positive
  packing).
- **H7 (key-sensitivity as co-primary).** Any arm claimed to
  content-address must show: argmax tracks the probed key across the
  in-context key sweep in ≥ 90% of episodes; wrong-key stored-value
  leakage ≤ 10%; counterfactual-position profile flat (BDH arms). The
  Phase-6 signature (EM high, key-sensitivity ≈ 0) is an automatic
  reclassification to "positional read, new hat".

## 5. Instruments (all committed under `results/p7/`)

Battery per checkpoint (n=200/cell unless noted, Wilson 95% CIs):
clean EM × eval-K ∈ {1,2,4,6,8} × distance bins; held-out-pairing EM;
in-context key sweep (argmax tracking); full 62-key sweep (argmax-change
fraction); wrong-key leakage; distribution scores (gold logprob, mass on
in-context values, margin over best other stored value, prior-fallback
rate); BDH state isolation (full vs reset vs nofact, position-correct, A8
identity check ≤ 1e-4 pre-gate); counterfactual position sweep;
activation-density census (x, y, gate at probe positions); eval L-sweep
1..24 with per-level ‖Δx‖. Capacity probe (B) and write-ledger surgery (C)
per P7_RESEARCH §4, surgery gated by the no-op identity test.

## 6. Stop rules and reporting

- H1 failure ⇒ halt, redesign, document (no silent recipe drift).
- No BDH arm above prior-fallback at K=1 by 12k while rope-gpt passed ⇒
  run the zero-gap K=1 positive control for that arm before interpreting;
  a control failure reclassifies to "recipe uncalibrated for this arm".
- Any single-seed or n<200 number is "pilot" and marked so.
- Every claim carries {norm}×{mult} scope tags. Censoring reported as
  censoring. All eval outputs committed; no stdout-only numbers (C6).

## 6b. Amendment F2 (2026-08-15, pre-registered before any F2 run)

H1 as designed **failed**: `ropegpt_s0` at cap 24k reached gate K=1 = 1.0
but K=4 plateaued at 0.19 for 8k steps; battery shows the K=1 solution is
query-blind (query_blind_rate 1.0, wrong-key leakage 1.0, EM ≈ 1/K at all
K) — the control learned nonce-identification, never binding. Per the §6
stop rule, the recipe is amended before any cross-architecture comparison:

- **F2.1 multi-probe episodes (training only):** probe all K facts in
  uniformly random order; every answer token carries loss (K× the
  selection supervision). Evaluation and gates remain single-probe
  (`make_episode` unchanged), so no leakage enters any reported number.
- **F2.2 K-weighting:** training K ~ {1: .1, 2: .2, 3: .3, 4: .4}.
- **F2.3 recall fraction 0.5 → 0.75** (LM scaffold retained, reduced).
- Everything else — geometry, vocab, held-out pairings, optimizer, cap,
  gates, battery — byte-identical to F1.

F1 runs already in flight are handled as follows: `bdh32d_s0` (F1)
continues to cap — its K=1 clause (can the state transport a nonce at
randomized distance at all?) is informative independent of the K=4
recipe failure, with the query-blindness caveat attached. `bdh32r_s0`
(F1, 1k steps in) is killed and its slot given to the F2 control;
raw-vs-denom (H4) will be tested under F2. H1 is re-posed for F2:
`ropegpt_f2_s0` must reach gate K=4 ≥ 0.9 within 24k; a second failure
ends the capability track for this phase and the finding becomes the
recipe result itself (with the capacity/anatomy tracks unaffected).

## 6c. Amendment F3 (2026-08-15, pre-registered before any F3 run)

F2's control also plateaued at the query-blind ceiling (K=4 ≈ 0.25 for 16k
steps; battery: query_blind_rate 0.99, wrong-key leak 1.0, stored_mass
0.797 — the model tracks the stored-nonce *set* nearly perfectly and
selects uniformly). Diagnosis of F2, owned as a design error: multi-probe
episodes admit an **elimination shortcut** — probes 2..K are answerable by
set-difference over consumed values, query-blind — so the added
supervision still rewarded a non-binding solution family. The §6b stop
rule ("second failure ends the track") is overridden by documented
judgment on the grounds that the failure has a specific identified
instrument cause; **F3 is the final capability-recipe attempt this
phase**, hard commitment, and the capacity/anatomy tracks proceed
regardless of its outcome.

- **F3.1 single probe per training episode** (elimination shortcut dead).
- **F3.2 no K=1 training episodes**: K ∈ {2,3,4} weighted {.3,.3,.4}
  (kills the emit-the-only-nonce crutch; K=1 still evaluated).
- **F3.3 distance curriculum**: gap_hi(t) = 0 for t<2k; linear 0→8 over
  2k–10k; 8 with the long tail active after 10k. At gap 0 the binding is
  the *locally cheapest* solution (adjacent-fact induction); the ramp
  then forces it to generalize over distance. Eval and gates unchanged
  (full randomized geometry throughout) — gate numbers stay comparable
  across F1/F2/F3.
- recall_frac 0.75 as in F2. Everything else byte-identical.

## 6d. Extension protocol (pre-registered before any extension run)

Per §3, cap-outs are censored, never "cannot". For censored F3 BDH arms
the following single extension is authorized: if gate_k4 at cap is > 0.3
with a rising last-6k trend, the arm gets **one warm restart** from its
final checkpoint with a fresh 24k cosine schedule (tag suffix `_x`,
labeled warm-restart in every table; steps-to-criterion reported as
24k + extension steps). No second extension. Arms ending ≤ 0.3 or flat
are reported censored-at-cap. The GPT control's cold criterion at 7.5k
stands as the acquisition-speed reference regardless of extension
outcomes.

## 7. Cost envelope (measured-rate extrapolation)

rope-gpt ≈ 40 min; gpt-trunc ≈ 20 min; bdh32 ≈ 1–2 h each; bdh128d ≈ 4–8 h;
batteries ≈ 1 h. Concurrency 2–3 jobs on the 4090. Core ≈ 12–18 GPU-h.
