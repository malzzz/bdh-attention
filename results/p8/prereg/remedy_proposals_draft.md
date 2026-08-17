# Remedy proposals draft — U / FF / PAR recipe iteration 3 (vg3)

**STATUS: DRAFT — NOT PRE-REGISTRATION. Nothing here is binding until it is
reviewed by Mallory and lands as an append-only `task_designs.md` amendment
through the coordinator. No spec is manifested, no generator is edited, and
no GPU minute is spent on any of this until then.**

2026-08-17, coordinator synthesis of the overnight 12-agent design panel
(6 independent designers, 2 per family with opposing lenses; 6 adversarial
critics). Full designs and critiques:
`results/p8/design_review/remedy_panel_20260817.json`. Panel outcome: 6/6
designs verdicted **repairable**, 0 fatal flaws; every recommendation below
is the designer's core with its critic's repairs folded in. Trigger:
`results/p8/vg2_verdict.md` (U budget closed, FF lane fix insufficient).

**Provenance rule for this document**: several numbers below were measured
CPU-side by panel agents during the design round. They are cited as
*(panel, uncommitted)* and have NO standing until re-taken from a committed
bench script — the critics caught designer numbers drifting under
reproduction (e.g. stage-4 median distance 52 vs 56), which is the
packed-U lesson applying to the panel itself. Every such number is listed
in its family's pre-launch obligations.

---

## 1. U — new diagnosis: the control never formed keyed retrieval at all

The panel's central U finding *(panel, uncommitted)*: the vg1/vg2 plateau
triple (back-half means ~0.39 / ~0.26 / ~0.27) sits within noise of the
**key-blind recency-weighted sampler over in-episode value tokens**
(0.370 / 0.284 / 0.273 on the frozen seed-898 pool) and misses every keyed
readout by ≥0.3 on some split. The trendless ±0.1 oscillation is eval
sampling noise (±2SE at n=129 ≈ 0.086): the control is *converged in
distribution*, not slowly learning. Budget and density were levers on how
much signal reaches a basin that is a local optimum of the expected loss —
which is why both closed without effect.

**Instrument caveat discovered by both U critics, binding on ALL future U
reads**: the keyed-lookback-w3 readout scores **1.000 / 1.000 / 1.000 on
the frozen seed-898 primary cell** — the primary cell alone cannot
distinguish a 3-fact-window circuit from true keyed selection. Any future
U pass must have its checkpoint scored on the load-sweep cells
(899/900/901, 908/918; eval-only, cheap) before the pass licenses
anything.

### Recommended design: merged diagnostic ladder (vg3u, 6 rows + 1 local oracle)

Merge of U-diagnosis-first (the ladder + decision matrix) and U-lever-first
(the curriculum rung's staged-geometry design, which has the measured stage
tables and shortcut stage-invariance checks):

1. **u_overfit oracle** — 512 fixed episodes, answer-only supervision, 4k
   steps, ~10 min on the local 4090: separates "capacity cannot represent
   the map" from "optimization never finds it".
2. **u_diag_base_s2** — third independent 48k umix seed, checkpoint
   retained and fed to the basin-decomposition instrument (per-episode EM
   split over readout signatures).
3. **u_diag_evaldist_s0** — train on the eval-cell law (O-dist): is the
   D6 train/eval distribution gap itself the blocker?
4. **u_diag_dense_s0** — multiprobe density oracle, **repaired per critic:
   B=16** (~3.1× density, avoiding the B=64 large-batch LR confound), and
   the probe-order spec fixed (strict-subset probing so probe 1's
   distribution matches eval exactly).
5. **u_diag_curr_s0** — curriculum rung, using **U-lever-first's staged
   geometry ramp** (stage-0 gap0/no-tail/target-120 → frozen distribution
   by 24k; endpoint = the binding D3 law; eval pools byte-identical;
   shortcut family measured stage-invariant *(panel, uncommitted)*).
6. **u_diag_mix_s0** — frozen production `mix` vector, zero new machinery:
   the first-ever production-lane control observation; read gate_u_*
   conditional on gate_k4.

Not adopted: lever-first's B=32 hedge pair (the multiprobe row carries the
economics axis; one lever per row), and R3 multi-probe *as a remedy* (stays
closed on the program's own shortcut record — rev_residue R3 BLOCKER; the
dense row uses it only as a diagnostic oracle with the elimination-shortcut
guard).

Repairs folded in from the critics: the w3-lookback row goes into the
committed readout panel and the primary-cell degeneracy is stated in the
amendment; oracle rows train to cap with criterion logged-not-stopping (or
criterion armed only after final-stage entry) so the waiting-time lesson
isn't violated by early stopping; any fired oracle's checkpoint is scored
on the load-sweep cells before its remedy amendment is licensed; branch
triggers are conjunction-aware (latest ≥0.55 AND retain ≥0.45 — the
chain-latest shortcut signature latest-up/retain-floor is pre-classified as
shortcut adoption, not progress).

Pre-launch obligations (all CPU except the B-smoke, all committed before
the amendment): `results/p8/bench/u_plateau_readouts.{py,txt}` with the
FULL closed-form family (uniform-value, emit-latest, emit-first,
emit-2nd-latest, chain-latest, recency-sampler, **keyed-lookback w∈{1,2,3}**)
on the frozen primary cell AND the staged-geometry tables re-measured from
the committed script; eval-pool byte-identity sha (Amendment-2 procedure);
GOLDEN_MIX_SEED17/23 green (mix never calls set_u_stage); answers/step
re-measured per config via the ff_severing_survival.py pattern; multiprobe
max ep_len ≤ 511 over ≥100k draws; loss-normalization audit note
(train.py:748 means-over-supervised-tokens, so "3.31% of supervised
tokens" is not the operative currency); harness + test_tasks green.

Cost: ~5 cloud rows ≈ $1.8 + one 10-min local oracle.

---

## 2. FF — new diagnosis: the floor IS the answer marginal, and `<unset>` is uncopyable

The panel's central FF finding *(panel, uncommitted; one number already
matches the committed record)*: the gate cell's answer marginal has a mass
point of exactly **79/256 = 0.30859 on `<unset>`** — bit-exact the plateau
of all six vg1/vg2 FF runs. And `<unset>` is **context-absent** (the token
never appears in the episode body), so the copy/induction acquisition route
— the only route this control has ever demonstrated — cannot produce it;
its natural ceiling is the copyable-answer share 0.691. The constant
answer is a *reinforced partial solution*, not starvation: severing and
density fixes couldn't touch it, which is exactly what vg2 measured.

### Recommended design: combined wave, both levers priced (vg3ff, 7 rows)

Run the two designs together — economics is the prereg-named lever and
must be closed by measurement, not argument; task-structure targets the
actual mechanism:

- **ffmix90 2×2** (FF-mixture-economics): `MIX_FRACS["ffmix90"] =
  (0, 0, 0.90, 0.10)` × {B=16, B=64}, 2 gpt seeds each = 4 rows. The
  design's own arithmetic *(panel, uncommitted)* predicts the vector-only
  pair re-censors (+4% answers/step; the real effect is ~2.5× less LM
  gradient competition) — kept because two $0.35 rows close the named
  lever honestly. The B=64 pair is the true economics ceiling (4.2× FF
  episode volume). Repairs: replace the false "R2 kills bounded lookback"
  claim with the computed FF readout-ceiling table (w-command lookback
  0.430/0.527/0.645 at w=1/2/3); pre-state the lr/optimization-scale
  confound on BOTH branches (pass and null); LM fraction never 0 (the
  measured `Streamer._refill` hang); contrasts-only licensing — a
  family-pure pass licenses frozen-mix cells ONLY via the conditional
  bridge row (gptrope-on-mix gate_ff curve).
- **ffcur pair** (FF-task-structure): flips_hi curriculum — S1 trains
  where answers are copyable, ramping `<unset>` rate to the binding D8 law
  — 2 gpt seeds. Repairs: stage cuts recalibrated to ~20k/28k (the
  designer's 10k/16k gave only ~152k supervised answers by S1-end vs the
  ~289k umix first-movement precedent), with the re-cut branch made
  primary and its trigger pre-stated as trajectory shape
  (rising-but-below-0.45 at S1-end → re-cut; flat-at-floor → lever
  closes); the confounded S1-end diagnostic (first-SET scores 0.316 vs
  floor 0.309 — unreadable at 2 episodes' separation) replaced by the
  answer-type audit split (value-EM vs `<unset>`-EM), which also gives the
  genuinely new diagnostic state "retrieval formed, erase rule didn't".
- **1 shared bdh pilot** on ffcur (recipe plumbing, no bar).

The explicit-erase (EE) rescue configs are **deferred to iteration 4**,
launched only on the pre-stated S3-shock signature (climbs during S1/S2,
recaptured at full `<unset>` rate) — EE pools are a new distribution and
carry their own SH-audit obligation; no need to pay that until the
curriculum answers.

Joint reading, pre-stated: economics-censors + curriculum-passes → the
constant-answer basin is the mechanism, ffcur becomes the FF recipe;
both-pass → cheapest recipe wins for 8B; both-censor → EE iteration (and
FF's failure collapses onto U's open diagnosis — one shared cause,
handled in the U ladder). Any 1/2 split → §8 third-seed adjudication.

Pre-launch obligations: commit
`results/p8/bench/ff_task_structure.{py,txt}` (answer-marginal
composition, closed-form readout table incl. the w-command-lookback family
and where it crosses bar) and
`results/p8/bench/ff_mixture_economics.{py,txt}` (exact MixedStreamer
replay for (ffmix, ffmix90) × (B=16, B=64): aligned-step share,
answers/step, surviving LM tokens); frozen-pool byte-identity sha
(980–989); golden-stream hashes unchanged (new recipe name, no retirement);
B=64 300-step GPU smoke incl. save_full under `.gpu.lock`;
spec_parse_check dry-run; harness green.

Cost: ~7 rows ≈ $2.6 (B=64 rows priced 2× pending first-row wall).

---

## 3. PAR — new diagnosis: saddle oscillation, and the BDH pilot was RECAPTURED

The panel's central PAR finding *(panel, uncommitted, computed from the
committed vg1 jsonls)*: the gpt control's constant-parity sign flips 33
times across gpt_s0's 97 gate reads — a saddle oscillation between the two
constant basins, never counting. And the BDH pilot did not merely "show a
small-k signal": it **acquired genuine counting late (pair-min{7,8}
0.949–0.973 for 6 consecutive gates, steps 45000–47500) and was then
recaptured by the constant attractor in the final 500 steps** (k8 0.973 →
0.59). The PAR problem is basin escape AND basin retention.

### Recommended design: buy the head-to-head (vg3par, 5 rows)

The two designs disagree mechanistically in a way argument cannot settle:
the k-curriculum's end state IS the distribution under which recapture was
measured (and its early stages *strengthen* the constant refuge:
constant-even scores 2/3 at k_hi=2), while the running-parity design (RP)
makes small effective counts permanent and the constant refuge 0.5 by
construction — but halves terminal-law exposure (12 → 6 answers/step, its
critic's finding, now stated). The RP critic priced the comparison at ~$2:
**run both, 2 gpt seeds each, plus 1 shared bdh pilot** (no bar), §8
adjudicators conditional.

- **k-curriculum arm** (2 rows), with its critic's repairs: extended
  stage-window shortcut table (adds bounded suffix windows w∈{96,192,288}
  and fitted position classifiers; the warm-stage family max restates to
  ~0.5x); the false CRITICAL_ARGS-catches-resume claim fixed (add
  `par_curriculum` to the real check_cfg comparison and test it); the
  nonexistent "LM packed survival" measurement dropped (ParStreamer has no
  packed lane); a resume-exactness test that actually crosses a phase
  boundary; stale trainer/docstring text corrected.
- **RP arm** (2 rows), with the **repaired law** (its committed version,
  from the critique): p ~ U{112..383}; prefix-scaled band (last marker
  ~U{p−96, p−1}, remaining markers uniform below — D9 decorrelation
  carried into the running half, Bayes(p,gap) killed at 0.498);
  c|even ~ U{2..16}, c|odd ~ U{1..15} (presence dead at 0.500); every
  audit-family member ≤0.510, out-of-family spacing-Bayes residual
  (0.557) reported beside the terminal law's own 0.588 as a matched-refuge
  statement; `gate_par_run` MANDATORY with pre-stated thresholds
  (HIGH ≥0.9 / LOW ≤0.6, middle → raise-running_frac branch);
  `--par-unary` × running_frac refused.
- **1 shared bdh pilot** (curriculum arm — the recapture dynamics observed
  in vg1 make its trajectory the more informative plumbing smoke; no bar,
  no capability read).

Eval pools byte-identical in both arms; criterion (gate_par on the
unchanged terminal cells) untouched; both stream goldens preserved at
defaults. Joint reading pre-stated in the amendment: whichever arm's
controls go 2/2 becomes the PAR recipe; both 2/2 → cheaper machinery wins
(RP: no schedule state); both 0/2 with gate_par_run HIGH → count-resolution
ceiling → shrink task scale (k_hi 16→8, cells {3,4,7,8}); both 0/2 with
LOW → escalate within the losing mechanisms per each arm's pre-stated
branch. The U lesson binds: budget is not a PAR branch.

Pre-launch obligations: stage-window shortcut table (curriculum) and
`par_rp_shortcuts.txt` (RP, launch-blocking above 0.55) committed;
byte-identity shas both arms; ParStreamer goldens (running_frac=0
bit-exact; new golden at 0.5); running-law self-test (per-octile parity
balance, corr(c,p)=0, ep_len 390); answers/step measured (expect ~12,
1.000 survival — and the RP terminal-halving stated); seed-collision
assert (1177); harness green.

Cost: 5 rows ≈ $1.8.

---

## 4. Cross-cutting

- **Total wave**: ~17 cloud rows + 1 local oracle ≈ **$6–7, one overnight
  Vast wave** (or U first if sequencing is preferred — U's ladder is the
  one whose outcome re-ranks other families' readings, since FF's
  both-censor branch collapses onto U's diagnosis).
- **Amendment order**: three separate task_designs amendments (one per
  family), each carrying its bench files, filed only after Mallory review
  of this draft; specs manifested only after harness + byte-identity
  gates pass.
- **The H1-form rule is untouched**: every row above is control
  calibration; no BDH capability read exists anywhere in this wave except
  the no-bar plumbing pilots.
- **Panel process note**: the adversarial round earned its cost — it
  found one instrument degeneracy (U primary cell vs w3-lookback), one
  self-blocking law (RP's original running law failed its own audit at
  0.556/0.572 and was repaired in-round), and several designer numbers
  that drifted under reproduction. All three families' remedies now rest
  on measured mechanisms rather than the next-cheapest guess.

## 5. Decisions queued for Mallory

1. Approve/modify the three family designs above (or reorder: U-first
   sequencing vs one combined wave).
2. U: confirm dropping the B=32 hedge pair (multiprobe row carries
   economics) — the panel splits on this.
3. FF: confirm deferring explicit-erase to iteration 4.
4. PAR: confirm buying the head-to-head vs picking one arm on argument
   (coordinator recommends buying it).
5. Unrelated queue, still open: 8E.2 monosemanticity battery scheduling
   (ckpt_m128_i1/i2.pt ready); Vast anchor-bench record (referee F6)
   before the next production wave; C-ii binding probe build.
