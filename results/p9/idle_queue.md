# Idle-compute queue

**Purpose (coordinator, 2026-08-20).** Two lanes, deliberately separated
so the chaos continues without contaminating the evidentiary structure:

- the **main scientific line** — pre-registered, gated, verdict-bearing;
- this, the **idle-compute speculation line** — experiments not important
  enough to interrupt the main line, but interesting enough to burn
  unused silicon on.

The observation this institutionalises: the Qwen carving track existed
because a 4090 was idle, and the parameter-reduction track existed
because a 3090 was idle. Neither began with a strong expectation of
convergence, and both produced observations that changed what was worth
thinking about. Scarce compute biases toward the already-legible —
extend the hypothesis, improve the number, finish the ablation. An idle
GPU lowers the threshold for the 90 %-chance-of-nothing branch, and in
this project those have repeatedly been the useful ones.

**Budget rule:** ~10–20 % of otherwise-idle GPU-hours. No requirement
that an entry serve the current write-up. The only requirements are that
it be **cheap enough to abandon** and **weird enough that a surprising
result would change the map**.

**Every entry carries five fields, and none may be skipped:** question,
predicted outcomes (all of them, before running), maximum GPU-hours,
artifact path, kill criterion.

**Dispatch rule:** when a GPU goes idle and the main line does not need
it, run the highest-value entry that fits the remaining budget. Entries
run under `flock .gpu.lock` like everything else. **Nothing here may
pre-empt a main-line wave** — the PAR shrink wave holds the lock until it
lands, and every GPU entry below is blocked on that.

---

## FROZEN

**Q-02 is RETIRED — answered 2026-08-20**, see `Retired` below.
**Q-03, Q-04, Q-05 remain frozen** pending their own effect-derived n —
`results/p9/q0x_freeze_and_protocol.md`. The instrument is not trustworthy
enough to adjudicate the question, and no further provenance measurement
runs until the survival-style protocol exists and is committed. Q-01
(CUDA saturation threshold) stays open: it is a direct threshold probe,
not an estimate of a tail-heavy quantity.

## Open

### Q-01 — where does BF16 `sigmoid` actually saturate on the CUDA path?
- **Question.** CPU round-to-nearest puts the transition to exactly 1.0 at
  `b = 6.2344` (`ln(511) = 6.2364`). The measured incidence in E0 came
  from CUDA kernels. Does the CUDA path agree, or does a fast-math or
  fused route move it?
- **Predictions.** (a) identical to CPU, 6.2344 — most likely; (b) lower,
  if a fast approximation saturates earlier, which would *raise* the true
  annihilation rate; (c) higher, if the kernel computes in FP32 and
  rounds late — which would *lower* it.
- **Max GPU-hours.** 0.02 (seconds).
- **Artifact.** `results/p9/q01_sigmoid_cuda.json`
- **Kill criterion.** None needed; it terminates by construction.
- **Why it matters.** E0's empirical incidence is a direct measurement and
  unaffected (full frame: 39/48 layers at β = 1.0, 0.886 % above 0.99 —
  `q0x_annihilation.md`), but any *theoretical* statement about when
  saturation must occur rests on this number.

### Q-02 — counterfactual recurrence replay on the real streams
- **Question.** E0c showed on a synthetic layer that key alignment causes
  the short provenance horizon (5.4–10.1×). Does it on the real model?
- **Method.** Capture the true `(k, v, β, g)` streams once (one hooked
  forward, ~30 s), then replay the recurrence **offline on CPU** under
  counterfactual key geometries with everything else held fixed:
  observed; mean-centred; whitened; time-shuffled (marginal preserved);
  isotropic with matched norms; orthogonalised/local-frame. Recompute the
  attenuation curve for each.
- **Predictions.** (a) whitening/isotropisation lifts the median
  half-life from ~6.5 tokens to tens or hundreds → **"the learned key
  geometry closes the ledger"** becomes causal for Qwen; (b) all
  geometries give ~6 tokens → E0a/E0c's mechanism story dies immediately
  and the cause is elsewhere (β magnitude, or the decay gate after all);
  (c) partial movement → the geometry is one of several contributors and
  the decomposition is the result.
- **Max GPU-hours.** 0.1 for the capture. The replay is CPU and free.
- **Artifact.** `results/p9/q02_counterfactual_replay.{md,json}`
- **Kill criterion.** If (b), stop the alignment line entirely and say so.
- **Priority.** Highest. This is the experiment that can falsify the
  current explanation, which is why it goes first.

### Q-03 — key covariance forensics: is it really low-rank?
- **Question.** `cos² ≈ 0.23` is consistent with several different
  geometries. Which one is it? Per-layer/head covariance spectrum,
  participation ratio, mean-centred `cos²`, whitened `cos²`,
  cross-document and shuffled-token controls, and the stability of the
  dominant eigenvectors across documents and sequence positions.
- **Predictions.** (a) participation ratio in single digits and stable
  eigenvectors → a genuine low-rank architectural geometry, an
  architectural result in its own right, and the clean explanation for
  why the projector is so destructive; (b) `cos²` mostly disappears after
  mean-centring → it is a shared mean direction, not a subspace, which is
  a different and cheaper phenomenon; (c) alignment is document-specific
  and eigenvectors are unstable → it is content structure, not
  architecture.
- **Max GPU-hours.** 0.2 (capture only; analysis is CPU).
- **Artifact.** `results/p9/q03_key_spectrum.{md,json}`
- **Kill criterion.** If (b), the "four effective dimensions" reading is
  retired and replaced with "a shared mean key direction".
- **Note.** The `1/cos² ≈ 4.3` effective-dimension figure in E0a is a
  crude geometric intuition and is **not** a participation-ratio
  measurement. This entry is what would license that language.

### Q-04 — does the provenance horizon move with corpus?
- **Question.** β, `g` and key geometry are all input-dependent, and every
  number so far comes from WikiText at length 512. What do code,
  multilingual text, and repetitive/structured text do to the horizon?
- **Predictions.** (a) horizon roughly invariant → it is an architectural
  constant and the scope caveat can be narrowed; (b) code or repetitive
  text moves it substantially → every current number is corpus-scoped and
  must be restated.
- **Max GPU-hours.** 0.3.
- **Artifact.** `results/p9/q04_corpus_sensitivity.{md,json}`
- **Kill criterion.** None; both outcomes are reportable.

### Q-05 — the same profile on a non-delta linear-attention model
- **Question.** Everything measured so far is one architecture. Does a
  gated-decay-only model (no delta projector) show the long horizon the
  algebra predicts?
- **Predictions.** (a) horizon much longer, matching its decay gate →
  strong external validity for the whole mechanism; (b) also short →
  something other than the projector is closing the ledger, and E0c's
  synthetic result does not transfer.
- **Max GPU-hours.** 1.0 (model acquisition dominates).
- **Artifact.** `results/p9/q05_cross_architecture.{md,json}`
- **Kill criterion.** Abandon if no suitable small checkpoint runs on the
  existing stack within the budget.

---

## Retired

### Q-02 — counterfactual recurrence replay — **ANSWERED 2026-08-20**
**Outcome: (c) partial contributor.** *(The "strong depth gradient" this
line originally claimed is WITHDRAWN — near-circular, Spearman −0.109,
perm-p 0.48. Full frame: important on 43 of 48 GDN layers, unresolved on 5
that are NOT depth-ordered. The four-layer numbers below are superseded by
`q0x_geometry.md` §13.)*
Removing the learned key geometry is *important* (CI wholly above 2.0) on
layers 28 and 57 — **3.18x [3.04, 3.35]** and **9.04x [8.02, 10.41]** —
and *unresolved* on layers 0 and 1, which land on the 2.0 bar at 1.99x and
2.00x. It is *small* nowhere. Prediction (b), the outcome that would have
killed the alignment line outright, is excluded on every layer.

The first attempt at this entry (n = 24, concatenated documents, censored
observations imputed at the window edge) could not have answered it: the
null interval on the ratio at that n is [0.51, 2.29] at the live tau=384
([0.47, 2.55] at the withdrawn tau=512). The answer above
comes from the rebuilt instrument at n = 6720 over 35 document clusters.

**Verdicts hold at the 0.5 threshold only** — three of four layers change
verdict at 0.25 or 0.75, and that sweep is the live follow-up.
Artifacts: `results/p9/q0x_geometry.{md,json}`, `p9/q0x_capture.py`,
`p9/q0x_geometry.py`, `p9/q0x_survival.py`.

---

## Explicitly NOT queued

**Networking the machines into a tightly coupled cluster.** The work is
embarrassingly parallel; tight coupling buys little and creates a new
failure domain. The boring architecture is the right one: immutable job
bundle + checkpoint/input hashes → node-local process → heartbeat/result
in a small store → artifacts to object storage → node disappears. The
scheduler should know `4090-A` is idle; it should not require `4090-A` to
know `3090-B` exists. A switch failure should not mean "why is the entire
lab offline?"
