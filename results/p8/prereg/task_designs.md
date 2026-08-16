# P8 pre-registration: U / FF / PAR task designs, eval cells, and bars (package T3 — BINDING)

**Date**: 2026-08-16 · **Status**: BINDING for every Phase-8 mixture and PAR
arm. This file binds into the pre-registration everything package T1
implemented (`p7/data_tasks.py`, commit `28b9af0`; draft index
`tasks_t1_decisions.md`, which this file supersedes as draft) and everything
package T2 gated (`p7/gates.py` + trainer wiring, commit `6ffb98f`; prereg
`gate_families.md`), plus the task-validity-gate protocol of P8_DESIGN §2.1
and its run spec `p8ops/specs/validity_gates.json`. Nothing here overrides
P8_DESIGN; every place T1/T2/T3 diverged from the §4 text is listed in §6
with which document governs. Amendments append-only below the last line.

Driving referee findings: rev_residue R2/R3/R5/R6/R13/R15, rev_theory
T4/T5/T10/T15/T22 (files under `results/p8/design_review/`).

---

## 1. Vocabulary: V3.1 and the comparability rule (R24)

**VocabV3.1** = VocabV3 + append-only tokens, order frozen:
`<set> <reset> <unset> <mark> <ref> parity even odd` (V3 size 573 → V3.1
size 581). Ids `0..572` are identical to V3, so V3 checkpoint embedding rows
are prefix-compatible and REC/LM episodes encode byte-identically under
either vocab (asserted in `p7/test_tasks.py`). **All Phase-8 mixture and PAR
arms build the model at `vocab_size = 581`.** Comparability rule (R24, as
already applied to VocabV4 in §2.6 of P8_DESIGN): no cross-vocab number is
quoted against P7 runs; V3.1 arms are compared only to V3.1 arms. The P7
runs remain the labeled pure-REC reference row of §2 (M5) and never enter a
cross-arm test — the loss-mask fix (loss_mask.md) already forced that
demotion independently.

## 2. Episode grammars: the T1 decisions, adopted verbatim (D1–D11)

The following is the decision block of the `p7/data_tasks.py` module
docstring at `28b9af0`, quoted verbatim and **adopted as binding** — the
code is the normative implementation of each clause:

> D1. Rebinds reuse the SAME fact template as the initial bind ("the
>     word for K is V .") — no lexical update cue: the erase decision
>     in delta arms must be content-based (erasure-by-lookalike), and
>     "another fact/rebind" stays surface-symmetric for the R2
>     decorrelation cells.
> D2. U probe: rebound key w.p. 1/2, else uniform over distractors
>     (== the prereg's {rebound, distractor} coin at K=2). probe_kind
>     "latest"/"retain" is the T4 endpoint split.
> D3. Length constancy: fixed token target U_TARGET=300 (=FF_TARGET);
>     the probe-side final gap is drawn with the P7 stage-8 rule
>     (uniform 0..8 filler sentences, 25% long tail 8..30) IDENTICALLY
>     across cells, then interior gaps are budget-filled to the target.
>     No length-rejection resampling exists (R13's bias removed by
>     construction); long-tail episodes may exceed the target (bounded
>     <=460 for U), identically across R up to a few tokens of
>     truncation asymmetry.
> D4. U/FF value draws filter each key's candidate nonces by the
>     held_out predicate directly (train: non-held-out only, eval: held
>     out only) instead of P7's episode-level rejection loop — exact
>     exclusion, zero resampling. All values distinct within episode.
> D5. U/FF geometry is FIXED at the hardest stage (gap_hi=8,
>     long_tail=True); the F3 curriculum (set_stage) applies to the REC
>     component of the mixture only.
> D6. U training draws K ~ F3_K_WEIGHTS {2,3,4}, R ~ uniform{1..4},
>     straddle at rate 0.15 (so the straddle structure is
>     in-distribution for the T5 eval cell); eval cells fix (K, R)
>     explicitly, primary cell K=2 R=1 (R5).
> D7. Straddle: the FIRST distractor's fact appears once before the
>     first rebind and is restated (same pairing) after the last
>     rebind. Straddle retain-probes probe the straddled key; straddle
>     eval cells use force_post=None (the restate already decorrelates
>     latest-probes; realized post_writes metadata splits the cell).
> D8. FF semantics: register's first command is SET k v; later commands
>     per register are 50/50 SET-with-fresh-nonce / RESET; commands are
>     "<set> k v ." / "<reset> k ."; probe reuses the P7 probe
>     templates; answer = current value nonce, or "<unset>" if the last
>     command was RESET. Held-out discipline binds every SET pairing
>     (RESET carries no pairing). Training draws R ~ uniform{3..6},
>     per-register command count ~ uniform{1..3}; eval fixes R (<=12).
> D9. PAR: body length fixed at 384 tokens (192 content + 192 <ref> in
>     the unary variant); k ~ uniform{0..k_hi} at train (k=0 counts,
>     parity even); last marker at a content position uniform in the
>     fixed band [Lc-96, Lc-1] independent of k, remaining k-1 markers
>     uniform below it; markers OVERWRITE filler tokens; probe
>     "parity ? answer :", answer token "even"/"odd".
> D10. PAR stream mixes PAR rows 0.75 / LM rows 0.25 (phase convention
>     applied to the separate family), all episode-aligned.
> D11. Mixture proportions are per-EPISODE-DRAW (the P7 recall_frac
>     convention); MixedStreamer.counts exposes realized draws. U rows
>     queue up during packed refills and emit as an aligned batch
>     whenever B are available, so realized proportions equal the draw
>     fractions exactly.

Binding per-generator clauses (from the T1 function docstrings, same
commit): U — "*ONE probe (R3)* … *force_post: True -> >=1 value write after
the probed key's final binding (R2 decorrelation cell)* … *straddle requires
force_post=None (D7)*"; FF — "*R registers, interleaved … ONE probe uniform
over registers* … *Command->probe distance randomized by interleaving + gap
draws (R2)*"; PAR — "*the LAST marker's content position ~ uniform over the
fixed band [Lc-96, Lc-1] independent of k … so k is decorrelated from both
length and last-marker position by construction (self-tested)*"; the
severing/alignment split — "*packed windows (with the O2 severing mask) stay
the default for REC/FF/LM; U and PAR train EPISODE-ALIGNED — one episode per
row, right-padded, pos0=0*" (loss_mask.md §4 assigns this half of the O2
remedy here).

**Measured invariants carried as binding evidence** (`p7/test_tasks.py` at
`28b9af0`): REC byte-identity to the pre-refactor streamer (sha256 golden,
recipes f1/f3); single supervised token per U/FF row (R3); held-out property
tests over every pairing class — current, superseded, distractor, FF SET
(R6); `force_post` semantics + the ≥1/3 realized post-final-write floor
(R2); PAR k-reconstruction, band property, |corr(k, last_marker_pos)| < 0.1
over 2000 episodes, exact length constancy (R15/T22); U length constancy
|Δmean| < 12 tokens between (K=2,R=1) and (K=4,R=4) (R13).

## 3. Mixtures (numbers, and the freeze rule)

- **`--recipe mix`** (every 8B arm, one joint run per arm per seed —
  "Reading A", O4): per-episode-draw fractions **REC .375 / U .1875 /
  FF .1875 / LM .25** (= P8_DESIGN §4's recall 0.75 split REC:U:FF = 2:1:1
  + LM 0.25, D11). F3 curriculum on REC only (D5); U rows episode-aligned,
  REC/FF/LM packed under the O2 severing mask; straddle_frac 0.15 (D6).
- **`--data par`** (separate run family): PAR .75 / LM .25, all
  episode-aligned; train `--par-k-hi 16`; `--par-unary` is the T22 rescue
  arm on its own distribution.
- **Family-pure validity mixtures** (NEW, bound here; used ONLY by the §8
  validity gates): **`--recipe umix`** = U .75 / LM .25 (U rows
  episode-aligned, LM packed under the severing mask) and **`--recipe
  ffmix`** = FF .75 / LM .25 (both packed), per-episode draws, same D5
  fixed-hardest geometry, same training draw laws as in mix (D6/D8),
  vocab 581. These are the PAR convention (D10) applied to U and FF. CLI
  and streamer wiring have **no landed owner** — obligation row in
  `pre_launch_obligations.md` (T3 amendment); must land before
  `validity_gates.json` is manifested.
- **Freeze rule** (P8_DESIGN §4: "provisional until the task-validity gates
  run, frozen before 8B"): the numbers above freeze when the §8 validity
  gates are scored; any later change is an append-only amendment here plus
  a validity-gate re-run for the changed family.

## 4. Eval cells, endpoints, and bars

Common to every cell: n = 256 episodes, pool `heldout` with **every**
pairing held out (R6 — current, superseded, distractor, FF SET), hardest
stage geometry (D5), Wilson 95% CI per proportion; a bar is met only if
the CI excludes it (§2.4/M6). Cell verdict = median over seeds; seeds
failing REC acquisition are excluded from capability cells with the count
reported (M6). **Every family reports its endpoint as a slope over its
load axis, not a point** (T15/Route-0 discipline): U → rebind count R,
FF → register count R, PAR → k. Slopes with bootstrap CIs; falsification
attaches only to the §4-starred A cells after the §2.4 replication rule.

**Conjunctive bar template** (R2 fix a, R20): a capability cell passes iff
**EM ≥ 0.9** (CI excluding 0.9) AND **query-blind rate ≤ 0.05** AND
**leakage not above the family's control** — where:

- *query-blind* (P7 battery form): re-run each episode with the probe key
  swapped to a different in-episode key (U: the other of rebound/distractor
  class; FF: another register), all other tokens unchanged; rate = fraction
  with unchanged argmax prediction. PAR instantiates this term structurally
  (below).
- *leakage-vs-control* (R20): per-family leak rates (below) reported with
  Wilson 95% CIs next to the same cell measured on the family's gptrope
  validity-control checkpoint at its criterion; the term passes iff the
  arm's leak CI lies below or overlaps the control's CI (never an absolute
  bar).
- Standing battery riders (§2.5): isolation (full/reset/nofact) and the
  counterfactual-position sweep (R21) run on every capability checkpoint
  for U and FF cells; position sweep is n/a for PAR (the band draw is the
  position control by construction).

### 4.1 U (update/rebind)

Eval seed formula `777 + 100 + 10K + R` (straddle pools `777 + 150 + 10K +
R`; bands verified disjoint: plain ≤ 921, straddle 948–971, FF 980–989,
PAR ≥ 1077). Every cell is generated by
`u_eval_episodes(seed, K, R, n=256, decor_frac=0.5)` and split on realized
metadata (T4/R2):

| cell | seed | role |
|---|---|---|
| **K=2, R=1** | 898 | **primary** (R5 capacity-matched: 3 write-sets < M*=4) — the prime claim rests here |
| K=2, R∈{2,3,4} | 899/900/901 | load sweep — the Route-0 slope axis (predicted: negative slope B0, ~zero B1a/B1b, ~zero B3 on gated addresses) |
| K∈{3,4}, R=1 | 908/918 | K-axis secondary |
| straddle, K=2, R∈{1,4} | 948/951 | T5 variant: distractor evidence straddles the update block; `force_post=None`, retain-probes probe the straddled key (D7) |

Endpoints, each reported separately per cell (T4):

- **U_latest** = EM on `probe_kind == "latest"` episodes (~129/256 at the
  frozen primary seed); **U_retain** = EM on retain episodes (~127/256);
  **U_decor** = EM on latest ∧ realized `post_writes ≥ 1` (83/256 at the
  frozen seed) — the R2 cell, **held to the same conjunctive bar as
  U_latest**, reported separately. The decor split is reported on every
  non-straddle cell (free — realized metadata).
- **Primary metric is state-space** (rev_theory T1): the read-mixture
  projection ratio onto dir(new value) vs dir(old value) at the probe
  position (`ledger.py` instrument), per-episode
  proj_new/(proj_new+proj_old), cell statistic = median. Its bar is
  **provisional** (no calibrating precedent — M12): pilot-calibrated on one
  existing P7 checkpoint plus the first gptrope validity checkpoint, then
  frozen by append-only amendment here before any 8B U cell is scored. EM
  is the secondary/behavioral endpoint with the bars above.
- Leak keys: `leak_superseded` (latest-probe prediction ∈ probed key's
  earlier values — the failed-update signature) and `leak_wrongkey`
  (prediction ∈ another in-episode key's values). Both reported vs control
  per the template.
- Retention prediction discipline (T5): B1a/B3 U_retain predictions are
  stated as functions of the measured code overlap ⟨q_A, q_D⟩, which is
  logged per arm (kernel/certificate packages own the probe); no absolute
  retention contrast bar exists.
- Capacity controls (R5): `capacity.py` load curve at the U write burden
  committed **before any U-training arm launches** (obligation row), and
  one mult-128 B0 U arm as the width control (§4 of P8_DESIGN).

### 4.2 FF (multi-flip-flop)

Eval seed formula `777 + 200 + R`; cells generated by
`ff_eval_episodes(seed, R, n=256)`.

| cell | seeds | role |
|---|---|---|
| R=6 | 983 | gate cell (hardest trained load, D8) |
| R ∈ {3,4,6,8,10,12} | 980/981/983/985/987/989 | register-count sweep — the T10 discriminating axis; 8 = n_head is the B3s capacity boundary; R ∈ {8,10,12} are the beyond-training extrapolation cells (train draws R ~ U{3..6}) |

Endpoints: EM per cell under the conjunctive template; slope vs R is the
load endpoint. EM additionally reported split by answer type (value vs
`<unset>`) as an audit key, no separate bar. Leak keys: `leak_otherreg`
(prediction ∈ another register's current value) and `leak_stale`
(prediction ∈ a superseded SET value of the probed register). The §4
matrix's starred B1a/B3 FF cells are scored on this sweep with the beyond-
n_head cells load-bearing for B3-diagonal vs B3s (T10).

### 4.3 PAR (marker parity)

Eval seed formula `777 + 300 + k`; cells generated by
`par_eval_episodes(seed, k, n=256)`; same cells with `unary_ref=True` for
the T22 rescue arm (gated on its own distribution via `--par-unary`).

- **Curve cells: adjacent-parity pairs** {0,1}, {3,4}, {7,8}, {15,16},
  {23,24}, {31,32}, {47,48}, {63,64} (train range ≤ 16; extrapolation past
  it; ≤ 64 = `PAR_EVAL_K_MAX`). Pair statistic = **pair-min EM** (min over
  the two members) — the T2 smoke lesson generalized from the gate to the
  battery: any parity-constant readout is capped at pair-min 0
  (`results/p8/bench/smoke_t2_mix.txt`).
- **Criterion (M11/T22), a curve, never a point**: pair-min EM ≥ 0.9 (CI
  excluding 0.9) at every pair with k ≤ 32, AND pair-min EM above the
  **positional-readout ceiling** at every pair through k = 64.
- **Positional-readout ceiling** (R15's length-parity control, bound here
  in computed form — divergence §6.5): for each pair, the max pair-min EM
  over the closed-form readout family {constant-even, constant-odd,
  parity(episode length), parity(last-marker body position)}, evaluated on
  the same episode pools. Under D9 geometry episode length is exactly
  constant and |corr(k, last_marker_pos)| < 0.1 (self-tested), so the
  ceiling ≈ chance; it is computed and committed with every PAR analysis
  rather than assumed.
- **Blindness term, PAR instantiation**: the pair-min structure is the
  population-level blindness kill (a count-blind or query-blind readout
  scores pair-min 0); additionally a per-episode **single-marker-flip
  counterfactual** (insert one `<mark>` in the band → prediction must
  flip) is reported at the {31,32} pair, n=256 — reported, not gating.
  Leakage keys are n/a (binary answer set) — stated, not silently dropped.
- **State-level parity probe** (T22): linear/logistic readout of parity
  from the state at the probe position, alongside EM; bar provisional,
  pilot-calibrated (M12) on the first acquired PAR checkpoint, then frozen
  by amendment. Instrument owned by the battery/eval package.
- Seeds per §4 of P8_DESIGN: 5 on B0 and B1b, 2 on other arms; the
  length-parity ceiling is computed for every reported cell.

## 5. Gate keys, criterion conjunctions, and gate seeds (T2, restated binding)

The `gate_families.md` pre-registration is incorporated whole (fixed-pad-512
compiled GateRunner template, **bf16 phase-wide** per `gate_dtype.md`,
`--gate-n 256`, gate numerics frozen mid-phase). The frozen table:

| family | seed formula | gate cell | realized seed |
|---|---|---|---|
| REC | 777 + K | K ∈ {1, 4}, hardest stage | 778 / 781 |
| U | 777 + 100 + 10K + R | K=2, R=1, decor_frac 0.5 | 898 |
| FF | 777 + 200 + R | R=6 | 983 |
| PAR | 777 + 300 + k | adjacent-parity pairs of k_hi (16 → 7,8,15,16) | 1084..1093 |

Stopping conjunctions (`p7/gates.py::criterion_keys`, all keys ≥ 0.9 twice
consecutively → +2k consolidation; every family in the run's mixture logged
every gate regardless — O3):

| run family | conjunction |
|---|---|
| episodes f1/f2/f3 | `gate_k4` (P7 verbatim) |
| episodes mix | `gate_k4` AND `gate_u_latest` |
| data par | `gate_par` (min over train-k pair cells) |
| **umix** (NEW, §8 validity gates only) | `gate_u_latest` AND `gate_u_retain` AND `gate_u_decor` |
| **ffmix** (NEW, §8 validity gates only) | `gate_ff` |
| data bytes | none (trains to cap) |

The umix/ffmix rows bind the criterion for the to-be-landed recipes: for a
validity control the stopping event IS the validity event (the full family
bar), so `censored=True` at cap is itself the family's verdict input. Logged
keys per run: umix logs `gate_u_latest/retain/decor`; ffmix logs `gate_ff`;
REC keys are not logged there (REC is not in those mixtures — O3's rule is
scoped to families present).

## 6. Divergence ledger (T1/T2/T3 vs P8_DESIGN §4 — which governs)

1. **FF absent from the mix stopping rule** (§2.8/O3 read naively vs T2):
   §4's matrix predicts B0/B2 fail multi-FF architecturally, so an FF
   criterion term would censor every baseline run at cap by design.
   `gate_families.md` **governs**: FF is logged every gate, scored from
   curves and checkpoint sweeps, never a stopping term in mix runs. (In
   ffmix validity runs FF IS the stopping term — the control is supposed
   to clear it.)
2. **Length constancy mechanism** (§4 "trimming gap draws" vs D3
   budget-fill): D3 **governs** — same goal (R13's conditioning bias
   removed), achieved with zero resampling by construction; measured
   |Δmean| < 12 tokens across the extreme cells.
3. **Decor fraction** (§4 "≥ 1/3 of eval episodes" vs T2 `decor_frac=0.5`
   with realized-metadata split): T2 **governs** — half the pool
   force-posts (≥ the 1/3 floor), the cell is defined by realized
   `post_writes ≥ 1` (83/256 at the frozen primary seed), and D1 keeps the
   post-write surface-identical to any other fact write.
4. **PAR stopping vs capability bar** (T2 trained-range pair cells vs M11
   full curve): both live — T2 **governs stopping** (trained range only),
   §4/M11 **governs the capability claim** (§4.3 curve criterion incl.
   extrapolation cells). A criterion stop is never a capability verdict.
5. **Length-parity control** (§4 "control arm" vs §4.3's computed
   ceiling): T3 **binds the computed form** — under D9 the episode length
   is exactly constant, so a *trained* length-only arm is degenerate; the
   closed-form readout ceiling reports "what a length-only readout
   achieves" (R15's requirement) exactly and upper-bounds any trained
   variant. Function preserved, mechanism changed, stated here.
6. **Distractor retention measurement** (§4 offered "state snapshots or
   separate episodes"): D2 **binds the separate-episodes option** (retain
   probes are their own single-probe episodes via the probe coin); state
   snapshots remain available to the battery but no bar depends on them.
7. **Validity-gate form** (§2.1 "the P7 H1 form" vs §9's
   "ropegpt × {U,FF,PAR,2-hop} × 2 seeds" = family-pure runs): T3 **binds
   family-pure mixtures** (umix/ffmix/par, §3) — a mixture-trained control
   confounds family learnability with mixture interference; §9's run
   accounting already implies one run per family. The H1 *criterion* form
   (control reaches the family bar within cap, C5 discipline) is carried
   verbatim.
8. **2-hop validity gate** (§2.1 lists it): deferred to the 8C.2 package
   with VocabV4 (R24 compatibility matrix required first) — not covered by
   `validity_gates.json`; stated so the deferral is explicit, not silent.

## 7. Training protocol (§A3, applied to these families)

Every arm: **48k single cosine** (`--cap 48000`, `--lr-horizon 0`), gate
cadence 500, `--gate-n 256`, bf16 gates, criterion per §5. Capability cells:
**5 init seeds** (P≥1 ≈ 0.92 at measured p̂ ≈ 0.4); rate-comparison cells:
**10**; init seeds are the sampling axis; `--seed-data = --seed-init` per
run so matched-seed arms share the data stream (§2.3 paired analyses). Speed
claims: right-censored survival at the single 48k cap, no warm extension
(M4). Warm extension (§6d, "no second extension" and censored-at-cap
clauses carried — R25) is capability salvage only and its checkpoints are
excluded from rate/speed statistics.

## 8. Task-validity gates (P8_DESIGN §2.1 — run FIRST, can halt)

**Spec**: `p8ops/specs/validity_gates.json` (sm_89 lane, LPT manifest per
fleet_ops.md; makespan quoted in the spec's `_prereg` block). Nine runs:

- `ropegpt` (P7 shape: 12 × 256, SDPA per sdpa.md) × {umix, ffmix, par} ×
  **2 init seeds** (seed-init 0/1, seed-data = seed-init), 48k cosine,
  criterion per §5.
- One **bdh-B0 pilot** per family (mult 32, raw, 1 seed, tag suffix
  `_pilot`): recipe sanity only — stream/vocab/gate/resume plumbing on the
  BDH side. **Not part of any matrix, no capability read, no bar**; §4's
  B0 rows come exclusively from the 8B wave.

**Verdicts per family** (C5 discipline, binding): family bar = the §5
umix/ffmix/par criterion conjunction, cleared within cap. 2/2 control seeds
clear → family **valid**, mixture numbers freeze (§3), BDH arms on it are
interpretable. 0/2 → family **uncalibrated**: halt the family, redesign,
re-run gates; no BDH arm on it is interpreted (F1/F2 precedent language).
1/2 → one pre-registered adjudicating third seed (seed-init 2); majority
governs. **PAR exception carried from §2.1**: the fixed-depth transformer
is the positive control only on the trained-range curve (the `gate_par`
cells); at high k it is a negative control, and PAR's positive control
proper is the CoT/restate arm (8C.3), which doubles as Route 3's
known-positive. The gptrope PAR verdict therefore reads `gate_par` only,
never the k > 16 cells.

**Costing** (stated so est_minutes has provenance): bdh pilots from the T2
smoke — mix ≈ 17.5 it/s incl. 4-family n=256 bf16 gates every 100 steps
(production cadence 500 is cheaper) → 48k ≈ 46 min, est 60; PAR ≈ 15.5 it/s
steady → ≈ 52 min, est 65; vram 7000 MB (8d1 precedent at identical
B=16/T=512 geometry). gptrope rows: no gptrope T2 smoke exists — priced
from the record (P7 transformer ~8.8 it/s co-scheduled; solo + SDPA 1.93×
at the P7 shape per sdpa.md; §9's validity-gate allocation ~45 min/run):
est 45, vram 3000 MB (the 8Z gptrope smoke measured 2.4 GB at the same
B/T with a larger model). First-row measured wall supersedes estimates as
usual.

## 9. Obligations created or discharged by this package

Discharged: T1 generators (28b9af0) and T2 gate families (6ffb98f) are now
bound into the prereg by this file; `tasks_t1_decisions.md`'s DRAFT status
is superseded. Created (rows in `pre_launch_obligations.md`, T3 amendment):
umix/ffmix trainer wiring before `validity_gates.json` is manifested;
`capacity.py` U-write-burden load curve before any U-training arm (R5);
provisional-bar calibrations of §4.1 (projection ratio) and §4.3 (state
parity probe) frozen by amendment before their cells are scored. Standing
(restated, other owners): B1/B3 production kernel + `--require-compile`;
B0 anti-write certificate after the R14 mirror equivalence gate; mult-128
B0 U capacity arm scheduled with the 8B wave.

---
Amendments (append-only) below this line.

---
## Amendment 2026-08-16 — shortcut-hunt fix pass (SH-U1 / SH-U2 / SH-P1 / PR1–PR4)

Audit record: `results/p8/prereg/shortcut_audit.md`. All changes landed
before any mixture/PAR/validity arm exists; the plain U eval pools are
**byte-identical** before/after (sha256 over ctx/probe/answer/probe_kind/
post_writes across all six plain cells equal pre- and post-change;
primary-cell splits still 129/127/83), so no frozen number moves.

1. **§5 mix conjunction (SH-U1, BLOCKER).** The `episodes mix` row now
   reads **`gate_k4` AND `gate_u_latest` AND `gate_u_retain`**. The
   query-blind chain-tracking readout ("emit the last value of the
   most-repeated key") scores latest 1.000 AND decor 1.000 on every plain
   U cell while never reading the probe; only the retain split (0.000)
   kills it. Full record + regression test: `gate_families.md` amendment.
   umix/ffmix/par rows unchanged.

2. **§2 D7 amended (SH-U2, MAJOR) — D7′, binding, generator changed in
   place** (`p7/data_tasks.py`, docstring updated to match; the §2 quote
   above remains the verbatim `28b9af0` text). New clause:

   > D7′. Straddle: the FIRST distractor's fact appears once before the
   >     first rebind and is restated (same pairing) after the last
   >     rebind; at K=2 one forced SAME-PAIRING re-write of the
   >     non-probed key is appended after the restate (retain-probes:
   >     the chain key at its current value; latest-probes: the
   >     straddled key again). Straddle retain-probes probe the
   >     straddled key; straddle eval cells use force_post=None;
   >     realized post_writes >= 1 on every K=2 straddle episode by
   >     construction.

   Reason: at K=2 the restate insert range is degenerate (the sole
   distractor precedes the first rebind), so the restate was
   deterministically the FINAL fact in 256/256 episodes of both committed
   straddle cells — emit-latest scored 1.000 on straddle-retain,
   emit-second-latest 1.000 on straddle-latest, and the 2-fact-lookback
   rule 1.000 on every split: the cells were a positional window read.
   Post-fix (measured at seeds 948/951): emit-latest 0.000 on both probe
   kinds, emit-second-latest 0.000, 2-fact-lookback 0.000 on
   straddle-latest. Training distribution affected only in the ~4.5%
   straddle-K2 draws (0.15 × P(K=2)=0.3); straddle pool composition
   re-randomizes (948: 122 latest / 134 retain, 951: 121/135) — no
   straddle cell was ever scored. Regression tests:
   `test_tasks.py::test_u_generator` (geometry + eval-cell predictor
   kills at the committed seeds).

3. **§4.1 straddle rider (SH-U2): the w-fact-lookback readout ceiling**
   — analogous to PAR's positional-readout ceiling, bound here: every
   straddle-cell report computes, on the same episode pool, the EM of
   the key-conditional w-fact-lookback readout ("probe key ∈ last w
   facts → its most recent value there, else the w-th-from-last value")
   for w ∈ {1, 2, 3}, per split; a straddle split counts as
   above-ceiling evidence only where the model's EM CI lies above the
   w=2 ceiling. Stated honestly: the straddle-RETAIN 2-fact ceiling is
   **1.000 by construction** (the restate is the 2nd-from-final fact —
   inherent to any design that restates after the last rebind), so
   straddle-retain EM alone is never above-ceiling evidence; its
   pre-registered uses are (i) the T5 cross-arm retention CONTRAST at
   matched ceiling (every arm faces the same readout ceiling, so the
   B1a-vs-B3 contrast still reads), (ii) the conjunctive blindness/
   probe-swap term, and (iii) the state-space instruments. The
   straddle-LATEST 2-fact ceiling is 0.000 post-fix (clean split).
   Owner: the battery/eval package (obligations row, this date).

4. **§4.3 positional-readout ceiling family extended (SH-P1, MINOR).**
   The closed-form family now additionally contains **marker-presence**
   (odd iff any `<mark>` present) and **parity(band-marker-count)**
   (parity of `<mark>` count in the band [Lc−96, Lc−1]). Measured
   pair-min on the committed pools: both score **1.000 at {0,1}**
   (exact by construction — k=1's single marker is band-constrained,
   k=0 has none) vs the previous family's ≈0.59 there, and ≤ 0.508 at
   every other committed pair (presence 0.000; band-parity 0.332–0.508;
   constants 0.000 everywhere; ep_len exactly 390). Consequence, stated:
   the {0,1} pair is **presence-confounded** — its ceiling is 1.000, so
   it can never contribute above-ceiling counting evidence (the k ≤ 32
   ≥ 0.9 criterion clause is unaffected: both new readouts are dead at
   every other pair).

5. **Records (no §-text change).** PR2: the §6.1 divergence entry (FF
   absent from the mix stopping rule vs P8_DESIGN §2.8's plain language)
   was referee-checked with both quotes and **stands** — a T3-or-later
   design-review sign-off remains the open formality. PR3: the
   battery/eval scoring package (incl. the P8_DESIGN §4 **R13
   realized-distance per-cell reporting**, which §4.1 above never
   restated — it is binding and now has an owner row) is opened in
   `pre_launch_obligations.md`, this date. PR4: `tasks_t1_decisions.md`
   carries its supersession amendment. PR1: `criterion_keys` raises on
   unknown recipes and pre-wires the §5 umix/ffmix conjunctions +
   vocab-581 pin; the four umix/ffmix wiring touchpoints are enumerated
   in `pre_launch_obligations.md` and `validity_gates.json` `_blockers`.

---

## Amendment 1 (2026-08-16, post-wiring, pre-launch; from commit 9208d9c's findings)

- **gate_ff reporting rule**: the FF gate cell (seed 983, R=6, n=256) has a
  constant-answer floor of 0.30859 (the <unset> share); both architectures
  sit exactly on it by step 500 in smokes. Every reported gate_ff number
  carries the cell's <unset> share alongside it; 0.309 is a null result.
  (FF analogue of the PAR positional-readout ceiling.)
- **Supervised-token composition (measured, D11 consequence, no number
  changed)**: episode draws match §3 exactly, but supervised tokens are
  LM-dominated — U answers are 0.85% of supervised tokens in mix, 3.31% in
  umix; FF ≤3.4% in ffmix. Pre-stated: if a validity gate returns 0/2, this
  supervision dilution is the FIRST alternative explanation to rule out
  before the §8 family-uncalibrated verdict; the remedy iteration (raising
  family supervision density) would be a recipe amendment, not a task
  redesign.
- **Curriculum scope**: umix/ffmix never call set_stage — D5's F3 ramp
  applies to REC only, and these mixtures contain none; gap_hi/long_tail sit
  at hardest-stage defaults with zero behavioral effect. The constant gap_hi
  in their stream state is by design, not a bug.

---

## Amendment 2 (2026-08-16, post-validity-verdict; measurements in
## results/p8/bench/ff_severing_survival.{py,txt}, commit c238b7a)

The 9/9 validity censoring decomposes into THREE mechanisms (supersedes the
single-dilution reading of validity_gates_verdict.md §Reading):

1. **U — budget-limited real acquisition.** 0→0.403 at 48k, still climbing
   (decelerating: 0.054@19k, 0.333@28.5k, 0.403@48k). The aligned U lane
   already realizes 15.2/16 = 95% of its geometric answers/step ceiling —
   there is NO density headroom, and packing U was measured a 32% net LOSS
   (24.9 raw/step × 0.416 survival = 10.3 vs aligned 15.2); it would also
   import a distance skew into the one family whose realized-distance
   distribution is a pre-registered endpoint. **Remedy: budget — the U
   validity rows re-run at cap 96k (single cosine, --lr-horizon 96000),
   geometry unchanged.** Pre-stated reading order: if U censors again with a
   plateau below bar, the budget explanation is closed and the task-lever
   axes (episode length D3, batch size, probe economics R3) get their turn.
2. **FF — structural severing (lane assignment).** Only 42.5% of packed FF
   answer tokens survived the (correct) O2 mask, and survival tracks
   (T−L)/T, so packing also under-weighted long command→probe distances — a
   train/eval distance mismatch on the R2/R13 axis, worse than the rate
   loss. **Remedy (landed, c238b7a): FF rides the aligned lane in ffmix AND
   the frozen mix recipe** (generator untouched; eval pools byte-identical;
   ffmix 10.6→15.2 and mix 2.9→5.0 effective answers/step). The frozen-mix
   scope matters: every planned 8B arm inherited the defect, invisible to
   mix stopping rules (FF is not a criterion term) — the validity gate is
   what exposed it. FF validity rows re-run under the amended lane at 48k.
3. **PAR — shortcut adoption, not starvation.** Constant-even for the full
   48k (the paired-cell instrument caught it as designed). Density remedies
   are not indicated. Remedy design deferred to its own decision; leading
   candidate: a k-curriculum (train small k first — the F3 lesson), motivated
   by the BDH pilot's small-k counting signal (k7=0.977).

REC stays packed deliberately: it is the one family with direct evidence that
packed training suffices (all of P7); recorded in the bench file.

Attribution note: the trainer half of the FF lane change (u_queue→
align_queue) rode into K2's commit ea85921 via a staging sweep of in-flight
edits — HEAD was broken for mixture runs between ea85921 and c238b7a (any
such run died at first save_full; none were launched in the window). The
repair and the data_tasks half are c238b7a. Mix golden hashes are superseded
by this intentional distribution change; retired values preserved in test
comments.

### Amendment 2 correction (same day, from wire-umix's retraction)

The attribution note above under-credits K2. The record as corrected: the
shared p7/train.py could not be split non-interactively; K2 messaged
wire-umix BEFORE committing, offered both commit orders and to hold,
attributed the concurrent hunks explicitly in ea85921's message, flagged the
transient inconsistency, and ran the full harness green on the combined tree.
Landing both authors' hunks and asking the other package to complete the pair
was correct practice under the phantom-twin lesson, not a staging error. The
neutral operational fact stands unchanged: mixture runs launched between
ea85921 and c238b7a would have failed at first save_full (none were). The
CLAUDE.md staging line stands on its own merits and protects both sides of a
shared file; it is not a finding against K2's conduct.
