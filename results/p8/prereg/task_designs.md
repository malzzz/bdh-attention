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

---

## Amendment 3 (2026-08-17) — vg3 U: the diagnostic ladder
## (machinery `d2994a0`; measurements in
## `results/p8/bench/u_plateau_readouts.{py,txt}`)

Source: `results/p8/prereg/remedy_proposals_draft.md` §1 — the merged
U-diagnosis-first + U-lever-first design from the 12-agent remedy panel
(ledger §R2 below), approved by Mallory 2026-08-17 with **decision 1: the
B=32 hedge pair is DROPPED** (the multiprobe row carries the economics
axis; one lever per row). Panel numbers have no standing: every number
below is re-taken from the committed bench script, and §A3.8 lists each
place the measurement supersedes the panel. Nothing here amends D1–D11
for the frozen `mix` recipe, and no eval byte moves.

### A3.1 Mechanism targeted, and why the closed explanations miss it

vg2 closed **budget** (96k moved no split's back-half mean —
`vg2_verdict.md`) and Amendment 2 closed **density** (the aligned U lane
realizes 94.0% of its B=16 geometric ceiling — 15.04 of 16.0
answers/step, PART E). Both are levers on how much signal reaches the
model. Neither says what the control *learned*, and that is now measured.

All four committed U control runs sit in the **key-blind corner** of the
closed-form readout family (PART B, L∞ over the three splits): 0.021–0.036
from the recency-weighted value sampler (0.370 / 0.284 / 0.273 on the
frozen primary cell), 0.071–0.086 from uniform-over-in-episode-values
(0.333³), and **0.725–0.748 from the nearest key-conditional readout**
(lookback-w2/w3, keyed-oracle — all 1.000 on latest). Back-half means:
vg1_u_gpt_s1 0.404/0.248/0.252 (n=49); vg2_u_gpt_s0 0.400/0.249/0.275;
vg2_u_gpt_s1 0.391/0.263/0.269; vg2_u_bdh_pilot 0.385/0.263/0.258 (n=97
each). Stated as the identification it is, not more: the family is **not
closed under mixtures**, so this is *consistent with a key-blind value
guess with a recency tilt*, not *identified as the recency sampler* (the
U-lever-first critic's repair, adopted). What survives either reading is
the negative: **no partial keyed-retrieval circuit is present in any
committed run**, so the live question is acquisition of the selection
circuit, not signal quantity — the axis budget and density never touched.

Two supporting facts, both measured. (i) The operative currency is
answers/step, not the supervised-token share: `p7/train.py` computes
`loss = (ce * mb.view(-1)).sum() / mb.sum().clamp_min(1)` — the MEAN over
supervised tokens — so an aligned U batch is a full-magnitude update over
its B binding decisions regardless of the LM tokens other batches carry
(PART F). Amendment 1's "U answers are 3.31% of supervised tokens in
umix" is true and is **not** the quantity that matters. (ii) U trains at
median fact→probe distance 116 (train draws) / 144 (frozen eval pool),
*beyond* REC-F3's hardest stage (median 106) — the task this same control
acquires routinely — with the curriculum removed by D5 (PART C).

### A3.2 Instrument degeneracy — BINDING on every future U read

**keyed-lookback-w3 scores 1.000 / 1.000 / 1.000 on the FROZEN seed-898
primary cell** (PART A) — a full pass of the unchanged umix conjunction
(`gate_u_latest` AND `gate_u_retain` AND `gate_u_decor` ≥ 0.9, twice).
The cause is structural, not a bug: at K=2, R=1 an episode holds exactly
3 facts, so a bounded 3-fact keyed window IS the complete Bayes solution
of the cell.

Consequences, pre-stated and binding beyond this wave:

1. A primary-cell pass certifies **key-conditional retrieval with recency
   resolution over a 3-fact window**, and nothing about update semantics
   at load. It is not, by itself, a U capability claim.
2. **Any** future U pass — this wave's, the 8B wave's, any later
   iteration's — must have its retained checkpoint re-scored on the plain
   load-sweep cells (899 K2R2, 900 K2R3, 901 K2R4, 908 K3R1, 918 K4R1;
   eval-only, cheap) **before the pass licenses anything**.
3. The load sweep does discriminate, so the check is known to work:
   w3's min-split there is 0.725 / 0.495 / 0.504 / 0.704 / 0.481 — all
   sub-bar — while keyed-oracle stays 1.000³ on every cell (PART A).
4. NEW, and not in the panel: **both straddle cells are w3-degenerate
   too** (948 and 951 score 1.000/1.000/1.000), so the straddle cells
   cannot serve as the degeneracy check either. Only the plain load sweep
   can. (The SH-U2 straddle rider of the 2026-08-16 amendment is
   unaffected; this adds the w=3 row to what that rider must report.)
5. The conjunction still kills the weaker windows on the primary cell:
   lookback-w2 is 1.000/0.606/1.000 (retain kills it) and chain-latest is
   1.000/0.000/1.000 (the SH-U1 readout the mix conjunction was amended
   for). lookback-w1 is numerically identical to emit-latest
   (0.357/0.173/0.000) — a 1-fact keyed window is emit-latest wearing a
   key, not a keyed readout.

### A3.3 Machinery: three default-OFF knobs on the U TRAIN lane

Landed at `d2994a0` in `p7/data_tasks.py` / `p7/train.py`; **U1/U2/U3**
in the module docstring are the normative implementation.

- **U1 staged train geometry** — `u_train_row(gap_hi=, long_tail=,
  target=)` + `MixedStreamer.set_u_stage`, table `u_stage_v1`
  (`U_STAGE0_END` 6000, `U_RAMP_END` 24000): D3's own two clauses ramp
  from (0, False, 120) to the FROZEN endpoint (GAP_HI, LONG_TAIL,
  U_TARGET) by step 24000 and stay there. **D5 is not amended**: for a
  `--u-curriculum v1` umix row it binds as the ENDPOINT of the ramp
  (reached at 24000, held for the back half); for `mix` and for every
  other recipe it stands verbatim. Stage is a pure function of `it` (the
  F3 mechanism), so `--resume-full` is stage-exact with no new stream
  state — tested across the it=6000 boundary
  (`test_tasks.py::test_u_curriculum_resume_exact`, 38 distinct stages,
  restore mid-run reproduces the stream bit-for-bit).
- **U2 eval-law cell** — `--u-cell K,R` (`fixed_cell=(K,R)`): the U train
  row is drawn under the eval cell's own law (K, R fixed, straddle off,
  force_post coin at `U_EVAL_DECOR`) but from `pool="train"`, so the R6
  held-out discipline is intact. K is capped at 2 ≤ K ≤ 4, R at 1..4.
- **U3 strict-subset multiprobe** — `--u-multiprobe`: probe 1 is the
  episode's own D2 probe **verbatim** (a multiprobe row is a byte-PREFIX
  of the single-probe row from the same rng, pinned by
  `test_u_ladder_rows`), then K−2 of the remaining K−1 keys, so at least
  one key is never probed and the query-blind set-difference readout is
  never determined (rev_residue R3). Training rows only; eval pools stay
  single-probe. Row bound is **derived, not empirical**: `U_ROW_MAX` =
  `MAX_EP_TOKENS` 460 + (Kmax−2)×(`U_PROBE_TOKENS_MAX` 9 + 1) = 480 ≤ 511,
  asserted inside `u_train_row`; the measured max over 100000 draws (seed
  909) is 384 tokens and is reported as confirmation, not as the bound
  (PART E).

Guards (refuse rather than silently no-op — the `--gated-bias`
precedent): all three knobs require `--recipe umix`; the frozen `mix`
recipe refuses them at **both** layers (MixedStreamer asserts on
`u_cell`/`u_multiprobe`/`set_u_stage`, and argparse errors), because
propagating a U-lane change into the production mixture retires the mix
golden hashes and is its own amendment; `--u-cell` with `--u-curriculum`
is refused as an unregistered composition. `u_cell` / `u_multiprobe` /
`u_curriculum` join `CRITICAL_ARGS` and the args-level `check_cfg` loop,
whose `if k in pa` guard keeps pre-vg3 full checkpoints resumable
(harness full-resume test green).

**Byte identity** (Amendment-2 procedure, captured pre-change and
re-derived inside the committed bench, PART F): all six plain U eval
pools, both straddle pools, and the mix / umix / ffmix training streams
hash identically before and after. Primary cell 898 K2R1 n=256 sha256
`29ba97ee…8856`, splits **129/127/83** unchanged; the eight pool shas are
pinned as `U_POOL_SHAS` / `U_STRADDLE_SHAS` in
`test_tasks.py::test_u_eval_pool_bytes` (verified green by this filing).
Stream goldens: `mix` seed 17/23 unchanged (`932b321b…`, `791b8875…`);
**new** goldens `GOLDEN_UMIX_SEED31` `4a96873e…` and `GOLDEN_FFMIX_SEED31`
`5664b4b9…` (no family-pure stream golden existed before). **Nothing is
retired.**

### A3.4 Shortcut-ceiling statement for U (standing rider)

The committed panel (PART A) is the full closed-form family —
uniform-value, emit-latest, emit-first, emit-2nd-latest, chain-latest,
recency-sampler, keyed-lookback w∈{1,2,3}, keyed-oracle — scored on the
primary cell, all five plain load-sweep cells, both straddle cells, and
every curriculum stage. Frozen primary cell (latest/retain/decor):
uniform 0.333/0.333/0.333; emit-latest 0.357/0.173/0.000; emit-first
0.000/0.394/0.000; emit-2nd-latest 0.643/0.433/1.000; chain-latest
1.000/0.000/1.000; recency-sampler 0.370/0.284/0.273; lookback-w1
0.357/0.173/0.000; w2 1.000/0.606/1.000; **w3 1.000/1.000/1.000**;
keyed-oracle 1.000³.

Every reported U gate number carries this table, exactly as gate_ff
carries the 0.309 floor rider (Amendment 1) and the straddle cells carry
the w-fact-lookback rider (2026-08-16 amendment item 3).

**The curriculum teaches no shortcut**, measured over the whole family
rather than argued: the maximum across-stage spread of any readout on any
split is **0.011** (lookback-w3) — emit-latest 0.535→0.529 latest,
chain-latest 0.953→0.950, recency-sampler 0.320→0.320, emit-2nd-latest
0.307→0.305 (PART D, n=20000/stage, seed 4242).

**Multiprobe elimination ceiling** (query-blind reader that knows the
per-key latest values and what it has already emitted, then guesses
uniformly among the rest, PART E): SHIPPED strict-subset slot1 0.350 /
slot2 0.405 / slot3 0.500, overall **0.397**; the REJECTED probe-ALL-K
spec slot1 0.350 / slot2 0.585 / slot3 0.714 / slot4 1.000
(deterministic), overall 0.592. This is a bound on TRAIN rows only — the
frozen eval pools stay single-probe, so the criterion cell is untouched
and a multiprobe row's gate numbers stay directly comparable to vg1/vg2.

### A3.5 Supervision economics, measured through `MixedStreamer.batch()`

(B=16, T=512, 600 steps/config, seed 7 — PART E; this is the call
`train.py` makes.)

| config | aligned % | rows/step | answers/step | ans/row |
|---|---|---|---|---|
| umix baseline | 94.0% | 15.04 | 15.04 | 1.00 |
| umix `--u-cell 2,1` | 94.0% | 15.04 | 15.04 | 1.00 |
| umix `--u-multiprobe` | 94.0% | 15.04 | **31.45** | 2.09 |
| umix `--u-curriculum` @0/4/8 | 94.0/94.2/94.0% | — | 15.04/15.07/15.04 | 1.00 |
| `mix` (reference) | 64.7% | 10.35 | 10.35 (u 5.09 + ff 5.25) | 1.00 |
| `ffmix` (reference) | 93.8% | 15.01 | 15.01 | 1.00 |

Two of the three rungs are **economically neutral by construction** (the
eval-law cell and every curriculum stage) — they are pure distribution
levers, which is what one-lever-per-row wants. Multiprobe is the
economics rung and its honest price at B=16 is **2.09× total keyed
decisions and 1.00× EVAL-MATCHED supervision**: the first-probe slot rate
is unchanged at 15.04/step because it is still one per row; the extra
16.4 answers/step are probes 2..K−1, whose context is conditioned on
earlier QA pairs and therefore does **not** match the single-probe eval
distribution. Probes/row histogram 1×30097 / 2×29902 / 3×40001, mean
2.099 (PART E).

### A3.6 Validation rows (all gptrope control rows; H1-form)

Common protocol unless stated: `--recipe umix`, 48k single cosine
(`--cap 48000 --lr-horizon 0`), gate cadence 500, `--gate-n 256`, bf16
gates, frozen seed-898 cell, **criterion conjunction unchanged**
(`gate_u_latest` AND `gate_u_retain` AND `gate_u_decor`). Measured
planning envelope from the committed vg2 jsonls: a 48k umix row walled
29.8 min (`vg2_u_gpt_s1.…jsonl` at it=48000) / 44.2 min
(`vg2_u_gpt_s0.…`) on gptrope and 46.7 min on the bdh pilot — the
design's "~75 min/row" is a planning ceiling, not a price.

| row | protocol | reads |
|---|---|---|
| `u_diag_overfit` | LOCAL, `p8diag/u_overfit.py`: 512 fixed train-pool episodes of the gate-cell law, answer-only supervision, B=16, 4k steps (~10 GPU-min under `.gpu.lock`) | optimization sanity: train-set EM ≥ 0.99 |
| `u_diag_base_s2` | umix, `--seed-init 2 --seed-data 2`, checkpoints retained (24k copy + final) → `p8diag/u_decompose.py` | 3rd independent protocol observation + basin decomposition |
| `u_diag_evaldist_s0` | umix `--u-cell 2,1`, seed 0 | breadth lever (D6 train/eval gap) |
| `u_diag_dense_s0` | umix `--u-multiprobe`, **B=16**, seed 0 | economics lever (R3), priced at 2.09×/1.00× |
| `u_diag_curr_s0` | umix `--u-curriculum v1`, seed 0 | curriculum lever (D3 ramp / F3 precedent) |
| `u_diag_mix_s0` | `--recipe mix`, zero new machinery, seed 0; gate_u_* read conditional on gate_k4 | production-instrument check (NOT one lever — §A3.7 R6) |

No BDH row is in this ladder: the family is uncalibrated because the
**control** fails, so BDH re-enters only at re-validation (§8).

### A3.7 PRE-STATED READING ORDER (binding; a null may not be
### reinterpreted later)

**R0 — gate on the oracle.** `u_diag_overfit` train-EM < 0.99 ⇒ an
optimization defect in the aligned single-token lane: **halt** ladder
spend and audit before any lever conclusion is drawn. No other row is
read until this rung is green.

**R1 — release trigger, conjunction-aware.** A row counts as having
released the basin only if **gate_u_latest ≥ 0.55 AND gate_u_retain ≥
0.45** on ≥3 consecutive gate reads. The **latest-up / retain-at-floor**
signature (chain-latest: 1.000/0.000/1.000) is **pre-classified as
shortcut adoption, not progress** — it closes that row and it does not
re-open any axis.

**R2 — fire = the umix conjunction** (all three keys ≥ 0.9, twice
consecutively). A fired row **licenses nothing** until its retained
checkpoint is re-scored on the plain load-sweep cells (899/900/901,
908/918) per §A3.2; the lever counts as fired only if that load read is
not floor-flat. Straddle cells may not substitute (both are
w3-degenerate).

**R2b — early fire under a curriculum.** A criterion firing on
`u_diag_curr_s0` **before final-stage entry** (it < 24000) is recorded as
"early stop at stage s" and is not a validity pass on its own: no trainer
flag arms the criterion late, so this is a reading rule plus a
checkpoint-retention obligation — the checkpoint is re-scored on the load
sweep and the row is re-run to cap under the frozen endpoint law before
the lever is called fired.

**R3 — exactly one lever fires** ⇒ iteration 4 is that lever as a minimal
recipe amendment (append-only here) plus a 2-seed control re-validation
at the unchanged conjunction. Freezing it into the frozen `mix` recipe is
a **separate** amendment (it retires the mix goldens and needs a gate_k4
sanity read).

**R4 — several fire** ⇒ adopt in ascending order of task distortion:
`u_diag_curr` (schedule only) > `u_diag_dense` (R3 training convention) >
`u_diag_evaldist` (trains on the tested cell's law). `u_diag_mix` is not
in this ordering (R6).

**R5 — multiprobe rider.** If `u_diag_dense` fires, the adopting
amendment must state the train/eval mismatch for probes 2..K−1 and the
first-probe loss must be read **separately** from the aggregate. The
trainer logs one aggregate loss today, so a first-probe loss channel is a
**prerequisite** of that adoption, not an optional extra.

**R6 — `u_diag_mix` is relabelled, and the relabel binds.** It is not one
lever: measured, `mix` cuts U supervision to 5.09 answers/step (vs umix
15.04) on 64.7% aligned steps *while* adding REC + FF and the REC F3
curriculum. A PASS is attributable only as "the production instrument
suffices" (and still requires the R2 load-sweep re-scoring, and licenses
a §6.7 instrument revision, not a task change). A NULL **closes nothing**
and may not be quoted as evidence against the scaffold hypothesis.

**R7 — released but censored** (R1 satisfied, then < 0.9 at cap) ⇒ the
mechanism is confirmed for that lever, and the budget axis re-opens **for
that new recipe only** (96k single cosine, `--lr-horizon 96000`) and only
with a still-climbing, non-plateau trajectory as evidence. vg2's budget
closure stands for the old distribution and is not re-opened by anything
else in this wave; a plateau is a closure, never a reason to buy steps.

**R8 — everything censors with R0 green and the plateau reproducing the
key-blind envelope** ⇒ before any task-side verdict the waiting-time
discipline requires **one repeat seed** of `u_diag_curr` and of
`u_diag_mix` (a single negative 48k row closes nothing at unknown
per-seed rates — 8D.1 measured ≈43%/seed for cold REC). If the repeats
also censor, the D3 / breadth / R3-economics axes close **for umix at the
§A3 protocol**, and the named next candidate is the scale-down axis
("U-small": U_TARGET 160, gap_hi 4, long_tail False, K=2 fixed, R∈{1,2},
straddle out of the primary instrument). **U-small is NOT licensed
here** — it retires pool bytes and golden hashes and requires its own
amendment, a fresh SH shortcut audit on the new pools, and a 2-seed
control re-validation; small-U numbers would never be quoted against
full-U numbers (R24 convention).

**R9 — 1/2 splits** inside any two-seed reading go to the §8
adjudicating third seed (seed-init 2); majority governs.

### A3.8 Where the measurement supersedes the panel (measured wins)

| quantity | panel / critic | binding (u_plateau_readouts.txt) |
|---|---|---|
| U stage-0 / 4 / 8 median distance | 25 / 52–56 / 119–120 | **24 / 54 / 116** (seed 4242, n=20000) |
| U stage-8 mean distance; max ep_len | 134–135; 357–369 | **131.6; 367** |
| REC-f3 stage-8 median distance | 108 | **106** (stage-0 14 / stage-4 49 reproduce) |
| emit-latest, stage-0 train draws | 0.517 / 0.231 | **0.535 / 0.250** |
| recency-sampler, stage-0 train draws | 0.309 / 0.214 | **0.320 / 0.213** |
| chain-latest on train draws | 0.489 "flat" | **0.488 pooled** — and the informative form is per split, 0.953 latest / 0.026 retain |
| umix answers/step at B=16 | 15.2 | **15.04** converged (14.93 at the reference's 60-step count) |
| mix U answers/step | 5.4 | **5.09** (mix FF 5.25 vs the record's 5.0) |
| share of umix steps that are pure-U aligned | "~95%" | **94.0%** |
| multiprobe density | 12× (designer, probe-all-K @B=64) / 4.2× (critic) | **2.09× total, 1.00× eval-matched** at the shipped strict-subset spec and B=16 |

The stage drifts are seed/n effects (every stage number now carries seed
4242 and n=20000 from a committed script). The economics drifts are
**methodological**: this bench drives `MixedStreamer.batch()` while
`ff_severing_survival.py` replays `Streamer._refill` and refills *before*
checking the aligned queue, buying one extra aligned batch in 60 steps.
Every reading the 15.2 headline supported (aligned lane near its B=16
ceiling; no density headroom) survives — and any document quoting 15.2 /
5.4 / 5.0 carries this reconciliation.

**Line-number drift, recorded honestly**: the loss-normalization audit
cites the *expression*, located by pattern at run time, not a line. It
printed `train.py:748` for the panel, `:840` in the committed txt (at
`d2994a0`), and `:1019` when this filing re-ran the script at HEAD
(`a77eaad`, after the FF and PAR commits). The expression is unchanged;
the line number is not an invariant and is not cited as one.

### A3.9 Obligations that must clear before any ladder row launches

1. **`p8diag/u_overfit.py` and `p8diag/u_decompose.py` do not exist yet.**
   Rows 1 and 2 cannot run without them; the decomposition instrument
   classifies each frozen-cell prediction into {latest-chain value,
   superseded, probed-distractor value, other in-episode value,
   out-of-episode nonce, non-nonce} per split, converting §A3.1's
   inference into an observation.
2. No wave spec exists (`p8ops/specs/vg3_u_*.json`); `spec_parse_check`
   must dry-run clean against the row table above before manifest. The
   trainer side is already dry-run clean (each knob parses and prints its
   resolved contract; six guard combinations refuse).
3. No GPU smoke and no B-smoke has been taken for the multiprobe row: at
   B=16 with 2.09 answers/row it is ~29% longer in supervised tokens than
   baseline but identical in sequence length. VRAM/it-s from a short
   smoke under `.gpu.lock` supersedes any estimate.
4. Checkpoint retention is mandatory on every ladder row (§A3.7 R2/R2b
   depend on re-scoring); `p8ops/mirror.sh all` is the backup path.

### A3.10 H1-form (unchanged)

Every row here is **control calibration**. No BDH conclusion of any kind
follows from any U cell until a recipe iteration passes the control at
the family bar, and — per §A3.2 — not even then until the passing
checkpoint has been re-scored on the load-sweep cells. The 8B unlock
matrix's U column stays blocked; the ladder can license a recipe, never a
capability.

---

## Amendment 4 (2026-08-17) — vg3 FF: the combined wave, `ffmix90` +
## `ffcur` (machinery `6dbedb5`; measurements in
## `results/p8/bench/ff_task_structure.{py,txt}` and
## `results/p8/bench/ff_mixture_economics.{py,txt}`)

Source: `remedy_proposals_draft.md` §2 — FF-mixture-economics +
FF-task-structure, both from the 12-agent remedy panel (ledger §R2),
approved by Mallory 2026-08-17 with **decision 2: explicit-erase (EE) is
DEFERRED to iteration 4** (§A4.9). Panel numbers have no standing; every
number below is re-taken from the committed bench scripts and §A4.8 lists
each supersession. No FF eval byte moves and no golden hash retires.

### A4.1 Mechanism targeted: the floor IS the answer marginal, and
### `<unset>` is uncopyable

Measured on the frozen gate cell (seed 983, R=6, n=256, `preds_ff`'s own
pool — ff_task_structure.txt PART A; independently re-derived by this
filing from `p7/data_tasks.ff_eval_episodes`):

- **P(answer == `<unset>`) = 79/256 = 0.30859** — bit-exact the plateau
  of every vg1/vg2 FF run: the three vg2 finals are 0.313 / 0.309 / 0.313
  and gate_ff never exceeded 0.328 across 97 gate reads of all three
  (`vg2_verdict.md`).
- **P(answer token in ctx) = 177/256 = 0.69141** — the exact complement,
  and the copy/induction route's **ceiling**.
- **Episodes whose body contains `<unset>`: 0/256.** The token is
  *context-absent*, so the only acquisition route this scale has ever
  demonstrated (copy/induction — all of P7 REC) cannot emit it.

FF is therefore two tasks sharing one output position: copy (177/256) and
classify-to-a-fixed-symbol (79/256), with no surface cue separating them,
and every RESET-final episode re-rewards the constant answer. Cell
composition, for the record: probed-register command counts {1:81, 2:99,
3:76}; commands/episode 11.81; resets/episode 2.83 (max 8); dist mean
143.6 (q10/50/90 44/131/266); ep_len mean 297.8 (max 354);
`leak_stale`-testable 96/256 under the value-answer definition and
175/256 under the any-superseded definition — **the definition is stated
with the number** (both are binding forms; §4.2's leak key uses the
value-answer definition).

**Why the closed explanations do not cover it.** Budget: FF shows no
trend at all across 97×3 gate reads — not deceleration. Density: ffmix
realizes 94% of the B=16 aligned-lane geometric ceiling (15.01–15.04 of
16.0, ff_mixture_economics.txt PART A), so nothing task-side can raise
it. Severing: closed by Amendment 2 — only 42.5% of packed FF answer
tokens survived the O2 mask, the lane fix landed at `c238b7a`, and all
three re-run rows stayed pinned at the floor. The one named untested lever — mixture share
/ LM fraction — is bought here rather than argued (§A4.3), but no share
change removes a mass point: at **any** FF share one third of FF's own
gradient reinforces the basin token, and `<unset>`'s context-absence
still blocks the copy path. Task structure is the axis `vg2_verdict.md`
explicitly left open ("leaving mixture economics and task structure").

### A4.2 Machinery: two new RECIPE NAMES, zero generator-law changes

Landed at `6dbedb5` (`p7/data_tasks.py`, `p7/gates.py`, `p7/train.py`);
**FF1/FF2** in the `data_tasks` module docstring are normative.

- **`ffmix90`** = `MIX_FRACS["ffmix90"] = (0, 0, 0.90, 0.10)` — a mixture
  row only. The economics lever at its own name so the vg2 `ffmix` rows
  stay reproducible.
- **`ffcur`** = the `ffmix` vector **verbatim** (FF .75 / LM .25 — density
  and LM share held fixed so the task lever is isolated) plus a
  train-time staged command depth: `ff_stage_v1(it)` +
  `MixedStreamer.set_ff_stage`, flips_hi **1 → 2 → 3 at 0 / 20000 /
  28000**, where S3 (flips_hi=3) **is the binding D8 law byte-for-byte**.
  Stage is a pure function of `it` (the F3 mechanism), so `--resume-full`
  is stage-exact with no new stream state; resume exactness across the
  it=20000 boundary is tested at stream level and end-to-end, and a
  `ffcur → ffmix` resume is refused via `CRITICAL_ARGS`.
- **D5 is scoped, not amended**: its "the F3 curriculum applies to the REC
  component only" clause continues to govern `mix`, `umix` and `ffmix`;
  `ffcur` is a *new recipe* carrying its own train-lane FF curriculum,
  and `set_ff_stage` is refused on the frozen `mix` recipe (mirroring
  `set_u_stage`) and refuses flips_hi < 1. D8 is unamended — S3 is it.
- **Fail-closed invariants added at import**: every `MIX_FRACS` row must
  have LM > 0 (the measured `Streamer._refill` hang, §A4.5), and
  `GATE_FAMILIES` must cover every `MIX_FRACS` row (instead of a
  run-start `KeyError`).

**New logged keys** (all logged every gate, **never gating**):

- `gate_ff_value` / `gate_ff_unset` — the §4.2 answer-type audit split
  (no separate bar), computed on the same episodes as `gate_ff`, for
  **every** FF-family recipe (`gate_ff_audit`).
- `gate_ff_s1` — the S1-SURFACE diagnostic cell for `ffcur` runs only:
  seed **1683** = 777 + 900 + R at R=6, flips_hi=1, held-out, its **own
  distribution**, and **never compared numerically to `gate_ff`**. On
  that cell the constant readout scores **0.0000 by construction** (no
  `<unset>` answer exists) and the task readout 1.000, so "is retrieval
  forming?" is read on a 0-to-1 scale (ff_task_structure.txt PART D).

**Byte identity** (Amendment-2 procedure, computed on a clean
`git archive HEAD` checkout pre-change and on the worktree post-change —
ff_task_structure.txt PART E): **all ten** FF eval pools identical,
including the six committed §4.2 cells, enumerated rather than described
as a range: **980 (R=3), 981 (R=4), 983 (R=6, gate cell), 985 (R=8),
987 (R=10), 989 (R=12)**; gate cell sha `d7488b55…`. Pinned as
`FF_POOL_SHAS` in `test_tasks.py::test_ff_eval_pool_bytes` together with
the 79/256 and 177/256 re-assertions (verified green by this filing).
Golden streams: none retired; `mix` 17/23, `umix` 31, `ffmix` 31
unchanged; **new** `ffmix90` seed 31 `dc66602f…`, `ffcur@S1` seed 31
`fa8db149…`, `ffcur@S2` seed 31 `ca230dda…`, and **`ffcur@S3` seed 31 ==
`ffmix` seed 31 byte-for-byte** — the "ffcur uses ffmix's vector
verbatim" claim made executable (`test_ff_recipes`).

### A4.3 What the .90/.10 vector really moves (measured, and it is not
### density)

2-seed means at B=16 (ff_mixture_economics.txt PART C):

| quantity | ffmix | ffmix90 | ratio |
|---|---|---|---|
| aligned-step share | 0.9392 | 0.9783 | 1.04× |
| FF answers/step | 15.03 | 15.65 | 1.04× |
| LM tokens/step DRAWN | 493.4 | 175.8 | 0.36× |
| LM tokens/step **SURVIVING** | 442.0 | **158.7** | **0.36× (2.78× drop)** |
| FF share of supervised tokens | 0.0329 | 0.0903 | 2.75× |
| LM-step cadence (1 in N) | 16.4 | 46.4 | 2.82× |
| FF episodes per 48k | 721,280 | 751,360 | 1.04× |

The answers/step half is real and small — the aligned lane is already at
94% of its B=16 ceiling, so the vector **cannot buy density**. The
lever's real effect is on the other side of the mixture: surviving LM
gradient mass drops **2.78×** and the LM-step cadence stretches 1-in-16 →
1-in-46. **Pre-stated on both branches**: if the constant-`<unset>` basin
is maintained by periodic LM-step interference, a B=16 pass **confirms
the LM-interference channel** — it is not read as "contradicting the
saturation arithmetic".

B=64 is the only knob with real headroom: 60.2 → 62.6 answers/step and
**3.00–3.01M FF episodes per 48k = 4.0×** the B=16 volume (PART A;
supersedes the design's "4.2×"). `ffcur` is **density-neutral at every
stage** — 15.04 / 15.04 / 15.01 answers/step and 435.8 / 439.2 / 446.2
surviving LM tokens/step at S1/S2/S3, 1.00 answers/row throughout (PART
B) — because D3's budget fill holds FF episode length stage-invariant
(295.9 / 296.2 / 296.5 tokens, |Δ| 0.5 token). That is what makes the
ffmix90-vs-ffcur pair a clean two-lever design.

**The lr / optimization-scale confound, pre-stated on BOTH branches**
(the FF-mixture-economics critic's repair): a B=64 **null** closes volume
**at the §A3 protocol recipe** (lr 2e-3, 48k cap, fixed step count), not
volume per se — 4× tokens/step at fixed lr is a different optimization
treatment, and lower-noise gradients can entrench a noise-escaped
attractor as easily as break it. A B=64 **pass** confounds per-step count
with total volume and with effective optimization scale at fixed lr —
acceptable under H1-form, which asks only whether the control can learn
the task under *some* reasonable recipe; mechanism attribution is not
claimed from that row.

### A4.4 The `ffcur` stage laws and the S1-end decision instrument

Stage laws, n=20000 draws/stage, **seed 4242 pinned** (PART C):

| stage | P(`<unset>`) | cmds/ep | ep_len | dist | resets/ep |
|---|---|---|---|---|---|
| S1 flips_hi=1 (it < 20000) | **0.0000** | 4.50 | 295.9 | 166.0 | 0.00 |
| S2 flips_hi=2 (it < 28000) | 0.2501 | 6.74 | 296.2 | 153.8 | 1.12 |
| S3 flips_hi=3 (D8 law) | 0.3302 | 9.03 | 296.5 | 144.7 | 2.26 |

S1's zero is **by construction** (the first command per register is
always SET and flips_hi=1 leaves zero extra commands, so the RESET branch
is unreachable — 0/20000): the constant-answer basin does not exist while
the key-conditional retrieval circuit forms.

**Cut provenance, measured not asserted**: at 15.03 answers/step, S1-end
at 20000 buys ≈300k supervised answers against the umix first-movement
precedent of ≈286k (gate_u_latest 0.054 @ 19k, Amendment 2); the
designer's 10k would have bought ≈150k — an S1-end read taken before the
only comparable trajectory had moved. S3 still gets 20000 of the 48k cap
at the exact binding law.

**The raw gate cannot read S1 success** (PART D): on the frozen cell
first-SET-probed scores 0.31641 against the constant floor 0.30859 — a
difference of **2 episodes = 0.27 binomial sd at n=256**. The shipped
instrument is the answer-type split plus the S1-surface cell:

| state of the control | gate_ff | value-EM | unset-EM |
|---|---|---|---|
| constant-`<unset>` (the floor) | 0.3086 | 0.0000 | 1.0000 |
| S1 law generalized as first-SET | 0.3164 | 0.4576 | 0.0000 |
| stale-blind copy circuit | 0.6914 | 1.0000 | 0.0000 |
| query-blind last-written | 0.2969 | 0.1751 | 0.5696 |
| competent (keyed oracle) | 1.0000 | 1.0000 | 1.0000 |

Three of those states are within 0.02 raw EM; every one is separated in
the split. On the S1-surface cell (1683) the largest **bounded** readout
is window-x192 at 0.5312, so a `gate_ff_s1` climb reads as S1 retrieval
only **above 0.53**; anything at or below is not evidence. The cell
carries **no bar** — it is a trajectory key.

**No spurious-fire hazard**: a model that perfectly learned the S1 law
tops out at the 0.691 copy ceiling on the frozen S3 gate cell, far below
the 0.9 bar, so the `ffcur` criterion cannot fire during S1. (Contrast
§A3.7 R2b, where U's curriculum does carry that hazard.)

### A4.5 Shortcut-ceiling statement for FF (the standing rider next to
### every reported `gate_ff`)

Frozen gate cell (983, R=6, n=256 — ff_task_structure.txt PART B):
constant-`<unset>` **0.30859** (the Amendment-1 floor rider);
last-SET-of-probed (stale-blind copy) **0.69141**; first-SET-of-probed
0.31641; last-SET-anywhere 0.17969; last-written-anywhere 0.29688;
uniform-over-register-states 0.24805; uniform-value 0.10240;
keyed-oracle 1.000. **Every query-blind readout caps at the 0.309
floor.**

Bounded-context families, which the design's "R2 already kills bounded
lookback" sentence got wrong and which is **deleted and replaced by this
table**: the key-conditional w-COMMAND lookback scores **0.4297 / 0.5273
/ 0.6445 at w = 1/2/3** and first crosses the 0.9 bar at **w=8 (0.9062)**
of a mean 11.8-command episode; the positional window over the model's
actual input (ctx+probe) scores 0.4258 / 0.6328 / 0.7852 / 0.9141 /
0.9961 at X = 64/128/192/256/320 and first crosses at **X=256** of a
~298-token episode.

**Binding consequence**: intermediate `gate_ff` values are read against
this table — a climb to 0.53 is the w=2 ceiling, not partial binding —
and the table is the companion rider to every reported `gate_ff`, exactly
as the 0.309 floor is.

**Load-dependent crossings (NEW, not in the panel), for §4.2 R-sweep
SCORING**: R=3 crosses at w=4 (0.9258) of 6.1 commands and X=256; R=4 at
w=6; R=6 at w=8; R=8/10/12 never cross within w ≤ 12. Consequence: a high
EM at R=3 is **weaker evidence** than the same EM at R=6+, and the
sweep's SLOPE is the endpoint. This binds the battery/eval package's
ceiling riders; it does not affect this wave's control gate (R=6).

**Streamer hang guard, measured** (ff_mixture_economics.txt PART D): with
fracs (0, 0, 1.0, 0.0), 20000 draws produced a packed buffer of 0 tokens
(need 8209) and 20000 rows in the aligned queue with `Streamer._refill`
still spinning — the trainer would hang at step 0 with no error and no
log line. **LM > 0 is a mechanical requirement**, now asserted at import
over every `MIX_FRACS` row. `ffmix90`'s 0.10 is the smallest
pre-registered value and still leaves ~1 LM step in 43.

### A4.6 Validation rows

48k single cosine (`--cap 48000 --lr-horizon 0`), gate cadence 500,
`--gate-n 256`, bf16, criterion `gate_ff` ≥ 0.9 twice → +2k consolidation
(for a validity control the stopping event IS the validity event, §5).
Planning envelope from the committed vg2 jsonls: FF rows walled **32.3 /
45.8 min** (gptrope s0/s1) and **48.7 min** (bdh pilot) at 48k —
`vg2_ff_gpt_s0.…jsonl`, `vg2_ff_gpt_s1.…jsonl`,
`vg2_ff_bdh_pilot.…jsonl`. The panel's "75 min/row" is a **planning
ceiling**, not a price.

| row | protocol |
|---|---|
| `vg3ff_e90_gpt_s0` / `_s1` | gptrope, `--recipe ffmix90 --batch 16`, seed-init/data 0 and 1 — the named-lever pair |
| `vg3ff_e90b64_gpt_s0` / `_s1` | gptrope, `--recipe ffmix90 --batch 64`, seeds 0 and 1 — the economics ceiling (62.5 answers/step, 3.00M FF episodes/48k) |
| `vg3ff_cur_gpt_s0` / `_s1` | gptrope, `--recipe ffcur`, seeds 0 and 1 — the task-structure pair |
| `vg3ff_cur_bdh_pilot` | bdh mult 32 raw, `--recipe ffcur`, seed 0 — recipe/plumbing sanity only, **no bar, no capability read** (§8) |
| `vg3ff_*_gpt_s2` | CONDITIONAL: the §8 adjudicating third seed, on the variant that split 1/2 only |
| `vg3ff_mixctl_gpt_s0` | CONDITIONAL bridge (§A4.7 clause 3): gptrope, `--recipe mix --batch 16`, seed 0; runs **only after** some variant goes 2/2 |

### A4.7 PRE-STATED READING ORDER (binding; a null may not be
### reinterpreted later)

**Economics arm.**
1. Read the **B=16 pair first**. 0/2 at B=16 **and** 0/2 at B=64 ⇒ **the
   supervision-economics axis is CLOSED for FF at the §A3 protocol
   recipe** (lr 2e-3, 48k cap, fixed step count) — the vector at its
   ceiling and 4.0× volume both insufficient. Not "volume is closed"
   without that scope.
2. B=16 0/2 but B=64 2/2 ⇒ FF is **calibrated at {ffmix90, B=64}**;
   economics was binding through volume; the contrasts-only licensing
   clause below engages and the bridge row runs.
3. B=16 2/2 ⇒ FF calibrated at **{ffmix90, B=16}** (the minimal passing
   variant is the calibrated recipe), and it is read as **confirming the
   LM-interference channel** (§A4.3), not as contradicting arithmetic.
4. Any 1/2 ⇒ the §8 third adjudicating seed (seed-init 2) on that variant
   only, before any branch is taken.

**Curriculum arm.** The S1-end read at it=20000 is taken on
`gate_ff_value`/`gate_ff_unset` and `gate_ff_s1` — **never** on the raw
gate (§A4.4).
5. **Rising but below 0.45 at S1-end** ⇒ **RE-CUT the schedule** (this is
   the PRIMARY branch, pre-authorized: one re-cut amendment, appended
   here, stating the new cuts and their measured answer-exposure).
6. **Flat at the floor at S1-end** ⇒ the curriculum lever **closes**:
   retrieval is not forming even where the basin does not exist, so FF
   inherits U's diagnosis (§A3) rather than an FF-specific result.
7. Terminal signatures: `gate_ff` pinned at 0.309 = basin held;
   **value-EM high / unset-EM ≈ 0** = "retrieval formed, erase rule did
   not" — a genuinely new diagnostic state, below bar, and the signature
   that indicates the deferred EE lever (§A4.9); **value-EM mid /
   unset-EM high** = the constant basin plus recency noise, which
   **collapses onto U's shared recency diagnosis** and is not scored as
   an FF-specific finding; ≥ 0.9 twice = pass.

**Joint reading across the two arms.**
8. Economics censors **and** curriculum passes ⇒ the constant-answer
   basin is the mechanism and **`ffcur` becomes the FF recipe**.
9. Both pass ⇒ the cheapest passing recipe is certified for 8B (`ffcur`
   carries no batch/VRAM change; `ffmix90` carries no schedule state —
   the tie-break is measured cost at manifest time, stated in the
   certifying amendment).
10. Both censor ⇒ FF's failure **collapses onto U's open diagnosis**
    (one shared cause, handled in the U ladder), and the EE iteration
    (§A4.9) is launched only on the pre-stated S3-shock signature.

**Contrasts-only licensing (the crux, binding).**
- A 2/2 family-pure pass discharges the §2.1/§8 H1-form task-validity
  obligation for FF **at the calibrated recipe** (family-pure, same
  vector and B). BDH FF arms become interpretable for absolute capability
  reads **at that recipe only** — that is the like-for-like cell.
- It does **NOT** license absolute FF verdicts from **frozen-mix** 8B
  cells. Measured gap: `mix` delivers **5.25 FF answers/step**
  (u_plateau_readouts.txt PART E) vs 15.65 family-pure at B=16 and 62.51
  at B=64 — a **≈3.0× / ≈11.9×** supervision deficit that the validity
  gate deliberately does not probe (§6.7 chose family-pure to exclude
  mixture interference; the same choice cuts the other way for
  licensing). Frozen-mix FF cells stay interpretable as **contrasts**
  (arm vs arm at matched economics, paired seeds / shared stream, §7), so
  the §4 matrix's B1a-vs-B0 FF reading survives — but a mix-cell FF null
  **must not** be read as "arm lacks FF" absolutely, and the starred
  B1a/B3 FF cells' pass predictions **must not** be scored falsified from
  a frozen-mix cell alone.
- **The bridge row is the only thing that closes that gap**:
  `vg3ff_mixctl_gpt_s0`, gptrope on the frozen `mix` at 48k. `gate_ff` is
  logged every 500 in every mix run (`GATE_FAMILIES`) and the mix
  criterion (`gate_k4` ∧ `gate_u_latest` ∧ `gate_u_retain`) will not
  fire, so the row trains to cap censored and yields the full `gate_ff`
  curve. **≥ 0.9** ⇒ frozen-mix FF economics suffice and the 8B FF
  columns are fully licensed for absolute reads. **Floors while
  family-pure passed** ⇒ frozen-mix FF cells are declared **economically
  censored** for absolute reads, and the remedy goes through the §3
  freeze rule (amend the mix FF share, with a validity re-run for the
  changed family — or attach family-pure FF add-on cells at the
  calibrated recipe to the 8B arms).

### A4.8 Where the measurement supersedes the panel (measured wins)

| quantity | panel / critic | binding (committed benches) |
|---|---|---|
| ffcur stage laws P(`<unset>`) | 0.0000/0.2517/0.3315 (seed unstated); critic 0.0000/0.2510/0.3372 @seed 0 | **0.0000 / 0.2501 / 0.3302** (seed 4242 pinned, n=20000) |
| ffcur ep_len / dist per stage | 296.0/296.1/296.4; 165.8/152.4/144.6 | **295.9/296.2/296.5; 166.0/153.8/144.7** |
| LM surviving tok/step, ffmix B=64 | 1812–1824 (designer); 1754 (critic) | **1745.3 / 1745.4** (both seeds) |
| LM surviving tok/step, ffmix90 B=64 | 667–676 (designer); 728 (critic) | **680.6 / 581.5**, mean **631** (LM batches are rare here — the honest read is the seed pair) |
| LM-interference ratio | ~2.5× (brief) / 2.7× (critic) | **2.78×** (2-seed mean 442 → 159; per-seed 2.60× and 3.01×) |
| aligned-lane ceiling fraction | 15.2/16 = 95% | **15.01–15.04 = 94%** (the 15.2 headline is `ff_severing_survival.py`'s refill-before-queue-check; reading unchanged) |
| B=64 FF episode volume | 4.2× | **4.0×** (3.00M vs 0.75M per 48k) |
| positional-window convention | — | measured over **ctx+probe** (the model's input): 0.4258/0.6328/0.7852/0.9141; over ctx alone the same readout gives 0.4492/0.6523/0.8008/0.9219 — the committed script uses ctx+probe and says so |
| vg2 FF row wall | 75 min (design est) | **32.3 / 45.8 / 48.7 min** (committed vg2 jsonls) — est_minutes is a planning ceiling |

Everything else reproduced bit-exactly, including 79/256, 177/256, the
readout table, {1:81, 2:99, 3:76}, `leak_stale` 96/256 and 175/256, the
w-lookback family and its w=8 crossing, and the answers/step tables.

### A4.9 Explicit-erase (EE): DEFERRED to iteration 4 (Mallory,
### 2026-08-17)

No `--ff-explicit-reset` flag, no `explicit_reset` knob and no EE pool
exists anywhere in the tree, and this amendment creates none. Reason: EE
pools are a **new distribution** and carry their own SH-audit obligation
(fresh closed-form family on the realized EE pools, own floor rider, own
byte-identity baseline) — there is no reason to pay that until the
curriculum answers. EE is launched only on the pre-stated signatures of
§A4.7 clause 7 (climbs during S1/S2 and is recaptured at the full
`<unset>` rate; or value-EM high with unset-EM ≈ 0), and only through its
own amendment.

### A4.10 Obligations before any FF row launches

1. **GPU**: a 300-step **B=64** gptrope smoke including one `save_full`
   under `.gpu.lock` (VRAM, it/s, aligned queue ≈3.4k rows mid-cycle)
   before any `ffmix90`-B=64 spec is manifested. B=64 does not fit the
   BDH form on a 24 GB card (bdh mult-32 measured 7000 MB at B=16, §8
   costing); a future B=64 BDH recipe would be `--accum 4` at B=16 and
   gets its own mini-prereg.
2. No `p8ops` spec json exists yet; `spec_parse_check` must dry-run clean
   for all four invocations (ffmix90 B=16 / ffmix90 B=64 / ffcur / bdh
   ffcur pilot) before manifest.
3. `gate_families.md` carries its own append-only amendment for the three
   new logged keys (`gate_ff_value`, `gate_ff_unset`, `gate_ff_s1`);
   this file binds their **meaning and non-gating status**.

### A4.11 H1-form (unchanged)

Every row here is control calibration. No BDH conclusion of any kind
follows from any FF cell until a recipe iteration passes the control, and
even then only at the calibrated recipe and only as scoped by the
contrasts-only rule (§A4.7). The 8B unlock matrix's FF column — including
the starred B1a/B3 state-editability cells, which are FF-criterion
cells — stays blocked.

---

## Amendment 5 (2026-08-17) — vg3 PAR: the head-to-head, k-curriculum vs
## repaired running-parity (machinery `a77eaad`; measurements in
## `results/p8/bench/par_curriculum_shortcuts.{py,txt}` and
## `results/p8/bench/par_rp_shortcuts.{py,txt}`)

Source: `remedy_proposals_draft.md` §3 — PAR-k-curriculum and
PAR-alternative-to-curriculum (PAR-RP), both from the 12-agent remedy
panel (ledger §R2), approved by Mallory 2026-08-17 with **decision 3: the
head-to-head is BOUGHT** — both arms ship, because the two designs
disagree mechanistically in a way argument cannot settle. Panel numbers
have no standing; every number below is re-taken from the committed bench
scripts or recomputed here from the committed vg1 jsonls, and §A5.8 lists
each supersession. No PAR eval byte moves; the `gate_par` criterion is
untouched in both arms.

### A5.1 Mechanism targeted: shortcut adoption **plus recapture**, not
### starvation

Amendment 2 item 3 already recorded PAR's failure as shortcut adoption
and stated "density remedies are not indicated". The vg1 re-analysis
(recomputed for this amendment from `results/p8/fleet/vg_par_gpt_s0.…
jsonl`, `vg_par_gpt_s1.…jsonl`, `vg_par_bdh_pilot.…jsonl`, 97 gate reads
each) sharpens it into two facts:

1. **The control oscillates between the two constant basins — a saddle,
   not learning.** Classifying each gate read by which parity the model
   emits (even-side cells k8,k16 vs odd-side k7,k15), `vg_par_gpt_s0`
   flips sign **32 times** across its 97 reads (33 if the all-zero it=0
   read is counted as a transition — the panel's figure), and
   `vg_par_gpt_s1` flips **24 times**. gpt_s0's `gate_par` is **0.000 at
   every one of its 97 reads**; gpt_s1's single non-zero `gate_par`
   (0.4258 at it=22500, all four cells in 0.426–0.621) is the **crossing
   transient of a sign flip** — constant-even at 23000 and constant-odd
   at 23500 — not a counting event. NEW relative to the panel, which
   quoted the 0.426 without noting it is the flip transient.
2. **The BDH pilot acquired counting and was RECAPTURED.** pair-min{7,8}
   reads 0.969 / 0.973 / 0.949 / 0.969 / 0.973 / 0.973 at it = 45000,
   45500, 46000, 46500, 47000, 47500 — six consecutive gates — then
   **0.590 at the final read (it=47999; k8 0.973 → 0.590)**. Throughout
   that window k15 = 0.000 and k16 = 1.000, i.e. the high-k pair stayed
   pinned at the constant-even readout and `gate_par` stayed 0.000: the
   acquisition was **small-k only**, which is exactly the bounded-window
   signature named in §A5.4.

So the PAR problem is **basin escape AND basin retention**, and the
closed explanations do not reach it: budget is closed (the U lesson,
§A5.7 R6), density is closed by construction here — `--data par` has
**no packed lane**, every row is episode-aligned including LM filler, so
survival is 1.000 and there is nothing to sever or to un-sever
(par_curriculum_shortcuts.txt PART D). Starvation is not the mechanism;
supervision geometry and presentation order are.

### A5.2 Machinery: two arms, both TRAIN-lane only, one lever per row

Landed at `a77eaad` (`p7/data_tasks.py`, `p7/gates.py`, `p7/train.py`);
**PAR1/PAR2** in the `data_tasks` docstring are normative.

**Arm A — k-curriculum** (`--par-curriculum`): `make_par_episode(k_lo=)`
+ `ParStreamer.set_k_window` + `par_stage_v1(it, k_hi)`, with the
schedule constants at module level (`PAR_WARM_END` 6000, `PAR_RAMP_END`
18000, `PAR_WARM_LO/HI` 2/5): warm k ~ U{2..5} to 6000, top ramping to
`--par-k-hi` by 18000, then **the frozen D9 law U{0..k_hi} for the last
30k of a 48k cap**. `k_lo = 2` is the anti-presence mechanism (on a naive
U{0..1} warm stage marker-presence scores 1.000 on train; with every
episode carrying markers it degenerates to a constant, and the warm
window's two even + two odd values pin **both** constants at 0.5070).
Logs the in-window diagnostic pair `gate_par_k3` / `gate_par_k4` (the
already-registered §4.3 cells 1080/1081, from the existing `preds_par`
cache — no new pool), **logged, never gating**. Gate-cost delta, counted
not estimated: the criterion gate is 4 cells × n=256 = **397,312** forward
tokens; the two diagnostics add **198,656 (+50.0%)**.

**Arm B — running parity** (`--par-running-frac`):
`make_par_running_episode` + `ParStreamer(running_frac=)`. **The shipped
law is the CRITIQUE'S repaired one**, not the designer's: p ~ U{112..383};
prefix-scaled band (last marker ~ U{p−96, p−1}, the other c−1 uniform
below it — D9's R15 decorrelation carried into the running half);
c|even ~ U{2,4..16}, c|odd ~ U{1,3..15}; row length exactly 390 with ONE
supervised token at index p+4. Self-tests over 20000 draws (PART A):
P(odd) 0.5031, per-p-octile P(odd) 0.488–0.520, corr(c,p) +0.0047, exactly
c markers in the prefix and 0 after the probe on 20000/20000, last marker
in [p−96, p−1] on 20000/20000. `gate_par_run` is **MANDATORY** whenever
`running_frac > 0` (seed **1177**, n=256, with per-episode (p, c) metadata
cached for 4 p-quartile and 3 count-bin splits = 8 logged keys), **never
a criterion term**, seed-collision asserted at import against every
committed band. Gate-cost delta, counted: **+64,871 tokens = +16.3%** (its
rows end at the probe — mean 253 tokens vs 388).

**Guards** (one lever per row): `--par-curriculum` × `--par-running-frac`
refused; `--par-unary` × `running_frac > 0` refused in argparse **and**
asserted in the `ParStreamer` constructor; both flags refused outside
`--data par`; `running_frac` range-checked. Resume safety is **two-layer**:
`par_curriculum` and `par_running_frac` join the real `CRITICAL_ARGS`
comparison, **plus** a `POST_HOC_CRITICAL` block inside `check_cfg` that
raises unconditionally — **not downgradeable by `--allow-cfg-change`** —
when a saved-args dict lacks the key while the flag is set (the
`align_queue`-refusal precedent). Both paths are proven in
`p7/test_harness.py::test_par_arm_flags`.

**D9/D10 scope**: D9 is **not amended** — it governs every PAR eval pool
and the terminal train draws, and Arm A's frozen phase *is* D9's
k ~ U{0..k_hi}. The running law is a **new train-lane law** that appears
at eval exactly once, as the logged-only `gate_par_run` pool. D10 (PAR
.75 / LM .25) is unchanged; at `running_frac 0.5` the PAR .75 splits into
terminal .375 / running .375.

**Byte identity** (baselines recorded at `6dbedb5` before any edit and
re-verified after — par_curriculum_shortcuts.txt PART E): **all 32 PAR
eval pools** (16 plain + 16 unary, k ∈ {0,1,3,4,7,8,15,16,23,24,31,32,
47,48,63,64}) equal pre/post, gate cells 1084 `83718c6d…`, 1085
`39f6e0ca…`, 1092 `15a29a39…`, 1093 `080f27b4…`; pinned as
`PAR_POOL_SHAS` / `PAR_UNARY_POOL_SHAS` in
`test_tasks.py::test_par_eval_pool_bytes` (verified green by this
filing). Stream goldens: `ParStreamer(31)` `738413cd…`,
`ParStreamer(31, unary_ref=True)` `b3b3963c…`, `ParStreamer(19)`
`dcdf3298…` all equal pre/post — **no golden retired** — plus one NEW
golden for the remedy config, `ParStreamer(31, running_frac=0.5)`
`5fbff9cb…`. Mechanism: `k_lo` defaults to 0 so `rng.randint(k_lo, k_hi)`
consumes the identical stream, and the running coin is drawn **only** when
`running_frac > 0` (short-circuit).

### A5.3 Measured economics (never estimated)

Real `ParStreamer`, B=16, T=512, 600 steps, seed 7.

Arm A is **density-neutral** (par_curriculum_shortcuts.txt PART D): PAR
answers/step 12.05 frozen-law / 11.81 warm / 11.90 ramp-mid / 12.01
ramp-end (max |Δ| 0.242 = binomial draw noise at 600 steps), against the
draw expectation B × par_frac = 12.0. **Survival 1.000, executable**: PAR
answers/step == PAR rows/step in every cell. LM is 370.6–391.6 supervised
tokens/step on 3.95–4.19 aligned LM rows/step — **short aligned rows, not
a packed lane**. The design's "LM packed survival, stage-invariant" names
a lane that does not exist and is **struck**.

Arm B **halves terminal-law exposure** — the arm's intended bet, recorded
as a known cost (par_rp_shortcuts.txt PART D): at `running_frac 0.5` the
total is unchanged at 11.87 answers/step but terminal drops **12.05 →
6.00** (0.498×; **578k → 288k** terminal answers over a 48k cap) with
running at 5.87; at the escalation value 0.75 terminal drops to 3.01. A
slow terminal curve is therefore ambiguous between mechanism failure and
halved exposure unless this number is carried — so it is carried, here
and in every RP report.

**Exposure the Arm-A schedule buys** (PART D): warm 6000 steps ≈ **72k**
supervised answers; ramp 12000 ≈ **145k**; frozen law 30000 ≈ **362k**.
See §A5.7 R5 — 72k is well below the ≈286k first-movement precedent that
re-cut ffcur's S1, and the reading order handles it rather than hiding
it.

### A5.4 Shortcut-ceiling statement for PAR (standing rider, both arms)

**Arm A, train side** (full audited family — constants, parity(ep_len),
marker-presence, parity(band-count), parity(last-mark-pos), bounded
suffix windows w ∈ {96,192,288}, and FITTED first/last-position and
window-count classifiers, fit and tested on disjoint 20000-draw sets,
seed 4242 — par_curriculum_shortcuts.txt PART B):

- **Warm window U{2..5}: family max 0.5930 (parity form of the w=288
  bounded counter) / 0.6583 (its fitted-count form).** The design's
  "warm-stage family max ≤ 0.50 + noise" is **REFUTED and is not what
  ships**; the critic's ~0.589 is the parity form. What the design got
  right survives: both constants 0.5070 and presence 0.5070 (dead,
  because k_lo = 2).
- Ramp: the constant transient peaks at **0.5969** (hi = 6, i.e. 3/5 of
  the window); the fitted w=288 counter is the argmax at **every**
  window, decaying 0.6406 (hi=6) → 0.5575 (hi=16).
- Final law U{0..16} = the vg1 distribution verbatim: constants 0.5264
  (= 9/17), presence 0.5315, parity(w=288) 0.5799, fitted w=288-count
  0.5949.
- **Criterion side** (the frozen cells 7/8/15/16 at seeds
  1084/1085/1092/1093, pair-min as `gate_par` takes it — PART C):
  constants pair-min 0.0000, presence 0.0000, parity(band-count) 0.4023,
  parity(last-mark-pos) 0.4766, parity(w=192) 0.5000, parity(w=288)
  **0.5117** (the family max), fitted w=288-count 0.0039. **Family max at
  the criterion 0.5117 vs the 0.9 bar**, and it is invariant across
  curriculum phases because the curriculum adds no eval distribution.
- **NAMED FAILURE SIGNATURE (new, binding on the reading)**: a
  warm-taught bounded counter appears as **{3,4} passing while {15,16}
  sticks near 0.6**. That is the bounded-window basin, **not** progress —
  and it is exactly the shape of the vg1 BDH pilot's small-k acquisition
  (§A5.1 fact 2). Clearing 0.9 at {15,16} requires k resolved to ±1, i.e.
  counting the whole 384-token body (w=384 scores 1.0000 and IS the
  task).

**Arm B, the running law** (committed audit family, fit 100000 / test
100000, seed 4242, binomial sd 0.0016 — par_rp_shortcuts.txt PART B):
constants 0.5003, parity(ep_len) 0.5003, presence 0.5003, parity(p)
0.5005, fitted threshold-p 0.4996, parity(last-mark-pos) 0.5009,
parity(gap last→probe) 0.5006, parity(window-16/32/64/96)
0.5035/0.5039/0.5090/**0.5203**, fitted window-16/32/64/96-count
0.5013/0.5060/**0.5148**/**0.5282**. **FAMILY MAX 0.5282.** Verdict
against the pre-registered launch block (> 0.55 blocks): **NOT
BLOCKED.**

- **The critique's "every committed audit-family member ≤ 0.510" does NOT
  reproduce** and must not be carried as written: three members exceed it
  (the three bolded above). Diagnosed cause: the repaired c-supports are
  **mean-unmatched** — E[c|even] = 9.0 vs E[c|odd] = 8.0 — so any
  estimator of count MAGNITUDE carries a sliver of parity. It is a 1–3
  point effect at the widest bounded window, far below the block and
  below the same member's terminal-law counterpart.
- **The repair was necessary, measured**: the designer's ORIGINAL law
  scores presence **0.5514** and parity/fitted window-64 **0.5682** —
  both above its own 0.55 launch block (PART A).
- **Matched-refuge statement** (SH-U2 style, replacing "no refuge by
  construction"): the strongest 2-gap spacing-Bayes readout scores
  **0.5783 on the running law vs 0.5761 on the frozen D9 terminal TRAIN
  law the controls already train** — a matched refuge, not a regression;
  the critique's (d0,d1) variant reproduces at 0.5523 / 0.5761. Every
  bounded committed member is **below** its terminal-law counterpart
  (deltas −0.025 to −0.032).
- **Wide windows are partly the task**, stated rather than hidden: a
  trailing window of w tokens contains the whole prefix whenever p ≤ w.
  Under p ~ U{112..383}: P(p ≤ 192) = 0.298, P(p ≤ 288) = 0.651,
  P(p ≤ 96) = 0.000 — which is why p_min was raised to 112 and why the
  committed family stops at w = 96.
- `gate_par_run`'s own pool floor: realized P(odd) 0.4727 at n=256, so the
  **constant readout scores 0.5273 on that exact pool** — LOW ≤ 0.6 sits
  ≈0.07 above the pool's own floor and HIGH ≥ 0.9 far above it (PART E).

Both tables are **standing riders**: every reported `gate_par` carries the
criterion-side family max (0.5117), and every reported `gate_par_run`
carries its 0.5273 constant floor and the 0.5282 family max.

### A5.5 Validation rows

48k single cosine, gate cadence 500, `--gate-n 256`, bf16, criterion
`gate_par` (min over the trained-range pair cells) **unchanged in both
arms**; §8 discipline unchanged, including the PAR exception (the fixed
depth transformer is the positive control only on the trained-range
curve; PAR's positive control proper is the CoT/restate arm, 8C.3).
Planning envelope from the committed vg1 jsonls: PAR gptrope rows walled
**14.9 min** (`vg_par_gpt_s0`) and **9.2 min** (`vg_par_gpt_s1`) at 48k,
bdh pilot **39.6 min** — the design's "~75 min/row" is a planning
ceiling, not a price.

| row | protocol |
|---|---|
| `vg3par_cur_gpt_s0` / `_s1` | gptrope 12×256 SDPA, `--data par --par-curriculum --par-k-hi 16`, seed-init/data 0 and 1 |
| `vg3par_rp_gpt_s0` / `_s1` | gptrope, `--data par --par-k-hi 16 --par-running-frac 0.5`, seed-init/data 0 and 1 |
| `vg3par_cur_bdh_pilot` | bdh mult 32 raw, curriculum arm, seed 0 — plumbing sanity only, **no bar, no capability read** (§8). The arm is chosen because vg1's recapture dynamics make the curriculum trajectory the more informative smoke |
| `vg3par_{cur,rp}_gpt_s2` | CONDITIONAL: the §8 adjudicating third seed, on whichever arm split 1/2 |

Tags are distinct per arm on purpose: both panel designs proposed
`vg3_par_gpt_s0` for their own arm, and a head-to-head cannot reuse a tag
(the trainer's tag-reuse guard would refuse it anyway).

### A5.6 PRE-STATED READING ORDER (binding; a null may not be
### reinterpreted later)

**R1 — either arm 2/2 ⇒ that arm's recipe IS the PAR recipe.** The
certified arm binds onto **all future PAR arms, including the 8B BDH
wave** (the k-curriculum critic's amendment-scope repair, adopted): a
future PAR arm that does not run the certified recipe is not
interpretable against the §4.3 criterion.

**R2 — both 2/2 ⇒ the cheaper machinery is certified** and the other arm
is retained as supporting evidence. Cheapness is measured, not asserted:
Arm B carries no schedule state and no resume-phase surface and costs
+16.3% of PAR-gate forward tokens; Arm A costs +50.0% and adds a phase
boundary to every resume. The certifying amendment states the comparison
it used.

**R3 — both 0/2 with `gate_par_run` HIGH (≥ 0.9)** ⇒ running parity was
acquired but the count axis was not: a **count-resolution ceiling**. Next
branch is **task scale — shrink k_hi 16 → 8 with cells {3,4,7,8}**. That
is an eval-pool-changing redesign (pool and golden retirement stated up
front, fresh SH audit on the new cells, its own amendment).

**R4 — both 0/2 with `gate_par_run` LOW (≤ 0.6)** ⇒ each arm escalates
within its own mechanism, one lever per iteration:
- Arm B: raise `running_frac` to **0.75** (terminal exposure drops to
  3.01 answers/step — the known cost is restated at that decision), OR
  hand the family to Arm A with this result as its prior.
- Arm A: **(i)** no seed leaves the {3,4} floor by it=6000 ⇒ **double the
  warm** (0–12000, ramp 12000–24000) — and see R5, which pre-classifies
  this case; if a doubled warm also never moves {3,4}, PAR at body 384 is
  miscalibrated for ~30M and the shrink-the-task axis of R3 is invoked.
  **(ii)** {3,4} acquired then decaying during the ramp while {15,16}
  never rise (the recapture signature, and the vg1 pilot's exact shape)
  ⇒ **slow the ramp** (`PAR_RAMP_END` 30000).

**R4b — `gate_par_run` in the middle zone (0.6 < x < 0.9)** ⇒ the
raise-`running_frac` branch of R4, not a closure.

**R5 — warm-length calibration, pre-classified so a null cannot be
over-read.** The approved schedule buys only **72k** supervised answers
in the warm phase (§A5.3) against the ≈286k first-movement precedent that
re-cut ffcur's S1; even the design's own warm-doubling branch reaches only
145k. Therefore: an Arm-A 0/2 **in which `gate_par_k3`/`gate_par_k4`
never leave the floor by it=6000** is pre-classified as **"warm too
short" → the R4(i) doubling branch**, and is **NOT** a closure of the
curriculum lever. Only an Arm-A 0/2 with the {3,4} pair moving (and then
decaying, or plateauing under the frozen law) reads on the mechanism. The
coordinator may instead re-cut `PAR_WARM_END` / `PAR_RAMP_END` **before**
launch; that is its own append-only amendment and it supersedes this
clause's exposure numbers.

**R6 — budget is NOT a PAR branch.** The U lesson binds: no outcome of
this wave licenses raising the cap, and the k-curriculum design's "budget
is the last lever if the curve is rising everywhere" clause is
**explicitly not adopted**. A plateau closes a lever; it never buys steps.
Claims stay protocol-level rates with seed budgets, never per-cell
outcomes.

**R7 — 1/2 in either arm** ⇒ the §8 adjudicating third seed (seed-init 2)
on that arm; majority governs.

**R8 — reading `gate_par` itself.** `gate_par` = min over the four
trained-range cells; a criterion stop is never a capability verdict
(§6.4), the k > 16 curve cells are not read from a gptrope row (§8 PAR
exception), and any nonzero `gate_par` is checked against the sign-flip
transient signature of §A5.1 before it is called counting.

### A5.7 The RP c-support asymmetry: an OPEN decision, recorded

The residual leak in Arm B's family (fitted trailing-window counters
0.5148–0.5282) comes from E[c|even] − E[c|odd] = 1. A mean-matched
variant (e.g. c|even ~ U{2,4..14}, c|odd ~ U{1,3..15}, both mean 8) would
likely remove it, **but that is a different law from the one approved**,
so it was not implemented or shipped. It is recorded here as a decision
for the coordinator with its mechanism measured; if it is ever adopted it
is a new law, a new golden, a fresh audit table and its own amendment. In
the meantime, every RP result carries the 0.5282 family max and the
0.5783 / 0.5761 matched-refuge pair.

### A5.8 Where the measurement supersedes the panel (measured wins)

| quantity | panel / critic | binding |
|---|---|---|
| warm-stage family max (Arm A) | "0.50 + noise" (design); ~0.589 (critic) | **0.5930 parity / 0.6583 fitted** (w=288 bounded counter) |
| RP audit family | "every committed member ≤ 0.510" | **max 0.5282**; three members above 0.510 — the claim does not reproduce and is not carried |
| RP matched refuge | 0.557 running / 0.588 terminal | **0.5783 running / 0.5761 terminal** (strongest variant differs by law: (d1,d2) running, (d0,d1) terminal, the latter reproducing at 0.5523 / 0.5761) |
| RP designer's original law | presence 0.556 / window-64 0.572 | **0.5514 / 0.5682** — same sign, same verdict (above its own 0.55 block) |
| `gate_par_run` gate cost | "~1/4 of the PAR gate" | **+16.3%** counted exactly (mean row 253 vs 388 tokens); the {3,4} diagnostics' +50% DOES reproduce exactly |
| committed `shortcut_audit.md` PAR line (terminal train law, w=288) | 0.587 (2000-fit/2000-test) | **0.5801 parity / 0.5949 fitted** at 200k/100k draws — same conclusion, ±0.008 |
| vg1 constant-sign flips, gpt_s0 | 33 | **32** resolved flips across 97 reads (33 counting the all-zero it=0 read); gpt_s1 **24** |
| vg1 gpt_s1 "best pair-min{7,8} 0.426" | quoted as a partial-counting datum | **the flip transient** at it=22500 (all four cells 0.426–0.621, constant-even at 23000, constant-odd at 23500) |
| vg1 bdh pilot recapture | 0.949–0.973 ×6 gates, k8 0.973 → 0.59 | **reproduces exactly** (45000–47500; 0.590 at it=47999), with the added fact that k15/k16 stayed 0.000/1.000 throughout |
| PAR row wall | ~75 min (design est) | **14.9 / 9.2 min** gptrope, **39.6 min** bdh pilot (committed vg1 jsonls) |

### A5.9 Obligations before any PAR row launches

1. No `p8ops` spec exists (`p8ops/specs/vg3_par_*.json`);
   `spec_parse_check` must dry-run clean against the §A5.5 row table
   before manifest. The trainer's `--parse-only` contract already prints
   `par_curriculum` / `par_stage_breaks` / `par_running_frac`.
2. No GPU smoke of either arm has been run (the packages were CPU-only
   apart from the CUDA test suites). A 300-step smoke including one
   `save_full` under `.gpu.lock` is taken before manifest, as the FF wave
   requires.
3. Checkpoint retention on every row: R3/R4 depend on reading
   `gate_par_run` and the {3,4} pair against the final state.

### A5.10 H1-form (unchanged)

Every row here is control calibration. No BDH conclusion of any kind
follows from any PAR cell until an arm passes the control — and the BDH
pilot's vg1 small-k acquisition is **not** an exception: it is a no-bar
plumbing observation on a family whose control has never passed, and
under §A5.4's named failure signature it is precisely the shape a
bounded-window basin produces. The 8B unlock matrix's PAR column stays
blocked.

---

## §R2 ledger (2026-08-17) — the vg3 remedy design panel, and how these
## three amendments were checked

**Panel**: 12 agents overnight — 6 independent designers (2 per family,
deliberately opposing lenses: diagnosis-first vs lever-first for U,
mixture-economics vs task-structure for FF, k-curriculum vs
running-parity for PAR) and 6 adversarial critics, one per design.
**Outcome: 6/6 verdicted repairable, 0 fatal.** Full designs and
critiques: `results/p8/design_review/remedy_panel_20260817.json`
(`.designs` / `.critiques`, matched by `design_name`; each critique's
`repairable_flaws` and `strongest_version` were treated as mandatory
repairs, not suggestions). Coordinator synthesis, explicitly non-binding:
`results/p8/prereg/remedy_proposals_draft.md`. Trigger:
`results/p8/vg2_verdict.md`.

**Mallory's three modifications (2026-08-17), carried in Amendments 3–5**:
(1) U's B=32 hedge pair dropped — the multiprobe row carries the
economics axis, one lever per row; (2) FF explicit-erase deferred to
iteration 4; (3) the PAR head-to-head bought — both arms ship.

**What the adversarial round bought, recorded because it priced itself**:
one instrument degeneracy (the U primary cell cannot distinguish a
3-fact-window circuit from keyed selection — §A3.2, and the straddle
cells turned out to be degenerate too, which the panel did not know); one
self-blocking law (PAR-RP's original running law failed its own 0.55
launch block at presence 0.5514 / window-64 0.5682 — measured,
`par_rp_shortcuts.txt` PART A, and the shipped law is the critique's
repair); one false shortcut claim deleted (FF's "R2 already kills bounded
lookback", replaced by the computed ceiling table — §A4.5); one
nonexistent measurement struck (PAR's "LM packed survival": `--data par`
has no packed lane); one false resume claim fixed (PAR `CRITICAL_ARGS`,
now two-layer); and several designer numbers that drifted under
reproduction.

**Provenance discipline applied to the panel itself.** Panel-round
numbers were uncommitted and had no standing. Every number in Amendments
3–5 comes from a committed bench script
(`u_plateau_readouts.{py,txt}`, `ff_task_structure.{py,txt}`,
`ff_mixture_economics.{py,txt}`, `par_curriculum_shortcuts.{py,txt}`,
`par_rp_shortcuts.{py,txt}`) or from a committed measurement file
(`results/p8/fleet/*.jsonl`), and each amendment carries a table of the
places where the measurement **supersedes** the panel (§A3.8, §A4.8,
§A5.8).

**Checks run by this filing before the amendments were written**: all
five bench scripts re-run from the committed tree at `a77eaad` —
`ff_task_structure`, `ff_mixture_economics`, `par_curriculum_shortcuts`
and `par_rp_shortcuts` reproduce their committed `.txt` **byte for
byte**; `u_plateau_readouts` reproduces every measured number and differs
in exactly one place, the loss-normalization line number, which the
script locates **by pattern** at run time (`:840` when it was committed
at `d2994a0`, `:1019` at HEAD after the FF and PAR commits, `:748` in the
panel) — the expression is unchanged and the line number is not an
invariant. The pinned pool hashes were re-verified green
(`test_u_eval_pool_bytes`, `test_ff_eval_pool_bytes`,
`test_par_eval_pool_bytes`), and the FF gate cell's 79/256 `<unset>` /
177/256 answer-in-ctx / 0 context occurrences and the U primary splits
129/127/83 were re-derived independently from the generators. The vg1 PAR
re-analysis in §A5.1 was recomputed from the committed
`results/p8/fleet/vg_par_*.jsonl` (and it moved one panel number: 32
resolved sign flips, not 33).

**Machinery commits bound by these amendments**: U `d2994a0`, FF
`6dbedb5`, PAR `a77eaad` — all with `p7/test_harness.py` ending "ALL
HARNESS TESTS PASS" and `p7/test_tasks.py` ending "ALL TASK TESTS PASS"
on their trees.

**Standing**: this ledger records process, not results. Nothing in the
vg3 wave has run; the H1-form rule is untouched by all three amendments
(§A3.10, §A4.11, §A5.10).

---

## Amendment 3 correction (2026-08-17) — vg3 U verifier fix pass
## (machinery `b404a4c`; every number below re-measured by this
## filing, scripts named inline)

The vg3 U adversarial verifier returned **fix_required** with 10
findings against Amendment 3. This filing reproduced **all ten** with
its own measurements — none was disputed — and closes each one here or
in the machinery commit. Nothing in the wave has run; no U row has
launched.

**Append-only discipline.** Amendment 3's filed text is not edited. Each
subsection below names the clause it **supersedes** and the superseding
text is the one that binds. Where a subsection only ADDS a branch, it
says so, and the filed text stands unchanged beside it.

**Why this is worth a fix pass rather than a launch.** Findings 2, 3 and
5 are holes in the READING ORDER: an outcome the wave can produce with
no pre-stated reading is exactly how a future session reinterprets a
null in its own favour, and three of the six rows could produce one. The
$4-scale cost of the wave is not the quantity being protected here.

### §A3C.0 The ten findings and where each is closed

| # | severity | finding (verifier's words, compressed) | closed in |
|---|---|---|---|
| 1 | major | U flags absent from `POST_HOC_CRITICAL`: a pre-vg3 checkpoint resumed WITH a U flag is silently accepted | §A3C.1 (machinery + harness test) |
| 2 | major | no pre-stated reading for "fires on the primary cell, load-sweep re-score floor-flat" — the EXPECTED mode for `u_diag_evaldist_s0`; "floor-flat" carries no number | §A3C.2 (new branch + numeric bars) |
| 3 | major | `u_diag_base_s2` has no pre-stated reading for ANY positive outcome | §A3C.3 (new rule R10) |
| 4 | major | §A3.5's "2.09× at 1.00× eval-matched" omits the WEIGHT consequence of mean-over-supervised-tokens normalization | §A3C.4 (measurement + bounded null) |
| 5 | major | R2b's remedy has no executable path in the shipped tree | §A3C.5 (`--crit-arm-it` shipped; R2b restated) |
| 6 | minor | §A3.9's "~29% longer in supervised tokens" contradicts the family's own +110% | §A3C.6 |
| 7 | minor | `--u-cell`×`--u-multiprobe` and `--u-curriculum`×`--u-multiprobe` silently accepted | §A3C.7 (both refuse) |
| 8 | minor | `p8diag/u_overfit.py` does not exist and its knobs are unregistered | §A3C.8 (shipped + registered) |
| 9 | minor | the mandatory load-sweep re-score has no committed script | §A3C.9 (`p8diag/u_loadsweep.py`) |
| 10 | minor | R8's U-small audit does not explicitly bind the w-lookback ceiling family | §A3C.10 |

**Reproduction record** (this filing's own scripts, not the verifier's):
`check_cfg` probed directly on synthetic pre-/post-vg3 arg dicts; the
guard matrix re-run through `p7/train.py --parse-only`; the readout
family re-implemented from the episode dict and scored on all six plain
cells; supervision economics re-measured through `MixedStreamer.batch`
(B=16, T=512, 300 steps, seed 31) and over 20000 paired `u_train_row`
draws (seeds 909000+i). Every finding reproduced. The three numeric
findings' measurements are committed as
`results/p8/bench/u_verifier_fixpass.{py,txt}` (CPU, deterministic,
every seed and draw count printed beside its number) — panel-style
"~29%" estimates have no standing against it, and neither would mine.

### §A3C.1 (finding 1) The U flags join `POST_HOC_CRITICAL`, and the
### escape hatch stops covering the train law

**Supersedes** §A3.3's clause "`u_cell` / `u_multiprobe` /
`u_curriculum` join `CRITICAL_ARGS` and the args-level `check_cfg` loop,
whose `if k in pa` guard keeps pre-vg3 full checkpoints resumable
(harness full-resume test green)" — the parenthetical named a hazard as
a feature.

Measured before the fix (`check_cfg` called directly): with saved args
LACKING the keys — i.e. every vg1/vg2 U checkpoint — `--u-cell 2,1`,
`--u-multiprobe` and `--u-curriculum v1` were all **ACCEPTED**, while
`--par-curriculum` and `--par-running-frac 0.5` were REFUSED by
`POST_HOC_CRITICAL`. The PAR arms had closed this exact hole one commit
earlier (`a77eaad`) and harness-tested it; U had not.

Aggravator, also measured: `--allow-cfg-change` downgraded a
post-vg3 U-flag mismatch to a WARNING — and §A3.7 R7 prescribes a 96k
continuation, which is precisely the operation that needs that hatch
(`cap` and `lr_horizon` are both `CRITICAL_ARGS`).

**Binding now** (machinery): `u_cell`, `u_multiprobe`, `u_curriculum`
and `crit_arm_it` are members of `POST_HOC_CRITICAL`, which carries two
properties:

1. a `--resume-full` whose saved args LACK the key while the flag is set
   is **refused outright** (`check_cfg`'s `k in pa` comparison cannot see
   it), and
2. a mismatch on any `POST_HOC_CRITICAL` key is **not downgradeable by
   `--allow-cfg-change`**, which continues to buy exactly what R7 needs
   (`cap` / `lr_horizon`) and no longer carries the train law or the
   stopping rule with it.

`p7/test_harness.py::test_u_ladder_flags` pins both, plus the negative
control (a pre-flag checkpoint still resumes with all four flags off)
and the positive control (a warm `--cap` extension still works under the
hatch).

### §A3C.2 (finding 2) The load-sweep re-score: numeric bars and the
### missing branch

**Supersedes** §A3.7 R2's final clause "the lever counts as fired only
if that load read is not floor-flat" — which excluded the row from
R3/R4 without saying what it *was*, and left "floor-flat" as the only
un-numbered term in an otherwise fully numeric reading order.

**Why this is the wave's most likely non-null outcome, not a corner
case.** §A3.2 already records that the frozen seed-898 primary cell
holds exactly 3 facts/episode, so keyed-lookback-w3 == keyed-oracle ==
1.000/1.000/1.000 there. `u_diag_evaldist_s0` trains under `--u-cell
2,1`, i.e. exactly that law, whose complete Bayes solution IS the 3-fact
keyed window. A row that fires the umix conjunction while generalizing
no further than that window is the EXPECTED success mode of the breadth
rung. Re-derived by this filing from the frozen generators (own readout
implementation): facts/episode = K + R exactly; primary 3 facts →
w3 1.000³; load-sweep w3 retain 0.725 / 0.495 / 0.504 / 0.704 / 0.481
with keyed-oracle 1.000³ on every cell — the committed PART A table
reproduces. The verifier's point is that the ENTIRE band between each
cell's floor and its w3 value was unclassified; the three-way below
covers the whole line, so no outcome is left to be named after the data
is seen.

**The discriminating split is `retain`, and only `retain`.** On every
plain load-sweep cell the query-blind `chain-latest` readout scores
**1.000** on `latest` and on `decor` (committed PART A). Those two
splits therefore cannot separate a keyed circuit from a shortcut at
load; they are reported with every re-score and they never classify.

**Bars (binding).** On the retain split of the five plain load-sweep
cells 899 K2R2 / 900 K2R3 / 901 K2R4 / 908 K3R1 / 918 K4R1, at the
phase-wide `--gate-n 256`:

| cell | key-blind envelope KB | w3 ceiling W3 | L1 bar KB+m | L2 bar W3+m | retain n |
|---|---|---|---|---|---|
| 899 K2R2 | 0.350 | 0.725 | **0.450** | **0.825** | 120 |
| 900 K2R3 | 0.308 | 0.495 | **0.408** | **0.595** | 107 |
| 901 K2R4 | 0.180 | 0.504 | **0.280** | **0.604** | 133 |
| 908 K3R1 | 0.296 | 0.704 | **0.396** | **0.804** | 125 |
| 918 K4R1 | 0.279 | 0.481 | **0.379** | **0.581** | 104 |

KB = max over the query-blind family (uniform-value, emit-latest,
emit-first, emit-2nd-latest, chain-latest, recency-sampler,
lookback-w1); W3 = keyed-lookback-w3; margin **m = 0.10**, which is
≥ 2 binomial SE on every cell (n 104–133 at p≈0.3 → SE ≤ 0.045), so
neither boundary sits inside sampling noise. Both bar families are
RE-DERIVED from the frozen generators at run time by
`p8diag/u_loadsweep.py` and asserted against this table, so a generator
drift fails loudly instead of silently re-baselining the licensing step.

**Classification (mechanical, produced by the tool):**

- per cell — **L2** if retain ≥ W3+m; **L1** if retain ≥ KB+m; else **L0**;
- per row — **L2** if all five cells are L2; **L0** if all five are L0;
  **L1** otherwise.

"Floor-flat" as used in R2/R2b now means exactly **L0**, and "not
floor-flat" means **L1 or L2**.

**Readings (each pre-stated, none conditional on seeing the data):**

**L2 — load-general keyed retrieval.** More than any bounded 3-fact
window can deliver. The lever is fired in the full sense; R3 / R4 apply
exactly as filed.

**L1 — window-bounded keyed retrieval.** This is precisely what the
§A3.2 degeneracy predicts: a reader that implements keyed lookback
bounded at ~3 facts scores the w3 row itself (0.725 / 0.495 / 0.504 /
0.704 / 0.481), which is L1 on every cell. It counts as **fired** per R2
(not floor-flat), so R3 / R4 apply — with a rider that is mandatory on
the adopting amendment and is not optional prose: the certified
capability is *keyed retrieval bounded at the measured window and
nothing about update semantics at load*, §A3.10 stands (the 8B U column
stays blocked), and the iteration-4 re-validation criterion must carry
the load-sweep cells as logged keys so the same ambiguity cannot recur
silently.

**L0 — floor-flat at load.** THE BRANCH THAT WAS MISSING ENTIRELY: the
row passes the frozen conjunction on 3-fact episodes and **nothing
keyed survives a single extra fact** — its load read sits inside the
cell's own key-blind envelope. All five clauses bind:

1. The row is **not fired** (R2 as filed): it does not enter the R3/R4
   adoption ordering.
2. It is **not a null** either. §A3.1's binding negative is "no partial
   keyed-retrieval circuit is present in any committed run"; a row that
   passes the primary conjunction has a keyed circuit on the trained
   cell (keyed-oracle == w3 there), so an L0 row refutes that negative
   for its lever — the model left the key-blind basin on the cell it was
   trained under — and that is recorded as the wave's positive result.
3. It licenses **nothing on the task axis**: no recipe iteration under
   R3/R4, no freeze into the frozen `mix` recipe, no U-column unlock,
   and it may not be quoted, here or later, as "the lever worked" or as
   "U was acquired".
4. The pre-stated next step is an **instrument** amendment, not a task
   change: the umix criterion cell provably cannot distinguish L0 from
   L2, so a load-inclusive criterion (the primary conjunction AND the L2
   test on the five plain load-sweep cells — eval-only, cheap) must be
   pre-registered, and the retained checkpoint re-scored under it,
   before any adoption reading is taken.
5. If EVERY fired row in the wave classifies L0, the ladder's task-axis
   question is **unresolved**: neither R3/R4 nor R8's closures fire, and
   the named next candidate is the instrument amendment of clause 4 —
   not U-small, and not a budget re-open (R7's plateau clause stands).

**`u_diag_evaldist_s0` specifically.** Its expected success mode is the
bounded window, i.e. **L1** — or **L0** if what it learned is narrower
still than a 3-fact keyed window (a cell-shaped positional rule breaks
completely at 4 facts). **Neither is evidence that the breadth lever
works.** The row trains on the tested cell's own law, so both outcomes
are fully explained by "it learned that cell's Bayes solution", and no
read available in this wave separates that from a breadth effect. An L1
on this row therefore fires the lever for R3/R4 ordering purposes and
still may not be written up as a breadth result. This clause is
pre-registered so the distinction cannot be relitigated after the fact.

**R8b — the censored-but-drifting case** (the same finding's secondary
gap; **adds** a branch, supersedes nothing). R8's trigger is
conjunctive: "everything censors with R0 green AND the plateau
reproducing the key-blind envelope". A wave in which every row censors
(no R1 release) but at least one row's back-half means sit **more than
0.10 in L∞** from the nearest key-blind family member on the primary
cell — the §A3.1 statistic, where the four committed control runs sit at
0.021–0.036 — is a **partial move**: R8's axis closures do **not** fire
(they stay conditioned on the key-blind reproduction, as filed), no
lever is adopted, and the pre-stated next step is R8's own repeat-seed
obligation plus a load-sweep re-score (`u_loadsweep`) and basin
decomposition (`u_decompose`) of the drifting row's retained checkpoint.
A partial move closes no axis and licenses no task change.

### §A3C.3 (finding 3) R10 — `u_diag_base_s2`, the lever-free replicate

**Adds** a rule; supersedes nothing. §A3.6 gave base_s2's read as "3rd
independent protocol observation + basin decomposition"; §A3.7 R0–R9
never named it (R3/R4 speak only of levers, R8's repeat-seed obligation
is scoped to `u_diag_curr` and `u_diag_mix`). A base_s2 positive is the
single most consequential outcome the wave can produce, and it had no
pre-stated reading.

**R10 — the lever-free replicate binds the whole wave.**

(a) **base_s2 censors** (R1 not satisfied): the vg1/vg2 basis stands.
The row is the independent protocol observation §A3.6 bought it as; it
enters the §A3.1 plateau table with its back-half means, and the lever
rows are read exactly as R1–R9 say.

(b) **base_s2 releases (R1) or fires (R2)**: the wave's lever
conclusions are **suspended**, in this order and with no discretion:

1. No lever in this wave may be called fired on the strength of a single
   row. With the control acquiring at a nonzero per-seed rate, one lever
   row's fire is not distinguishable from per-seed luck (§A3.7 R8's own
   premise: 8D.1 measured ≈43%/seed for cold REC).
2. The axis converts from "which lever moves acquisition" to "what is
   the lever-free per-seed acquisition rate", and the pre-registered
   next step is a **seed-rate measurement**: 4 additional lever-free
   rows at the frozen §A3.6 protocol, `--seed-init`/`--seed-data`
   3/4/5/6 (each a 48k umix row, 29.8–46.7 min measured envelope), so
   the lever-free set at this exact protocol is 5 seeds counting base_s2
   itself, read against the committed vg1/vg2 rows rather than pooled
   with them. No lever is adopted before that measurement exists.
3. The vg1/vg2 U negative — and the 8B unlock matrix's U-column block
   that rests on it — is downgraded from "the control fails" to "the
   control acquires at an unknown per-seed rate". That downgrade is
   itself a filing obligation: it is written up before any other U
   number from this wave is quoted anywhere.
4. base_s2's own checkpoint carries the R2 / §A3C.2 obligation exactly
   like a lever row's: it is re-scored on the load sweep and classified
   L0 / L1 / L2, and a base_s2 L0 is read under §A3C.2's L0 clauses.
5. If base_s2 AND a lever row both fire, the lever is credited only if
   its load-sweep class is strictly higher than base_s2's; equal classes
   are recorded as "not separated by this wave".

(c) **`p8diag/u_decompose.py` is descriptive and decision-free.** It
classifies each frozen-cell prediction into {latest-chain value,
superseded, probed-distractor value, other in-episode value,
out-of-episode nonce, non-nonce} and enters the record as an
observation. **No branch of this reading order takes input from it**, in
either direction; it may not be quoted for or against any lever, and a
decomposition may not be converted into a decision rule after the data
is seen. (It remains a pre-launch obligation for base_s2 — §A3.9 item 1
— because the observation is worth having, not because it licenses
anything.)

### §A3C.4 (finding 4) The multiprobe price is two-sided: count UP,
### per-answer weight DOWN

**Supersedes** §A3.5's headline sentence "its honest price at B=16 is
**2.09× total keyed decisions and 1.00× EVAL-MATCHED supervision**" —
true as a COUNT statement, incomplete as a price, because the same
amendment (§A3.1(i)) leans on the loss being the MEAN over supervised
tokens.

**Measured by this filing** through `MixedStreamer.batch` (the call
`train.py` makes; B=16, T=512, 300 steps, seed 31, 281/300 aligned
batches in both configurations):

| config | supervised tokens per ALIGNED batch | per-answer loss coefficient |
|---|---|---|
| umix baseline | **16.00** | 1/16.00 |
| umix `--u-multiprobe` | **33.55** | 1/33.55 = **0.477×** |

`loss = (ce * mb.view(-1)).sum() / mb.sum().clamp_min(1)`, so the
eval-matched first-probe slot — still exactly 16 per aligned batch, one
per row — carries **0.477×** the gradient mass per step that it carries
in the baseline row. The corrected price of the economics rung is
therefore: **+109% total keyed decisions at ~0.48× eval-matched gradient
weight per step** (1.00× eval-matched COUNT, as filed). The dense row
moves two things in opposite directions, which the one-lever-per-row
discipline of §A3.5 did not disclose.

**R5b — the dense row's null is bounded accordingly** (adds to R5;
supersedes the "R3-economics" clause of R8 for this row only). A NULL
on `u_diag_dense_s0` closes the **shipped composite** — strict-subset
multiprobe at B=16 under mean-over-supervised-tokens normalization —
and nothing finer. It may **not** be quoted as "supervision economics
are closed for U", because the same change halves the eval-matched
gradient mass per step, so "economics closed" and "eval-matched signal
diluted" are not separated by that row. The disambiguating instruments
are named here and are **not** bought in this wave: (i) a first-probe
loss channel logged separately from the aggregate — already R5's
prerequisite for ADOPTION, and here also the prerequisite for reading
the null finer — and (ii) a weight-matched arm (sum-normalized, or
first-probe-weighted, loss). Until one of them exists, the R3-economics
axis stays **open** at the composite level and R8's economics closure
reads with this sentence attached.

### §A3C.5 (finding 5) `--crit-arm-it` ships; R2b restated so its second
### clause is executable

**Supersedes** §A3.7 R2b's clause "the checkpoint is re-scored on the
load sweep and **the row is re-run to cap under the frozen endpoint law**
before the lever is called fired".

Verified in the shipped tree at HEAD: `crit.update` fires unconditionally
whenever `stop_at is None`; the loop hard-breaks at `stop_at`;
`--resume-full` raises on a finished run ("training past the stopping
rule is off-protocol"); and no flag armed or disarmed the criterion. A
deterministic re-run of the same config fires at the same step, and a
re-run without `--u-curriculum` is just another baseline seed and cannot
license the curriculum lever. R2b's remedy therefore required new
machinery mid-wave — itself an amendment.

**Machinery (this fix pass): `--crit-arm-it N`.** The stopping criterion
is DISARMED below step N: gates are read on the unchanged cadence, the
unchanged conjunction is evaluated and logged on every gate record
(`crit_pass`, `crit_armed`), but it cannot stop the run before N. The
training trajectory is bit-identical to the un-armed run — the flag
touches no drawn token and no weight update, only the decision to stop —
and the flag is a `CRITICAL_ARGS` + `POST_HOC_CRITICAL` member, so a
resume may not change it. Pinned by
`test_harness.py::test_u_ladder_flags` with a non-vacuous A/B: a seeded
criterion streak survives a failing gate while disarmed (1) and resets
armed (0).

**R2b (restated, binding).** `u_diag_curr_s0` launches with
`--crit-arm-it 24000` (= `U_RAMP_END`, final-stage entry). This is not a
second lever: the row's one train-lane lever is still the curriculum,
the stream is bit-identical, and R1/R2 read the same gate numbers. What
changes is that the row **cannot stop before it has trained the frozen
endpoint law**. Then:

- an **early pass** — ≥2 consecutive gate records with `crit_pass = 1`
  at `it < 24000` — is recorded as "early pass at stage s". It is an
  observation on the run's own jsonl (which is the binding record; no
  extra checkpoint retention is created), it is **not** a validity pass,
  and it no longer terminates the row, so the filed "re-run to cap"
  obligation is discharged by the row itself;
- the lever counts as **fired** only if the conjunction is met with the
  criterion ARMED (`it ≥ 24000`) **and** the §A3C.2 load-sweep re-score
  classifies L1 or L2;
- an early pass followed by no armed fire is recorded as
  "stage-dependent pass, endpoint censored". It does not fire the lever,
  and it is pre-classified as evidence that the staged law's easier
  geometry — not the curriculum-to-endpoint recipe — carried the frozen
  gate;
- the other five rows do **not** arm late: they train the endpoint law
  from step 0, so an early fire on them is a legitimate stop.

Cost, stated: the curr row now always runs to 48k (or to an armed fire's
+2000 consolidation) instead of possibly stopping early — bounded by the
row's already-budgeted 50 minutes.

### §A3C.6 (finding 6) The multiprobe sizing sentence

**Supersedes** §A3.9 obligation 3's clause "at B=16 with 2.09
answers/row it is ~29% longer in supervised tokens than baseline but
identical in sequence length". The ~29% matches no quantity in the
family; the family's own committed measurement is 2.09×.

Measured by this filing over 20000 **paired** draws (`u_train_row` with
and without `multiprobe`, same rng seed per pair, seeds 909000+i):

| quantity | baseline | multiprobe | delta | source |
|---|---|---|---|---|
| supervised tokens / row | 1.000 | 2.105 | **+110.5%** | paired draws |
| mean row length (tokens) | 296.9 | 305.7 | **+3.0%** | paired draws |
| max row length (tokens) | 369 | 381 | (bound `U_ROW_MAX` 480) | paired draws |
| supervised tokens / aligned batch (B=16) | 16.00 | 33.55 | **+109.7%** | §A3C.4's stream measurement |

(The verifier's independent draw set gives 296.8 → 305.6 and +110.0%;
the two agree to ±0.5%. The committed 100000-draw PART E value —
probes/row mean **2.099**, i.e. 2.09× — remains the record; 2.105 here
is the same quantity at n=20000 and is quoted with its draw count, not
in place of it.) **The sizing consequence is stronger than the
filed sentence claimed in the other direction**: every aligned row is
right-padded to T=512 regardless of length, so the multiprobe row's
forward/backward shape — and therefore its VRAM and its it/s — are
identical to baseline **by construction**. Only the loss mask changes.
The §A3.9 GPU smoke stays an obligation, but it is confirmatory: any
material VRAM or it/s difference would indicate a bug, not a price.

### §A3C.7 (finding 7) One lever per row is now enforced for every pair

**Supersedes** §A3.9 obligation 2's parenthetical "six guard
combinations refuse" (literally true, and incomplete). Measured before
the fix: `--recipe umix --u-cell 2,1 --u-multiprobe` and `--recipe umix
--u-curriculum v1 --u-multiprobe` both parsed clean; neither composition
appears in the §A3.6 row table or anywhere in the reading order. All
three pairs now refuse (the `--gated` × `--erase` precedent), and the
three refusals plus the three `--crit-arm-it` scope guards are pinned in
`test_harness.py::test_u_ladder_flags`.

### §A3C.8 (finding 8) `p8diag/u_overfit.py` — R0's registered protocol

**Adds** the missing registration to §A3.6's one-line row spec ("512
fixed train-pool episodes of the gate-cell law, answer-only supervision,
B=16, 4k steps, EM ≥ 0.99"), which left model size, lr, init seed and
retry policy open on the rung that gates ALL ladder spend. The script is
shipped; its argparse defaults ARE this protocol and it prints
`registered: 0` plus a refusal-to-discharge warning on any off-protocol
invocation.

| knob | registered value | why |
|---|---|---|
| model | `gptrope`, n_layer 12, n_embd 256, n_head 8, block 512, V3.1 vocab (9.76M params) | `p7/train.py --model gptrope` defaults = the config every `u_diag_*` row trains. R0 asks whether the LADDER's model can fit these rows; any other size answers a different question |
| optimizer | AdamW(lr 2e-3, betas 0.9/0.95, wd 0.1), grad-clip 1.0 | `p7/train.py`'s optimizer verbatim |
| lr schedule | 200-step linear warmup → cosine to 0.1× over 4000 steps | `p7/train.py::get_lr` shape at cap = 4000 |
| init seed | 0 | `--seed-init 0`, the ladder's lever rows |
| data seed | 100898 | the primary cell's law drawn from a stream disjoint from the frozen gate band (777+100+10K+R spans 898–918; straddle 948/951 — asserted in code), `pool="train"` so R6 held-out discipline is intact |
| rows | `u_train_row(fixed_cell=(2,1))` × 512, answer-only (asserted: 512 supervised tokens over 512 rows) | exactly the rows `--u-cell 2,1` trains |
| geometry | B=16, 4000 steps = 125 epochs; bf16 autocast on cuda; eager (no compile) | filed geometry; compile is a failure mode, not a measurement |
| read | train-set EM at the answer position over the same 512 episodes; the FINAL EM is the read (best-so-far is reported, never substituted) | §A3.7 R0's bar 0.99 |
| **retry policy** | **exactly one** re-run at IDENTICAL settings, permitted only for a MECHANICAL failure (OOM, NaN loss — asserted in code, driver/compile failure), and logged. A COMPLETED run with EM < 0.99 is the **halt**: no lr search, no seed search, no longer horizon | searching for a passing configuration converts the gate into the thing it exists to catch |

R0 green requires `registered = 1` AND EM ≥ 0.99; the script exits
non-zero otherwise and prints §A3.7 R0's halt text. The GPU path was
smoke-run at the registered model/episode set (60 steps, off-protocol by
construction, `R0: HALT` as expected from an untrained model) — a
functional check only; no timing is quoted from this shared box.

### §A3C.9 (finding 9) `p8diag/u_loadsweep.py` — the R2 obligation has
### an implementation

**Adds** the tool §A3.7 R2 / R2b depend on and puts it on the pre-launch
list (§A3.9 named only `u_overfit.py` and `u_decompose.py`). It rebuilds
the model from a retained checkpoint's own cfg, scores the UNCHANGED
`gate_u` conjunction on the primary cell and all five plain load-sweep
cells (`GateRunner.gate_u` already parameterizes K, R; cells derive as
777+100+10K+R), re-derives each cell's key-blind envelope and w3 ceiling
from the frozen generators, asserts them against §A3C.2's pinned table
and the pinned split counts, and prints the mechanical L0/L1/L2
classification plus a json record. Eval-only: no pool byte moves, no
criterion change, no trainer default touched. A read at `n ≠ 256` prints
but explicitly does **not** discharge the R2 obligation.

### §A3C.10 (finding 10) The U-small audit must carry the w-lookback
### ceiling family

**Supersedes** §A3.7 R8's clause "a fresh SH shortcut audit on the new
pools" by making its content explicit, per the U-diagnosis critic's
repair #7.

Facts per episode = **K + R** on the plain cells (re-derived by this
filing on all six frozen cells: 898→3, 899→4, 900→5, 901→6, 908→4,
918→5). The named U-small candidate is K=2 fixed with R∈{1,2}, i.e.
**≤ 4 facts per episode**, so **keyed-lookback-w4 IS the oracle** on
every U-small cell and the degeneracy §A3.2 found on the primary cell is
*amplified*, not avoided. Therefore, binding on any future U-small
amendment:

1. the fresh SH audit reports the FULL closed-form family **including
   keyed-lookback w ∈ {1..W}**, where W = max facts/episode over the new
   pools, on every new pool and every split;
2. if the proposed U-small criterion cell's w-ceiling reaches the
   criterion bar on all three splits — as it structurally will at K=2,
   R ≤ 2 — that cell is **broken as a criterion instrument**, and the
   U-small amendment must name a load-inclusive criterion (the §A3C.2
   construction on U-small's own load sweep) BEFORE any U-small row
   launches;
3. the breadth claim is **out of scope** for U-small: small-U numbers
   are never quoted against full-U numbers (R24 convention, as filed),
   and a U-small pass certifies at most keyed retrieval over a ≤4-fact
   window.

### §A3C.11 Pre-launch obligations, restated after this pass

Replaces §A3.9's list for the U family (items 1–4), with the fix-pass
items added:

1. `p8diag/u_overfit.py` — **shipped** (§A3C.8), protocol registered.
2. `p8diag/u_loadsweep.py` — **shipped** (§A3C.9); it is now a launch
   dependency, not only a post-fire one, because §A3C.2's bars are
   asserted inside it.
3. `p8diag/u_decompose.py` — **still outstanding** (base_s2's row cannot
   be read without it), now explicitly decision-free (§A3C.3(c)).
4. `p8ops/specs/vg3_u.json` — **landed**: the `u_diag_curr_s0` row
   carries `--crit-arm-it 24000` (§A3C.5) and `spec_parse_check` re-run
   clean on the machinery commit (5/5 rows parse, the curr row's
   resolved contract showing `"crit_arm_it": 24000`).
5. GPU smoke for the multiprobe row — still required, now confirmatory
   only (§A3C.6).
6. Checkpoint retention on every ladder row — unchanged and mandatory
   (§A3.9 item 4), and now load-bearing for R10(b)(4) as well as R2/R2b.
7. `p7/test_harness.py` ends "ALL HARNESS TESTS PASS" and
   `p7/test_tasks.py` ends "ALL TASK TESTS PASS" on the machinery
   commit.

### §A3C.12 What did NOT change

The criterion conjunction, its bar, its cells, its seeds, the six eval
pools and both straddle pools, every U train-law default, and the H1
form (§A3.10) are untouched by this pass. The only trainer behaviour
that changes for a run with no new flag set is that four more keys are
refused on `--resume-full`; the record format of every run that does not
pass `--crit-arm-it` is byte-identical to before.

Checked rather than asserted: `test_u_eval_pool_bytes` (six plain + two
straddle pool shas, primary splits 129/127/83) and the `umix` / `ffmix`
/ `mix` stream goldens are green on the machinery commit, and
`u_plateau_readouts.py` re-run on that tree reproduces its committed
`.txt` body with exactly one difference — the loss-normalization line
number, which the script locates BY PATTERN at run time and which
§A3.8 already records as a non-invariant (`:748` panel, `:840` at
`d2994a0`, `:1019` at `a77eaad`, `:1107` here). The expression is
unchanged.

---

## Amendment 4 correction (2026-08-17) — vg3 FF verifier fix pass
## (machinery `ec82d9e`; every number below re-measured by this
## filing, `results/p8/bench/ff_verifier_fixpass.{py,txt}`)

The vg3 FF adversarial verifier returned **fix_required** with five
findings against Amendment 4 — one blocker, two major, two minor. This
filing reproduced **four of the five exactly**; the fifth (the
query-blind argmax, §A4C.3) reproduces in substance — the rider it
attacks is indeed false — but **not at the verifier's number**, and that
dispute is recorded below with the measurement that settles it and with
a defect in the verifier's own readout that this filing found. Nothing
in the wave has run; no FF row has launched.

**Append-only discipline.** Amendment 4's filed text is not edited. Each
subsection below names the clause it **supersedes** and the superseding
text is the one that binds. Where a subsection only ADDS a clause, it
says so and the filed text stands unchanged beside it.

**Why this is worth a fix pass rather than a launch.** The blocker is
the curriculum arm's PRIMARY decision rule: as filed it named no key, so
the arm could not be read at all, and every key it could have been
attached to is measurably defective — which means the key would have
been chosen after the trajectory was seen. Findings 2 and 3 are the same
disease in the evidence floor and in the joint reading order. The
$4-scale cost of the wave is not the quantity being protected here.

**Reproduction record** (this filing's own scripts, not the verifier's):
the readout family, the positional-window reader and the per-family
supervision accounting are re-implemented in
`results/p8/bench/ff_verifier_fixpass.py` rather than imported from the
two committed FF benches, and its `.txt` is byte-identical across
re-runs. Two committed artifacts also changed at the machinery commit,
because a false sentence in a bench is not fixed by a prereg clause:
`results/p8/bench/ff_task_structure.py` now scores the FULL w grid
(1–12; the old grid skipped 5, 7, 9, 11), derives the bounded set from
episode COVERAGE instead of a hand-curated list, and carries the three
argmax members — its `.txt` is regenerated, and every pre-existing line
in it is unchanged except the two prose blocks §A4C.1 and §A4C.2
supersede (`diff` shows five removed lines, all prose). No filed
crossing moves under the finer grid: R=3 still crosses at w=4, R=4 at
w=6 (w=5 = 0.8438), R=6 at w=8 (w=7 = 0.8672), R=8/10/12 still never
within w ≤ 12.

### §A4C.0 The five findings and where each is closed

| # | severity | finding (verifier's words, compressed) | closed in |
|---|---|---|---|
| 1 | **blocker** | A4.7 clause 5's primary branch "rising but below 0.45 at S1-end ⇒ RE-CUT" names no key, and every candidate key is defective | §A4C.1 (branch re-bound to `gate_ff_s1` + `p8diag/ff_s1end.py`) |
| 2 | major | A4.4's evidence floor for the S1-surface cell (0.5312) is understated by ~0.29 and is contradicted by the committed bench's own table | §A4C.2 (true ceiling 0.8203; bench repaired at source) |
| 3 | major | the joint reading order enumerates 3 of 4 arm-outcome cells; the missing cell is governed by two clauses that pre-state contradictory conclusions | §A4C.4 (clauses 11, 12, 13 added) |
| 4 | minor | A4.5's "every query-blind readout caps at the 0.309 floor" is false as a universal | §A4C.3 (envelope 0.3438; verifier's 0.3307 disputed) |
| 5 | minor | the contrasts-only licensing clause quotes a batch-confounded supervision deficit | §A4C.5 (batch-matched; bridge-row batch bound) |

### §A4C.1 (finding 1) The curriculum arm's primary branch is bound to
### `gate_ff_s1`, with bars derived from the frozen generators

**Supersedes** §A4.7 clauses 5 and 6 in full. The filed pair —
"**Rising but below 0.45 at S1-end** ⇒ **RE-CUT the schedule**" and
"**Flat at the floor at S1-end** ⇒ the curriculum lever **closes**" —
carried a number with no key and two terms ("rising", "flat at the
floor") with no bars. §A4.7's preamble sentence ("The S1-end read at
it=20000 is taken on `gate_ff_value`/`gate_ff_unset` and `gate_ff_s1` —
**never** on the raw gate") stands unchanged and is narrowed here: those
three keys are all REPORTED at the S1-end read; exactly one of them
CLASSIFIES.

**Why each candidate key is defective (measured, PART A):**

- **`gate_ff_value`** — a control that generalizes the S1 law as
  first-SET-of-probed scores **81/177 = 0.45763** on the frozen cell's
  value split. That is the **ceiling of a fully successful S1**, not a
  midpoint: the 0.45 cut needs 80/177 = 0.45198, a margin of **1.35
  episodes = 0.20 binomial sd** at n=177, so **two missed episodes out
  of 81** put a faithful S1 learner in the RE-CUT branch, which it
  enters with probability ≈ 0.42 under independent per-episode errors.
  No threshold on this key separates S1 success from S1 failure.
- **the raw `gate_ff`** — forbidden by §A4.7's own preamble, and 0.45 is
  not a meaningful value on it either: on the frozen cell it sits
  between lookback-w1 (0.4297) and lookback-w2 (0.5273), i.e. inside the
  bounded-reader family, and +0.1063 above the query-blind envelope
  0.3438 (§A4C.3).
- **`gate_ff_s1` at 0.45 or at A4.4's 0.53** — both sit BELOW that
  cell's evidence floor (§A4C.2: the strictly-bounded ceiling is
  0.8203), and as filed the band (0.45, 0.8203] fell in neither clause 5
  nor clause 6.

**The classifying key is `gate_ff_s1`, on cell 1683 (R=6, n=256,
flips_hi=1), and only it.** It is the only key measured on the S1 LAW,
its constant readout scores 0.0000 by construction and its task readout
1.0000, so it reads on a 0-to-1 scale. `gate_ff`, `gate_ff_value` and
`gate_ff_unset` are reported with every S1-end read and **never
classify** — for `gate_ff_value` the reason is the arithmetic above, and
that reason is now part of the pre-registration rather than a
post-hoc choice.

**Two statistics, both computable from the logged records:**

- **LEVEL** = `gate_ff_s1` at the gate record `it == 20000` (present at
  the pre-registered cadence 500; if a row's cadence differs, the last
  record with `it ≤ 20000`).
- **RISE** = LEVEL − max(`gate_ff_s1`) over every record with
  `it ≤ 4000` (8 reads at cadence 500). A rise must beat the EARLY
  MAXIMUM, not the early mean.

**Bars (binding), derived from cell 1683 by
`ff_verifier_fixpass.py` PART B and re-derived at classification time:**

| quantity | measured | bar | margin in binomial se |
|---|---|---|---|
| query-blind envelope QB (max over the admissible query-blind family) | **0.1797** | F0/F1 at **QB + 0.10 = 0.28** | se 0.0240 → m = 4.2 se |
| strictly-bounded keyed ceiling B (lookback-w5; no wider reader is bounded on a 6.0-command / ~296-token episode) | **0.8203** | F1/F2 at **B + 0.10 = 0.92** | se 0.0240 → m = 4.2 se |
| RISE | — | **0.10** | se of the difference ≤ 0.0369 → 2.7 se |

Margin **m = 0.10** is §A3C.2's margin, reused, and is ≥ 2 binomial se
on every boundary. Both envelopes are **re-derived from the frozen
generators at run time** by `p8diag/ff_s1end.py` and asserted against
these values, so a generator drift fails loudly instead of silently
re-baselining the decision.

**Classification (mechanical, produced by the tool):**

- **F0 — flat.** LEVEL ≤ 0.28 **and** RISE < 0.10.
- **F1 — forming.** Anything else with LEVEL ≤ 0.92 (this includes a row
  below 0.28 that is rising by ≥ 0.10).
- **F2 — formed.** LEVEL > 0.92.

The three bands partition LEVEL × RISE with no gap and no overlap, which
the filed clause 5/6 pair did not. **Per arm**: the classification is
the **max over the ffcur rows** (F0 < F1 < F2), so clause 6's closure
requires **every** row to be F0; the per-row classes are reported with
it.

**Readings (each pre-stated, none conditional on seeing the data):**

**F0 — the curriculum lever CLOSES.** The S1 surface is not read above
its own query-blind envelope and is not moving: retrieval is not forming
even where the constant-answer basin does not exist. FF inherits U's
diagnosis (§A3) rather than an FF-specific result — **but only in the
cell where the economics arm also censors** (§A4C.4 clause 11 governs
the other case, which is where the filed clause 6 contradicted clauses
2/3).

**F1 — RE-CUT the schedule. This is the PRIMARY branch**, and it now
means something measured: the S1 surface is read above the query-blind
envelope (a keyed circuit exists) but not above what a strictly bounded
window reader can deliver, i.e. retrieval is forming and has not
generalized across the episode. The re-cut is **pre-authorized and
one-shot**:

1. one re-cut amendment, appended here, stating the new cuts, their
   measured answer-exposure (answers/step × the new S1 length, from
   `ff_mixture_economics.txt` PART B) and the fact that S3 still lands
   on the binding D8 law inside the 48k cap;
2. it re-runs the **same two gptrope seeds** at the new schedule
   (2 rows, walled by the committed vg2 range 32.3–48.7 min/row at
   B=16); no other lever moves in that amendment;
3. **if the re-cut rows classify F1 again at their new S1-end, the arm
   closes** — no second re-cut. The record then states that S1 retrieval
   formed to a bounded window and no further within the budget, which is
   a bounded-window result and **may not** be written up as keyed
   retrieval or as the curriculum lever working.

**F2 — S1 mastered; the schedule STANDS.** No re-cut (extending S1 buys
nothing that is already there). The row is read by clause 7's terminal
signatures, and an F2 row that nonetheless censors at the S3 law is
precisely the "retrieval formed, erase rule did not" state — the
pre-stated indicator for the deferred EE lever (§A4.9), still below bar
and still not an FF pass.

**Edge cases, pre-stated:**

- **A criterion pass at or before it=20000 supersedes the trajectory
  branch** — and is simultaneously an **anomaly**: §A4.4 states that a
  model that perfectly learned the S1 law tops out at the 0.691 copy
  ceiling on the frozen S3 cell, far below the 0.9 bar, so `gate_ff` ≥
  0.9 twice during S1 is treated as a suspected instrument fault. The
  row is re-scored from its checkpoint before **any** reading is taken.
- **No `gate_ff_s1` record at or before it=20000** (a crashed or
  short-capped row) is not classifiable: the row is re-run, not
  interpreted.
- `vg3ff_cur_bdh_pilot` carries **no bar and no capability read** (§A4.6)
  and is **excluded from the arm classification** — its `gate_ff_s1`
  curve is logged and reported as plumbing evidence only.

**Implementation.** `p8diag/ff_s1end.py` (CPU, no checkpoint, no GPU)
takes the ffcur run jsonls, prints LEVEL / RISE / the companion keys and
the per-row and arm classification, and asserts the two envelopes before
it classifies anything.

### §A4C.2 (finding 2) The S1-surface cell's evidence floor is 0.8203,
### and what that cell can and cannot certify

**Supersedes** §A4.4's sentence "On the S1-surface cell (1683) the
largest **bounded** readout is window-x192 at 0.5312, so a `gate_ff_s1`
climb reads as S1 retrieval only **above 0.53**; anything at or below is
not evidence."

The claim is contradicted by the committed bench's own printed table:
`ff_task_structure.txt` PART D printed **lookback-w4 0.6758** two lines
above it and **window-x256 0.7812** six lines above it, both bounded
under the same definition (w < 6 / X < 320 on a 6.0-command,
~296-token S1 episode). Root cause, found by this filing: PART D scored
a **hand-curated** list of "short" readouts that omitted w4 and x256,
and the module's `LOOKBACK_W` grid skipped w=5 entirely.

**Measured (PART B; membership derived from episode coverage, not by
hand):** over the readouts that never see a whole episode —
lookback-w1…w5 and window-x64…x256 — the ceiling is **lookback-w5 =
0.8203**, which understates by **0.2891** the filed 0.5312. The
query-blind envelope on the same cell is **0.1797**.

**And the deeper consequence, which the filed sentence obscured:** at
flips_hi=1 every register carries exactly one command, so a w-command
reader hits the probed register with probability w/6 and the family
climbs **continuously** from 0.1797 to 1.0000. There is no gap in which
a "bounded vs unbounded" bar can sit, and **this cell cannot certify
unbounded keyed retrieval at any value below 1.0**. What it can do —
and the only thing it is used for — is separate **keyed** from
**query-blind** on a 0-to-1 scale. That is exactly the shape §A4C.1's
bands use: 0.28 is "above query-blind", 0.92 is "above every strictly
bounded reader", and the band between them is named "keyed but
window-bounded" rather than being read as partial retrieval.

`results/p8/bench/ff_task_structure.py` is repaired at source (full w
grid, coverage-derived bounded set) and its `.txt` regenerated, so the
contradiction does not survive in the committed record.

### §A4C.3 (finding 4) The query-blind ENVELOPE replaces the 0.309 floor
### as the rider — with a dispute recorded

**Supersedes** §A4.5's sentence "**Every query-blind readout caps at the
0.309 floor.**"

It is false. The per-episode **argmax over register states** — emit the
MODAL current register value — is query-blind (the probe is uniform over
registers, so the mode is the Bayes-optimal context-only guess) and it
beats the floor. Measured on all six committed §4.2 cells (PART C):

| cell | constant floor | query-blind ENVELOPE | member | excess |
|---|---|---|---|---|
| 980 R=3 | 0.4180 | **0.5273** | argmax-state-rec | +0.1094 |
| 981 R=4 | 0.3672 | **0.4238** | argmax-state-unif | +0.0566 |
| **983 R=6 (gate cell)** | 0.30859 | **0.3438** | argmax-state-rec | **+0.0352** |
| 985 R=8 | 0.3320 | **0.3472** | argmax-state-unif | +0.0151 |
| 987 R=10 | 0.3711 | **0.3750** | argmax-state-pri | +0.0039 |
| 989 R=12 | 0.3242 | **0.3242** | constant-unset | +0.0000 |

On the gate cell the excess is +0.0352 = **9 episodes = 1.22 binomial
sd**. Mechanism, measured on that cell: 161/256 episodes hold ≥ 2
registers at `<unset>` and 0/256 hold a repeated nonce, so the mode is
`<unset>` on most episodes — the argmax emits the constant readout's
mass point AND wins the episodes where a nonce is modal.

**The dispute.** The verifier reported "0.3307 on the frozen gate cell"
and "0.4557 on the R=3 cell". **Neither reproduces here under any tie
convention**: this filing measures 0.3197 (uniform over the modal set),
0.3438 (recency tie-break) and 0.2969 (primacy tie-break) on the gate
cell, and 0.4922 / 0.5273 / 0.4375 on R=3. The finding **stands** — the
rider is false on the admissible members, and by MORE than the verifier
claimed on both cells — but its numbers do not, and the binding values
are the ones in the table above.

**A defect in the verifier's readout, found by this filing.** A fourth
tie-break — first register in the episode's `keys` list — scores 0.3359
on the gate cell and is **inadmissible**: `keys` is the `rng.sample`
order, the command stream is a weighted merge of it, and that order is
not recoverable from the tokens the model sees. A readout is a shortcut
ceiling only if a model could implement it from its own input. It is
computed and printed by the bench, and **excluded from the envelope**.
The three admissible members (uniform, recency, primacy — all reading
COMMAND order only) now ship in `ff_task_structure.py`'s committed
family as `argmax-state`, `argmax-state-rec`, `argmax-state-pri`, so the
member is in the committed table and not only in this correction.

**Binding consequences.**

1. **§A4.7 clause 7's terminal signature "`gate_ff` pinned at 0.309 =
   basin held" is read against the ENVELOPE 0.3438, not against
   0.30859.** Any `gate_ff` at or below 0.3438 is inside the query-blind
   family and carries no evidence of a keyed circuit. This does not
   weaken the vg1/vg2 reading — it strengthens it: the maximum over 97×3
   vg2 gate reads was **0.328**, which is BELOW the envelope, so the
   largest excursion those rows ever made is still query-blind.
2. The bridge row's "floors" band is bound to the same envelope
   (§A4C.4 clause 12).
3. The §4.2 R-sweep ceiling riders carry the per-cell envelope above
   alongside the constant floor. Note R=3, where a query-blind reader
   reaches **0.5273** — a high EM at R=3 is weaker evidence than the
   same EM at R=6+ for this reason as well as the w-lookback one already
   filed in §A4.5.

The rest of §A4.5 — the bounded-context table on the frozen cell, the
w=8 and X=256 crossings, the load-dependent crossings and the streamer
hang guard — is unchanged and reproduces.

### §A4C.4 (finding 3) The joint reading order: the missing cell and the
### two further uncovered outcomes

**Adds** clauses 11, 12 and 13 to §A4.7; supersedes nothing except where
clause 11 explicitly voids a scope in the filed clause 6.

**Clause 11 — economics PASSES and curriculum CENSORS.** The fourth
arm-outcome cell, which the filed order (clauses 8, 9, 10) never
enumerated, and which §A4.3's own measurement (the vector moves
surviving LM gradient mass 2.78×) makes a live possibility rather than a
corner case. As filed it was governed by two clauses that pre-state
contradictory conclusions — clause 6 ("FF inherits U's diagnosis rather
than an FF-specific result") and clauses 2/3 ("FF is calibrated at
{ffmix90, B=…}") — so it was re-interpretable at will. Binding now:

1. **FF is calibrated at the passing economics recipe** (clauses 2/3 as
   filed), the contrasts-only licensing engages at that recipe, and the
   bridge row runs (§A4C.5 for its batch).
2. **Clause 6's inheritance sentence is VOIDED in this cell.** "FF
   inherits U's diagnosis" is scoped, from here on, to the case where
   **no** FF variant passes (clause 10). A wave in which an FF control
   demonstrably learns the task under some recipe has not shown a shared
   FF/U cause, and may not be written up as one.
3. The curriculum arm's result in this cell is a **negative mechanism
   result with its own reading, taken from the S1 classification**
   (§A4C.1): an **F0** ffcur arm says the staged command depth did not
   start a keyed circuit at all, so the constant-answer basin was not
   the binding obstacle and the credit goes to the economics channel as
   pre-stated in clause 3 (LM-interference) or clause 2 (volume); an
   **F1 or F2** ffcur arm says retrieval formed under the curriculum and
   the S3 law still censored it, which is the erase-rule signature and
   the EE indicator (§A4.9) — and in that case the re-cut of §A4C.1 is
   still taken if the class is F1, because the two arms answer different
   questions and a pass on one does not close the other.
4. It licenses **nothing** about `ffcur` as a recipe: the certified
   recipe is the passing economics one, and `ffcur` carries no
   capability claim from this cell.

**Clause 12 — the bridge row's intermediate band.** The filed clause
gave readings only for "≥ 0.9" and "floors" (:1262–1265), with nothing
for an intermediate `gate_ff` — including the 0.6914 stale-blind-copy
plateau the same amendment names as a live state (:1119). Binding now,
on the bridge row's own `gate_ff` curve:

- **≥ 0.9 on two consecutive gate records** (the criterion's form) ⇒ as
  filed: frozen-mix FF economics suffice and the 8B FF columns are fully
  licensed for absolute reads.
- **max `gate_ff` over the row ≤ 0.44** (= the query-blind envelope
  0.3438 + the 0.10 margin, §A4C.3) ⇒ "floors" as filed: frozen-mix FF
  cells are declared **economically censored** for absolute reads and
  the remedy goes through the §3 freeze rule.
- **anything between** ⇒ **PARTIAL MOVE**, the band that was missing.
  The frozen-mix row left the query-blind envelope and did not reach the
  bar. It licenses **nothing** — absolute reads from frozen-mix FF cells
  still require ≥ 0.9 — and it also **does not** establish economic
  censoring, because the mix FF share is shown insufficient-to-bar
  rather than insufficient. The row's `gate_ff_value`/`gate_ff_unset`
  split is reported against §A4.4's state table with the reading:
  ≈ 0.69 with value-EM ≈ 1.0 and unset-EM ≈ 0.0 is the stale-blind copy
  circuit (the copy ceiling, not partial binding); ≤ 0.44 with unset-EM
  ≈ 1.0 is the basin. The named next step is the §3 freeze-rule remedy
  list of the filed clause, unchanged.

**Clause 13 — third-seed adjudication when more than one pair splits.**
§A4.6's conditional row is written for "the variant that split 1/2"
(singular), leaving the both-pairs-split case undefined. Binding now:
the §8 third adjudicating seed (seed-init 2) runs on **every** variant
that splits 1/2, independently, before any branch is taken — up to three
of them (`ffmix90` B=16, `ffmix90` B=64, `ffcur`); `vg3ff_cur_bdh_pilot`
has no bar and never adjudicates. The wave's row arithmetic, stated so
no later session has to reconstruct it: **7 filed rows**; pre-authorized
conditionals **≤ 3 third seeds + 1 bridge = 11**; a §A4C.1 re-cut adds
**2** more under its own amendment, so the worst case is **13 rows**.
Walls come from the committed vg2 range (32.3 / 45.8 / 48.7 min at
B=16); the B=64 wall is unmeasured until the §A4.10 GPU smoke and is not
estimated here.

### §A4C.5 (finding 5) The contrasts-only licensing clause: the deficit
### restated at matched batch, and the bridge row's batch bound

**Supersedes** §A4.7's sentence "Measured gap: `mix` delivers **5.25 FF
answers/step** (u_plateau_readouts.txt PART E) vs 15.65 family-pure at
B=16 and 62.51 at B=64 — a **≈3.0× / ≈11.9×** supervision deficit".

The 11.9× compares `mix` at B=16 against `ffmix90` at B=64 and is a
mixture factor multiplied by a batch factor. Measured here by the same
`MixedStreamer.batch` replay, **split by family** because a `mix` row's
aligned batches carry U rows and FF rows together (PART D, 2-seed means,
600 steps at B=16 / 300 at B=64):

| recipe | FF answers/step B=16 | FF answers/step B=64 |
|---|---|---|
| `mix` (frozen production mixture) | **5.15** | **20.64** |
| `ffmix` | 15.03 | 60.16 |
| `ffmix90` | 15.65 | 62.61 |

- mixture-share deficit at **matched batch**: **3.04×** at B=16 and
  **3.03×** at B=64 — the honest supervision gap the bridge row exists
  to test;
- the batch factor alone is a separate **4.01×**;
- their product is the filed 11.9× (measured 12.15×), which is not a
  mixture deficit and is not what a B=16 bridge row can close.

**Binding now.** The bridge row's batch is **bound to the calibrated
recipe's batch**: if the passing variant is `{ffmix90, B=64}`, the
bridge row is `--recipe mix --batch 64` (and inherits §A4.10's
obligation that the B=64 GPU smoke has been taken); if it is
`{ffmix90, B=16}` or `{ffcur}`, the bridge row is `--batch 16` as filed
in §A4.6. The comparison the row licenses is always matched-batch, and
the licensing statement quotes the matched-batch ratio (3.0×) — never
the cross-batch product.

**The `ffcur`-passes case, pre-stated (the second half of the finding).**
If the passing variant is `ffcur`, the bridge row on the frozen `mix`
recipe **cannot test the mechanism that passed**: `mix` carries no FF
curriculum and `MixedStreamer.set_ff_stage` refuses on it **by design**
(propagating the curriculum into the production mixture retires the
`mix` golden hashes and is its own amendment). Therefore:

1. a bridge-row floor in that case is **not** read as "economically
   censored" — the filed label is scoped to a passing variant whose
   lever is the mixture vector. It is read as **untested for the passing
   mechanism**: the row shows frozen-mix economics do not reach the bar
   without the curriculum, which is not the same claim;
2. the remedy list gains a third named option beside the two filed ones
   (amend the mix FF share with a validity re-run; attach family-pure FF
   add-on cells at the calibrated recipe): **propagate the curriculum
   into the production mixture** — a NEW recipe name carrying `mix`'s
   fractions plus the staged `flips_hi` law, with its own byte-identity
   baseline, its own golden stream hash and its own amendment, because
   it retires nothing only if it is a new name;
3. which of the three is taken is decided in the certifying amendment at
   manifest time on measured cost, exactly as clause 9 already requires
   for the both-pass tie-break.

### §A4C.6 Pre-launch obligations, restated after this pass

§A4.10's three obligations stand and are all still OPEN (the verifier
confirmed each independently): the 300-step B=64 gptrope smoke including
one `save_full` under `.gpu.lock`; `spec_parse_check` dry-running clean
for all four invocations; and `gate_families.md`'s own append-only
amendment for `gate_ff_value` / `gate_ff_unset` / `gate_ff_s1`. Two are
added by this pass:

4. that `gate_families.md` amendment must also record the S1-surface
   cell's two envelopes (0.1797 query-blind, 0.8203 strictly bounded)
   and the F0/F1/F2 bars, since they are what the logged key is read
   against;
5. `p8diag/ff_s1end.py` runs on the ffcur rows' jsonls before any
   curriculum-arm branch is taken, and its assertion on the two
   envelopes must pass — a failed assertion means the decision rule is
   not readable and the branch is not taken.

### §A4C.7 What did NOT change

The criterion (`gate_ff` ≥ 0.9 twice), its cell, its seeds, the ten FF
eval pools and their shas, the stage laws and their pinned seed, the
`ffcur` = `ffmix`-vector-verbatim identity, all five golden stream
hashes plus the three new ones, the economics table of §A4.3, the
lr/optimization-scale confound pre-statement, the EE deferral (§A4.9)
and the H1 form (§A4.11) are untouched by this pass. **No trainer
behaviour changes at all**: the machinery commit touches only
`results/p8/bench/` and `p8diag/`, so every run record produced by the
FF wave is byte-identical to what Amendment 4's machinery would have
produced. `p7/test_harness.py` ends "ALL HARNESS TESTS PASS" and
`p7/test_tasks.py` ends "ALL TASK TESTS PASS" on the machinery commit.

---

## Amendment 5 correction (2026-08-17) — vg3 PAR verifier fix pass
## (machinery `11a76ca`; every number below re-measured by this filing,
## `results/p8/bench/par_verifier_fixpass.{py,txt}` plus the two
## re-run committed benches)

The vg3 PAR adversarial verifier returned **fix_required** with 9
findings (5 major, 4 minor) against Amendment 5. This filing reproduced
**all nine** with its own measurements and closes each one here or in the
machinery commit. One finding's supporting number did not reproduce as
the verifier stated it; the finding itself survives and is closed, with
the correction recorded in the open (§A5C.8). Nothing in the wave has
run; no PAR row has launched.

**Append-only discipline.** Amendment 5's filed text is not edited. Each
subsection below names the clause it **supersedes**, and the superseding
text is the one that binds. Where a subsection only ADDS a branch it says
so, and the filed text stands unchanged beside it.

**Why this is worth a fix pass rather than a launch.** Findings 1 and 5
are holes in the READING ORDER, and finding 1's hole has a price
attached: filed R3 routes a HIGH `gate_par_run` straight into an
eval-pool-CHANGING redesign, and a bounded-window counter — the exact
failure mode the wave exists to detect — clears the filed HIGH ≥ 0.9 bar
on the pool while being worth nothing at the criterion (measured:
**0.9297 on the seed-1177 pool, 0.4883 pair-min at the frozen criterion
cells**, par_verifier_fixpass.txt PART B). An amendment whose reading
order can be satisfied by the failure it is testing for is how a future
session reinterprets a null in its own favour; the $4-scale cost of the
wave is not the quantity being protected here.

### §A5C.0 The nine findings and where each is closed

| # | severity | finding (verifier's words, compressed) | closed in |
|---|---|---|---|
| 1 | major | `gate_par_run` cannot separate "running parity acquired" from the bounded-window basin; a trailing-window counter clears HIGH ≥ 0.9, and R3 routes that confound into a pool-CHANGING redesign | §A5C.1 (instrument + bar restated) and §A5C.3 (R3 rebound, R3b added) |
| 2 | major | the RP committed audit family is truncated below its own stated cutoff (stops at w=96, jumps to 192), so "FAMILY MAX 0.5282" is not the family's max | §A5C.2 (family carried to w=111; true max and verdict restated) |
| 3 | major | the gate-cost economics are wrong on their named axis — `_pad_tensors` fixed-pads to PAD_T=512, so the cost is per episode (+25.0%), not the +16.3% content count; §A5.8 superseded a CORRECT panel number with an incorrect one | §A5C.4 |
| 4 | major | §A5.1's vg1 re-analysis has no committed script, and gpt_s1 has THREE non-zero `gate_par` reads, not "its single non-zero read" | §A5C.5 (script committed; claim corrected; R8 bound to a measured discriminator) |
| 5 | major | three holes in the reading order: (a) §A5.4's OWN named failure signature has no branch, (b) Arm A has no middle-zone branch, (c) R3 and R5 can both fire and prescribe mutually exclusive levers | §A5C.3 |
| 6 | minor | `--par-curriculum` × `--par-unary` is accepted silently — the one composition of the three PAR knobs that did not refuse | §A5C.6 (machinery + harness test) |
| 7 | minor | a criterion stop before `PAR_RAMP_END` has no pre-stated reading | §A5C.7 (new rule R1a) |
| 8 | minor | the RP mechanism claim was never honestly re-scoped as the critique required (refuge removal + probe geometry, NOT a curriculum substitute on the count axis) | §A5C.8 (re-scoped; the critique's c-marginal numbers corrected) |
| 9 | minor | the Arm-A bench's PART C prints per-cell EMs at one orientation and the pair-min at the other | §A5C.9 (bench re-run; family max unchanged at 0.5117) |

**Reproduction record** (this filing's own code, not the verifier's).
The vg1 re-analysis was recomputed from the three committed
`results/p8/fleet/vg_par_*.jsonl` by a script written for this pass; the
trailing-window family was re-implemented from the episode dicts and
scored on the running law (100000 draws, seed 4242), on the exact
seed-1177 `gate_par_run` pool, on the frozen D9 terminal train law and at
the four frozen criterion cells; the gate tensors were built through
`p7/gates.py::_family_tensors` and their shapes printed; the c-marginals
were computed exactly from `PAR_RUN_C_EVEN`/`PAR_RUN_C_ODD` and checked
against 20000 draws. Every finding reproduced. The measurements are
committed as `results/p8/bench/par_verifier_fixpass.{py,txt}` (CPU,
deterministic, every seed and draw count printed beside its number), plus
the two committed benches re-run in place:
`par_rp_shortcuts.{py,txt}` (family extended) and
`par_curriculum_shortcuts.{py,txt}` (orientation + per-pair ceilings).

### §A5C.1 (finding 1, the instrument) What a HIGH `gate_par_run`
### certifies — and what no version of that pool can certify

**Supersedes** §A5.2's parenthetical "(seed **1177**, n=256, with
per-episode (p, c) metadata cached for 4 p-quartile and 3 count-bin
splits = 8 logged keys)" and the *meaning* attached to HIGH ≥ 0.9
wherever Amendment 5 states it (§A5.2, §A5.4's last bullet, §A5.6 R3 —
R3's branch itself is superseded in §A5C.3).

Measured (par_verifier_fixpass.txt PART B; trailing-window-w parity at
best orientation; LAW = 100000 draws at seed 4242, POOL = the exact
seed-1177 pool the trainer scores, CRITERION = the same reader's pair-min
over cells {7,8,15,16}):

| w | P(p ≤ w) | RUN law | **RUN pool** | TERM law | **CRITERION** |
|---|---|---|---|---|---|
| 96 | 0.000 | 0.5206 | 0.5117 | 0.5451 | 0.4023 |
| 111 | 0.000 | 0.5299 | 0.5781 | 0.5490 | 0.4414 |
| 192 | 0.298 | 0.6925 | 0.6719 | 0.5553 | 0.5000 |
| 256 | 0.533 | 0.8140 | 0.8398 | 0.5669 | 0.4922 |
| 288 | 0.651 | 0.8713 | 0.8711 | 0.5802 | 0.5117 |
| **320** | 0.768 | 0.9268 | **0.9297** | 0.6068 | **0.4883** |
| 352 | 0.886 | 0.9741 | 0.9688 | 0.6760 | 0.5039 |
| 383 | 1.000 | 1.0000 | 1.0000 | 0.9784 | 0.9531 |

**BINDING RESTATEMENT.** `gate_par_run` ≥ 0.9 certifies **"the row counts
markers over a trailing window of roughly ≥ 320 tokens"** and NOTHING
more. It is **not** evidence that running parity was acquired in the
sense R3 used, it is **not** evidence of a count-resolution ceiling, and
it **never** licenses an eval-pool change on its own (§A5C.3). LOW ≤ 0.6
is unchanged and keeps its meaning: never escaped the constant saddle
(the pool's own constant floor is 0.5273). Every reported
`gate_par_run` from here on carries this sentence and the 0.9297 number
beside the 0.5273 floor.

**The surface cannot be repaired by a better bar or a better split.** In
the running law p ≤ 383 < 384, so a w = 383 reader covers the whole
prefix on 100% of the pool and scores 1.0000 there; nothing measurable on
that pool separates it from a true whole-prefix counter. The distance
between "383-token window" and "384-token body" is exactly the gap the
criterion cells measure, which is why §A5C.3 moves the pool-changing
decision onto the criterion side rather than raising this bar.

**What the instrument gains instead: the SPAN profile** (machinery,
`p7/gates.py`; `PAR_RUN_SPAN_QS`). `span = p − (first marker position)`
is the reach a reader must cover to see every marker, and a w-window is
exact exactly when `w ≥ span`. The pool is now split on its own span
quartiles as well as its p-quartiles and count bins — **12 logged keys**
(`gate_par_run`, `_p1..p4`, `_s1..s4`, `_c1_4/_c5_10/_c11_16`), same
pool, same seed, same episodes, no eval byte moved, no new forward pass.
Reference profiles on the pool (par_verifier_fixpass.txt PART B; cuts
s1 ≤ 143, s2 (143,203], s3 (203,278], s4 > 278, n = 66/62/64/64):

| reader | s1 | s2 | s3 | s4 | overall |
|---|---|---|---|---|---|
| window-192 | 1.0000 | 0.8710 | 0.6562 | 0.5312 | 0.6719 |
| window-288 | 1.0000 | 1.0000 | 1.0000 | 0.5156 | 0.8711 |
| window-320 | 1.0000 | 1.0000 | 1.0000 | 0.7188 | 0.9297 |
| window-352 | 1.0000 | 1.0000 | 1.0000 | 0.8750 | 0.9688 |
| whole prefix | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**Reading rule (binding, logged-only):** a `gate_par_run` ≥ 0.9 whose
span profile **declines by ≥ 0.10 from s1 to s4** is a trailing-window
reader and is read as the bounded-window basin (§A5C.3 R3b); a profile
flat within 0.10 across s1..s4 is consistent with whole-prefix counting
and is a **necessary, not sufficient**, condition for R3.

### §A5C.2 (finding 2) The RP committed audit family, carried to its own
### stated cutoff — and the launch verdict re-stated honestly

**Supersedes** the §A5.4 Arm-B sentence "parity(window-16/32/64/96)
0.5035/0.5039/0.5090/**0.5203**, fitted window-16/32/64/96-count
0.5013/0.5060/**0.5148**/**0.5282**. **FAMILY MAX 0.5282.**", the
§A5.8 row "RP audit family … **max 0.5282**", and the standing-rider
sentence "every reported `gate_par_run` carries its 0.5273 constant floor
and the 0.5282 family max".

The filed family defined itself as the windows with `w < p_min = 112`
("the widest window that can never contain the whole prefix") and then
stopped at w = 96, 15 tokens short, with the entire band 97..191 never
measured. `par_rp_shortcuts.py` now carries `WIN_BOUNDED = (16, 32, 64,
96, 104, 111)` with an assert that `max(WIN_BOUNDED) == p_min − 1`, and
prints the skipped band with its prefix coverage. Re-measured (fit
100000 / test 100000, seed 4242 — the filed protocol, unchanged):

| member | filed | **re-measured** |
|---|---|---|
| parity(window-96) | 0.5203 | 0.5203 |
| parity(window-104) | — (never measured) | **0.5267** |
| parity(window-111) | — (never measured) | **0.5315** |
| fit:window-96-count | 0.5282 | 0.5282 |
| fit:window-104-count | — (never measured) | **0.5326** |
| fit:window-111-count | — (never measured) | **0.5354** |

**TRUE FAMILY MAX 0.5354** (`fit:window-111-count`). **VERDICT against
the pre-registered launch block (> 0.55 blocks): NOT BLOCKED — 0.5354 ≤
0.55, margin +0.0146** (the filed margin was +0.0218; it is 33% smaller
than filed, and it is the number that binds). **Seven** committed members
now exceed the critique's "≤ 0.510", not three. The verifier's own
measurement of the same two members (parity 0.5314 / 0.5334 and fitted
0.5387 / 0.5412 on two independent seed bases) is on the record beside
mine (0.5315 / 0.5354): the two disagree by ≤ 0.006, both are above the
filed 0.5282, and **both are below 0.55, so the verdict is the same on
either measurement.** Had the true max crossed 0.55 the RP arm would be
launch-BLOCKED and this subsection would say so; the threshold is not
adjusted in either direction.

**The band the family excludes, and why — stated so the cutoff is a
decision and not an omission** (par_rp_shortcuts.txt PART B):

| w | coverage P(p ≤ w) | parity | fitted | class |
|---|---|---|---|---|
| 111 | 0.0000 | 0.5315 | 0.5354 | bounded, blocking |
| 112 | 0.0037 | 0.5341 | 0.5355 | partly the task |
| 120 | 0.0331 | 0.5505 | 0.5505 | partly the task — **crosses 0.55** |
| 128 | 0.0625 | 0.5658 | 0.5658 | partly the task |
| 191 | 0.2941 | 0.6920 | 0.6920 | partly the task |

From w = 120 upward the readings cross 0.55. Those members are excluded
from the blocking family because a window of w ≥ p_min contains the WHOLE
prefix on a stated fraction of draws — its count then IS the answer, not
a positional trick — and that cutoff is why p_min was raised from 32 to
112 in the first place, **before any of this was measured**. The
exclusion is therefore not a reaction to the numbers; the numbers are
published next to it so a reader can disagree with the cutoff on the
record.

**New standing rider (supersedes §A5.4's last sentence).** Every reported
`gate_par_run` carries three numbers, not two: the pool's constant floor
**0.5273**, the bounded-family max **0.5354**, and the window confound
**0.9297** (w = 320 on this pool, §A5C.1). Every reported `gate_par`
continues to carry the criterion-side family max **0.5117**
(par_curriculum_shortcuts.txt PART C, unchanged by this pass).

**On the two arms using different family definitions** (verifier's
closing remark on finding 2): they now each run to their own surface's
bound and say which it is. Arm A's body is fixed at 384, so its family
runs to w = 288 with w = 384 printed as the task at 1.0000; Arm B's
prefix is variable with p ≥ 112, so its bounded family stops at
w = p_min − 1 = 111 and everything above is printed with its coverage.

### §A5C.3 (findings 1 and 5) The PRE-STATED READING ORDER, corrected:
### R3 rebound to the criterion side, R3b / R4(iii) / R4(iv) added, and
### the precedence rule stated

**Supersedes** §A5.6 **R3** and **R4b** in full, and **replaces** §A5.6
R4's Arm-A branch list with the exhaustive partition below. R1, R2, R5,
R6, R7 stand as filed except where §A5C.7 (R1a) and §A5C.5 (R8) add to
them.

**Instrument definitions used below** (all already logged; none is a
criterion term):
`m34 = min(gate_par_k3, gate_par_k4)` (Arm A only),
`m78 = min(gate_par_k7, gate_par_k8)`,
`m1516 = min(gate_par_k15, gate_par_k16)`, and
`gate_par = min(m78, m1516)` unchanged. Audited shortcut ceilings for
these pair-mins, measured on the frozen pools
(par_curriculum_shortcuts.txt PART C, per-pair table): **{3,4} 0.5000**,
**{7,8} 0.5117**, **{15,16} 0.5117**. "Left the floor" means **≥ 0.60**
— the {3,4} ceiling plus the §A3C.2 margin of 0.10 — and "passing" means
**≥ 0.9**, the criterion bar, at two consecutive gates.

**R3 (RESTATED) — the count-resolution ceiling, and the only branch that
may change an eval pool.** Both arms 0/2 **and** `gate_par_run` HIGH
(≥ 0.9) **and** the criterion-side condition: on some row of the wave,
**`m78` ≥ 0.9 at two consecutive gates while `m1516` ≤ 0.6**. Only then
is the failure a count-resolution ceiling, and only then is the next
branch **task scale — shrink k_hi 16 → 8 with cells {3,4,7,8}** (an
eval-pool-changing redesign: pool and golden retirement stated up front,
fresh SH audit on the new cells, its own amendment, and the row tag whose
`m78` triggered it named in that amendment).
*Why the condition sits on the criterion side:* the {7,8} pair is exactly
the pair that BECOMES the top load at k_hi = 8, its audited shortcut
ceiling is 0.5117 against the 0.9 bar, and a redesign whose new top cells
the model already fails buys nothing. The running pool cannot supply this
evidence at any bar (§A5C.1).

**R3b (NEW) — the bounded-window basin.** Both arms 0/2, `gate_par_run`
HIGH, and the R3 criterion-side condition **NOT** met. Reading: a
trailing-window/limited-span counter, **not** a count-resolution ceiling
— the failure mode this wave exists to detect, appearing at its
strongest. Supporting evidence, recorded but not required: a span profile
declining ≥ 0.10 from s1 to s4 (§A5C.1). **No eval-pool change is
licensed on this branch, at all** — in particular the k_hi 16 → 8 shrink
is NOT available here, and a later session may not reach it by
re-describing this outcome as R3. The next lever is on the span axis
inside the existing pools, one per iteration: Arm B raises `running_frac`
to 0.75 (with §A5.3's terminal-exposure cost restated at the decision),
or the family is handed to Arm A with this result as its prior.

**R4 (Arm-A branch list, RESTATED as an exhaustive partition on the
`m34` trajectory).** Every Arm-A 0/2 falls in exactly one case:
- **(i) never left the floor** — `m34` < 0.60 at every gate with
  `it ≤ PAR_WARM_END`. ⇒ warm too short (R5 governs) ⇒ **double the warm**
  (0–12000, ramp 12000–24000). Unchanged from filed R4(i), now with a
  number for "floor".
- **(ii) acquired then decaying** — `m34` ≥ 0.9 at some gate AND the
  median of the row's **final four gate reads** (at the §A5.5 protocol:
  it = 46500, 47000, 47500 and the last read) is < 0.8.
  ⇒ **slow the ramp** (`PAR_RAMP_END` 30000). Unchanged from filed
  R4(ii), now with a decision rule.
- **(iii) PERSISTENT PLATEAU (NEW — §A5.4's own named failure
  signature)** — `m34` ≥ 0.9 at some gate AND the median of the same
  final four gate reads is ≥ 0.8 AND `m1516` ≤ 0.75 at **every** gate with
  `it ≥ PAR_RAMP_END`. This is "{3,4} passing while {15,16} sticks near
  0.6" — §A5.4's bounded-window basin, and the vg1 BDH pilot's shape one
  k-decade lower (§A5.1 fact 2 / §A5C.5). It covers both the "near 0.6"
  plateau and the pinned-constant case (`m1516` = 0.000 with the high
  pair at the constant readout), because both are the same reader.
  **Levers that add small-k exposure are excluded here by
  pre-registration: NOT (i)'s warm doubling and NOT (ii)'s ramp
  slowing** — they feed the basin. Pre-registered next branch:
  **hand the family to Arm B** (running parity), whose measured mechanism
  is refuge removal + probe-geometry variety (§A5C.8), with this result
  as its prior; the k_hi 16 → 8 shrink is available **only** under R3's
  criterion-side condition (`m78` ≥ 0.9 twice) and carries R3's full
  pool-change cost. This branch closes the "more warm / slower ramp"
  family of levers and **is not** a closure of the curriculum lever as
  such.
- **(iv) PARTIAL, unresolved (NEW)** — `m34` ≥ 0.60 at some gate but
  never ≥ 0.9. The evidence is ambiguous between "warm too short" and
  "the curriculum works but slowly", and R6 forbids buying steps.
  Pre-registered lever: **slow the ramp** (`PAR_RAMP_END` 30000), which
  lengthens in-window exposure at a fixed cap; the row is re-read at the
  same bars. Not a closure.

**R4b (RESTATED) — the middle zone, and Arm A's independence from it.**
`gate_par_run` in (0.6, 0.9) is an **Arm-B-only** reading and takes Arm
B's raise-`running_frac` branch, not a closure — unchanged. **Arm A rows
have no `gate_par_run` at all** (`running_frac = 0` builds no pool), so
Arm A's branch in the middle zone — and under R3, R3b and R4 alike — is
selected **solely** by the (i)–(iv) partition above on its own keys. The
middle zone changes nothing for Arm A. This closes the hole where R4b
routed only one arm.

**Precedence (NEW — closes the R3/R5 collision).** The arms are separate
rows with separate levers, and a wave outcome assigns **at most one next
lever per arm**:
1. **Arm A's** branch comes from the (i)–(iv) partition, read on Arm-A
   rows. R5's pre-classification governs case (i) and is **not**
   overridden by anything measured on Arm B's rows.
2. **Arm B's** branch comes from `gate_par_run`: HIGH → R3 or R3b; middle
   → raise `running_frac`; LOW → R4's Arm-B lever.
3. **The eval-pool change is a wave-level decision and is taken LAST.**
   It is licensed only by R3's criterion-side condition, and it is **not
   taken in the same iteration** in which either arm still has an
   unexhausted pre-registered within-mechanism lever from (1)/(2); in
   that case it is recorded as *licensed and deferred* and the cheaper
   lever is read first.
So the case the verifier named — both 0/2, `gate_par_run` HIGH, Arm-A
{3,4} floored — resolves without ambiguity: **Arm A doubles the warm**
(R5 → R4(i)); **Arm B reads R3 vs R3b** on the criterion-side condition;
and because Arm A has an unexhausted lever, **no pool change is taken
this iteration** even if R3's condition holds.

### §A5C.4 (finding 3) The gate cost, on the axis Amendment 5 named

**Supersedes** §A5.2's "Gate-cost delta, counted: **+64,871 tokens =
+16.3%** (its rows end at the probe — mean 253 tokens vs 388)", the
§A5.6 R2 clause "costs +16.3% of PAR-gate forward tokens", and the §A5.8
row "`gate_par_run` gate cost | "~1/4 of the PAR gate" | **+16.3%**
counted exactly".

`p7/gates.py::_pad_tensors` builds `x = torch.zeros((len(seqs), PAD_T))`
with `PAD_T = 512`: every gate episode is **fixed-padded**, so a forward
costs the same whatever the episode's true length. Printed tensors
(par_verifier_fixpass.txt PART C): criterion cells `(256, 512)` each with
true lengths 388; the `gate_par_run` pool `(256, 512)` with true lengths
118 / 253.4 / 387.

| axis | criterion gate | + `gate_par_run` | + {3,4} diagnostics |
|---|---|---|---|
| **FORWARD tokens (rows × PAD_T)** | 524,288 | 131,072 = **+25.0%** | 262,144 = **+50.0%** |
| content tokens (episode text) | 397,312 | 64,871 = +16.3% | +50.0% |

The +16.3% reproduces exactly as a **content-token** count and is not
what the gate costs. **§A5.8 therefore superseded a CORRECT panel figure
("~1/4 of the PAR gate") with an INCORRECT one**, which is recorded here
as the panel-vs-measurement ledger's one inversion in this wave. R2's
ordering is unaffected on either axis: **Arm B +25.0% < Arm A +50.0%**,
and R2's cheapness comparison now states the forward number.

### §A5C.5 (finding 4) The vg1 re-analysis: a committed script, the
### "single non-zero read" corrected, and R8 bound to a measurement

**Supersedes** §A5.1 fact 1's clause "gpt_s1's **single** non-zero
`gate_par` (0.4258 at it=22500, all four cells in 0.426–0.621) is the
**crossing transient of a sign flip** … not a counting event", the §A5.8
row "vg1 gpt_s1 'best pair-min{7,8} 0.426' | … | **the flip transient**",
and §A5.6 R8's unnumbered clause "any nonzero `gate_par` is checked
against the sign-flip transient signature of §A5.1 before it is called
counting".

The re-analysis now has a committed script,
`results/p8/bench/par_verifier_fixpass.{py,txt}` PART A (the RP
critique's repair (e): commit the counting script with the number).
Recomputed from the three committed jsonls, 97 gate reads each:

- **`vg_par_gpt_s1` has THREE non-zero `gate_par` reads, not one**:
  **0.1055 at it=500**, **0.1953 at it=11500**, 0.4258 at it=22500. The
  filed sentence is false as written and does not bind.
- **`vg_par_bdh_pilot` has FIVE** (0.2461 / 0.0156 / 0.2656 / 0.0039 /
  0.1758 at it = 21500 / 29500 / 33500 / 36500 / 44000) — never stated at
  all — and **40 resolved sign flips** (41 counting the all-zero it=0
  read), also never stated.
- `vg_par_gpt_s0`: 0 non-zero reads and 32 flips (33); `vg_par_gpt_s1`:
  24 flips (25). Both reproduce exactly as filed.
- Row walls reproduce as filed (**14.9 / 9.2 / 39.6 min**) from the
  **final** `dt` field, which is cumulative elapsed seconds. A script that
  SUMS `dt` gets 722 / 447 / 1951 min; this filing made that error on its
  first pass and records it so the next reader does not repeat it.

**The conclusion survives, and now on a measurement.** A constant readout
scores EM x on one cell of an adjacent-parity pair and exactly 1 − x on
the other, so its **PAIR SUM** is pinned at 1.000 however the crossing
wobbles; counting drives both cells up toward 2.000. Measured pair sums:

| row / read | k7+k8 | k15+k16 | reading |
|---|---|---|---|
| gpt_s1 it=500 (0.1055) | 0.988 | 0.977 | constant, mid-settle |
| gpt_s1 it=11500 (0.1953) | 1.074 | 1.027 | constant, mid-crossing |
| gpt_s1 it=22500 (0.4258) | 1.047 | 1.020 | constant, mid-crossing |
| pilot, 5 non-zero reads | 0.949–1.094 | 1.004–1.160 | constant, mid-crossing |
| pilot it=45000–47500 | **1.949–1.973** | 1.000 | genuine {7,8} counting |
| pilot it=47999 (recapture) | 1.566 | 1.000 | decaying out of it |

**R8′ (binding, replaces R8's unnumbered clause).** Any non-zero
`gate_par` read is classified by the pair sums **before** it is called
counting: **≤ 1.20 on both pairs ⇒ constant readout mid-crossing**,
reported as a transient; **≥ 1.50 on either pair ⇒ genuine partial
counting on that pair**, reported as such and checked against that pair's
audited family max (0.5117 for {7,8} and {15,16}, 0.5000 for {3,4});
**1.20–1.50 ⇒ unresolved**, reported as unresolved and NOT called
counting. The bands are calibrated on the measurements above: all eight
non-zero reads across the two gptrope rows and the pilot's five sit at
≤ 1.16, the pilot's genuine six-gate acquisition sits at 1.95–1.97, and
its rise (it=44500, 1.398) and its recapture (it=47999, 1.566) fall where
they should. §A5.1's two facts and the rest of §A5.8's vg1 rows are
otherwise unchanged: they reproduce exactly.

### §A5C.6 (finding 6) `--par-curriculum` × `--par-unary` now refuses

**Extends** §A5.2's "**Guards** (one lever per row)" list; nothing filed
is contradicted. The three filed guards refuse as filed (verified by
hand and in the harness); the fourth composition — the k-curriculum on
the T22 unary-reference stream — was accepted silently, which is the same
defect the vg3 U verifier's finding 7 named for the U knobs. It now
refuses in argparse: the unary stream is T22's own distribution and the
curriculum's stage laws are audited on the plain PAR law only (§A5.4 /
par_curriculum_shortcuts.txt PART B), so the composition is
un-pre-registered exactly like the other three. Proven in
`p7/test_harness.py::test_par_arm_flags` ("5 composition guards").

### §A5C.7 (finding 7) R1a — an Arm-A criterion stop before the frozen
### phase does not certify a recipe

**ADDS** to §A5.6 R1; R1's text stands.

The criterion fires on `gate_par` ≥ 0.9 twice consecutively with
`stop_at = it + 2000` (p7/gates.py `Criterion.update`), so an Arm-A run
can stop before `PAR_RAMP_END` = 18000 and never train the frozen D9 law
at all — while `par_stage_v1`'s docstring claims "the run ENDS trained on
the pre-registered distribution" and R1 would certify "that arm's
recipe". The eval cells are frozen and do not move with the curriculum,
so such a pass is a real capability read; but it is a read at cells
{15,16} that lie **outside the realized training window** at that step,
i.e. an extrapolation pass, on a row that never trained the distribution
the recipe is defined by.

**R1a (binding).** An Arm-A row whose **final gate read is at
`it < PAR_RAMP_END + 2000`** is reported as an **extrapolation pass**,
with its `stop_at` and its realized k-window at stop, and it **does not
certify under R1/R2 and does not count toward a 0/2**. The pre-registered
resolution is a confirmatory re-run of that row with
**`--crit-arm-it 18000`** (the flag shipped at `b404a4c`; it disarms the
stopping rule below that step and logs `crit_armed`/`crit_pass`
throughout), same seeds, same everything else, ≈15 min at the measured
gptrope wall — and R1/R2/R7 read the re-run's frozen-phase `gate_par`.
Reason it is not read as-is: the vg1 BDH pilot lost pair-min{7,8}
0.973 → 0.590 in a single gate under a stationary law (§A5.1 fact 2), so
a pass that has never seen the frozen phase is exactly the pass most
likely to be recaptured by it. The coordinator may instead arm every
Arm-A row at 18000 before launch; that is its own append-only note, and
it must state that the two arms then carry different stopping windows.

### §A5C.8 (finding 8) The RP mechanism claim, re-scoped — and the
### critique's own c-marginal corrected

**ADDS** the re-scoping the RP critique required to §A5.1/§A5.2; it
contradicts nothing filed (the amendment never asserted the
curriculum-equivalence framing — the letter of the repair was satisfied —
but it never stated the correction either, and R4's "hand the family to
Arm A with this result as its prior" is exactly where the distinction is
used).

**Binding statement.** PAR-RP delivers **refuge removal** (the constant
readout is 0.500 by construction, marker-presence is dead at c ≥ 1) plus
**probe-geometry variety** (the probe moves over p ~ U{112..383} instead
of sitting at 384). It is **NOT** a curriculum substitute on the **count**
axis, and its own draw law says so: measured exactly from
`PAR_RUN_C_EVEN`/`PAR_RUN_C_ODD` and checked against 20000 draws
(par_verifier_fixpass.txt PART D), **P(c ≤ 4) = 0.2500 on the running law
against P(k ≤ 4) = 0.2941 on the frozen D9 terminal law the controls
already train**, with **E[c] = 8.50 vs E[k] = 8.00**. The running law
gives *less* small-count exposure than the law it partly replaces, not
more. Any future claim that Arm B substitutes for Arm A's warm stage is
therefore unsupported, and R4's hand-off clause is a hand-off of the
FAMILY, never of the mechanism.

**Correction to the finding's supporting number, in the open.** The
verifier quoted this comparison as "0.292 vs 0.294". 0.292 is the
c-marginal of the DESIGNER'S ORIGINAL support (c|even ~ U{0,2..16}),
which is not what shipped; the shipped repaired law gives 0.2500. The
finding **stands and is strengthened** — the shipped law is further from
the terminal marginal than the verifier's number suggested, in the
direction that makes the re-scoping more necessary, not less.

### §A5C.9 (finding 9) The Arm-A bench prints one orientation per row

**Affects no filed number.** `par_curriculum_shortcuts.py` PART C printed
`parity(window-288)` as k7 0.4883 / k8 0.4688 / k15 0.4609 / k16 0.4883
beside a pair-min of 0.5117 — the cells at one orientation, the pair-min
at the other, so the reported family max could not be derived from the
row a reader sees. The bench now prints every deterministic row **at the
orientation its pair-min is taken at**, with an `orient` column
(`as-is` / `flipped` / `fit`); the same row now reads 0.5117 / 0.5312 /
0.5391 / 0.5117 → 0.5117. **The criterion-side family max is unchanged at
0.5117** and so is every other number in that table. The re-run added the
per-pair ceilings §A5C.3 needs ({3,4} 0.5000, {7,8} 0.5117, {15,16}
0.5117).

### §A5C.10 Where this correction supersedes Amendment 5 (the ledger)

| quantity | Amendment 5 | **binding after this pass** |
|---|---|---|
| meaning of `gate_par_run` ≥ 0.9 | "running parity acquired ⇒ count-resolution ceiling" | **"counts over a trailing window of ≳ 320 tokens", nothing more** (pool 0.9297 at w=320 vs criterion 0.4883) |
| `gate_par_run` logged keys | 8 (overall + 4 p-quartiles + 3 count bins) | **12** (+ 4 span quartiles) |
| RP committed family max | 0.5282 (`fit:window-96-count`) | **0.5354** (`fit:window-111-count`); NOT BLOCKED, margin +0.0146 |
| members above the "≤ 0.510" claim | 3 | **7** |
| `gate_par_run` gate cost | +16.3% (content tokens), superseding the panel's "~1/4" | **+25.0% forward** (PAD_T-padded, per episode); the panel's "~1/4" was right and is restored; +16.3% retained as the content count |
| vg1 gpt_s1 non-zero `gate_par` reads | "its single non-zero read" | **three** (0.1055 / 0.1953 / 0.4258) |
| vg1 bdh pilot | recapture stated | + **five** non-zero reads and **40** sign flips, stated |
| "is it counting?" test | "checked against the sign-flip transient signature" | **R8′ pair-sum bands** ≤1.20 / 1.20–1.50 / ≥1.50 |
| R3 trigger | `gate_par_run` HIGH alone | **HIGH + `m78` ≥ 0.9 twice while `m1516` ≤ 0.6**; otherwise R3b, and no pool change |
| Arm-A 0/2 branches | (i) never moved, (ii) acquired-then-decaying | **exhaustive (i)–(iv)**, incl. **(iii) the persistent plateau** and **(iv) partial** |
| middle zone (0.6, 0.9) | Arm B's lever only | + **Arm A reads its own partition; the zone is Arm-B-only** |
| R3 vs R5 collision | unstated | **precedence rule: per-arm levers first, pool change last** |
| Arm-A criterion stop < ramp end | unstated | **R1a: extrapolation pass, re-run with `--crit-arm-it 18000`** |
| RP mechanism | unstated | **refuge removal + probe geometry, NOT a count-axis curriculum** (P(c≤4) 0.2500 vs 0.2941) |
| `--par-curriculum` × `--par-unary` | accepted | **refused** |

### §A5C.11 Pre-launch obligations, restated after this pass

1. §A5.9's obligations stand: a **GPU smoke** of both arms (300 steps
   including one `save_full`) under `.gpu.lock` before manifest, and
   **checkpoint retention** on every row (R3/R3b/R4 all read the final
   state).
2. `p8ops/specs/vg3_par.json` now exists (committed `cda5874`), which
   discharges §A5.9.1's "no spec exists" — but its five row tags
   (`par_curr_s0/_s1`, `par_rp_s0/_s1`, `par_curr_bdh_pilot`) are **not**
   the §A5.5 table's tags (`vg3par_cur_gpt_s0` …). One of the two must be
   made to match before manifest; this filing does not change another
   agent's spec, and flags it as a launch obligation.
3. The smoke must confirm **12** `gate_par_run` keys on a
   `--par-running-frac` row (the span profile is what R3b reads), and
   that `gate_par_run` still never appears in `criterion_keys`.
4. `p7/test_harness.py` ends "ALL HARNESS TESTS PASS",
   `p7/test_tasks.py` ends "ALL TASK TESTS PASS" and
   `p7/test_gates.py` ends "ALL GATE TESTS PASS" on the machinery commit
   (all three re-run by this filing under `.gpu.lock`).

### §A5C.12 What did NOT change

The criterion (`gate_par` = min over cells {7,8,15,16} ≥ 0.9 twice), its
four cells, its seeds 1084/1085/1092/1093, `criterion_keys('f1','par') =
('gate_par',)`, all 32 PAR eval pools and their shas, the k-curriculum
stage table and its constants, the running law and its golden
(`5fbff9cb…`), the default PAR stream golden (`738413cd…`), D9/D10, the
economics of §A5.3, the §A5.4 criterion-side family max 0.5117, the
matched-refuge pair 0.5783 / 0.5761, the §A5.5 row table, R1/R2/R5/R6/R7,
the §A5.7 open decision on the mean-unmatched c-supports, and the H1 form
(§A5.10) are untouched. The machinery commit changes **one** thing a run
record can see: `gate_par_run` now logs four additional split keys on
rows that already logged it. No eval pool, no train law, no criterion and
no Arm-A record is altered by it.
---

## Amendment 3 correction 2 (2026-08-17) — vg3 U re-verifier round,
## the FINAL amendment round on this pre-registration
## (machinery `3a3711f`; every number below re-measured by this filing,
## `results/p8/bench/u_envelope_round3.{py,txt}`)

The vg3 U re-verifier read the Amendment 3 correction and returned
**fix_required** with one blocker, two majors and four minors. All ten
of the original findings were re-verified CLOSED. This filing reproduced
every new finding with its own measurements — none is disputed.

**This is the third and final amendment round on the vg3
pre-registration.** Rounds 1 and 2 each closed their findings and each
introduced new ones, because every added clause is new surface. A
pre-registration converges by DISCLOSURE, not by perfection. So every
item below ends in exactly one of two states, and says which:

* **CLOSED** — fixed, with the fix reproduced by this filing; or
* **DISCLOSED** — filed as a named open limitation in §A3C2.8, with what
  it is, which readings it weakens and by how much, and what would close
  it. **The wave launches with every §A3C2.8 limitation open.**

Nothing in the wave has run; no U row has launched. Append-only
discipline is unchanged: Amendment 3's and the Amendment 3 correction's
filed text is not edited, each subsection names the clause it
**supersedes**, and the superseding text binds.

### §A3C2.0 The seven findings and where each lands

| # | severity | finding (re-verifier's words, compressed) | state | where |
|---|---|---|---|---|
| 1 | **blocker** | §A3C.2's key-blind envelope KB is a max over a family that OMITS the min-count / "odd-one-out" readout — query-blind, closed-form, the exact complement of chain-latest | **CLOSED** (+ 3 disclosures) | §A3C2.1 |
| 2 | major | R1's release trigger sits below the completed query-blind frontier on the frozen primary cell and carries no margin discipline | **CLOSED** (+ 1 disclosure) | §A3C2.2 |
| 3 | major | restated R2b (§A3C.5) and un-superseded R7 give OPPOSITE readings of the same expected outcome on `u_diag_curr_s0`; no precedence rule | **CLOSED** | §A3C2.3 |
| 4 | minor | R10(a)/R10(b) overlapping triggers, opposite consequences, no precedence | **CLOSED** | §A3C2.4 |
| 5 | minor | R8b's trigger statistic has no committed implementation and its wording does not match what the committed script prints | **CLOSED** | §A3C2.5 |
| 6 | minor | "fires" is undefined for `u_diag_mix_s0`, whose stopping conjunction is not the umix conjunction R2 names | **CLOSED** | §A3C2.6 |
| 7 | minor | `u_overfit.py`'s registered-protocol check omits `--compile` and `--device` | **CLOSED** | §A3C2.7 |

**Reproduction record** (this filing's own scripts, not the
re-verifier's): the whole closed-form family re-implemented from the
episode dict and scored on all six plain cells; the K=2 degeneracy
proved episode-by-episode rather than argued; a query-blind BAYES
ceiling computed over the observable key pattern from an independent
100000-episode draw per cell; the (latest, retain) query-blind hull and
its mixture frontier; R8b's L∞ statistic recomputed over the four
committed control jsonls. Committed as
`results/p8/bench/u_envelope_round3.{py,txt}` (CPU, deterministic, every
seed and draw count printed beside its number).

### §A3C2.1 (BLOCKER) The key-blind envelope was a max over an
### INCOMPLETE family — CLOSED, and three licensing decisions move

**Supersedes** §A3C.2's bar table (the **KB column** and both derived
bar columns), §A3C.2's per-row classification rule, §A3C.2's L1 reading
sentence "a reader that implements keyed lookback bounded at ~3 facts
scores the w3 row itself … which is L1 on every cell", and §A3.4's
standing-rider family list. The W3 column, the split counts, the margin
m = 0.10, the retain-only rule and every L0/L1/L2 *reading* stand as
filed except where named below.

**The defect, reproduced.** §A3C.2's family contained `chain-latest` —
"the last value of the MOST-written key" — and not its exact complement,
"the value of the LEAST-written key". `make_u_episode` binds the chain
key A exactly R+1 ≥ 2 times and each of the K−1 distractors exactly
ONCE, so the min-write-count key set **is** the distractor set, and the
RETAIN split asks for a probed distractor's value. The readout never
looks at the probe key, so it is query-blind by the same definition
chain-latest is. Measured on the frozen cells (retain split, n = 256):

| readout | 898 K2R1 | 899 K2R2 | 900 K2R3 | 901 K2R4 | 908 K3R1 | 918 K4R1 |
|---|---|---|---|---|---|---|
| singleton-uniform | **1.000** | **1.000** | **1.000** | **1.000** | 0.500 | 0.333 |
| singleton-first | **1.000** | **1.000** | **1.000** | **1.000** | **0.592** | **0.442** |
| singleton-latest | **1.000** | **1.000** | **1.000** | **1.000** | 0.408 | 0.231 |
| perkey-uniform | 0.500 | 0.500 | 0.500 | 0.500 | 0.333 | 0.250 |
| chain-first | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| *filed KB (max over the incomplete family)* | 0.433 | 0.350 | 0.308 | 0.180 | 0.296 | 0.279 |

All five join the query-blind family; the max over it is the corrected
KB. The re-verifier's reading is confirmed exactly: under the SHIPPED
classifier a query-blind reader earned per-cell L2/L2/L2/L1/L0, i.e.
**row L1**, i.e. "not floor-flat", i.e. *the lever counted as fired* and
entered the R3/R4 adoption ordering while being certified as "keyed
retrieval bounded at the measured window".

**Why the K = 2 cells die, proved rather than argued.** At K = 2 the
min-count set is a SINGLETON on every retain episode and its value IS
the answer — checked episode-by-episode on all four K=2 cells
(`test_tasks.py::test_u_loadsweep_bars`, PART B of the bench). The
retain readout ceiling there is **1.000 by construction**, and the
program already has the ruling for that situation on file: the SH-U2
straddle rider (2026-08-16 amendment item 3) holds that a split whose
readout ceiling is 1.000 by construction is **never above-ceiling
evidence**. Cells 898 / 899 / 900 / 901 therefore cannot certify
anything on retain, at any bar.

**Corrected bars (binding).** m = 0.10 unchanged.

| cell | facts/ep | retain n | KB (completed) | W3 | L1 = KB+m | L2 = W3+m | status |
|---|---|---|---|---|---|---|---|
| 898 K2R1 | 3 | 127 | 1.000 | 1.000 | — | — | PRIMARY (criterion cell), never classified |
| 899 K2R2 | 4 | 120 | **1.000** | 0.725 | — | — | **DEGENERATE**, never classifies |
| 900 K2R3 | 5 | 107 | **1.000** | 0.495 | — | — | **DEGENERATE**, never classifies |
| 901 K2R4 | 6 | 133 | **1.000** | 0.504 | — | — | **DEGENERATE**, never classifies |
| 908 K3R1 | 4 | 125 | **0.592** | 0.704 | **0.692** | **0.804** | informative |
| 918 K4R1 | 5 | 104 | **0.442** | 0.481 | **0.542** | **0.581** | informative |

**Classification (mechanical, produced by `p8diag/u_loadsweep.py`):**

- a cell is **informative** iff KB + m ≤ 1.0 **and** KB < W3; otherwise
  it prints **DEGEN** and takes no part in the verdict;
- per informative cell — **L2** if retain ≥ W3+m; **L1** if retain ≥
  KB+m; else **L0**;
- **per row, over the INFORMATIVE cells only** — L2 if all are L2, L0 if
  all are L0, L1 otherwise;
- a sweep with **no** informative cell returns **UNCLASSIFIABLE** and
  does **not** discharge the R2 obligation.

This replaces "all five cells" in §A3C.2's per-row rule. On the
committed sweep exactly two cells are informative.

**The classification is mixture-closed, and that is now stated rather
than assumed.** §A3.1 records that the family is not closed under
mixtures — true across splits. The classification reads ONE split
(retain), and on a single split a mixture's score is a convex
combination of its components', so max-over-family **is** max-over-hull
there. No query-blind mixture can beat the corrected KB on retain.

**Evidence that the completion is now enough** (PART C). A query-blind
reader's complete observable statistic on a U episode is the **key
pattern** — which event positions belong to the most-written key and
which to each singleton — because values are fresh nonces and the chain
key is identifiable from write counts alone. The Bayes-optimal reader of
that pattern upper-bounds *every* query-blind readout of it, enumerated
or not. Estimated from an independent 100000-episode draw per cell
(seed 30030+10K+R) and evaluated on the frozen gate episodes:
**QB = 0.5874 on 908 and 0.3826 on 918**, i.e. at or BELOW the completed
enumeration's own 0.592 / 0.442. The completed KB is therefore not
leaving a further readout un-enumerated on the two informative cells;
the residual gap is frozen-set sampling noise in the conservative
direction. (Limitation L3 of §A3C2.8 states what this does not cover.)

**What moves, named exactly** — these are the licensing decisions the
corrected floor changes:

1. **A query-blind reader no longer fires a lever.** Best query-blind
   retain is 0.592 on 908 (bar 0.692) and 0.442 on 918 (bar 0.542):
   **L0 on both → row L0 → not fired.** Under the filed bars it was row
   L1 → fired. This is the blocker, closed.
2. **Three of the five load-sweep cells stop classifying.** 899 / 900 /
   901 print and never vote. The R2 licensing step now rests on 908 and
   918 alone.
3. **"L1 = window-bounded keyed retrieval" no longer holds cell by
   cell.** A pure keyed-lookback-w3 reader scores 0.704 on 908 (L1 by
   **+0.012**) and 0.481 on 918 (**L0**, short by 0.062). It still
   classifies **row L1**, so §A3C.2's L1 *reading* and its mandatory
   rider stand at the row level — but the sentence "which is L1 on every
   cell" is superseded, and the noise consequence is DISCLOSED as L1 in
   §A3C2.8.

**What does NOT move.** The R2 fire bar is untouched and is not exposed:
the maximum of min(latest, retain) over the completed query-blind hull
on the primary cell is **0.5316**, against a 0.9 conjunction on three
splits (PART E). The `latest` and `decor` splits are still query-blind
saturated on every cell (chain-latest 1.000), so the retain-only rule
stands. Split counts, W3, facts/episode = K+R, every pool byte, the
criterion conjunction and its bar are unchanged. §A3C.2's L0, L1 and L2
readings, R8b's calibration figures (§A3C2.5) and R10(b)(4)'s use of the
classification all stand as filed.

**Machinery, and how it was verified.** `p8diag/u_loadsweep.py` carries
the five added readouts in `readout_scores`/`KEY_BLIND`, the corrected
`PINNED` table, `informative()`, a `DEGEN` verdict and `row_class()`;
the bars are still RE-DERIVED from the frozen generators at run time and
asserted against `PINNED`. `p8diag/u_decompose.py` carries the same five
in its per-token form, and its `check_scores` asserts the two
independent implementations agree to 1e-12 on every episode of all six
plain cells — a cross-check, not a restatement.
`test_tasks.py::test_u_loadsweep_bars` now pins the K=2 degeneracy
episode-by-episode, the informative-cell count, `UNCLASSIFIABLE`, and
the property that the query-blind envelope itself classifies **L0** on
both informative cells.

### §A3C2.2 (major) R1 gets the margin discipline §A3C.2's bars got

**Supersedes** §A3.7 **R1**'s second sentence — "The **latest-up /
retain-at-floor** signature (chain-latest: 1.000/0.000/1.000) is
pre-classified as shortcut adoption, not progress" — which named ONE
query-blind point where the whole query-blind FRONTIER needed naming.
R1's 0.55 / 0.45 / ≥3-consecutive-reads trigger itself stands as filed
and is **added to**, not replaced.

**Measured on the frozen primary cell** (n = 256, PART E). Within the
filed family the best point at latest ≥ 0.55 was `emit-2nd-latest`
(0.643 / 0.433) and the filed-family mixture frontier held retain
**0.4274** at latest 0.550 — R1 sat 0.023 above it, with no stated
margin. With the family completed, `singleton-*` adds (0.000, 1.000) and
the query-blind hull becomes {(0.000, 1.000), (0.643, 0.433), (1.000,
0.000)}; at latest 0.550 it holds retain **0.5154**. **R1 as filed sits
0.065 BELOW the completed query-blind frontier**: a per-episode mixture
of `emit-2nd-latest` and the odd-one-out readout — neither of which
reads a key — clears 0.55 / 0.45 with slack, on three consecutive reads
as easily as on one.

R1 is not decorative: it gates R7 ("the mechanism is confirmed for that
lever" plus a 96k budget re-open), R10(b)'s suspension-and-buy-4-more-
rows branch, and R8/R8b's all-censor precondition.

**R1c (binding).** A gate read counts toward R1's ≥3-consecutive-read
streak only if

> `gate_u_latest ≥ 0.55` **AND** `gate_u_retain ≥ max(0.45,
> QBhull(gate_u_latest) + 0.10)`

where `QBhull` is the upper (latest, retain) frontier of the **completed
query-blind family** on the frozen primary cell, pinned at the three
vertices above and re-derived from the frozen generators at run time. A
read that clears the filed 0.55/0.45 but not the hull margin is recorded
as **query-blind-envelope adoption** and takes exactly the consequence
R1 already prescribes for chain-latest: **it closes that row, it does not
re-open any axis, it does not confirm a mechanism under R7, and it does
not trigger R10(b).** The generalization is from one point to the hull;
the consequence is R1's own, unchanged.

Effective retain bars, so the rule is legible without running anything:
**0.6154 at latest 0.55**, 0.5713 at 0.60, 0.5334 at 0.643, 0.4643 at
0.70, and the flat 0.45 floor from latest ≈ 0.712 upward. Why the hull
and not the per-readout max: R1 reads two splits jointly, and across
splits the family is *not* mixture-closed (§A3.1) — the hull is.

**Implemented and pinned**: `p8diag/u_drift.py` (`qb_hull`,
`hull_retain`, `r1_read`, `r1_streak`), tested in
`p8diag/test_u_drift.py`, which asserts that every query-blind readout
lies on or under the pinned frontier, that the filed rule accepts the
0.550/0.5154 query-blind point while R1c refuses it, that a read 0.10
above the hull still releases, and that all four committed control runs
have R1 streak 0 under both rules.

**The trade, stated rather than buried** (and DISCLOSED as L4): this
converts a false-positive risk into a false-negative one. A genuinely
partial keyed reader whose (latest, retain) point happens to sit within
0.10 of the hull is now recorded as envelope adoption rather than as a
release. R8's all-censor precondition therefore becomes *easier* to
satisfy — which is why R8 keeps its second conjunct (the plateau
reproducing the key-blind envelope) and why R8b, now implemented
(§A3C2.5), is the branch that catches exactly that row.

### §A3C2.3 (major) Precedence on `u_diag_curr_s0`: §A3C.5 R2b governs,
### R7 does not

**Adds** a precedence rule; supersedes nothing. §A3C.5's third bullet
and §A3.7 R7 give opposite readings of the same, expected outcome, and
the choice would otherwise be made after the data is seen:

* §A3C.5: "an early pass followed by no armed fire is recorded as
  *stage-dependent pass, endpoint censored*. It does not fire the lever,
  and it is pre-classified as evidence that the staged law's easier
  geometry — not the curriculum-to-endpoint recipe — carried the frozen
  gate."
* §A3.7 R7: "released but censored (R1 satisfied, then < 0.9 at cap) ⇒
  the mechanism is confirmed for that lever, and the budget axis
  re-opens for that new recipe only (96k single cosine)."

An early pass is ≥2 consecutive records with `crit_pass = 1` at
it < 24000 — all three keys ≥ 0.9 — which satisfies R1's per-read
condition trivially, and R1c's too. With `--gate-every 500` and the row
now always running to 48000, three consecutive qualifying reads are the
normal case, so the row `--crit-arm-it` exists to produce lands in both
branches.

**Precedence (binding).** On `u_diag_curr_s0`, and on any future row
launched with `--crit-arm-it`:

1. **§A3C.5's stage clauses are read FIRST and they govern.** An early
   pass with no armed fire is *stage-dependent pass, endpoint censored*,
   full stop. It does not fire the lever and it does not confirm a
   mechanism.
2. **R7 does not apply to a release whose qualifying reads are all
   DISARMED** (`crit_armed = 0`, i.e. it < 24000). R7's "released but
   censored" reading requires a release supported by ≥3 consecutive
   R1c-qualifying reads with `crit_armed = 1`. The trainer already logs
   `crit_armed` on every record of a `--crit-arm-it` row (`train.py`
   1235–1240), so this is decidable from the row's own jsonl with no new
   instrument.
3. If the row *does* accumulate an armed R1c release and then censors at
   cap, R7 applies exactly as filed — the 96k re-open is bought by the
   endpoint law, which is what R2b was built to guarantee.
4. Reason the order is this way round, pre-stated: the whole point of
   `--crit-arm-it` is that a pass on the staged law is not a pass on the
   frozen endpoint law. Letting R7 read a disarmed release as
   "mechanism confirmed" would hand the easier geometry the credit the
   arming was introduced to withhold, and would buy 96k GPU-minutes with
   it.

### §A3C2.4 (minor) Precedence between R10(a) and R10(b)

**Adds** a tie-break; supersedes nothing. R10(a) fires on "base_s2
censors (R1 not satisfied)" and R10(b) on "base_s2 releases (R1) or
fires (R2)". The criterion needs 2 consecutive reads at ≥ 0.9
(`p7/gates.py:152`, `CRIT_CONSEC = 2`) while R1 needs 3 consecutive at
the weaker bar, so a fire preceded by one sub-bar read satisfies both
triggers, whose consequences are opposite ("the vg1/vg2 basis stands"
vs "the wave's lever conclusions are suspended").

**Precedence (binding): R10(b) wins every overlap.** `u_diag_base_s2` is
read as R10(b) if it satisfies **either** trigger — an R1c release
**or** an R2 fire — and as R10(a) only if it satisfies **neither**.
Pre-stated reason: R10(b) is the conservative branch. It suspends lever
conclusions and buys a seed-rate measurement; R10(a) lets the lever rows
be read as filed. An outcome that is ambiguous between "the lever-free
control acquired" and "it did not" must not be resolved toward the
branch that licenses more, and a lever-free row that met the criterion
has plainly acquired whatever the criterion measures whether or not its
gate reads happened to line up three-in-a-row first.

### §A3C2.5 (minor) R8b's trigger statistic has an implementation

**Supersedes** §A3C.2 R8b's clause "at least one row's back-half means
sit more than 0.10 in L∞ from the nearest key-blind family member on the
primary cell — the §A3.1 statistic, where the four committed control
runs sit at 0.021–0.036" to the extent that it named a statistic no
committed script computed for the wave's own rows.
`u_plateau_readouts.py::part_b` computes L∞ only for a hardcoded
vg1/vg2 glob under `results/p8/fleet`, and prints `d:sampler`,
`d:uniform` and `d:keyed` — not the min over the key-blind family. The
vg3 rows write to `results/p8` and were not in that list. Same defect
class as original finding 9, on a branch the previous correction
introduced.

**Binding now.** R8b's statistic is

> `min over the COMPLETED key-blind family of L∞( row back-half means,
> that readout's (latest, retain, decor) on the frozen primary cell )`,

back half = `it ≥ cap/2`, computed by `p8diag/u_drift.py --jsonl`, which
reads any wave row's own jsonl, prints the statistic beside the R1c
verdict, and names the nearest family member. R8b fires when the
statistic exceeds **0.10** on at least one row of an all-censoring wave.

**Calibration re-checked under the COMPLETED family** — the previous
figures were `d:sampler` alone, so completing the family could have
moved them. It does not: the added readouts sit far from the observed
plateau (`singleton-*` at (0.000, 1.000, 0.000), `perkey-uniform` at
(0.500, 0.500, 0.500)), so the recency sampler is still the nearest
member on all four committed control runs and the figures reproduce
exactly — vg1_u_gpt_s1 **0.036**, vg2_u_gpt_s0 **0.035**, vg2_u_gpt_s1
**0.022**, vg2_u_bdh_pilot **0.021**. Pinned in
`p8diag/test_u_drift.py`.

`u_drift.py` is a **reading** instrument: it touches no pool byte, no
checkpoint and no trainer default, and it decides nothing — it computes
the two statistics R1c and R8b are stated in.

### §A3C2.6 (minor) "Fires" is now defined for `u_diag_mix_s0`

**Adds** a definition; supersedes nothing. `u_diag_mix_s0` is the one
row whose stopping conjunction is not the umix conjunction R2 names:
`p7/train.py --parse-only` prints criterion `['gate_k4',
'gate_u_latest', 'gate_u_retain']` for `--recipe mix` against
`['gate_u_latest', 'gate_u_retain', 'gate_u_decor']` for the umix rows,
so a mix stop with `gate_u_decor` < 0.9 was both a pass (its own
criterion) and not a fire (R2's), with R6's licensing clause attaching
to whichever reading was chosen afterwards.

**Binding.** On `u_diag_mix_s0` the two events are recorded separately
and both are readable from the row's own jsonl, because a `mix` run logs
the whole `u` family every gate regardless of which keys drive the stop
(`train.py` 1146, `gate_families ['rec','u','ff']`):

* **PASS** = the row's own criterion stop (`gate_k4` AND
  `gate_u_latest` AND `gate_u_retain` ≥ 0.9, twice consecutively). This
  is the "A PASS" of §A3.7 R6 and carries exactly R6's licensing — "the
  production instrument suffices", a §6.7 instrument revision, never a
  task change, and still subject to the R2 load-sweep re-score.
* **FIRE** = the **umix conjunction** — `gate_u_latest` AND
  `gate_u_retain` AND `gate_u_decor` ≥ 0.9 on the same two consecutive
  gate records. Only a FIRE plus a non-L0 load-sweep class is an R2 fire
  on this row.
* A PASS that is not a FIRE (i.e. `gate_u_decor` < 0.9) is recorded as
  **"mix pass, decor-censored"**. It takes R6's PASS licensing and
  **not** R2's, and it may not be described as the U conjunction having
  been met. `u_diag_mix` remains outside the R3/R4 ordering either way
  (R6).

### §A3C2.7 (minor) R0's registered-protocol check covers the execution
### path

**Supersedes** nothing in the filed text; it closes a gap between
§A3C.8's registered table and the shipped check. The table registers
"B=16, 4000 steps …; bf16 autocast on cuda; **eager (no compile)**" and
the script's own help calls compile "a failure mode, not a read", but
`u_overfit.py`'s off-protocol list compared only `n_ep`, `steps`,
`batch`, `lr`, `seed_init`, `seed_data`, `model`, `n_layer_gpt`,
`n_embd` — so `--compile` (and a non-cuda `--device`) could print
`registered: 1` and discharge R0 against a protocol registering eager.
R0 is the rung that gates all ladder spend.

**Binding now:** the check is a named function, `off_protocol(args)`,
and includes `compile` (registered `False`) and `device` compared on its
family (registered `cuda`, so `cuda:1` still registers because the bf16
autocast branch keys off the same prefix, while `cpu` does not). Pinned
in `p8diag/test_u_drift.py::test_r0_registration_covers_the_execution_path`.

### §A3C2.8 OPEN LIMITATIONS — the wave launches with these OPEN

Filed as limitations rather than closed with further clauses, per the
convergence discipline stated at the head of this amendment. Each names
what it is, which readings it weakens and by how much, and what would
close it.

**L1 — the L0/L1 boundary is no longer separated from sampling noise
for a window-bounded reader.** Under the corrected floor the
informative cells have retain n = 125 (908) and n = 104 (918), so
2 binomial SE at p ≈ 0.5 is **0.089** and **0.098** — the margin
m = 0.10 is only just outside it, and the L1/L2 band on 918 is
**0.038 wide**, well inside it. Concretely: a pure keyed-lookback-w3
reader clears 908's L1 bar by **+0.012** and misses 918's by 0.062.
*Weakens*: any row that classifies **L1** on the corrected instrument.
An L1 verdict certifies "not floor-flat on at least one informative
cell" and NOT "window-bounded keyed retrieval"; the difference between a
w3 reader and the query-blind envelope on 908 is 0.112, of which 0.100
is the margin. An L1/L2 distinction taken on 918 alone is not certified
at all. *Does not weaken*: **L0** (a query-blind reader lands there with
0.100 and 0.100 of margin on the two cells) or **L2** (0.804 / 0.581,
both ≥ KB + 0.21 / KB + 0.14). *What would close it*: raising `--gate-n`
on the load-sweep re-score only — the sweep is eval-only and cheap, and
n = 1024 would put 2 SE at ≈ 0.031 — which requires re-deriving the
pinned bars at the new n and re-filing this table, i.e. a fourth round.
**The wave launches with L1 open**, and any L1 verdict it produces
carries this paragraph.

**L2 — the R2 licensing step now rests on two cells.** 898 / 899 / 900 /
901 are retain-degenerate and 908 / 918 are what remains, so a generator
change or a pool retirement touching either cell retires the instrument.
*Weakens*: the generality of any L1/L2 verdict — it is a statement about
K ∈ {3, 4} at R = 1, not about load in general, and specifically not
about the R-axis (899/900/901 were the R = 2/3/4 cells and they no
longer vote). *What would close it*: a load sweep with more K ≥ 3 cells,
which retires no pool byte (the cells derive as 777+100+10K+R) but does
need its own pre-registration of bars. **The wave launches with L2
open.**

**L3 — the completed family is still an enumeration.** PART C's
pattern-Bayes ceiling bounds every query-blind readout that is a
function of the **key pattern**, and shows the enumeration is not
leaving headroom there (0.5874 vs 0.592 on 908; 0.3826 vs 0.442 on 918).
It does **not** bound a readout that uses something outside the pattern —
episode length, the filler-token gaps between events, or any correlation
those carry with the generator's placement branches through the rng
stream. *Weakens*: the claim "KB is the query-blind ceiling", which
should be read as "KB is the ceiling over the committed family, and over
every pattern-based reader". *What would close it*: a ceiling computed
over a richer sufficient statistic, or a trained query-blind probe. The
standing rider stands: a query-blind readout later found above a bar
retroactively invalidates that bar's licensing, and this filing's
correction is itself the precedent. **The wave launches with L3 open.**

**L4 — R1c trades a false positive for a false negative.** §A3C2.2
raises the effective retain bar from 0.45 to **0.6154 at latest 0.55**
(and to 0.4643 at latest 0.70; unchanged above latest ≈ 0.712), so a row
whose genuine partial-keyed signal happens to sit within 0.10 of the
query-blind hull is recorded as envelope adoption rather than as a
release. *Weakens*: R8's all-censor precondition, which becomes easier
to satisfy — a wave that would have shown one "release" under filed R1
can now read as all-censoring and reach R8's axis closures. *Mitigated,
not closed*, by R8's second conjunct (the plateau must reproduce the
key-blind envelope) and by R8b, now implemented, which is exactly the
branch for a censored-but-drifting row. *What would close it*: a power
analysis of R1 at n = 256 against a stated partial-keyed alternative,
which does not exist and is not bought here. **The wave launches with
L4 open.**

**L5 — the Amendment 3 record is not re-run.**
`results/p8/bench/u_plateau_readouts.{py,txt}` and §A3.4's standing-rider
table carry the *filed* family; this filing supersedes them with
`u_envelope_round3.{py,txt}` rather than re-running or editing them
(append-only). *Weakens*: nothing licensing — the shipped instruments
(`u_loadsweep.py`, `u_decompose.py`, `u_drift.py`) all carry the
completed family and are the tools every reading actually runs through —
but any future quotation of §A3.4's family list or of PART A's KB column
is quoting a superseded table and must carry this amendment.
**The wave launches with L5 open.**

**L6 — nothing sequences the 5-row cloud spend behind R0.**
`p8ops/specs/vg3_u.json` contains only the five cloud rows; R0
(`p8diag/u_overfit.py`, local) is not in the manifest, so §A3.7 R0's
"no other row is read until this rung is green" is a reading rule with
no launch interlock, and §A3C.11 item 5 (the multiprobe GPU smoke, now
confirmatory) is still un-run. *Weakens*: nothing in the reading order —
R0's halt still binds on the READ — but it means the wave can spend
before R0 is green. *What would close it*: a manifest-level dependency
in `p8ops`, or running R0 first by hand. **The wave launches with L6
open**, and the operator note is: run `p8diag/u_overfit.py` under
`.gpu.lock` before the manifest.

### §A3C2.9 Pre-launch obligations, restated after this pass

§A3C.11's list stands, with these changes:

1. `p8diag/u_overfit.py` — shipped; its registered check now covers the
   execution path (§A3C2.7).
2. `p8diag/u_loadsweep.py` — shipped; bars corrected and re-pinned
   (§A3C2.1). Still a launch dependency.
3. `p8diag/u_decompose.py` — **shipped** (it was outstanding in
   §A3C.11), decision-free, and now carrying the completed family in its
   per-token form.
4. `p8diag/u_drift.py` — **NEW and shipped**: R1c and R8b have an
   implementation (§A3C2.2, §A3C2.5).
5. `p8ops/specs/vg3_u.json` — landed, unchanged by this pass.
6. GPU smoke for the multiprobe row — still required, confirmatory only.
7. Checkpoint retention on every ladder row — unchanged and mandatory.
8. `p7/test_harness.py` ends "ALL HARNESS TESTS PASS", `p7/test_tasks.py`
   ends "ALL TASK TESTS PASS", `p8diag/test_u_decompose.py` ends "ALL
   U-DECOMPOSE TESTS PASS" and `p8diag/test_u_drift.py` ends "ALL
   U-DRIFT TESTS PASS" on the machinery commit.

### §A3C2.10 What did NOT change

No trainer behaviour changes in this pass at all — `p7/train.py`,
`p7/gates.py`, `p7/data_tasks.py` and every default are untouched, so
every run record and every stream golden is byte-identical to the
previous commit. The criterion conjunction, its bar, its cells, its
seeds, the six plain and two straddle eval pools, the split counts
129/127/83, the W3 ceilings, facts/episode = K+R, the margin m = 0.10,
the retain-only classification rule, §A3C.2's L0/L1/L2 *readings* and
their riders, R2's fire bar, R3–R6, R8, R9, R10's substance, §A3C.4's
economics and R5b, §A3C.6's sizing, §A3C.8's registered table (other
than the two knobs added to its check), §A3C.10's U-small clauses and
the H1 form (§A3.10) all stand. The only files that change behaviour are
`p8diag/u_loadsweep.py` (bars + classification), `p8diag/u_decompose.py`
(five descriptive columns), `p8diag/u_overfit.py` (registration check)
and the new `p8diag/u_drift.py`.

### §A3C2.11 Errata on this amendment (append-only correction)

One arithmetic overstatement in §A3C2.8 L1, found by this filing's own
re-check of every number it filed, and corrected here rather than
edited:

> "*Does not weaken*: … or **L2** (0.804 / 0.581, both ≥ KB + 0.21 /
> KB + 0.14)."

**Superseded.** The measured gaps between each informative cell's L2 bar
and its corrected key-blind envelope are **0.2120 on 908** (0.804 −
0.592) and **0.1385 on 918** (0.581 − 0.4423) — so the second figure is
KB + 0.138, not KB + 0.14. The clause the sentence supports is unchanged
and holds on the corrected numbers: both L2 bars sit above their cell's
query-blind envelope by more than the margin m = 0.10 and by more than
2 binomial SE (0.089 / 0.098), so an **L2** verdict is not weakened by
limitation L1. Every other number in §A3C2.1–§A3C2.8 was re-checked
against `results/p8/bench/u_envelope_round3.txt` and stands.

---

## Amendment 4 correction 2 (2026-08-17) — vg3 FF re-verifier round,
## the FINAL amendment round on this pre-registration
## (machinery `024fdae`; every number below re-measured by this filing
## with an implementation that imports only `p7.data_tasks`)

The vg3 FF **re-verifier** returned `fix_required` on the Amendment 4
correction (§A4C) with seven findings — one blocker, three major, three
minor. This is the **third and final** amendment round on this
pre-registration. Rounds 1 and 2 each closed their findings and each
introduced new ones, because every added clause is new surface; a
pre-registration converges by **disclosure**, not by perfection. So
every item below lands in exactly one of two states and says which:

- **CLOSED** — fixed, and this filing reproduced the fix itself;
- **DISCLOSED** — filed as a named open limitation in §A4C2.7, with what
  it is, which readings it weakens and by how much, what would close it,
  and the statement that **the wave launches with it open**.

**Append-only discipline.** No filed text is edited. Each subsection
names the clause it **supersedes**, and the superseding text binds.

**Reproduction record.** Every measurement in this filing was taken with
a readout implementation written for it that imports **only**
`p7.data_tasks.ff_eval_episodes` — no `results/p8/bench/` module and no
`p8diag/` module — and it reproduces the committed tables member for
member before it is used for anything new: on cell 1683 lookback-w1…w5 =
0.1797 / 0.3398 / 0.4609 / 0.6758 / 0.8203 and window-x64/128/192/256 =
0.1172 / 0.3086 / 0.5312 / 0.7812; on cell 983 lookback-w8 = 0.9062,
window-x256 = 0.9141, the query-blind envelope 0.3438 and the constant
floor 0.30859, and §A4.4's five-state split table (0.0000/1.0000,
0.1751/0.5696, 0.4576/0.0000, 1.0000/0.0000, 1.0000/1.0000) exactly.
The re-verifier's disputed numbers all reproduce; nothing it reported on
FF failed to reproduce here.

### §A4C2.0 The seven findings and where each lands

| # | severity | finding (compressed) | lands |
|---|---|---|---|
| 1 | **blocker** | the F1/F2 bar 0.92 is below the true strictly-bounded ceiling of cell 1683 (0.9414), so the F2 band is not "beyond every strictly bounded reader"; and its own arithmetic (ceiling + 0.10 = 1.04) makes that band empty | §A4C2.1 — **CLOSED** for the bar's derivation, the F2 semantics and the two grids a reading runs through; **DISCLOSED** as **L1** for what no bar on this cell can separate |
| 1b | **blocker** (raised by the coordinator, out of the re-verifier's five) | the **criterion** bar `gate_ff` ≥ 0.9 on cell 983 sits below audited bounded ceilings on that same cell (lookback-w8 0.9062, window-x256 0.9141), and nothing reads a PASS against them | §A4C2.1 — **DISCLOSED** as **L2**, with a pre-registered INSTRUMENT-amendment trigger on a pass |
| 2 | major | a curriculum row that is F0/F1 at S1-end and fires the criterion AFTER it=20000 has two contradictory pre-stated readings | §A4C2.2 — **CLOSED** (precedence rule + `PASS-LATE` in the tool + test) |
| 3 | major | §A4.7 clause 7's terminal signatures carry no numeric bars and are not exhaustive | §A4C2.3 — **CLOSED** (two numeric boxes + an explicit default that licenses nothing + test) |
| 4 | minor | `ff_s1end.py` raises an uncaught `ValueError` instead of the pre-stated refusal on the cadence-differs case; does not exclude the no-bar pilot; docstring states the F0 bar as 0.29 | §A4C2.4 — **CLOSED** (all three, each with a test) |
| 5 | minor | §A4C.6 re-files pre-launch obligation 2 as OPEN though it was discharged 82 minutes earlier; the committed spec's row tags do not match the pre-registered row names | §A4C2.5 — **CLOSED** (erratum + the tag mapping filed and taught to the tool) |
| 6 | minor | clause 12's bridge-row partition mixes a consecutive-pair condition with a max condition, so a single ≥ 0.9 spike with max > 0.44 falls under none of the three bands | §A4C2.6 — **CLOSED** (residual case named) |

### §A4C2.1 (BLOCKER) The bounded ceilings are above the bars derived
### from them — what that changes, and what it does not

**Supersedes** §A4C.1's bar-table row "strictly-bounded keyed ceiling B
(lookback-w5; **no wider reader is bounded on a 6.0-command / ~296-token
episode**) 0.8203", the F2 band's name ("formed") and its reading
("beyond every strictly bounded reader ⇒ S1 mastered"), and §A4C.4
clause 11(3)'s phrase "an **F1 or F2** ffcur arm says retrieval formed".
Also supersedes the `first X >= 0.9` column of the R-sweep crossing
summary for R=8 and R=12.

**Measured here (own implementation, step-1 window sweep to the
boundary).** Every FF pool pads to `FF_TARGET`, so on all eleven scored
cells `min(len(ctx) + len(probe)) = 288` and **X = 287 is the last
strictly bounded positional window** — whole-episode coverage 0/256,
against 3–11/256 already at X = 288. The three FF scripts each stopped
**31 tokens short** of that boundary on a hand-set stride
(`ff_task_structure.py` `WINDOW_X` at stride 64; `ff_verifier_fixpass.py`
`X_GRID` and `ff_s1end.py` `x_grid` at stride 32, all ending at 256), so
the "strictly bounded ceiling" each reported was **the ceiling of its
grid, not of its family**:

| cell | bounded w-lookback ceiling | bounded positional-window ceiling | bar derived from it |
|---|---|---|---|
| **1683** (S1 surface, flips_hi=1) | lookback-w5 = **0.8203** (w ≤ 5) | **window-x287 = 0.9414** (X ≤ 287) | F1/F2 at **0.92** |
| **983** (frozen gate cell, D8 law) | lookback-w6 = **0.8359** (w ≤ 6) | **window-x287 = 0.9727** (X ≤ 287) | criterion at **0.90** |

The unscored band on 1683 climbs x264 0.8398 → x272 0.8750 → x280
0.9141 → x282 0.9258 → x285 0.9336 → x287 0.9414, and on 983 x274 0.9453
→ x281 0.9531 → x287 0.9727. Across all ten frozen cells the strictly
bounded window ceiling is **0.9453–0.9922** — every one of them above
the 0.9 bar. There is no R at which this goes away.

**What is CLOSED.**

1. **The 0.92 bar keeps its value and gets an honest derivation.** It is
   `B_lookback + m` where `B_lookback = 0.8203` is the ceiling of the
   strictly bounded **w-COMMAND lookback** family (w ≤ 5; w = 6 covers
   256/256 episodes). That statement is exactly true. What is deleted is
   the parenthetical "no wider reader is bounded", which was false of the
   positional-window family.
2. **F2 is renamed and re-read.** It is no longer "formed / beyond every
   strictly bounded reader ⇒ S1 mastered". It is **"F2 — HIGH: at or
   above the bounded-window band"**, and its binding reading is: no
   re-cut (extending S1 buys nothing at LEVEL > 0.92), the schedule
   STANDS, the row is read by clause 7 — and **F2 does not certify S1
   mastery and does not certify unbounded keyed retrieval**. §A4C.2
   already said this cell "cannot certify unbounded keyed retrieval at
   any value below 1.0"; §A4C.1 then asserted a 0.92 bar that meant
   exactly that. The contradiction is resolved **in favour of §A4C.2**,
   the more conservative section.
3. **§A4C.4 clause 11(3) is narrowed to what the cell measures.** "An F1
   or F2 ffcur arm says **retrieval formed** under the curriculum" is
   superseded by "an F1 or F2 ffcur arm says the S1 surface is read
   **above the query-blind envelope with margin**, i.e. a key-conditional
   circuit exists". The EE-indicator consequence in that clause is
   retained — it is conditioned on the S3 law censoring a row whose S1
   surface is keyed, and that antecedent is what F1/F2 still certifies.
4. **The two grids a reading actually runs through are repaired at
   source, and the tool now derives and asserts three envelopes, not
   two** (the third grid, in `ff_verifier_fixpass.py`, is a dispute
   record rather than an instrument and is DISCLOSED as L4). `p8diag/ff_s1end.py`
   `envelopes()` returns `(QB, B_lookback, B_window)`, sweeps X at
   **stride 1** to the boundary, and pins `WINDOW_PINNED = 0.94140625`
   alongside the two existing pins, so a drift in the disclosure is as
   loud as a drift in the bar. It prints the disclosure above every
   classification. `results/p8/bench/ff_task_structure.py` gains the
   boundary points in `WINDOW_X` plus a `boundary_x()` assertion that
   the grid actually reaches `min input − 1` on each pool it scores, and
   its PART D now prints the two bounded families **separately** with the
   statement that only the lookback one is under the bar.
5. **The committed record now makes the criterion comparison
   unavoidable.** Every cell block in `ff_task_structure.txt` prints a
   `STRICTLY BOUNDED CEILING … >= the 0.9 bar  <-- THE BAR IS INSIDE ITS
   OWN AUDITED BOUNDED FAMILY` line. On the gate cell that reads
   `window-x287 = 0.9727`.
6. **Two filed crossings move, and they move against us.** The R-sweep
   summary's `first X >= 0.9` was **X=320 for R=8 and R=12** — an
   *unbounded* window. On the grid that reaches the boundary it is
   **X=272 (0.9219) for R=8** and **X=264 (0.9023) for R=12**, both
   **strictly bounded**. Superseded here; R=3/4/6/10 are unchanged at
   X=256. No w-crossing moves (R=3 w=4, R=4 w=6, R=6 w=8, R=8/10/12
   never within w ≤ 12).

**What is DISCLOSED, and why closing it here would be worse than
disclosing it.** Two limitations, **L1** and **L2** in §A4C2.7. The
short form:

- **The F1/F2 bar cannot be raised to clear the window family**, because
  `0.9414 + 0.10 = 1.04` and the F2 band would be **empty**. Nor can the
  cell be swapped: all ten frozen cells have bounded window ceilings
  ≥ 0.9453. The structural reason is that `FF_TARGET` padding makes every
  episode ~288–352 tokens, so a window that is "strictly bounded" by the
  coverage rule (X ≤ 287) is materially the **whole episode minus one
  token**. A membership rule with material content — a window that
  discards a stated fraction of the episode, rather than one token — is a
  new clause whose own correctness this round cannot verify, and the
  convergence rule says do not add one.
- **The criterion bar 0.9 is frozen.** It is the wave's identity
  (§A4C.7), it was set before this pre-registration, and it cannot be
  moved pre-launch without invalidating the vg2 comparison the whole
  design rests on. So it stays, and what is pre-registered instead is
  what a pass may and may not mean.

**PRE-REGISTERED, BINDING — what a PASS licenses (this is the operative
new clause).** Adds to §A4.7 and takes precedence over clauses 2, 3, 8
and 9 wherever they would certify a recipe from a criterion pass:

> **A `gate_ff` ≥ 0.9 pass at two consecutive gates on cell 983 does NOT
> by itself license a family-calibrated verdict for FF.** A closed-form
> reader that never sees a whole episode reaches **0.9141 at X = 256**
> and **0.9727 at X = 287** on that same pool, and a key-conditional
> w = 8 lookback of a mean 11.8-command episode reaches **0.9062** — all
> three at or above the bar, all three printed in
> `ff_task_structure.txt` with the crossing marker. A pass therefore
> triggers an **INSTRUMENT amendment** before any calibration is
> recorded:
>
> 1. it raises the FF bar **above the audited bounded ceiling of the
>    cell it is read on, with the wave's margin m = 0.10**, on a cell
>    whose bounded ceiling is **measured** rather than assumed — which,
>    given the table above, means the instrument amendment must change
>    the **cell or the readout**, not only the number: no threshold below
>    1.0 on any of the ten frozen cells clears the strictly bounded
>    window family;
> 2. only a pass **above that raised bar** licenses "FF is calibrated at
>    {recipe}" (clauses 2/3), "`ffcur` becomes the FF recipe" (clause 8),
>    the cheapest-passing-recipe certification (clause 9), or the
>    discharge of the §2.1/§8 H1-form task-validity obligation;
> 3. until then the **8B FF column stays blocked** exactly as §A4.11
>    already states, including the starred B1a/B3 state-editability
>    cells, and the passing rows are recorded as "reached the filed bar,
>    instrument amendment pending" — a real and reportable result, and
>    not a calibration;
> 4. the same rule binds the **bridge row's ≥ 0.9 band** (§A4C.4
>    clause 12): a bridge-row pass licenses the 8B absolute reads only
>    after the instrument amendment, not before.

**What is UNAFFECTED, and why the wave still launches.** The informative
outcomes of this wave do not touch the bounded ceilings at all:

- **A censor at the floor** — the pre-registered expectation from vg1/vg2
  — is read against the **query-blind envelope 0.3438** (§A4C.3), which
  is **0.5624 below the nearest audited bounded ceiling**
  (lookback-w8 0.9062). Nothing here moves it.
- **Any intermediate movement** is read against §A4.5's bounded-context
  table, which is precisely the table this finding says a pass should
  also have been read against. Intermediate readings were already
  correct; the defect is that a PASS was exempt from the same rider.
- **The F0/F1 boundary is untouched.** 0.28 = query-blind envelope
  0.1797 + 0.10, and no query-blind member on cell 1683 exceeds 0.1797.
  The cell's ability to separate **keyed from query-blind** — the thing
  §A4C.2 says is the only thing it can do — is intact and is what the
  primary curriculum branch rests on.
- **The clause-12 "floors" band (≤ 0.44)** and the whole economics
  reading order below the bar are unaffected.

So the wave launches. What this section decides is only what a passing
number will be allowed to mean, and it decides it **before** any row runs.

### §A4C2.2 (major) A criterion pass AFTER S1-end: the precedence rule

**Adds** clause 14 to §A4.7 and supersedes §A4C.1's edge-case list
insofar as it covered only "a criterion pass **at or before** it=20000".

The uncovered cell, demonstrated by the re-verifier on the shipped tool
and reproduced here: a `ffcur` row flat at `gate_ff_s1` = 0.18 through
it=20000 whose `gate_ff` fires at it=30000 printed
`ARM CLASSIFICATION: F0 → the curriculum lever CLOSES` — while §A4.7
clause 8 would certify the same row as the FF recipe. Both clauses bound
the same outcome and said opposite things. The cell is live: the only
comparable trajectory in the record (`gate_u_latest` 0.054 at 19k, cited
as this schedule's cut provenance in §A4.4) first moved at almost exactly
this step count, so "flat at 20k, formed by 48k" is the *expected* shape
of a late-forming run.

**Clause 14, binding:**

1. **The criterion governs the capability verdict.** A `gate_ff` ≥ 0.9
   pass at two consecutive gates at **any** iteration is a criterion
   pass; §A4.7 clauses 8/9 bind (as scoped by §A4C2.1's instrument
   amendment) and the row counts toward the `ffcur` pair. The S1
   trajectory class **never overrides a criterion pass** and never
   closes an arm that passed.
2. **The S1 class is demoted to mechanism evidence** on such a row, and
   is reported as such rather than as the arm's outcome.
3. **No re-cut is taken on a row that passed** — at F1 or at any class.
   The re-cut exists to buy S1 formation for a row that did not reach the
   criterion; a row that reached it has nothing to buy. This closes the
   re-verifier's "related, unstated" item.
4. **A late pass on an F0 row VOIDS clause 8's mechanism attribution for
   that row**, while its recipe pass stands. Clause 8 reads a curriculum
   pass as "the constant-answer basin is the mechanism". An F0 S1 surface
   means no keyed circuit formed **while the basin was absent by
   construction** (S1 has P(`<unset>`) = 0.0000, §A4.4), and a later pass
   means the circuit formed **while the basin was present** (S2 0.2501 /
   S3 0.3302). That is evidence *against* the basin mechanism, not for
   it, and it may not be written up as confirming it.
5. **Precedence between the two pass cases**: a pass that starts at or
   before it=20000 is the §A4C.1 **anomaly** case and takes precedence —
   the instrument is suspect, so the re-score from checkpoint comes
   first, before clause 14 or any other reading.

**Implemented and verified.** `p8diag/ff_s1end.py` now computes
`passed_before` and `passed_after` separately and emits a distinct
`PASS-LATE` class carrying clause 14's reading and, on an F0 row, the
clause-8 voiding note. `p8diag/test_ff_s1end.py::test_the_late_pass_cell_is_not_read_as_F0`
runs the shipped tool on the re-verifier's own synthetic row and asserts
the arm line says `PASS-LATE` and that the string "the curriculum lever
CLOSES" no longer appears anywhere in the output. **CLOSED.**

### §A4C2.3 (major) §A4.7 clause 7's terminal signatures, bound to
### numbers, exhaustive, and scoped like clause 11(2)

**Supersedes** §A4.7 clause 7's three unbound terms ("value-EM **high**",
"unset-EM **≈ 0**", "value-EM **mid**"), and its inheritance sentence.

As filed, a run landing at `gate_ff_value` = 0.70 with `gate_ff_unset` =
0.40 was "high" or "mid" at the reader's choice, and the two choices are
pre-registered as **opposite** conclusions: a genuinely new FF-specific
diagnostic state that triggers the deferred EE lever, versus a collapse
onto U's shared recency diagnosis that is not scored as an FF finding.
That is the closed blocker with the roles reversed — there a number with
no key, here a key with no number. Two states were also uncovered
outright (high/high below bar, and low/low).

**Anchors** (re-measured by this filing on the frozen gate cell 983,
reproducing §A4.4's table exactly): constant-`<unset>` (value **0.0000**,
unset **1.0000**); last-written-any (**0.1751**, **0.5696**);
first-SET-probed, i.e. the S1 law generalized (**0.4576**, **0.0000**);
last-SET-probed, the stale-blind copy circuit (**1.0000**, **0.0000**);
keyed oracle (**1.0000**, **1.0000**). Margin **m = 0.10**, the wave's.

**Binding (two boxes and a default):**

- **EE signature** — "retrieval formed, erase rule did not":
  `gate_ff_value` ≥ **0.56** (= 0.4576 + m, i.e. above the value-EM
  ceiling of a state that learned only the S1 law) **and**
  `gate_ff_unset` ≤ **0.10**. Reading as filed: below bar, and the
  pre-stated indicator for the deferred EE lever (§A4.9).
- **RECENCY signature** — "the constant basin plus recency noise":
  **0.10 ≤** `gate_ff_value` **≤ 0.28** (= 0.1751 + m; the lower edge
  puts the *pure* basin, value-EM ≈ 0, under the first terminal
  signature instead) **and** `gate_ff_unset` ≥ **0.47** (= 0.5696 − m).
- **Everything else is UNCLASSIFIED**, and UNCLASSIFIED **licenses
  neither conclusion**: not the EE lever, not the U-recency collapse. It
  is reported against §A4.4's state table and carries **no write-up
  entitlement**. This is what makes clause 7 exhaustive, and it is a
  refusal rather than a third conclusion precisely so that no new
  unverified reading is created in this round.

Consequences worth stating, all measured: the verifier's two ambiguous
pairs (0.70, 0.40) and (0.80, 0.80) are now **UNCLASSIFIED** — readable
neither way. The **competent** state (1.0000, 1.0000) is UNCLASSIFIED
here because it is handled by the criterion, not by clause 7. And every
member of the bounded-reader family sits at **unset-EM = 1.0000 exactly**
(an out-of-window register reads as `<unset>`, which is the gold answer
on unset episodes) with value-EM up to 0.9605 — so no bounded reader can
ever produce the EE signature, but equally the split **does not rescue
the bar of §A4C2.1**: window-x256 presents as (0.9141, 0.8757, 1.0000)
against the keyed oracle's (1.0000, 1.0000, 1.0000), and those are not
separated by a bar either. That is recorded under L2.

**The inheritance sentence is scoped.** Clause 7's "collapses onto U's
**shared recency diagnosis** and is not scored as an FF-specific
finding" is structurally identical to the clause-6 sentence that §A4C.4
clause 11(2) had to void, and is scoped the same way from here on:
**it applies only where no FF variant passes (clause 10).** Where some
FF variant passes, clause 11(2) governs and no shared FF/U cause may be
written up.

**Implemented and verified.** `terminal_signature()` in
`p8diag/ff_s1end.py`, printed for every row at its terminal gate record;
`test_terminal_signatures_are_an_exhaustive_partition` sweeps 10201
(value, unset) points asserting exactly one label each, checks all five
§A4.4 anchors land where this clause says, and pins both ambiguous pairs
as UNCLASSIFIED. **CLOSED.**

### §A4C2.4 (minor) Three defects in the decision tool itself

All three reproduced on the shipped tool and fixed, each with a test.

1. **The cadence-differs case crashed instead of refusing.**
   `ff_s1end.py:208` computed the RISE baseline as
   `max(r["gate_ff_s1"] for r in have if r["it"] <= BASE_IT)` and raised
   `ValueError: max() iterable argument is empty` on a row with no read
   at or before it=4000 — the exact case §A4C.1 contemplates for LEVEL
   but not for RISE's baseline. Reproduced here on a synthetic cadence-
   5000 row. **Binding**: with no read at or before `BASE_IT` there is no
   early MAXIMUM to beat, RISE is not computable, and the pre-stated
   refusal is the same one §A4C.1 files for a missing S1-end record —
   **the row is re-run at the pre-registered cadence 500, not
   interpreted**. Implemented as a `SystemExit` naming the first record's
   iteration; pinned by
   `test_no_early_baseline_is_a_refusal_not_a_crash`, which also fails if
   the crash regresses.
2. **The no-bar pilot was not excluded.** §A4C.1 states that
   `vg3ff_cur_bdh_pilot` is "excluded from the arm classification"; the
   tool took the max over whatever jsonls it was given, so an F2 pilot
   beside an F0 gptrope row produced an F2 arm. The pilot is now
   detected by the substring `bdh_pilot` (which matches both spellings,
   §A4C2.5), reported in full, and excluded from the max; the arm line
   prints the excluded class separately, and the tool refuses outright if
   every row given to it is the pilot. Pinned by
   `test_the_no_bar_pilot_is_excluded_from_the_arm_class`.
3. **The docstring stated the F0 bar as 0.29** while the code computes
   `round(0.1796875 + 0.10, 2) = 0.28` and §A4C.1 binds 0.28. The 0.29
   is a fossil of the pre-correction derivation that included the
   inadmissible `keys`-order tie-break (§A4C.3). Corrected to 0.28.

**CLOSED.**

### §A4C2.5 (minor) Erratum on §A4C.6, and the row-name ↔ spec-tag map

**Supersedes** §A4C.6's sentence "§A4.10's three obligations stand and
are **all still OPEN** (the verifier confirmed each independently)"
insofar as it covers obligation 2.

**Obligation 2 was discharged before that sentence was written.**
`p8ops/specs/vg3_ff.json` was committed at `cda5874`, 2026-08-16
22:37:43; the §A4C correction was committed at `e445a76`, 23:59:52 — 82
minutes later. Re-run by this filing:
`p8ops/spec_parse_check.py p8ops/specs/vg3_ff.json` → **7/7 rows parse**,
with the three `ffcur` rows carrying `ff_stage_breaks [20000, 28000]`,
`criterion ["gate_ff"]` and `gate_families ["ff"]` as filed, and the four
`ffmix90` rows carrying `--batch 16` / `--batch 64` as filed. Obligation
2 is **CLOSED**. Obligations 1, 3, 4 and 5 remain open and are restated
in §A4C2.8. The lesson filed with it: a correction may not re-file an
obligation as open on the strength of an earlier reviewer's snapshot; it
re-checks.

**The row names and the spec tags differ, and both are now filed.**
§A4.6 pre-registers the rows under one spelling and the manifest uses
another; nothing was wrong with either, but `p8diag/ff_s1end.py`'s usage
block pointed at filenames the fleet will not produce. **Binding map:**

| §A4.6 row name | `p8ops/specs/vg3_ff.json` tag (what the fleet writes) |
|---|---|
| `vg3ff_e90_gpt_s0` / `_s1` | `ff_econ90_b16_s0` / `_s1` |
| `vg3ff_e90b64_gpt_s0` / `_s1` | `ff_econ90_b64_s0` / `_s1` |
| `vg3ff_cur_gpt_s0` / `_s1` | `ff_cur_s0` / `_s1` |
| `vg3ff_cur_bdh_pilot` | `ff_cur_bdh_pilot` |
| `vg3ff_mixctl_gpt_s0` (conditional bridge) | not yet manifested — it runs only after a 2/2 |
| `vg3ff_*_gpt_s2` (conditional third seed) | not yet manifested — §A4C.4 clause 13 |

The two spellings denote the same rows; either may be used in the
record, and the tool's usage block and pilot detection now accept both.
**CLOSED.**

### §A4C2.6 (minor) Clause 12's bridge-row bands are a clean partition

**Supersedes** §A4C.4 clause 12's phrase "**anything between**".

The three bands mixed statistics: the top band is a **consecutive-pair**
condition (≥ 0.9 at two consecutive gate records) and the bottom band is
a **max** condition (max `gate_ff` ≤ 0.44), so a row with a single
≥ 0.9 spike and max > 0.44 satisfied none of the three literal
descriptions. Binding replacement, which is exhaustive on any row:

- **LICENSED** — `gate_ff` ≥ 0.9 at two consecutive gate records (as
  filed, and now subject to §A4C2.1's instrument amendment).
- **FLOORS** — max `gate_ff` over the row ≤ 0.44 (as filed).
- **PARTIAL MOVE** — **everything else**, explicitly including the
  single-spike case (max `gate_ff` > 0.44, and ≥ 0.9 on at most one
  record, or on two non-consecutive records). It licenses nothing and
  does not establish economic censoring, exactly as filed. The
  conservative reading was already the natural one — this makes it the
  literal one.

**CLOSED.**

### §A4C2.7 OPEN LIMITATIONS — the wave launches with these OPEN

Filed as limitations rather than closed with further clauses, per the
convergence discipline at the head of this amendment.

**L1 — cell 1683 cannot separate a bounded window from unbounded keyed
retrieval at any bar below 1.0, so F2 certifies less than its name did.**
The strictly bounded positional-window ceiling is **0.9414 at X = 287**
against an F1/F2 bar of 0.92, and the bar cannot be raised: 0.9414 + 0.10
= 1.04 and the F2 band would be empty. The structural cause is
`FF_TARGET` padding — min input is 288 tokens, so the last strictly
bounded window is the whole episode minus one token, and the family
climbs continuously to 1.0000 exactly as §A4C.2 says the lookback family
does. *Weakens*: any **F2** verdict, which now means "the S1 surface is
read at or above 0.92" and **not** "S1 is mastered" or "retrieval
generalized across the episode"; and the F1/F2 *boundary* as a
mechanistic distinction — F1 and F2 differ in degree on a continuum, not
in kind. *Does not weaken*: the **F0/F1** boundary (0.28 vs a query-blind
envelope of 0.1797, margin 0.10 = 4.2 binomial se, and no query-blind
member on this cell exceeds 0.1797), which is what the PRIMARY branch and
clause 6's closure both rest on; nor the F1 **RE-CUT** decision, which is
conservative in both directions. *What would close it*: a bounded-
membership rule with material content — e.g. a window that discards a
stated fraction of the episode rather than one token — or an S1-surface
pool with variable episode lengths, either of which needs its own bars,
its own byte-identity baseline and a fourth round. **The wave launches
with L1 open**, and every F2 verdict it produces carries this paragraph.

**L2 — the FF criterion bar (0.9) lies inside its own audited bounded
shortcut family, and this defect predates the vg3 wave.** On the frozen
gate cell 983, key-conditional lookback-w8 scores **0.9062** and the
strictly bounded window-x256 scores **0.9141** — both printed in
`results/p8/bench/ff_task_structure.txt` with `<-- >= 0.9 (crosses the
bar)` since Amendment 4 — and the strictly bounded family reaches
**0.9727 at X = 287**. §A4.5 disclosed the crossings but bound them only
to *intermediate* `gate_ff` values; no clause read a **PASS** against
them. This is the frozen criterion, set before this pre-registration, and
it is the one bar in the wave whose gate lies inside its own audited
shortcut family — the amendment treats the identical hazard in the
opposite way one section earlier (S1 cell: bar = ceiling + 0.10; criterion
cell: bar = ceiling − 0.014 against window-x256, and − 0.073 against
window-x287). The sister family got this right: §A5C.3 puts PAR's branch
condition on the criterion side and states the comparison explicitly.
*Weakens*: **only a PASS.** It weakens "FF is calibrated at {recipe}"
(clauses 2/3), "`ffcur` becomes the FF recipe" (clause 8), the
cheapest-recipe certification (clause 9), the discharge of the §2.1/§8
H1-form validity obligation, and the bridge row's ≥ 0.9 band — all of
which §A4C2.1's instrument-amendment clause now blocks until the bar is
re-set on a measured cell. *Does not weaken*: a censor at the 0.30859
floor or a plateau at the 0.3438 query-blind envelope (0.5624 below
the nearest audited bounded ceiling, lookback-w8 0.9062); any intermediate value, which §A4.5's table
already governs; the whole economics reading order below the bar; or the
curriculum arm's F0/F1 branch. *What would close it*: an instrument
amendment that changes the **cell or the readout** — measured here across
all ten frozen cells (980–989), the strictly bounded window ceiling is
0.9453–0.9922, so **no threshold below 1.0 on any existing FF pool
clears the family**, and no choice of R rescues it. **The FF gate as
filed cannot distinguish the capability at its own bar. The wave
launches with L2 open**, and any FF pass it produces is recorded as
"reached the filed bar, instrument amendment pending" and unlocks
nothing — the 8B FF column, including the starred B1a/B3 cells, stays
blocked.

**L3 — the answer-type split does not rescue the bar either.** Measured
here: every bounded reader in the audited family sits at unset-EM
**1.0000** with value-EM up to 0.9605, so at the bar window-x256
presents as (EM 0.9141, value 0.8757, unset 1.0000) against the keyed
oracle's (1.0000, 1.0000, 1.0000). *Weakens*: any hope of reading L2's
ambiguity off the `gate_ff_value` / `gate_ff_unset` split post hoc — the
split separates the five states of §A4.4's table (which is what it was
built for and does do) but not a near-bar bounded window from near-bar
keyed retrieval. *What would close it*: a readout whose bounded and
unbounded members differ on the split, which is a design question for the
instrument amendment. **The wave launches with L3 open**, and it is filed
so that no later session tries the split as a rescue and reports success.

**L4 — `ff_verifier_fixpass.py`'s window grid is not repaired.** Its
`X_GRID = range(32, 353, 32)` still stops at 256 for the same reason the
other two did. It is the *dispute record* for §A4C.3's query-blind
envelope, not an instrument any reading runs through, and its query-blind
numbers — the only ones anything is read against — are unaffected by the
window grid. *Weakens*: nothing licensing; but PART B of its `.txt`
prints the same understated bounded ceiling this section supersedes, and
a future reader quoting that line is quoting a superseded number.
`ff_task_structure.{py,txt}` and `p8diag/ff_s1end.py` — the two that a
reading actually runs through — **are** repaired. *What would close it*:
regenerating that bench, which changes a committed dispute record for no
licensing gain. **The wave launches with L4 open.**

### §A4C2.8 Pre-launch obligations, restated after this pass

§A4C.6's five, corrected:

1. **OPEN** — the 300-step **B=64** gptrope smoke including one
   `save_full` under `.gpu.lock`, before any `ffmix90`-B=64 spec is
   manifested. VRAM/it-s at B=64 is still unmeasured.
2. **CLOSED** — `spec_parse_check` dry-runs clean: 7/7 rows of
   `p8ops/specs/vg3_ff.json`, re-run by this filing (§A4C2.5).
3. **OPEN** — `gate_families.md`'s own append-only amendment for
   `gate_ff_value` / `gate_ff_unset` / `gate_ff_s1` (and the `ffmix90` /
   `ffcur` recipe names). Re-checked here: still unfiled.
4. **OPEN, extended** — that amendment must also record the S1-surface
   cell's **three** envelopes (query-blind 0.1797, bounded w-lookback
   0.8203, bounded positional-window **0.9414**) and the F0/F1/F2 bars,
   plus the note that the third sets no bar and is the §A4C2.1
   disclosure.
5. **OPEN** — `p8diag/ff_s1end.py` runs on the `ffcur` jsonls with its
   envelope assertion passing before any curriculum-arm branch is taken;
   the assertion now covers all three envelopes, so a drift in the
   disclosure also blocks the branch.
6. **NEW, OPEN** — the instrument amendment of §A4C2.1 is written
   **before** any FF pass is written up as a calibration. It is not a
   launch blocker (nothing writes it until a row passes), and it is
   listed here so a passing wave cannot skip it.

### §A4C2.9 What did NOT change

The criterion (`gate_ff` ≥ 0.9 twice), its cell (983), its seeds, the ten
FF eval pools and their shas, the stage laws and their pinned seed 4242,
the `ffcur` = `ffmix`-vector-verbatim identity, the golden stream hashes,
the economics table of §A4.3 and §A4C.5's matched-batch restatement, the
query-blind envelope table of §A4C.3, the F0 bar 0.28 and the RISE bar
0.10, the EE deferral (§A4.9), the H1 form (§A4.11) and the row
arithmetic of §A4C.4 clause 13 are untouched by this pass. **No trainer
behaviour changes at all**: this commit touches only
`results/p8/bench/ff_task_structure.{py,txt}`, `p8diag/ff_s1end.py`,
`p8diag/test_ff_s1end.py` and this file, so every run record the FF wave
produces is byte-identical to what Amendment 4's machinery would have
produced. `p7/test_harness.py` ends "ALL HARNESS TESTS PASS",
`p7/test_tasks.py` ends "ALL TASK TESTS PASS" and
`p8diag/test_ff_s1end.py` ends "ALL FF-S1END TESTS PASS" on this commit.
`ff_task_structure.txt` is byte-identical across two consecutive
re-runs, and the FF eval pools are unchanged — `p7/test_tasks.py`
carries `FF_POOL_SHAS` and it is green.

## Amendment 5 correction 2 (2026-08-17) — vg3 PAR re-verifier round,
## the FINAL amendment round on this pre-registration
## (machinery: none — no trainer byte changes; measurements in
## `results/p8/bench/par_reading_order_check.{py,txt}`,
## `results/p8/bench/par_prelaunch_smoke.{py,txt}` and the re-run
## `results/p8/bench/par_verifier_fixpass.{py,txt}`)

The vg3 PAR **re-verifier** confirmed all nine of Amendment 5
correction's closures — reproducing the §A5C.1 window table, the
extended RP family, the PAD_T gate cost, the vg1 recount and all five
composition guards with its own implementations — and returned
**fix_required** on **nine NEW findings** the corrections themselves
created (1 blocker, 3 major, 5 minor). Every added clause is new surface;
that is why this is the **third and final** amendment round on this
pre-registration.

**This round converges by DISCLOSURE, not by perfection.** Each finding
below ends in exactly one of two states, and each says which:
**CLOSED** — fixed, and reproduced by this filing's own code; or
**DISCLOSED** — filed in §A5C2.9 as a named open limitation, with what it
is, which readings it weakens, what would close it, and the statement
that the wave launches with it open. No clause was added that this
filing could not execute: the three structural claims the corrections
asserted and never ran (R3's scope, R4's "exhaustive partition", R8''s
bands) are now **machine-checked**, together with the two the round adds,
in `par_reading_order_check.py`.

**Append-only discipline.** Amendment 5's and Amendment 5 correction's
filed text is not edited. Each subsection names the clause it
**supersedes**, and the superseding text binds.

### §A5C2.0 The nine findings and where each lands

| # | severity | finding (re-verifier's words, compressed) | lands |
|---|---|---|---|
| 1 | **blocker** | R3's new criterion-side conjunct is scoped "on some row of the wave", and the wave contains the H1-blocked BDH pilot — so an eval-pool-changing redesign can be licensed by the row §A5.5 gives "no bar, no capability read" | **CLOSED** §A5C2.1 (row scope, stated once, audited over every clause) |
| 2 | major | R4's replacement Arm-A branch list is asserted to be an exhaustive partition and is neither exhaustive nor disjoint | **CLOSED** §A5C2.2 (a real partition, machine-checked) + **DISCLOSED** L1 (case (v) has no lever) and L6 (R5 re-scoped) |
| 3 | major | R3's conditions are stated twice, in two subsections that can disagree because their conjuncts are measured on different rows | **CLOSED** §A5C2.3 (stated once; the span profile demoted to reported evidence) + **DISCLOSED** L4 |
| 4 | major | `gate_par_run`'s HIGH/middle/LOW has no stated reduction over a row's ~97 gate reads or over the two Arm-B seeds | **CLOSED** §A5C2.4 (final-four median, both-seeds rule, machine-checked) + **DISCLOSED** L3 |
| 5 | minor | the stale §A5.7 rider still requires every RP result to carry the 0.5282 family max that §A5C.2 disproved | **CLOSED** §A5C2.5 |
| 6 | minor | `par_verifier_fixpass.py` PART B's span table takes the best orientation per split AND for the overall, so the splits cannot reproduce the overall | **CLOSED** §A5C2.6 (bench fixed and re-run; §A5C.1's table superseded) |
| 7 | minor | R8''s bands overlap at exactly 1.50, a reachable value, with opposite readings either side | **CLOSED** §A5C2.7 (one statistic, half-open bands) |
| 8 | minor | three branches hand the family to the other arm with nothing forbidding them firing together — a wave can deadlock | **CLOSED** §A5C2.8 (precedence 4) + **DISCLOSED** L7 (residual) |
| 9 | minor | two pre-launch obligations still open at HEAD (the 300-step GPU smoke of both arms; the spec-tag mismatch) | **CLOSED** §A5C2.10 (smoke RUN and committed; tag map filed on the FF precedent) |

**Reproduction record.** `par_reading_order_check.py` (CPU, ~2 s, no
torch) transcribes each filed clause into a predicate and executes it:
PART A recomputes R3's conjunct over the three committed
`results/p8/fleet/vg_par_*.jsonl`; PART B enumerates a 6,534-cell Arm-A
outcome grid; PART C enumerates all 263,169 attainable pair-sum cells;
PART D enumerates the 10,201-cell two-seed reduction; PART E enumerates
the 20-cell hand-off matrix. It ends `ALL READING-ORDER CHECKS PASS` and
its asserts fail if any repaired property regresses.
`par_prelaunch_smoke.py` checks the new GPU smoke artifacts against the
obligation text clause by clause and ends
`PAR PRE-LAUNCH SMOKE OBLIGATION SATISFIED`.

### §A5C2.1 (BLOCKER) ROW SCOPE — every branch-selecting conjunct
### reads CONTROL rows only, and the H1-blocked pilot licenses nothing

**Supersedes** §A5C.3 R3's phrase "**on some row of the wave**", and
scopes §A5C.3's precedence item 1 ("read on Arm-A rows") and item 2
("Arm B's branch comes from `gate_par_run`") to control rows.

**The defect, measured** (`par_reading_order_check.txt` PART A; my own
recount from the three committed vg1 jsonls, 97 gate reads each):

| row | gate reads | gates with `m78` ≥ 0.9 | consecutive pairs satisfying R3's conjunct |
|---|---|---|---|
| `vg_par_gpt_s0` (control) | 97 | 0 | **0** |
| `vg_par_gpt_s1` (control) | 97 | 0 | **0** |
| `vg_par_bdh_pilot` | 97 | **6** | **5** |

The five firing pairs are `it` 45000→45500→46000→46500→47000→47500 with
`m78` = 0.9688 / 0.9727 / 0.9492 / 0.9688 / 0.9727 / 0.9727 and
`m1516` = **0.0000 at every one of them**. So under the filed text the
single most likely source of R3's criterion-side conjunct in vg3 is
`vg3par_cur_bdh_pilot` — the row §A5.5 gives "**no bar, no capability
read**" and §A5.10 gives no conclusion of any kind — and it would
license R3's **eval-pool-CHANGING redesign**, the most expensive and
least reversible branch in the program. §A5C.3 R4(iii) classifies that
same shape ({7,8} passing, {15,16} pinned) as the **bounded-window
basin**, i.e. the failure the correction exists to keep away from a pool
change.

**BINDING — the row-scope rule, stated once for the whole PAR reading
order.**

> **CONTROL ROWS** are the four §A5.5 gptrope rows
> `vg3par_cur_gpt_s0`, `vg3par_cur_gpt_s1`, `vg3par_rp_gpt_s0`,
> `vg3par_rp_gpt_s1` (fleet tags `par_curr_s0`, `par_curr_s1`,
> `par_rp_s0`, `par_rp_s1`; §A5C2.10's map), plus any §8 adjudicating
> third-seed row `vg3par_{cur,rp}_gpt_s2` actually run.
> `vg3par_cur_bdh_pilot` (fleet tag `par_curr_bdh_pilot`) is **NOT** a
> control row.
>
> **Every conjunct, bar, count, trigger and reduction in the PAR reading
> order — R1, R1a, R2, R3, R3b, R4(i)–(v), R4b, R5, R6, R7 and
> precedence 1–4 — is evaluated ONLY on control rows.** No measurement
> taken on `vg3par_cur_bdh_pilot` may satisfy, or contribute to
> satisfying, any of them. In particular **R3's criterion-side condition
> reads: on some CONTROL row, `m78` ≥ 0.9 at two consecutive gates while
> `m1516` ≤ 0.6 at both.** "Both arms 0/2" counts the two gptrope
> control seeds of each arm and nothing else.

**The audit the finding asked for — every clause checked for the same
leak.** The pilot is an **Arm-A row**, so the leak was not confined to
R3: §A5C.3's precedence item 1 routes Arm A's branch off "Arm-A rows",
and R4(i)–(iv) and R5 are all stated per row.

| clause | what it reads | rows it may read, after this rule |
|---|---|---|
| R1 / R2 / R7 | 2/2, 0/2, 1/2 | the two gptrope **control** seeds of the arm |
| R1a | final gate read `it` | Arm-A **control** rows |
| R3 (a) both 0/2 | pass counts | control seeds |
| R3 (b) `gate_par_run` HIGH | `gate_par_run` | Arm-B **control** rows (§A5C2.4) |
| **R3 (c) criterion side** | `m78`, `m1516` | **control** rows — *this is the blocker's fix* |
| R3b | R3's conjuncts, (c) negated | as R3 |
| R4 (i)–(v) | `m34`, `m1516` | Arm-A **control** rows |
| R4b | `gate_par_run` middle zone | Arm-B **control** rows |
| R5 | `gate_par_k3`/`k4` floor | Arm-A **control** rows |
| R6 | nothing measured | — |
| precedence 1–4 | the above | the above |
| **R8′** | pair sums of any `gate_par` read | **any row, including the pilot — see below** |

**R8′ is the one deliberate exception, and it is not a leak.** R8′
(§A5C2.7) classifies a *read*; it selects no branch. A pilot read may be
classified — §A5C.5's table does exactly that for the vg1 pilot — but
such a classification **counts toward no 0/2, satisfies no conjunct of
R1–R7, and licenses nothing**, by this rule and by §A5.5 and §A5.10. A
report that says "the pilot's {7,8} pair sum reached 1.95, which R8′
classifies as genuine partial counting" is permitted; a report that
moves from there to any branch, bar or conclusion is not.

**Verification** (`par_reading_order_check.txt` PART A): the conjunct
fires **5 times unscoped** and **0 times control-scoped**, and every
firing pair is on the pilot. The check asserts both, so a future edit
that re-widens the scope fails the bench.

### §A5C2.2 (major) R4's Arm-A branch list, made a real partition

**Supersedes** §A5C.3's R4 case list (i)–(iv) **and its claim** "Every
Arm-A 0/2 falls in exactly one case", and **supersedes the scope
sentence of §A5.6 R5** ("never leave the floor **by it=6000**") — see the
disclosure L6.

**The defect, measured** (`par_reading_order_check.txt` PART B; a
6,534-cell grid over the four statistics the filed cases use):

- **OVERLAP, 2,532 cells.** Filed (i) is scoped to warm gates only
  (`m34` < 0.60 at every gate with `it` ≤ `PAR_WARM_END`) while
  (ii)/(iii)/(iv) are scoped to the whole run, so their conjunction is
  satisfiable. Breakdown: (i)&(ii) 648, (i)&(iii) 300, (i)&(iv) 1,584,
  and **0 overlaps that do not run through (i)** — the whole defect is
  (i)'s scope. Witness: `M34w`=0.00, `M34`=0.90, `MED34`=0.80,
  `M1516p`=0.00 → filed `['i','iii']`, i.e. simultaneously "double the
  warm" and "(iii): NOT (i)'s warm doubling — it feeds the basin". By
  §A5.3/R5's own exposure arithmetic (72k warm answers against the
  ≈286k first-movement precedent) "flat through warm, moves during the
  ramp" is the **modal** Arm-A trajectory, not a corner case.
- **GAP, 360 cells.** `gate_par` = min(`m78`, `m1516`), so `m78` = 0.95
  with `m1516` = 0.80 is still a 0/2 row: not (ii) (median ≥ 0.8), not
  (iii) (`m1516` > 0.75 post-ramp), not (iv) (`m34` did reach 0.9), not
  (i) if `m34` moved during warm. **The most encouraging null the
  curriculum arm can produce was unrouted.**

**BINDING — the statistics, defined once.** For one Arm-A **control**
row, over that row's own gate reads:

| symbol | definition |
|---|---|
| `M34` | max of `m34` over **all** gates of the row |
| `MED34` | **median** of `m34` over the row's **final four** gate reads (§A5.5 protocol: `it` = 46500, 47000, 47500 and the last read at 47999) |
| `M1516p` | max of `m1516` over gates with `it` ≥ `PAR_RAMP_END` |

A median over an even count is the **mean of the two middle values**;
this sentence binds wherever "median of the final four" appears in the
PAR reading order (§A5C.3 R4(ii)/(iii) and §A5C2.4).

**BINDING — the branch list, evaluated IN ORDER; the first case that
matches is the row's case.** Ordered evaluation makes it disjoint by
construction; case (v) is a catch-all, which makes it exhaustive by
construction. Both properties are asserted in
`par_reading_order_check.py` over the whole grid.

- **(i) NEVER LEFT THE FLOOR** — `M34` < 0.60. ⇒ warm too short (R5's
  pre-classification) ⇒ **double the warm** (0–12000, ramp
  12000–24000). *Changed from filed: the floor is now read over the
  WHOLE run, not only over warm gates.*
- **(ii) ACQUIRED THEN DECAYING** — `M34` ≥ 0.90 and `MED34` < 0.80.
  ⇒ **slow the ramp** (`PAR_RAMP_END` 30000). Unchanged.
- **(iii) PERSISTENT PLATEAU** — `M34` ≥ 0.90 and `MED34` ≥ 0.80 and
  `M1516p` ≤ 0.75. ⇒ **hand the family to Arm B**; warm doubling and
  ramp slowing remain **excluded by pre-registration** (they feed the
  basin); the k_hi 16 → 8 shrink remains available only under R3.
  Unchanged except that its conjuncts are now the table's statistics.
- **(iv) PARTIAL, UNRESOLVED** — 0.60 ≤ `M34` < 0.90. ⇒ **slow the
  ramp**. Unchanged.
- **(v) NEAR MISS AT THE TOP PAIR (NEW — the catch-all, and it is
  exactly the filed GAP)** — everything else, which is precisely
  `M34` ≥ 0.90 **and** `MED34` ≥ 0.80 **and** `M1516p` > 0.75 with the
  row still 0/2: {3,4} acquired and held, {15,16} rose above the plateau
  bar, and the criterion still never passed twice. Reading: **not** a
  bounded-window basin (the top pair moved), **not** a closure of the
  curriculum lever, and **no pre-registered lever fires**. It is
  **not** a licence to buy steps (R6 binds) and **not** a licence to
  change an eval pool (that is R3's alone, on R3's own condition,
  §A5C2.3). The pre-registered next step is procedural: the row is
  reported as a near-miss with `M34`, `MED34`, `M1516p` and the
  criterion trace stated, and the next lever is chosen in a **new
  append-only amendment that must name §A5C2.2(v)** — so the outcome
  cannot be quietly re-described as (ii), (iii) or (iv) after the fact.
  **This is filed as open limitation L1.**

**BINDING — two Arm-A control seeds in different cases.** §A5C.3's
precedence assigns "at most one next lever per arm" but its cases are
per row. If the two Arm-A control seeds land in **different** cases, Arm
A takes **no lever this iteration**; the §8 adjudicating third seed
(seed-init 2, `vg3par_cur_gpt_s2`) is run on Arm A — the machinery R7
already pre-registers for a 1/2 split, ≈15 min at the measured gptrope
wall — and the **majority case governs**. If all three land in different
cases, Arm A falls to case (v)'s amendment route.

**Verification** (`par_reading_order_check.txt` PART B): over 6,534
cells the corrected list matches **exactly one** case in every cell
(occupancy (i) 990, (ii) 1620, (iii) 750, (iv) 2574, (v) 600), and every
one of the 360 filed-GAP cells lands in **(v)** — the gap is not papered
over, it is named and disclosed.

### §A5C2.3 (major) R3 and R3b, stated ONCE

**Supersedes** §A5C.1's sentence "a profile flat within 0.10 across
s1..s4 is consistent with whole-prefix counting and is a **necessary,
not sufficient**, condition for R3", §A5C.1's two-statistic
flat/declining rule, and §A5C.3's separate statements of R3's and R3b's
conjunct lists.

**The defect.** R3's conditions were stated in two subsections that can
disagree, because their conjuncts are measured on **different rows**:
`gate_par_run` (and therefore the span keys) exists only on Arm-B rows
(`train.py:1180`), while `m78`/`m1516` exist on every row. So "Arm B is a
declining-span window reader **and** a control row shows `m78` ≥ 0.9
twice with `m1516` ≤ 0.6" was **barred from R3** by §A5C.1's necessary
condition and **excluded from R3b** by R3b's own text — an unrouted state
on the most expensive branch in the wave. Separately, §A5C.1's two
clauses used two different statistics (s1−s4 for "declines", max−min for
"flat"), so a non-monotone profile could satisfy neither: the re-run
bench exhibits one, `window-111`, whose s1−s4 is **0.0895** while its
max−min is **0.1052** (§A5C2.6's table).

**BINDING — the single statement.** Given both arms 0/2 on their control
seeds and `gate_par_run` **HIGH** under §A5C2.4's reduction:

- **R3** fires **iff** the criterion-side condition holds: on some
  **control** row, `m78` ≥ 0.9 at two consecutive gates while
  `m1516` ≤ 0.6 at both (§A5C2.1).
- **R3b** fires **iff** it does not.

R3 and R3b are exhaustive and disjoint on that one condition, by
construction. Everything else §A5C.3 says about the two branches — R3's
reading, its k_hi 16 → 8 redesign and its full pool-change cost; R3b's
reading, its prohibition on any eval-pool change, and its lever — stands
unchanged.

**BINDING — the span profile is REPORTED, not a conjunct.** Every
`gate_par_run` is reported with all four span keys and with
**`DECL` = s1 − s4** at the §A5C2.4 reduction; `DECL` ≥ 0.10 is read as
"declining — the trailing-window signature", `DECL` < 0.10 as "not
declining". One statistic, two exhaustive cases; non-monotone profiles
are reported with all four values beside `DECL`. The profile is **R3b's
supporting evidence and no branch's conjunct**. *What that costs is
disclosed as L4:* a declining Arm-B span profile no longer blocks R3.
The reason it may be given up is measured, not argued: **no version of
that pool can certify a whole-prefix counter** (§A5C.1 — in the running
law p ≤ 383 < 384, so a w = 383 reader scores 1.0000 there), so the
pool-change licence never rested on it; it rests entirely on the
criterion side, which the span profile cannot bear on. Precedence 3
(pool change taken last, deferred while either arm has an unexhausted
within-mechanism lever) is unchanged and still applies.

### §A5C2.4 (major) The `gate_par_run` reduction, quantified

**Supersedes** §A5C.3's precedence item 2 ("Arm B's branch comes from
`gate_par_run`: HIGH → R3 or R3b; middle → raise `running_frac`; LOW →
R4's Arm-B lever") **insofar as it leaves the reduction unstated**, and
§A5C.1's unreduced phrase "a `gate_par_run` ≥ 0.9".

**The defect.** Every other instrument in the corrected reading order is
explicitly quantified — R3's condition is "at two consecutive gates",
R4(i) was "at every gate with `it` ≤ `PAR_WARM_END`", R4(ii)/(iii) are
"the median of the row's final four gate reads" — while HIGH/middle/LOW
had **no reduction at all**, neither over a row's ~97 gate reads nor over
the two Arm-B seeds. It is the switch that decides whether R3's pool
change is on the table, and it was a free choice among final-read,
max-over-gates and per-seed readings.

**BINDING.** Per Arm-B **control** row,
**`G` = the median of `gate_par_run` over the row's final four gate
reads** (`it` = 46500, 47000, 47500 and the last read; median of four =
mean of the middle two, §A5C2.2). Reported beside `G` but **not**
deciding: `Gmax` (max over all gates), the final read, and the four span
keys under the same reduction (§A5C2.3's `DECL`). Arm level, over the
**two** Arm-B control seeds:

| arm-level reading | condition |
|---|---|
| **HIGH** | `G` ≥ 0.9 on **both** seeds |
| **LOW** | `G` ≤ 0.6 on **both** seeds |
| **MIDDLE** | otherwise — **including any split**, and including any pair straddling the two bars |

**Why the final-four median and not max-over-gates.** The one
`gate_par_run` trajectory anyone has measured is §A5C.1's bounded-window
sweep on the seed-1177 pool, and it **rises**: w = 192 → 0.6719,
256 → 0.8398, 288 → 0.8711, 320 → **0.9297**, 352 → 0.9688. A reader
whose effective window grows through training crosses 0.9 late and
noisily, so a max-over-gates reduction lets **one** transient read at the
bar license the most expensive branch in the wave; the median of the
final four cannot. Both numbers are reported; only the median decides.

**Why "both seeds" for HIGH.** A split arm (say 0.95 / 0.55) reads
MIDDLE and takes the **cheap** lever (raise `running_frac`), not the pool
change. The rule is deliberately asymmetric in the protective direction:
HIGH and LOW each need agreement, and every disagreement routes to the
cheapest branch.

**Verification** (`par_reading_order_check.txt` PART D): the reduction is
a total function on the 10,201-cell (G₀, G₁) grid — HIGH 121 cells, LOW
3,721, MIDDLE 6,359, exactly one label per cell — and (0.95, 0.55) is
asserted to read MIDDLE. *What the reduction is NOT is disclosed as L3:*
it is a choice, not a calibration.

### §A5C2.5 (minor) §A5.7's stale rider

**Supersedes** §A5.7's last sentence — "In the meantime, every RP result
carries the **0.5282** family max and the 0.5783 / 0.5761 matched-refuge
pair" — and its leak range "fitted trailing-window counters
**0.5148–0.5282**".

§A5C.2 carried the RP audit family to its own stated cutoff and measured
the true max at **0.5354** (`fit:window-111-count`), superseding three
sites — but not §A5.7, which §A5C.12 then affirmatively listed as
untouched. Under this repo's append-only rule an unnamed clause binds as
filed, so the pre-registration was carrying **two live riders demanding
different family maxima**. Corrected here:

> Every RP result carries the **0.5354** family max (`fit:window-111-count`,
> §A5C.2) and the 0.5783 / 0.5761 matched-refuge pair; the residual leak
> in Arm B's fitted trailing-window family is **0.5148–0.5354**.

**§A5C.12 is corrected on this point**: what is untouched in §A5.7 is its
**OPEN DECISION** on the mean-matched c-supports (a different law, not
implemented, not shipped) — *not* its rider numbers. The 0.5282 figure is
superseded everywhere it appears and no report may cite it as the family
max.

### §A5C2.6 (minor) The span table at ONE orientation

**Supersedes** §A5C.1's reference-profile table.

`par_verifier_fixpass.py` PART B called its best-orientation `em()` on
each span bin **independently** and again for the overall column, so a
row's four split values could not reproduce the overall value printed
beside them — the same defect §A5C.9 fixed in the Arm-A bench, recurring
in the bench the binding reading rule points at. The trainer has **no
orientation freedom**: `p7/gates.py::gate_par_run` logs
`gate_par_run_s{i}` = `(hits & mask).sum() / n_i` on raw `pred == gold`,
so a model implementing one w-window readout produces **one** orientation
across every split. The bench now picks the orientation on the **whole
pool** and prints every bin at it, with an `orient` column, and
**asserts** that the bins' weighted mean equals the overall EM.

Re-measured (`par_verifier_fixpass.txt` PART B, re-run in place; cuts
s1 ≤ 143, s2 (143,203], s3 (203,278], s4 > 278, n = 66/62/64/64):

| reader | s1 | s2 | s3 | s4 | overall | orient |
|---|---|---|---|---|---|---|
| window-192 | 1.0000 | 0.8710 | **0.3438** | **0.4688** | 0.6719 | as-is |
| window-288 | 1.0000 | 1.0000 | 1.0000 | **0.4844** | 0.8711 | as-is |
| window-320 | 1.0000 | 1.0000 | 1.0000 | 0.7188 | 0.9297 | as-is |
| window-352 | 1.0000 | 1.0000 | 1.0000 | 0.8750 | 0.9688 | as-is |
| whole prefix | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | as-is |

(window-96's s3 likewise reads 0.3906, not 0.6094.) The corrected values
are the numbers a trainer would actually log. **No branch moves**: at
every reader clearing HIGH the corrected `DECL` = s1 − s4 is still
≥ 0.10 (w=320: 0.281; w=352: 0.125) and the whole-prefix reader is still
flat at 1.0000. One classification does change and it is the evidence for
§A5C2.3's single-statistic rule: `window-111` has s1 − s4 = **0.0895**
(not declining) but max − min = **0.1052** (not flat) — under the filed
two-statistic pair it was neither, and under `DECL` it is unambiguous.
The overall EMs, the criterion column and every other number in
§A5C.1/§A5C.2/§A5C.4/§A5C.5/§A5C.8 are unchanged; `par_rp_shortcuts.txt`
and `par_curriculum_shortcuts.txt` are untouched by this pass.

### §A5C2.7 (minor) R8′ on one statistic

**Supersedes** §A5C.5's R8′ band statement ("≤ 1.20 on both pairs …
≥ 1.50 on either pair … 1.20–1.50 ⇒ unresolved").

Both cells are EMs over n = 256, so a pair sum is a multiple of 1/256 and
**1.500 = 384/256 is attainable exactly** (1.20 = 307.2/256 is not), and
at that value the filed text says both "genuine partial counting" and
"unresolved — NOT called counting".

**BINDING — R8″.** Let **`S` = max(`k7`+`k8`, `k15`+`k16`)**. Then:
**`S` ≥ 1.50 ⇒ genuine partial counting** on whichever pair reaches 1.50,
reported as such and checked against that pair's audited family max
(0.5117 for {7,8} and {15,16}, 0.5000 for {3,4});
**1.20 < `S` < 1.50 ⇒ unresolved**, reported as unresolved and NOT called
counting; **`S` ≤ 1.20 ⇒ constant readout mid-crossing**, reported as a
transient. Exhaustive, disjoint, and 1.50 belongs to the counting band
alone. The filed semantics are preserved exactly ("≤ 1.20 on both" ⇔
`S` ≤ 1.20; "≥ 1.50 on either" ⇔ `S` ≥ 1.50); only the ambiguity is
closed.

**Verification** (`par_reading_order_check.txt` PART C): over all
513² = 263,169 attainable cells the filed form double-classifies
**20,481** (769 of them at exactly `S` = 1.50, the rest where one pair is
in [1.20, 1.50] and the other is ≥ 1.50); the corrected form classifies
every cell exactly once, and **0** cells where the filed bands were
unambiguous change their reading. §A5C.5's six calibration points are
re-classified and all six are unchanged (gpt_s1 0.988/1.074/1.047 →
constant; pilot rise 1.398 → unresolved; pilot acquisition 1.949 and
recapture 1.566 → counting). R8′ as filed is superseded by R8″ only in
its boundary, not in any reading it has ever produced.

### §A5C2.8 (minor) No mutual hand-off (precedence 4)

**ADDS** precedence rule 4 to §A5C.3's list; rules 1–3 stand.

Three branches hand the family to the other arm and nothing forbade them
firing together: R4(iii) "hand the family to Arm B"; R3b "…or the family
is handed to Arm A"; R4's Arm-B lever "…OR hand the family to Arm A".
Arm A in case (iii) with Arm B on either disjunction's second limb is a
reachable combination in which **each arm points at the other and no
lever is executable**.

**BINDING — precedence 4.** A hand-off is **not executable against a
hand-off**. If the outcome routes Arm A to case (iii) (hand to Arm B)
**and** Arm B's branch offers a hand-off to Arm A (R3b's or R4's second
disjunct), **both hand-offs are refused**: Arm B takes its
within-mechanism disjunct — **raise `running_frac` to 0.75**, with
§A5.3's terminal-exposure cost restated at the decision — and Arm A takes
no lever this iteration and is reported as "handed off, awaiting Arm B's
raised-frac result". Both arms are re-read next iteration.

**Verification** (`par_reading_order_check.txt` PART E): all 20
(Arm-A case × Arm-B branch) combinations are enumerated; the filed levers
deadlock in **2** of them ((iii)×R3b and (iii)×LOW) and the corrected
rule deadlocks in **0**. *The residual is disclosed as L7:* if Arm B's
`running_frac` is already at 0.75, the within-mechanism lever is
exhausted on both arms and the outcome routes to §A5C2.2(v)'s amendment
route.

### §A5C2.9 OPEN LIMITATIONS — the wave launches with these OPEN

Each of these is a defect this round chose **not** to close, because
closing it would need a new clause whose own correctness this filing
could not verify. Each is named, each says what it weakens and by how
much, and each says what would close it. **The 17-row wave launches with
all seven open, and no reading of its results may be stated as though
they were closed.**

**L1 — Arm-A case (v) has no pre-registered lever.** §A5C2.2 makes the
Arm-A branch list a real partition by adding a catch-all, and the
catch-all is exactly the outcome the filed list missed: {3,4} acquired
and held, {15,16} above 0.75 post-ramp, criterion still not passed —
**600 of the 6,534 grid cells**, and the most *encouraging* null the
curriculum arm can produce. *Weakens:* the pre-stated reading order's
completeness for Arm A. In that outcome the wave has no pre-committed
next lever, so the lever is chosen after seeing the data — the exact
hazard a pre-registration exists to prevent. *Bounded by:* the outcome
still cannot buy steps (R6), cannot change an eval pool (R3 alone), and
the choosing amendment must name §A5C2.2(v), so the outcome cannot be
re-described as (ii)/(iii)/(iv). *What would close it:* a lever
calibrated on a measured near-miss trajectory. None exists — no Arm-A
curriculum row has ever been run at k_hi = 16 beyond the vg1 pilot, so
any lever filed now would be an invention. **Launches open.**

**L2 — R3's licence is, on all evidence available, unreachable from
control rows.** Across **194** vg1 control gate reads (`vg_par_gpt_s0`
and `_s1`, 97 each) there are **zero** gates with `m78` ≥ 0.9; the only
precedent for R3's conjunct anywhere in the record is the BDH pilot,
which §A5C2.1 now excludes. *Weakens:* R3 as a live branch. The practical
consequence is that "both arms 0/2 with `gate_par_run` HIGH" will almost
certainly read **R3b** (bounded-window basin) and the k_hi 16 → 8
redesign will not be licensed by this wave. *This is the intended
conservatism of the H1 rule, not an accident* — but it is a real
narrowing of what a null can conclude, and a report may not present R3b
as "the wave chose the basin reading" when R3 was nearly unreachable by
construction. *What would close it:* a control row producing
`m78` ≥ 0.9 at two consecutive gates. **Launches open.**

**L3 — the `gate_par_run` reduction is a choice, not a calibration.** No
Arm-B row has ever been run: there is no measured `gate_par_run`
trajectory anywhere in this program, and the final-four-median /
both-seeds rule of §A5C2.4 is calibrated only on **synthetic window
readers scored on the frozen pool**. *Weakens:* any claim that HIGH /
MIDDLE / LOW is well-separated in practice, and any inference from a
MIDDLE reading in particular (MIDDLE is 6,359 of the 10,201 grid cells
and absorbs every seed disagreement). *What would close it:* the first
Arm-B row's own trajectory, against which the reduction should be
re-stated in its own amendment before it is read a second time.
**Launches open.**

**L4 — the span profile now selects no branch, and its threshold is
uncalibrated on any trained model.** §A5C2.3 demotes the profile from a
necessary condition for R3 to reported evidence for R3b, and its
`DECL` ≥ 0.10 threshold is calibrated only on synthetic w-window readers
on the seed-1177 pool. *Weakens:* R3b's supporting-evidence clause, and
it means a declining Arm-B span profile no longer blocks R3. *Bounded
by:* the criterion-side condition, which is what actually licenses the
pool change, and precedence 3. *What would close it:* a trained Arm-B row
whose span profile can be compared against the synthetic readers'.
**Launches open.**

**L5 — R1a certifies on a thin sliver at its own boundary.** §A5C.7
requires an Arm-A row's final gate read to be at
`it` ≥ `PAR_RAMP_END` + 2000 to count as a capability read. A criterion
that fires exactly at `it` = 18000 gives a final read at 20000 and
certifies a recipe on **2000 steps (~24k answers) of frozen-phase
training against ~362k for a full phase**. The bar is pre-stated and
measurable, and R1a's re-run resolution (`--crit-arm-it 18000`) exists
and works — but a pass at the boundary is a much weaker certification
than a pass at 48000, and R1/R2 do not currently distinguish them.
*Weakens:* R1/R2 certification strength on an early-passing Arm-A row.
*What would close it:* a frozen-phase exposure floor in R1a, which this
filing cannot calibrate without a single measured curriculum run.
**Launches open.**

**L6 — R5's pre-classification is re-scoped, and that is a change, not a
clarification.** §A5C2.2 case (i) reads the {3,4} floor over the **whole
run**, superseding §A5.6 R5's "never leave the floor **by it=6000**".
This is what removes the (i)&(iii) overlap — but it also means a row that
is floored through warm and *later* moves is **no longer**
pre-classified as "warm too short", and so no longer takes the
warm-doubling lever R5 promised it. *The reason it was changed:* if
{3,4} reaches 0.60 at any point in the run, the warm stage was not the
binding constraint on {3,4} acquisition, and the failure is downstream —
which is exactly (iii)'s argument that warm doubling feeds the basin.
*Weakens:* R5's exposure argument as a general pre-classification; it now
governs only rows whose {3,4} pair never moves at all. This is stated
here rather than buried because it narrows a clause that existed to stop
a null being over-read. **Launches open.**

**L7 — precedence 4 has a residual deadlock.** If Arm A is in case (iii)
and Arm B's `running_frac` is **already** at 0.75 from a previous
iteration, the within-mechanism lever is exhausted on both arms and
§A5C2.8's refusal leaves nothing executable. That outcome routes to
§A5C2.2(v)'s amendment route by construction. *Weakens:* the claim that
the reading order always yields a next step; it does not, in the second
iteration of one specific branch. *What would close it:* a
pre-registered second Arm-B lever, which this filing will not invent.
**Launches open.**

### §A5C2.10 Pre-launch obligations, restated after this pass

1. **CLOSED — the 300-step GPU smoke of BOTH arms, including one
   `save_full`, under `.gpu.lock`** (§A5.9.2 / §A5C.11.1). Run by this
   filing on the 4090 at git `96444a6`; artifacts committed beside the
   checker:
   `results/p8/bench/vg3par_smoke_cur.mallory-dev-3.918c2130.jsonl`
   (Arm A, `--par-curriculum`),
   `results/p8/bench/vg3par_smoke_rp.mallory-dev-3.24db972e.jsonl`
   (Arm B, `--par-running-frac 0.5`) and
   `results/p8/bench/vg3par_smoke_cur_rs.mallory-dev-3.10236447.jsonl`
   (Arm A resumed from the Arm-A `save_full`). Checkpoints are disk-only
   and are not committed. `par_prelaunch_smoke.py` re-checks every clause
   of the obligation and ends
   `PAR PRE-LAUNCH SMOKE OBLIGATION SATISFIED`:
   - **12** `gate_par_run` keys on the `--par-running-frac` row
     (`gate_par_run` + `_p1..p4` + `_s1..s4` + `_c1_4/_c5_10/_c11_16`),
     **0** on the curriculum row — §A5C.3 R4b's premise ("Arm A rows have
     no `gate_par_run` at all") confirmed on the GPU and not only in the
     source; the {3,4} diagnostics appear on the curriculum row only.
   - `criterion.keys` = `["gate_par"]` on all three rows, bar 0.9 × 2,
     cells [7, 8, 15, 16], `run_seed` 1177 — `gate_par_run` never gates.
   - **Checkpoint retention proven end to end** (§A5.9.3, which R3 / R3b /
     R4 all depend on): the `save_full` written at `it` = 200 was reloaded
     with `--resume-full`, and every gate cell of the final read is
     **identical** across the resume (loss delta 3.0e-04, bf16 reduction
     order).
   - R8″ applied to all eight live gate reads: every one is the constant
     readout with its pair sums pinned at **1.000** — §A5C.5's invariant,
     now observed on a live GPU row rather than only on the vg1 records.
2. **CLOSED — the spec-tag mismatch** (§A5C.11.2), on the precedent
   §A4C2.5 set for FF: the two spellings denote the same rows and both
   are now filed, rather than one file being edited to match the other.
   `p8ops/spec_parse_check.py p8ops/specs/vg3_par.json` → **5/5 rows
   parse**, re-run by this filing, every row reporting
   `criterion ["gate_par"]`, and each row's parsed flags matching its
   §A5.5 protocol exactly. **Binding map:**

   | §A5.5 row name | `p8ops/specs/vg3_par.json` tag (what the fleet writes) |
   |---|---|
   | `vg3par_cur_gpt_s0` / `_s1` | `par_curr_s0` / `par_curr_s1` |
   | `vg3par_rp_gpt_s0` / `_s1` | `par_rp_s0` / `par_rp_s1` |
   | `vg3par_cur_bdh_pilot` | `par_curr_bdh_pilot` |
   | `vg3par_{cur,rp}_gpt_s2` (conditional third seed) | not yet manifested — §8 / R7 / §A5C2.2 |

   Either spelling may be used in the record. **§A5C2.1's row-scope rule
   is stated over BOTH spellings**, because an unnamed spelling is
   exactly how a scope rule leaks.
3. **Standing, unchanged** — checkpoint retention on every row (R3 / R3b /
   R4 read the final state).
4. `p7/test_harness.py` ends "ALL HARNESS TESTS PASS",
   `p7/test_tasks.py` ends "ALL TASK TESTS PASS" and
   `p7/test_gates.py` ends "ALL GATE TESTS PASS" on the combined tree
   (U `eb19af2` + FF `96444a6` + this pass), re-run by this filing under
   `.gpu.lock`.

### §A5C2.11 What did NOT change

**No trainer behaviour changes in this pass at all.** `p7/train.py`,
`p7/gates.py`, `p7/data_tasks.py` and every default are untouched, so
every run record and every stream golden is byte-identical to `96444a6`
— which the smoke rows demonstrate, having been produced by that commit's
trainer. Unchanged: the criterion (`gate_par` = min over cells
{7,8,15,16} ≥ 0.9 twice), its cells, its seeds 1084/1085/1092/1093,
`criterion_keys('f1','par') = ('gate_par',)`, all 32 PAR eval pools and
their shas, the seed-1177 running pool, the 12 `gate_par_run` keys, the
k-curriculum stage table and its constants, the running law and its
golden, D9/D10, §A5.3's economics, §A5C.2's RP family and its NOT-BLOCKED
verdict at margin +0.0146, §A5C.4's +25.0% / +50.0% gate cost, §A5C.5's
vg1 recount, §A5C.6's five composition guards, §A5C.7's R1a and
`--crit-arm-it`, §A5C.8's re-scoped RP mechanism and its c-marginals,
§A5C.9's Arm-A orientation fix and the criterion-side family max 0.5117,
the §A5.5 row table, R1/R2/R6/R7, and **the H1 form (§A5.10), which this
round's blocker fix enforces rather than amends**. Files this pass
touches: `results/p8/prereg/task_designs.md` (append-only),
`results/p8/bench/par_verifier_fixpass.{py,txt}` (span table at one
orientation), and the new
`results/p8/bench/par_reading_order_check.{py,txt}`,
`results/p8/bench/par_prelaunch_smoke.{py,txt}` and the three smoke
jsonls.

---

## Amendment 6 (2026-08-17) — H1-form gains a third state: CONTROL-INVERTED CALIBRATION

**Status: an AMENDMENT to the H1-form rule, not a relaxation of it.** Filed
by the coordinator at Mallory's direction after the vg3 PAR wave produced
an outcome the rule does not classify. Nothing below changes any
criterion, any bar, any eval pool, or any reading already filed. It adds a
named state for a case the rule's two existing states cannot express, and
it is *more* restrictive than silence, because today an unclassified
outcome is at the mercy of whoever writes it up.

### A6.1 The outcome that forced it

`par_curr_bdh_pilot` (BDH mult-32 raw, `--par-curriculum`) **met the
pre-registered PAR criterion**: `gate_par >= 0.9` on consecutive reads
from it=38000, invoking the existing early-stop rule, and the run
terminated at it=40500 rather than at the 48000 cap. Final `gate_par`
0.9531 (k7 1.000 / k8 1.000 / k15 1.000 / k16 0.953), max 0.9688.
Both matched controls (`par_curr_s0`, `par_curr_s1`) finished at
`gate_par` **0.0000** with the constant-even signature (k8 = k16 = 1.000,
k7 = k15 = 0.000) — the readout §A5 was written to expose.

Parameter counts, from the runs' own headers: pilot **6,588,928**;
each control **9,762,816**. The pilot carries **32.5% FEWER parameters**
than the models that failed. The capacity confound runs in the direction
unfavourable to the pilot, so it cannot explain the result.

### A6.2 Why H1 as filed cannot classify this

H1-form ("no BDH conclusion of any kind is drawn from U/FF/PAR cells
until a recipe iteration passes the control") is written around a real
epistemic problem: **if the positive control cannot solve the instrument,
a BDH failure is uninterpretable** — "BDH cannot" and "the task or gate is
broken" are indistinguishable.

That reasoning is sound and is preserved in full. But it is **asymmetric
in the direction of the evidence**, and the asymmetry is what H1 does not
express: an experimental arm that *passes* has directly demonstrated an
executable solution under the same task, the same gate, the same scale
and the same protocol. Task feasibility and criterion reachability are
therefore established BY the pass itself; they are not borrowed from the
control. What remains uncalibrated is strictly the **comparison against
the designated positive control**.

Treating this as plain BLOCKED discards information the rule was never
designed to classify. Treating it as UNLOCKED would license a comparative
claim the wave has not earned. Hence a third state.

### A6.3 The state, defined

> **CONTROL-INVERTED CALIBRATION.** The experimental arm satisfies the
> pre-registered task criterion while the pre-registered positive control
> fails it, at matched task, gate, protocol and scale.
>
> **This establishes**: (i) task feasibility at this scale; (ii) criterion
> reachability — the gate can fire and does; (iii) that the control's
> failure can no longer be attributed to task impossibility.
>
> **This does NOT license**: (a) the pre-registered comparative capability
> claim; (b) any downstream cell or 8B column whose unlock condition is a
> positive-control pass; (c) any rate statement, where the arm is n=1;
> (d) any statement of the form "the control cannot do this".
>
> **The licensed sentence**, and the only one: *the failure can no longer
> be attributed to task impossibility at this scale; under the tested
> recipe — itself designed from a BDH observation — the matched
> transformer controls reproducibly failed where the smaller BDH pilot
> succeeded.* "Reproducibly" is used at this document's own §8 standard
> (2/2 decides a control determination; 1/2 triggers a third seed).

### A6.4 The provenance limit — the strongest objection, filed rather than left to be found

The k-curriculum was **selected on evidence produced by the architecture
it now favours**: Amendment 2 item 3 names it "leading candidate: a
k-curriculum (train small k first — the F3 lesson), motivated by the BDH
pilot's small-k counting signal (k7=0.977)". No comparably-tailored
*control-favourable* recipe was ever designed or searched for.

This does not touch A6.3(i)-(iii) — the pilot solved the task, and that
fact is recipe-independent. It is precisely why (a) stays unlicensed: a
recipe chosen from one architecture's partial signal is not a neutral
instrument for comparing architectures. Any future write-up that omits
this clause is misreporting the result.

### A6.5 Hardening obligations before this state may be cited

The state is ENTERED by the outcome above and CITABLE only after both:

1. **Offline re-score of the retained checkpoint.** The pass rests on five
   gate reads at n=256 with a visible mid-consolidation dip (0.4492 at
   it=40000, recovering to 0.9531 at 40500). `ckpt_par_curr_bdh_pilot.pt`
   and `full_par_curr_bdh_pilot.pt` are retained. Re-score on the frozen
   PAR cells at larger n, and run the committed closed-form ceiling family
   against the same pool. Citable only if counting survives at tighter CI
   and no bounded readout approaches it. A re-score that fails to
   reproduce supersedes the gate reading, not the other way round.
2. **The n=1 statement is marked as such wherever it appears.** Existence,
   never a rate. This document's own hardest lesson (wave-2 refuted all
   four starred per-cell predictions) applies with full force to a single
   pilot seed.

### A6.6 What it changes downstream

- The 8B PAR column stays **BLOCKED**. (b) is explicit.
- The PAR family's next iteration re-targets: the open question is no
  longer "is PAR learnable" (it is) but "what does the CONTROL need" —
  a control-specific remedy, which is different work from the
  task-unlearnability branch R4 contemplates.
- Pre-registered as the cheapest next row and NOT yet run: 2-3 additional
  BDH pilot seeds under the identical recipe, converting existence into a
  rate. Any such wave reports the rate at §8's standard.
- This state is available to U and FF on the same terms; it is a property
  of the H1 rule, not of PAR.

---

## Amendment 3 rider (2026-08-17) — §A3C instrument seams, filed by the coordinator

Four properties of `p8diag/u_decompose.py`, self-reported by its author
and verified by the coordinator, that bind how any U basin decomposition
may be read. Filed as a rider because §A3C.3(c) scopes the tool but does
not describe its limits.

1. **The primary cell's degeneracy is stronger than equal triples.** At
   K=2 R=1 an episode holds exactly 3 facts, so keyed-lookback-w3 and the
   keyed oracle **emit the identical token on every episode** — not merely
   equal (latest, retain, decor) triples. No statistic on that cell, in
   this instrument or any other, separates a 3-fact-window circuit from
   keyed selection. The tool therefore runs the load sweep by default and
   never the primary cell alone.
2. **The L-inf column has a noise floor of ~0.025 at n=256** — a literal
   recency sampler lands that far from its own expectation. §A3.1's quoted
   0.021–0.036 distances are inside that floor, so **neighbouring family
   members must never be ranked**. The key-blind vs key-conditional gap
   (~0.73) is orders clear of it and is unaffected.
3. **Bimodality is not establishable from a single greedy pass.** With one
   Bernoulli outcome per episode, "every episode solved with probability
   p" and "a fraction p always solved" are indistinguishable on EM. What
   ships instead is the P(gold) distribution, the per-episode taxonomy,
   and `--dump` for a later repeat-seed analysis. No decomposition may
   assert a solved subpopulation on EM alone.
4. **Decision-freedom is only partly enforceable in code.** The tool has
   no bar, no classifier, no verdict key and always exits 0 — but it
   prints each cell's key-blind envelope and w3 ceiling (needed to locate
   a checkpoint), from which a reader who knows §A3C.2's margin can
   reconstruct the L0/L1/L2 decision by eye. §A3C.3(c)'s prohibition
   binds the reading order, not the tool.

## Amendment 3 result note (2026-08-17) — the ladder's load-sweep outcome

Both re-scored U checkpoints classify **L0 (floor-flat)** on the two
informative load-sweep cells, `p8diag/u_loadsweep.py`, records in
`results/p8/diag/`:

| row | primary cell (898) lat/ret/dec | 908 K3R1 | 918 K4R1 | class |
|---|---|---|---|---|
| `u_diag_base_s2` | 0.372 / 0.323 / 0.205 | 0.252 / 0.184 / 0.186 | 0.217 / 0.173 / 0.151 | **L0** |
| `u_diag_evaldist_s0` | 0.411 / 0.417 / **0.590** | 0.305 / 0.304 / 0.363 | 0.197 / 0.202 / 0.244 | **L0** |

This is the case §A3C.2 was written for. `u_diag_evaldist_s0`'s apparent
movement — decor 0.590 on the primary cell against the replicate's
0.205 — **does not survive the load sweep**: on the informative cells it
is floor-flat. §A3.2 pre-classified this row's expected mode as L1-or-L0
and as **NOT breadth evidence**; the measurement agrees, at L0.

Per §A3C.2, L0 "does NOT fire, is NOT a null, licenses ONLY an instrument
amendment — a load-inclusive criterion — never a task change, a mix
freeze, or a U-column unlock." No U lever fired in vg3.

---

## Amendment 3 result-note correction (2026-08-17) — filed after adversarial audit

The "Amendment 3 result note" appended earlier today contains two defects.
Append-only discipline: the note's text stands as filed; these clauses
supersede it.

1. **Mis-citation.** The note says "§A3.2 pre-classified this row's
   expected mode as L1-or-L0 and as NOT breadth evidence". The clause is
   **§A3C.2**, not §A3.2. The `vg3_verdict.md` inherited this and is
   corrected there.

2. **Scope — the load sweep is a DIAGNOSTIC here, not a licensing
   route.** The note applies §A3C.2's L0 clause to two censored rows.
   Every L0 clause is written for a row that **fired R2's conjunction**,
   and in vg3 **zero rows fired** — so the clause's antecedent is vacuous
   and the sweep on a censored row is licensed by **R8b as a diagnostic**.
   The classification stands as measured (both rows L0 on both informative
   cells) and the inversion it establishes stands; what does not follow is
   any licensing consequence read off the L0 clause.

3. **The governing branch for the vg3 U wave is R8b, and it closes
   nothing.** `p8diag/u_drift.py` over the five rows: **0 released,
   2 drifting** (`u_diag_evaldist_s0` L-inf 0.144, `u_diag_mix_s0` 0.111;
   non-drifting `base_s2` 0.033, `dense` 0.012, `curr` 0.040). Per
   §A3C.2 R8b, "R8's axis closures do not fire ... A partial move closes
   no axis and licenses no task change." The note's closing sentence
   ("No U lever fired in vg3") is true and is retained; any reading of it
   as an axis closure is **not** licensed. Three R8b obligations are
   open: repeat seed of BOTH `u_diag_curr` and `u_diag_mix`; a load-sweep
   re-score of the **drifting** rows (`u_diag_mix_s0` is unswept); and a
   decomposition of the **drifting** rows (only the non-drifting
   `base_s2` has been decomposed).

4. **Rider caveat carried forward.** The Amendment 3 rider puts the L-inf
   noise floor at ~0.025 at n=256; `u_diag_mix_s0`'s 0.111 sits near the
   0.10 drift bar and should not be treated as securely drifting on one
   seed. `u_diag_evaldist_s0`'s 0.144 is clear of it. This is a reason the
   R8b repeat-seed obligation exists, not a reason to discount it.

---

## Amendment 7 (2026-08-18) — the FF one-shot RE-CUT, exercised

§A4C.1 clause 5 pre-authorizes exactly one re-cut amendment when the
curriculum arm classifies F1, "stating the new cuts and their measured
answer-exposure". The vg3 arm classified **F1 on both seeds**
(`p8diag/ff_s1end.py`: `ff_cur_s0` LEVEL 0.1406 / base 0.0078 /
RISE +0.1328; `ff_cur_s1` 0.1211 / 0.0039 / +0.1172), so this is that
amendment. **It is the only one available**: §A4C.1's rider is that if
the re-cut rows classify F1 again at their new S1-end, the arm CLOSES and
there is no second re-cut. Filed before the rows are launched.

### A7.1 The new cuts

`ff_stage_breaks` moves from **[20000, 28000]** to **[28000, 36000]**.
Everything else is unchanged: same recipe (`ffcur`), same two gptrope
seeds (0 and 1), same 48k cap, same lr, same gate cadence, same frozen
eval pools.

**Measured answer-exposure** at the aligned lane's 15.2 supervised
answers/step (`results/p8/bench/ff_severing_survival.txt`):

| | S1 end | S1 exposure | S2 window | endpoint-law window |
|---|---|---|---|---|
| vg3 (filed) | 20 000 | ~304k answers | 8 000 steps | 20 000 steps |
| re-cut (this) | 28 000 | **~426k answers** | 8 000 steps | 12 000 steps |

### A7.2 Why longer S1 specifically, and the risk it takes

Both rows were F1 **via the RISE clause, with LEVEL BELOW the query-blind
envelope** (0.1406 and 0.1211 against QB 0.1797). The S1 surface was
rising and had not yet cleared query-blind when S1 ended. The single
minimal change consistent with that observation is to give S1 more time
at `flips_hi=1` before the ramp — hence +8 000 steps, +40% exposure.

The cost is stated rather than hidden: the endpoint-law window shrinks
from 20 000 to 12 000 steps. If the arm needs a long tail at the binding
D8 law to consolidate, this re-cut trades that away. That is a real risk
and it is the reason only one re-cut is authorized — a second would be
schedule-fitting.

### A7.3 Reading order, fixed before the rows exist

- **Both rows F0 at the new S1-end** ⇒ the curriculum lever behaves as
  intended at the new schedule; read on per §A4C.1 clause 4.
- **Either row F1 again** ⇒ **the arm CLOSES** (§A4C.1's rider, binding).
  FF then inherits U's diagnosis per clause 6, and no third schedule is
  filed.
- **Either row F2** ⇒ read per §A4C.1's F2 clause; not re-cut again.
- **A criterion pass at 0.9** remains subject to the standing FF
  instrument defect (§A4C2.1): the bar sits inside its own audited
  bounded family (lookback-w8 0.9062, window-x256 0.9141, strictly
  bounded ceiling window-x287 0.9727, all on gate cell 983), so a pass
  triggers an INSTRUMENT amendment raising the bar above the measured
  bounded ceiling — not a family-calibrated verdict and not an 8B unlock.
- **The F1 prose trap carries forward**: F1 reached via RISE with LEVEL
  below QB does NOT license §A4C.1's "a keyed circuit exists" reading.
  Any re-cut row classified F1 is reported with its LEVEL against QB.

---

## Amendment 8 (2026-08-18) — H1-form gains its third state, with entry conditions met

Amendment 6 introduced CONTROL-INVERTED CALIBRATION as a *description* of
an outcome the H1 rule could not classify. It withheld the comparative
claim on an explicitly quantitative ground: "the cross-arm evidence is
weak **by seed count** ... Adding control seeds is the cheap way to
strengthen the comparison; it is NOT run here, and until it is,
§A6.3(a) stands." That condition is now discharged. This amendment
promotes the state from description to a **defined state of the H1 rule
with entry conditions**, and records that PAR has entered it.

**This is an amendment to what H1 MEANS, not a lowering of its bar.**

### A8.1 Why the original rule no longer classifies this case

H1's justification is an implication:

> control does not solve the task ⇒ the task or instrument may be
> malformed ⇒ withhold the architecture claim.

The middle term is **empirical**, and it has now accumulated independent
counter-evidence in PAR specifically:

1. BDH exhibits first passage in **3/4** seeds by the fixed 48k horizon.
2. The passing checkpoint survives a **64× re-score** (n=16 384/cell):
   `gate_par` 0.9544 [0.9512, 0.9575], Bonferroni lower bound 0.9506.
3. The committed bounded-readout family reaches only **0.5005** on those
   same episodes — near chance for the pair-min statistic.
4. The residual error is **structured and characterisable** (747 errors,
   all flipping to `odd`, 735 of them the `first_pos == 0` population at
   k=16 only), not evaluation noise.
5. **0/6** identically-configured controls exhibit first passage. Verified
   config-identical: all six agree on every logged key — model, mult,
   norm, data, curriculum, k_hi, running_frac, stage breaks, cap, lr,
   lr_horizon, batch, block, gate cadence, gate n, recipe — differing
   only in seed.
6. **Both** pre-registered control remedies are exhausted at 0/2 each:
   Arm-A double-the-warm (R5) and Arm-B `running_frac` 0.75 (R4).
7. Arm-B leaves the **identical** LOW / constant-even phenotype
   (G = 0.5273 on every RP row at both 0.5 and 0.75), i.e. more of the
   diagnosed-deficient supervision moves the control no distance at all.

A rule that continues to read (5) purely as "the assay may be invalid",
after (1)-(4) and (6)-(7), would contain the architecture question inside
its own premise. If architecture A repeatedly enters a computational
regime and architecture B repeatedly does not, B's failure cannot
indefinitely be treated *solely* as evidence about the assay. It is also
the phenomenon under investigation.

### A8.2 The three states, defined

> **CONTROL-VALID.** Both arms establish task accessibility. Ordinary
> comparison; the pre-registered reading order governs unchanged.
>
> **CONTROL-UNRESOLVED.** The control fails and there is insufficient
> independent evidence that the experimental arm performs the intended
> computation. **The architecture claim is blocked.** This is H1's
> original state and remains the default.
>
> **CONTROL-INVERTED.** ALL of: (a) the experimental arm clears the
> task's own criterion; (b) it clears the shortcut/ceiling audit on the
> same episodes; (c) it replicates across seeds at a pre-registered
> budget; (d) the control fails repeatedly under **verified matched**
> conditions; (e) every pre-registered control remedy is exhausted; and
> (f) a **pre-specified** arm comparison supports a difference. In this
> state, control failure is no longer grounds for discarding the result —
> **it becomes part of the result.**

### A8.3 PAR's entry, clause by clause

| clause | evidence | met |
|---|---|---|
| (a) criterion | 3/4 seeds first-passage by 48k; all three criterion-stopped early | ✔ |
| (b) shortcut audit | committed family max 0.5005 vs 0.9544, same episodes, n=16 384/cell | ✔ |
| (c) replication | pre-registered seed budget (Amendment 6 §A6.6), 4 seeds run | ✔ |
| (d) matched control | 0/6, config-identical on every logged key but seed | ✔ |
| (e) remedies exhausted | Arm-A 0/2, Arm-B 0/2 — both filed levers | ✔ |
| (f) pre-specified comparison | see §A8.4 | ✔ |

### A8.4 The comparison was pre-specified, and git proves it

The exact arithmetic was committed **before any row ran**.
`p8ops/specs/vg4_levers.json` at `f145341` (2026-08-17 17:56:04 -0700)
states verbatim: *"adding a failing BDH seed would WEAKEN the permutation
test, controls strengthen it monotonically: 3/4 vs 0/5 gives p=0.048, vs
0/6 gives p=0.033"*. Every vg4 row's header records a **later** git sha
(`c49b8cd`, `02de8bc`). This was not a stopping rule discovered by
watching a p-value: the remedy was named in Amendment 6, the count was
fixed in a committed spec, all four rows were launched, all four were
observed, and the completed comparison gives the pre-computed value.

**Result.** One-sided exact (Fisher / hypergeometric, conditioning on the
margins): C(4,3)·C(6,0)/C(10,3) = 4/120 = **0.0333**.

### A8.5 The licensed claim, and the four it does NOT license

> **Licensed.** Under a fixed 48k training horizon and an identical
> k-curriculum, the BDH arm exhibited first passage through the
> pre-registered PAR acquisition criterion in **3 of 4** seeds versus
> **0 of 6** matched controls; the one-sided exact comparison gives
> **p = 0.0333**. Two pre-registered control-remediation strategies each
> failed in 0/2 seeds.

Not licensed, and each is a distinct over-reach:

1. **"BDH can count and transformers cannot."** No. The claim is about
   basin *accessibility* under one recipe, not representational capacity.
2. **"BDH is generally better at PAR."** No. One scale, one horizon, one
   curriculum, one k-range.
3. **"The transformer architecture fundamentally cannot solve this."**
   No — see §A8.6. Exhausting the *filed* remedies is not exhausting the
   remedy space.
4. **"The smaller model won, so the architecture is more efficient."**
   The parameter counts (6 588 928 vs 9 762 816) are a fact and they do
   run against the pilot. But parameters are not the only capacity
   measure here: BDH carries a per-head Hebbian state (N = 4096 at
   mult-32) that is exercised at inference and has no parameter-count
   analogue in the control. "32% fewer parameters" is true; "32% less
   working capacity" is **not** established and must not be implied.

### A8.6 The honest limit on (e)

Arm-A and Arm-B were designed against *diagnosed* mechanisms — case (i)
"never left the floor" ⇒ more warm; arm-level LOW ⇒ more running
supervision. Their failure means those diagnoses were wrong, or the
remedies were too weak, or the control's obstacle is not of that kind.
**It does not establish that no remedy exists.** CONTROL-INVERTED asserts
that the pre-registered remedy set is spent, which is what makes the
comparison readable — not that the control is incapable. Any future
control remedy that fires **exits** this state and returns PAR to
CONTROL-VALID, with the comparative claim withdrawn.

### A8.7 What still does not change

- **C-iii remains failed, on both clauses**: 0.75 < 0.80, and the
  k-curriculum is definitionally a per-capability hand-designed
  curriculum, so even 4/4 could not pass it. Nothing here rescues it.
- The **8B PAR column stays BLOCKED**. CONTROL-INVERTED licenses a
  comparative *observation*, not a capability cell.
- The §A6.5 narrowed counting claim propagates unchanged: within the
  trained range k ≤ 16, whole-body integration across the 384-token body,
  exactly, except at k=16 with a marker at the first body position;
  collapsing to constant-even beyond k ≥ 23.
- The **provenance limit stands**: the k-curriculum was selected from a
  BDH observation, and no comparably-tailored control-favourable recipe
  was ever designed. This is the strongest live objection to the
  comparison and it is not answered by seed count.

---

## Amendment 9 (2026-08-18) — Amendment 8's entry is WITHDRAWN; clause (e) was not met

Filed within hours of Amendment 8, after adversarial review falsified one
of its own entry conditions. **PAR has NOT entered CONTROL-INVERTED
CALIBRATION.** Amendment 8's three-state structure (§A8.2) stands as a
definition; its §A8.3 claim that PAR met all six conditions does not.

### A9.1 The finding: clause (e) is false

§A5.7 R4(i) reads, verbatim and un-superseded:

> **(i)** no seed leaves the {3,4} floor by it=6000 ⇒ **double the warm**
> (0–12000, ramp 12000–24000) — and see R5, which pre-classifies this
> case; **if a doubled warm also never moves {3,4}, PAR at body 384 is
> miscalibrated for ~30M and the shrink-the-task axis of R3 is invoked.**

Both Arm-A rows are case (i) under the binding §A5C2.2 statistic
(M34 = max over the run of min(k3, k4); case (i) iff M34 < 0.60):

| row | M34 | MED34 | case |
|---|---|---|---|
| `par_warm2_s0` | 0.4023 | 0.0000 | **(i) never left the floor** |
| `par_warm2_s1` | 0.0469 | 0.0000 | **(i) never left the floor** |

The doubled warm also never moved {3,4}. **R3's shrink-the-task axis is
therefore invoked — a pre-registered, named, unrun lever** (k_hi 16 → 8,
cells {3,4,7,8}). §A5C2.2 supersedes R4's *case list*, not the
second-iteration consequence attached to it, and §A5C.3's R4(i) says
"Unchanged from filed R4(i)"; under §A5C2.5 ("an unnamed clause binds as
filed") the continuation binds.

**Consequently false, and hereby withdrawn**: §A8.2 clause (e) as applied
to PAR; the §A8.3 (e) row; §A8.6's "the pre-registered remedy set is
spent"; and in `results/p8/vg4_verdict.md`, §2's "this exhausts the
pre-registered remedy set" and §5's "Every pre-registered lever across all
three families is now spent."

Compounding it: R5 pre-priced Arm-A as under-powered **before it ran**
(§A5.3: warm ≈72k supervised answers, doubled ≈145k, against the ≈286k
first-movement precedent), and §A5C2.9 **L6** confirms R5 still governs
these rows. Amendment 8 §A8.6 listed "the remedies were too weak" as one
of three live possibilities; the pre-registration had already named it the
expected one.

### A9.2 §A8.1's argument was circular at the load-bearing joint

§A8.1 quoted a sentence attributed to Amendment 6 — *"the cross-arm
evidence is weak by seed count … Adding control seeds is the cheap way to
strengthen the comparison"* — as the condition Amendment 8 discharged.
**That sentence is not in this pre-registration.** It is
`results/p8/par_seed_rate.md:93`, a *results* document committed at
`c49b8cd`, long after Amendment 6 (`6f3e6c6`).

Amendment 6's stated reason for withholding the comparative claim is
§A6.4: *"It is precisely why (a) stays unlicensed: a recipe chosen from
one architecture's partial signal is not a neutral instrument for
comparing architectures."* Amendment 8 §A8.7 then concedes that limit is
untouched by seed count. So Amendment 8 discharged a condition a results
document named, credited it to the pre-registration, treated it as the
only barrier, and conceded the real barrier still stood. Additionally,
"until X, (a) stands" does not entail "once X, (a) falls".

On independence: §A8.1 items 1–4 are genuinely independent of the control,
but they establish task feasibility and criterion reachability — exactly
§A6.3(i)–(iii), which Amendment 6 **already granted and already ruled
insufficient for (a)**. Item 5 is the control failure itself (a
malformed-instrument account predicts 0/6 as well as 0/1; replication buys
reliability, not discrimination). Item 6 is read the opposite way by
R4(i)/R5, per §A9.1. Item 7 is Arm-B, which runs a **different train law**
(`par_curriculum=False, par_running_frac=0.75`) from the comparison's
control arm.

### A9.3 The licensed sentence must carry its provenance clause

§A6.4 binds: *"Any future write-up that omits this clause is misreporting
the result."* §A8.5's licensed sentence omitted it. Superseded; the
licensed sentence is now:

> Under a fixed 48k training horizon and an identical k-curriculum —
> **a curriculum selected from a BDH observation, with no
> comparably-tailored control-favourable recipe ever designed or
> searched for** — the BDH arm exhibited first passage through the
> pre-registered PAR acquisition criterion in **3 of 4** seeds versus
> **0 of 6** matched controls; the one-sided exact comparison gives
> **p = 0.0333**. Two pre-registered control-remediation strategies each
> failed in 0/2 seeds, **and a third (R4(i)'s shrink-the-task axis) is
> named by the pre-registration and has not been run.**

A **fifth** over-reach joins §A8.5's four: *that the comparison is between
two architectures rather than between an architecture and a recipe chosen
to suit it.* "Identical k-curriculum" and "matched controls" read as
fairness guarantees; the curriculum is identical **and** BDH-derived.

### A9.4 Two further corrections

- **§A6.1's last sentence is superseded by name.** It reads "The capacity
  confound runs in the direction unfavourable to the pilot, so **it cannot
  explain the result**", which contradicts §A8.5 item 4. §A8.5 item 4 is
  correct and §A6.1's sentence is withdrawn: fewer parameters does not
  establish less working capacity, because BDH's per-head Hebbian state
  has no parameter-count analogue.
- **Only the arithmetic was pre-specified, not the decision rule.** The
  `f145341` spec commits the control count, the no-added-BDH-seed rule and
  p at the assumed outcome. It commits **no α, no outcome→conclusion
  mapping, and no branch for a control that passes** (3/4 vs 1/6 gives
  p = 0.1190; the spec is silent). CONTROL-INVERTED's six entry conditions
  were authored at `c5e5d47`, after every row ran. "Not a p-value found by
  adding controls until one appeared" remains true and defensible; "the
  decision rule was pre-specified" is **not** claimed and must not be
  inferred.

### A9.5 What PAR's state actually is

PAR remains in **CONTROL-INVERTED CALIBRATION as Amendment 6 defined it**
— a description of an unclassified outcome, not Amendment 8's promoted
state with entry conditions. What vg4 added is real and worth stating
plainly:

- a **much better replicated control null** (0/6, config-identical);
- a **stronger within-arm result** (3/4 first passage, re-scored at 64×);
- a pre-specified exact comparison at **p = 0.0333**;
- two exhausted remedies **and a third named, unrun** one.

The 8B PAR column stays BLOCKED. The comparative claim stays unlicensed —
now for the reason Amendment 6 actually gave (§A6.4 provenance), not for
the seed-count reason Amendment 8 mistakenly discharged.

---

## Amendment 10 (2026-08-18) — which sentence PAR may state today

Amendment 9 withdrew PAR's entry to the promoted state but repaired the
*entrant's* licensed sentence (§A9.3) without saying what PAR — now
outside that state — may assert. That gap is closed here, and it matters
in both directions: left open it invites either quoting a sentence
belonging to a state PAR is not in, or falling back to a sentence written
for evidence PAR has since exceeded.

### A10.1 Two sentences, two scopes

- **§A9.3's form is the repaired §A8.5 licensed sentence.** It binds any
  future entrant to CONTROL-INVERTED (§A8.2's definition survives
  Amendment 9). It is **not** available to PAR today.
- **PAR today falls back to §A6.3's licensed sentence** — which is
  **stale**, because it was written for the vg3 evidence.

### A10.2 §A6.3's sentence is updated for the current evidence

§A6.3 reads "the matched transformer controls reproducibly failed where
**the smaller BDH pilot** succeeded", and §A6.3(c) bars "any rate
statement, **where the arm is n=1**", with §A6.5 obligation 2 requiring
the n=1 marking wherever it appears. **The arm is no longer n=1.** It is
n=4 with 3 first passages, against a control arm of n=6 with none. (c)'s
antecedent therefore no longer holds and its rate bar does not apply;
`par_seed_rate.md` already reports 3/4 with Wilson [0.301, 0.954], and
§A6.5 obligation 2's marking obligation is discharged by stating n
explicitly rather than by suppressing the rate.

**The sentence PAR may state today**, replacing §A6.3's for all current
write-ups:

> Under a fixed 48k training horizon and an identical k-curriculum — a
> curriculum **selected from a BDH observation**, with no
> comparably-tailored control-favourable recipe ever designed or searched
> for — 3 of 4 BDH initialisations exhibited first passage through the
> pre-registered PAR acquisition criterion (Wilson 95% [0.301, 0.954]),
> against 0 of 6 config-identical transformer controls; the one-sided
> exact comparison gives p = 0.0333. Two pre-registered control remedies
> failed at 0/2 each and a third, R4(i)'s shrink-the-task axis, is named
> by the pre-registration and has **not been run**. The comparative
> capability claim remains **unlicensed** (§A6.4 provenance), the 8B PAR
> column remains **BLOCKED**, and C-iii remains failed on both clauses.

### A10.3 What does not change

§A8.5's over-reach list — now five with §A9.3's addition — applies to
this sentence unchanged, in particular that it compares an architecture
against **a recipe chosen to suit that architecture**, not two
architectures against each other. §A6.4's provenance clause is inside the
sentence rather than beside it, which is the point of both repairs.

### A10.4 Open, and deliberately not fixed here

**§A8.6's exit clause is incoherent** and is filed rather than repaired:
it returns a family to CONTROL-VALID while claiming the comparative claim
is withdrawn, but §A8.2 defines CONTROL-VALID as the state that *licenses*
ordinary comparison; and "fires" is undefined (one pass in twenty? a 1/2
split?). This is a live defect in a **standing** rule — §A6.6 makes the
state available to U and FF on the same terms — so the next family to
attempt entry inherits it. It is not moot merely because PAR's entry was
withdrawn. Any entry attempt must repair it first.
