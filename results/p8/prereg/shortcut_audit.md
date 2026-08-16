# P8 shortcut audit — referee pass over the T1/T2/T3 task instruments, and the fix pass

**Date**: 2026-08-16 · **Audited state**: commit `a2178c9` (T3 binding
prereg) · **Status**: audit record (SH-A1) plus the fix-pass ledger. The
binding changes live as append-only amendments in `gate_families.md`,
`task_designs.md`, `pre_launch_obligations.md`, `tasks_t1_decisions.md`
and in code at this commit; this file is the audit trail the SH-A1
finding asked for. All referee probes ran read-only on CPU against
`a2178c9`; the fix agent independently re-verified every actionable claim
before changing anything (probe script:
`verify_findings.py`, session scratchpad; measured numbers below are the
fix agent's reproduction and match the referee's exactly).

## 1. Holes found (both fixed before any affected arm existed)

- **SH-U1 (BLOCKER, fixed)**: the mix stopping conjunction
  (`gate_k4 AND gate_u_latest`) was satisfiable by the query-blind
  chain-tracking readout "emit the last value of the most-repeated key":
  latest **1.000**, decor **1.000**, retain **0.000** on all six plain U
  eval cells (898/899/900/901/908/918; 898 splits 129/127/83). The R2
  decor cell kills emit-latest (decor 0.000 everywhere) but not chain
  tracking. Query-blind solutions were the realized SGD attractor twice
  in P7 (F1/F2, query_blind_rate ~1.0 at EM ~0.99). Fix:
  `gate_u_retain` added to the mix conjunction
  (`p7/gates.py::criterion_keys`; `gate_families.md` amendment;
  regression test in `test_gates.py::test_criterion`).
- **SH-U2 (MAJOR, fixed)**: both committed straddle cells (948/951, K=2)
  were positionally trivial — the D7 restate was deterministically the
  FINAL fact (256/256 in both cells), so emit-latest scored 1.000 on
  straddle-retain, emit-second-latest 1.000 on straddle-latest, and the
  key-conditional 2-fact-lookback rule 1.000 on every split (vs 0.606 /
  0.293 retain on plain cells 898/901). Fix: D7′ (K=2 forced
  post-restate same-pairing write of the non-probed key) + the
  w-fact-lookback ceiling rider (`task_designs.md` amendment items 2–3).
  Post-fix at 948/951: emit-latest 0.000 both kinds, emit-second-latest
  0.000, 2-fact-lookback 0.000 on straddle-latest; the straddle-retain
  2-fact ceiling remains 1.000 **by construction** and is handled by the
  ceiling clause, stated openly. Plain pools byte-identical pre/post
  (sha256 equal over all six plain cells).
- **SH-P1 (MINOR, fixed)**: the PAR {0,1} curve pair is solved at
  pair-min **1.000** by marker-presence / band-count-parity readouts
  (exact by construction) which the committed positional-readout ceiling
  family omitted (its max there ≈ 0.59). Both readouts are dead at every
  other committed pair (presence 0.000; band-parity 0.332–0.508;
  constants 0.000; ep_len constant 390) so no false overall pass was
  possible. Fix: ceiling family extended, {0,1} marked
  presence-confounded (`task_designs.md` amendment item 4).

## 2. SH-A1 — audit pass-record (informational; referee's evidence, spot-re-verified)

All other tasked shortcut probes are killed by the committed
generators/cells; the held-out and single-probe disciplines hold at 5k
scale. Referee's measured record, quoted for the trail:

- **U**: emit-latest decor split = 0.000 exactly on all six plain cells
  (R2 kill verified); `gate_u_latest` under emit-latest = 0.357 at frozen
  seed 898 (splits 129/127/83, re-verified); train-distribution recency
  attractor P(answer == latest value) = 0.415.
- **FF** (cells 980/983/989, n=256): query-blind last-command EM
  0.484/0.297/0.195, constant-`<unset>` 0.418/0.309/0.324, query-blind
  last-SET 0.266/0.180/0.059 — all dead; key-aware bounded lookback needs
  w ≈ 256 of a ~300–340-token episode to clear 0.9 (w=128 → 0.633 at the
  R=6 gate cell; dist med 130, p90 266, max 340) — the R2
  randomized-distance defense holds at every window materially smaller
  than the episode; P(stream-final cmd is probed register) =
  0.336/0.207/0.074 ≈ 1/R.
- **PAR**: ep_len exactly constant at 390 (length-parity degenerate as
  designed, re-verified); R15-named predictors dead on the train
  distribution (2000-fit/2000-test, k ~ U{0..16}): last-pos classifier
  0.523, first-pos classifier 0.535 (corr(k, first_pos) = −0.628 carries
  no parity), bounded counting needs the full 384-token body (w=288 →
  0.587, w=384 → 1.000); corr(k, last_pos) = −0.013.
- **Held-out discipline (R6)**: 0 violations over 5000 U train episodes
  (every pairing: full superseded chain + distractors) and 0 over 5000 FF
  train episodes (all SET pairs); all pairings held out across 8 U + 6 FF
  eval cells at n=128.
- **Single-probe invariant (F3.1/R3)**: sum(mask)==1 and mask[-2]==1 in
  5000/5000 rows for each of `u_train_row`, `ff_train_packed`, `par_row`;
  0 unanswered probe templates or probe-leak tokens in 2000 U + 2000 FF
  train contexts (no F2 elimination surface).

## 3. Process findings (PR1–PR4, all closed or recorded this date)

- **PR1**: umix/ffmix wiring blocker enumerated as four touchpoints
  (`validity_gates.json` `_blockers`, obligations ledger);
  `criterion_keys` raises fail-closed on unknown recipes and pre-wires
  the §5 umix/ffmix conjunctions; `build_model` pins vocab 581 for
  umix/ffmix. Streamer/argparse/logged-key wiring remains with the
  trainer micro-package.
- **PR2**: divergence-ledger check of the mix conjunction vs P8_DESIGN
  §2.8 ("Stopping rules see every task in the mixture") — the landed
  FF-absent conjunction is the ratified, pre-registered divergence
  (task_designs.md §6.1 governs; an FF term would censor every B0/B2 run
  at cap by design). Both quotes checked; **stands, no action**; the
  T3-or-later design-review sign-off on §6.1 remains the open formality.
  Numeric bars re-verified: 0.9 / twice-consecutive / +2k, n=256, seed
  base 777.
- **PR3**: battery/eval scoring package (incl. P8_DESIGN §4's R13
  realized-distance per-cell reporting, which had no owner) opened as an
  obligations row.
- **PR4**: `tasks_t1_decisions.md` stale draft header corrected by
  append-only supersession amendment.

Amendments (append-only) below this line.
