# P8 pre-registration: task-family gates + criterion conjunction (package T2)

**Date**: 2026-08-16 · **Code**: `p7/gates.py` (gate_u/gate_ff/gate_par +
Criterion), `p7/train.py` (--recipe mix / --data par wiring), `p7/test_gates.py`
(extended), branch `fable-phase8` · **Status**: landed before any mixture/PAR
training run. Closes `pre_launch_obligations.md` row 3 (gate_u/gate_ff/gate_par
on the fast-lane template) and the T1 trainer-wiring open issue (--recipe mix,
--data par, vocab 581, MixedStreamer exact resume).

## Family gates (P8_DESIGN §2.8/O3)

All three families run on the `GateRunner` fixed-pad-512 compiled template —
same dtype rule as REC (**bf16 phase-wide default, `--gate-fp32` = the
compiled-fp32 fallback**; `gate_dtype.md` pins the families to this template
and its freeze clause: gate numerics never change mid-phase). Eval pools come
from the T1 generators (`p7/data_tasks.py`), held-out pairing discipline over
every pairing class (R6). Episodes encode under VocabV3.1; V3 ids are
identical, so REC gates are untouched.

**Fixed eval seeds by family** — the 777+offset convention (REC keeps the P7
`777+K` verbatim; all pools are prefix-stable in n, so a changed `--gate-n`
stays episode-comparable on the shared prefix):

| family | seed formula | gate cell | realized seed |
|---|---|---|---|
| REC | 777 + K | K ∈ {1, 4}, hardest stage | 778 / 781 |
| U | 777 + 100 + 10·K + R | K=2, R=1 (R5 primary), decor_frac 0.5 | 898 |
| FF | 777 + 200 + R | R=6 (hardest trained load, D8) | 983 |
| PAR | 777 + 300 + k | k ∈ adjacent-parity pairs of k_hi (16 → 7, 8, 15, 16) | 1084..1093 |

**Logged keys** (every `--gate-every`, all families present in the run's
mixture, regardless of which drive the criterion — O3):

- `gate_u_latest` / `gate_u_retain` — the rev_theory T4 endpoint split, on
  the realized `probe_kind` metadata (at the frozen seed and n=256: 129
  latest / 127 retain).
- `gate_u_decor` — the recency-decorrelated cell as its own key (rev_residue
  R2): latest-probe episodes with realized `post_writes ≥ 1` ("emit the most
  recent value in context" is wrong on every episode of this cell). 83/256
  at the frozen seed; the cell is split on realized metadata, half of the
  pool force-posts (`decor_frac=0.5` ≥ the R2 1/3 floor).
- `gate_ff` — EM at R=6, the hardest trained register load (train draws
  R ~ U{3..6}, D8). Logged, **not criterion-driving** (below).
- `gate_par_k{7,8,15,16}` + `gate_par` = min over the cells — the M11 curve
  criterion restricted to the trained range (T22: never a single point).
  The cell set is **adjacent-parity pairs at half and full trained load**
  ({k_hi/2−1, k_hi/2, k_hi−1, k_hi}); both parities are always present, so
  a parity-constant readout is capped at min EM = 0 and a coarse count
  estimate must resolve k to ±1. This replaced a first-draft quartile set
  (4, 8, 12, 16 — all even) after the T2 PAR smoke measured a 119-step
  constant-"even" checkpoint at EM 1.000 on every even cell and 0.000 on
  every odd cell: the even-only set would have fired the criterion on a
  parity-blind model (the R15/R2 shortcut class, caught pre-launch;
  record in `results/p8/bench/smoke_t2_mix.txt`). `--par-unary` gates on
  the run's own unary-reference distribution.

## Criterion (the pre-registered conjunction, §2.8/O3)

Encoded in `p7/gates.py::criterion_keys` / `Criterion`; **every non-bytes run
header carries the full criterion config** (keys, bar, consec, consolidate,
cap, gate_n, gate_every, gate_dtype, seed base, cells) so the stopping rule
in force is machine-readable per run.

| run family | conjunction (all ≥ 0.9, twice consecutively → +2k consolidation) |
|---|---|
| episodes, recipe f1/f2/f3 | `gate_k4` (P7 verbatim — unchanged) |
| episodes, recipe mix (REC+U+FF) | `gate_k4` AND `gate_u_latest` |
| data par | `gate_par` (= min over the train-k curve cells) |
| data bytes | none (trains to cap — 8z_configs.md, unchanged) |

FF is logged every gate but does not gate stopping: §4's matrix predicts B0
(and B2) fail multi-FF *architecturally*, so an FF term would make the
baseline arms' stopping rule unsatisfiable by design and censor every such
run at cap; FF capability is scored from the logged curves and checkpoint
eval sweeps (register count is the load axis, T10), not from the stopping
rule. `gate_u_latest` is the criterion's U term (the T4 primary endpoint at
the R5 capacity-matched cell); `gate_u_retain`/`gate_u_decor` are endpoint/
audit keys with their own bars in §4, not stopping terms.

**Cap default re-verified**: `--cap` now defaults to **48000** (§A3: 48k
single cosine is the phase-wide protocol); `--lr-horizon 0` keeps the cosine
denominator = cap, so the default run is exactly the §A3 protocol. The
criterion may consolidate past-cap only up to the `while it < cap` bound
(unchanged P7 semantics); `censored=` in the final line reports cap-outs.

## Trainer wiring (T1 open issues closed)

- `--recipe mix`: T1's `MixedStreamer` (frozen draws REC .375 / U .1875 /
  FF .1875 / LM .25; U rows episode-aligned; F3 `set_stage` curriculum on
  REC only, D5). `--data par`: `ParStreamer` (PAR .75 / LM .25, all aligned;
  `--par-k-hi` default 16, `--par-unary`). Both build the model at
  `vocab_size = V31.size` (581, R24); default recipes/data untouched
  (harness byte-identity green).
- Guards: `--recipe mix` requires `--data episodes`; `--trunc` refused with
  mix/par (silently-inert flag); block ≥ 512 for aligned rows; inert
  `--k-hi`/`--recipe` warned in par mode (the bytes-mode precedent).
- **Exact resume**: mix stream state additionally saves `u_queue` + `counts`
  (the data_tasks NOTE); par saves its rng. `par_k_hi`/`par_unary` join
  CRITICAL_ARGS. Verified: `test_gates.py::test_mix_full_resume` — resumed
  run == uninterrupted run, param diff 0.0e0.

## Measurement (this session, RTX 4090, driver 580.178.04)

- `p7/test_gates.py` (all pass, GPU under lock): fp32 fast lane == the
  sequential no-pad eager reference with **0/64 argmax flips per family per
  model** (bdh-tiny + ropegpt-tiny at vocab 581, compiled), split EMs
  recomputed independently from episode metadata; P7 REC equality tests
  unchanged (0/256 flips on trained checkpoints); speed smoke 3.83x
  (unchanged); criterion unit tests (conjunction, streak reset, par min,
  resume-carried consec).
- `p7/test_harness.py`: ALL HARNESS TESTS PASS after the trainer change;
  `p7/test_tasks.py` + `p7/test_train_bytes.py` green (REC byte-identity
  golden hashes intact).
- 300-step mixture smoke (4090, under lock): all gate keys present every
  gate record, loss decreases, no NaN — committed at
  `results/p8/bench/smoke_t2_mix.txt` with a 120-step PAR smoke.

Family gate cost at n=256 (bf16 lane): U ≈ 1×, FF ≈ 1×, PAR ≈ 4× a single
REC gate's episode count; a mix-run gate step ≈ 2× the P7 pair (four 256-
episode families vs two), well inside the §A1 fast-lane budget.

Amendments (append-only) below this line.

---
**2026-08-16 (shortcut-hunt fix pass — SH-U1, BLOCKER).** The mix stopping
conjunction is now **`gate_k4` AND `gate_u_latest` AND `gate_u_retain`**
(`p7/gates.py::criterion_keys`); the criterion-table row and the
"`gate_u_retain`/`gate_u_decor` are … not stopping terms" clause above are
superseded for `gate_u_retain`. Reason (measured on the frozen n=256
pools, re-verified independently by the fix agent): the query-blind
chain-tracking readout "emit the last value of the most-repeated key"
scores `gate_u_latest` **1.000** AND `gate_u_decor` **1.000** on every
plain U eval cell (seeds 898/899/900/901/908/918; splits at 898 reproduce
129/127/83) and `gate_u_retain` **0.000** — so the T2 conjunction was
satisfiable by the cheapest query-blind family (the twice-realized P7 SGD
attractor, P7 F1/F2). The R2 decor cell kills emit-latest (decor split
0.000 at every plain cell) but not chain tracking; only the retain split
kills it. `gate_u_retain` was already computed and logged every gate, so
the change costs nothing at runtime, and no mix arm has launched (the
umix/ffmix wiring is still unlanded), so no realized run is affected.
`gate_u_decor` remains an endpoint/audit key for mix (it separates
emit-latest, not chain tracking; §4 battery bars unchanged). The umix
conjunction is unchanged (already latest AND retain AND decor).
Regression test: `test_gates.py::test_criterion` feeds the chain-tracking
gate signature (latest/decor 1.0, retain 0.0) and asserts the mix
criterion never fires on it.

Additionally (PR1, fail-closed hardening): `criterion_keys` now RAISES on
unknown recipe values instead of silently defaulting to `("gate_k4",)`,
and carries the task_designs.md §5 umix/ffmix conjunctions (pinned by
tests) — argparse still rejects those recipes until the trainer
micro-package lands, so this is pre-wiring, not wiring.
