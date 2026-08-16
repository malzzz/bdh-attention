# P8 pre-launch obligations ledger — items with no landed owner

2026-08-16, referee fix pass. Three pre-registration / DO-NOW obligations
have no owner among the six landed Days-0–2 packages. None gates the
8Z/8D.1 launches (they need no delta code and mix only REC); **all must
land before their named triggers**. Recorded so the DO-NOW ledger has no
orphan rows when week-2 work is tasked — assignment itself is Mallory's
call.

| obligation | source | must land before | proposed owner |
|---|---|---|---|
| Delta T20 reassociation + per-level grad-ckpt in the **production** delta level (today the measured 1.29× / 2.44 GB exist only as bench scripts under `results/p8/bench/`) | perf_review §3 item 4 (DO NOW), §5 item 2 | any B1 arm launch (week 2) | B1/B3 kernel package |
| `--require-compile` fatal on delta/gated arms (today `p7/train.py` falls back to eager with a print — eager doubles the delta footprint) | P8_DESIGN §2.7/O12 | any delta/gated arm launch | B1/B3 kernel package |
| `gate_u`/`gate_ff`/`gate_par` families on the `p7/gates.py` fast-lane template (stopping rules must see every task in the mixture) | P8_DESIGN §2.8/O3; gate_dtype.md pins their dtype | task-validity gates / any mixed-task arm (Days 2–7) | task-generator package |

Related but already owned elsewhere: episode-aligned batching for PAR/U
(task-generator package, per loss_mask.md §4); delta dtype / combined /
2-proc co-residency benches (queue-gap items, perf_review §5 bench-first
queue).

Amendments (append-only) below this line.

---
**2026-08-16 (package T2).** Row 3 is **landed**: `gate_u`/`gate_ff`/
`gate_par` on the `p7/gates.py` fast-lane template, plus the O3 criterion
conjunction (`criterion_keys`/`Criterion`) wired into `p7/train.py` behind
`--recipe mix` / `--data par`, criterion config stamped in every non-bytes
run header, `--cap` default 48000 per §A3. Pre-registration + measurement:
`results/p8/prereg/gate_families.md`, `results/p8/bench/smoke_t2_mix.txt`
(the PAR smoke caught and fixed an even-only gate-cell shortcut before any
PAR arm). Rows 1–2 (delta production kernel, `--require-compile`) remain
open with the B1/B3 kernel package.

---
**2026-08-16 (package T3).** Task-generator obligations closed and bound;
the pre-8B remainder restated so this ledger stays the single list.

*Closed*:

- Task generators + gate families are DONE and now **binding**: T1
  `28b9af0` (U/FF/PAR generators, VocabV3.1, mixture/aligned streamers),
  T2 `6ffb98f` (gate_u/gate_ff/gate_par + criterion conjunction — row 3
  above). The binding pre-registration is
  `results/p8/prereg/task_designs.md` (this commit): D1–D11 adopted
  verbatim, eval cells/bars/seeds, criterion table, §A3 protocol,
  divergence ledger. `tasks_t1_decisions.md` is superseded as draft.
- Validity-gate spec committed: `p8ops/specs/validity_gates.json` —
  gptrope × {umix, ffmix, par} × 2 init seeds + 3 bdh-B0 1-seed `_pilot`
  rows (recipe sanity, no matrix membership); 9 runs / 455 min, LPT
  makespan 155 min at 3 workers (ideal 151.7), 90 at 6; verdict rule and
  PAR trained-range exception in task_designs.md §8.

*New rows (no landed owner)*:

| obligation | source | must land before | proposed owner |
|---|---|---|---|
| `--recipe umix` / `--recipe ffmix` single-family validity mixtures (U .75 / LM .25, FF .75 / LM .25; semantics + criterion conjunctions bound in task_designs.md §3/§5 — MixedStreamer/ParStreamer generalize directly) | P8_DESIGN §2.1 + §9 run table; task_designs.md §6.7 | `validity_gates.json` is manifested (its umix/ffmix rows fail argparse today) | trainer micro-package |
| `capacity.py` load curve at the U write burden, committed | rev_residue R5 / P8_DESIGN §4 | any U-training arm launches | eval/battery package |
| provisional-bar calibrations frozen by amendment: U read-space projection ratio (one P7 ckpt + first gptrope validity ckpt), PAR state-parity probe (first acquired PAR ckpt) | task_designs.md §4.1/§4.3; M12 | their cells are scored | eval/battery package |

*Restated, unchanged owners (rows 1–2 above + §2/§0 brackets)*:

1. B1/B3 production kernel: T20 reassociation + per-level grad-ckpt in
   the production delta level. D1's delta dtype-policy bench is executed
   and committed (`ff89817`): the dtype policy (bf16 matmuls, fp32 solve,
   fp32 S-chunk accumulator) is a **null lever (~1%)** — bf16 autocast
   already runs the recurrence exactly that way (probe-verified; no bf16
   CUDA solve exists) — so no separate dtype lever ships with the kernel;
   planning constants: B1 1.97× (T20+policy 91.4 ms), non-exclusive
   T20+policy+ckpt 2.69× @ 2.40 GB; B3's only admissible production form
   is the fp64-validated recurrence in `results/p8/bench/bench_gla.py`
   (§A1). Trigger unchanged: any B1/B3 arm launch.
2. `--require-compile` fatal on delta/gated arms. Trigger unchanged.
3. B0 anti-write certificate (rev_theory T8) before any 8B launch, built
   on the bdh-investigation mirror only **after** the R14 mirror
   equivalence gate vs `p7/modeling.py` (both norms, RoPE on, stated
   tolerance, output committed). Owner: certificate harness package.
4. mult-128 B0 U capacity-control arm scheduled with the 8B wave (R5).

*Trigger discipline*: the validity gates RUN and score before any BDH
mixture/PAR arm is interpreted (§2.1); the §4 mixture numbers freeze at
validity-gate close (task_designs.md §3).

---
**2026-08-16 (shortcut-hunt fix pass).** Audit record:
`results/p8/prereg/shortcut_audit.md`; binding changes in the
`gate_families.md` and `task_designs.md` amendments of this date (mix
criterion now `gate_k4` AND `gate_u_latest` AND `gate_u_retain` — SH-U1
BLOCKER; straddle D7′ generator fix — SH-U2 MAJOR; PAR ceiling family
extended — SH-P1).

*umix/ffmix row sharpened (PR1)*: the wiring blocker has FOUR load-bearing
touchpoints, not argparse alone. (1) `gates.criterion_keys` umix/ffmix
conjunctions — **landed this commit**, plus a fail-closed raise on unknown
recipes (previously any unknown recipe silently defaulted to
`("gate_k4",)`, which would have gated a umix run on REC EM it never
trains and censored it at cap); (2) `train.py::build_model` vocab-581
selection for umix/ffmix — **landed this commit** (previously umix would
have built at V3 size 573 without crashing, violating the task_designs.md
§3 vocab pin); (3) the gate-block logged-key set (train.py's non-mix
episodes branch logs REC keys today; §5 binds umix → u keys only, ffmix →
`gate_ff` only); (4) family-pure streamer wiring + `stream_state`/resume
coverage + argparse choices + mode guards. (3)+(4) remain with the trainer
micro-package; `validity_gates.json` `_blockers` now enumerates all four.
Tests pin (1) (`test_gates.py::test_criterion`); the micro-package must add
tests pinning the realized vocab and logged-key set on real umix/ffmix runs.

*New row (PR3 — the eval battery had no owner anywhere)*:

| obligation | source | must land before | proposed owner |
|---|---|---|---|
| battery/eval scoring package for the task_designs.md §4 cells: per-cell endpoints incl. the **R13 realized-distance distributions** (per-episode `dist`/`ep_len` metadata already exposed by the T1 generators), query-blind probe swaps, leak keys vs control, isolation/position riders, PAR pair-min curve + positional-readout ceiling (as amended: + marker-presence, band-count parity) + single-marker-flip counterfactual, U straddle w-fact-lookback ceiling (SH-U2 rider) | P8_DESIGN §4 (R13 bullet); task_designs.md §4 + fix-pass amendment | any 8B U/FF/PAR cell is scored | eval/battery package |

---
**2026-08-16 (package K3 — certificate harness).** Restated row 3 is
**discharged**: the R14 mirror equivalence gate ran first and PASSED
(worst rel 2.1e-6 vs `p7/modeling.py`, both norms, RoPE on, trained
checkpoints included, 0 argmax flips; `results/p8/certs/gate_mirror.json`),
then the B0 anti-write certificate (rev_theory T8) **PASSED with a
measured boundary** (flip +0.653 / mass-war control +0.364 / 98.5%
state-space cancellation; fixed-gain anti-write bounded at old-mass ≤ 2,
chain R ≤ 2), and the B1a flip-flop certificate PASSED (battery 1.00
all-correct; s≡0 ablation 0.30, final-RESET registers 0.099). Binding
pre-registration: `results/p8/prereg/certificates.md` — including the
§4 rule that the anti-write probe must first detect the certificate's
constructed anti-write (positive control) before its trained-checkpoint
verdicts are interpreted, and that the production delta kernel (rows 1–2,
still open) must be equivalence-tested against
`p7/certs/mirror_ext.MirrorBDH._delta_read` (the fp64 reference form).

---
**2026-08-16 (K-fix pass — referee findings F4/F5 + rows 1–2 closure).**
Rows 1–2 (the original table rows, restated as rows 1–2 in the T3
amendment) are **discharged**, hash-pinned per the ledger's own closure
precedent (T1 `28b9af0`, T2 `6ffb98f`):

- **Row 1 — delta/gated production kernels: DISCHARGED.** B1 landed at
  `92cdf16` (kernel_b1.md + `kernel_b1_bench.txt`: T20 reassociation +
  per-level `--erase-ckpt` in the production level; fp64 trained-key
  gate ≤1.14e-6). B3 landed at `12a629c` + `ea85921` (kernel_b3.md +
  `kernel_b3_bench.txt`: the bench_gla.py-form fold — the §A1 "only
  admissible production form" clause has its landed owner; O10
  acceptance 6.4e-6/8.7e-6). The K1-referee BLOCKER on the launch path
  (xcheck_b1_report.md finding 1: the benign-saturation device-side
  assert, "fix before any B1 arm launches") is **fixed at `1478640`** —
  host-side realized-max mechanism on both kernels, contract test
  `p7/test_erase_invariant.py` tracked and 5/5 on CUDA, kernel_b1.md /
  kernel_b3.md Amendment 1 — so the row's launch condition is met as
  amended, not merely as landed.
- **Row 2 — `--require-compile` fatal on delta/gated arms: DISCHARGED**
  at `92cdf16` (erase) + `ea85921` (gated): forced on, fullgraph, no
  eager path (`p7/train.py` guard block), now pinned by BOTH
  `test_gated_flags` and (new at `1478640`, finding F7)
  `test_erase_flags`; parse-only contract re-verified live this pass
  (`"require_compile": 1` + the forced-on NOTE for both arms).
- The certificates.md rider on rows 1–2 (production kernel vs
  `MirrorBDH._delta_read`, finding F3) is discharged at `1478640`
  (`test_production_vs_mirror_delta`, worst rel 3.4e-07 ≤ 1e-4;
  certificates.md amendment of this date).

*Hash addendum (finding F5)*: the package-K3 row-3 closure paragraph
above cites its result files but no commits; it is hereby pinned:
mirror equivalence gate `b64cf2a`, B0 anti-write + B1a flip-flop
certificates `4e0e55f`, binding certificates.md + ledger row `5a7ae15`.

*Ledger note*: no open rows remain from the original three-row table.
Still-open rows from later amendments (trainer micro-package touchpoints
(3)+(4), capacity curve, provisional-bar calibrations, eval/battery
package, mult-128 U capacity-control arm) are unchanged by this pass.
