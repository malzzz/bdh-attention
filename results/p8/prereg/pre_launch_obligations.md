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
