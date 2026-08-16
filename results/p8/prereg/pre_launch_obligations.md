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
