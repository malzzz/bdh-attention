"""Phase 10 — parity-balanced eval battery (mixed parity).

E1/E1b's par pool (k ∈ {2,4,8,16}) is ALL EVEN — a parity-constant
readout can exploit it (E1b audit: e1b_forced_choice.md §par). The
campaign's own training gate already solved this with adjacent-parity
pairs (p7/gates.py::par_gate_ks — both parities present, constant
readout scores ≤ chance by construction). The P10 battery carries that
design into the cross-model eval pool: cells {3,4,7,8,15,16}, equal n
per cell, so always-even and always-odd both score exactly 0.5.

Episodes come from the FROZEN generator (p7.data_tasks.make_par_episode
via par_eval_episodes) — same grammar, same bodies; only the k cells
and seeds differ from E1's selection. Seeds sit at 777 + 2000 + k,
clear of every committed pool range (REC 778-781, U ≤ 951, FF 977-989,
PAR 1077-1141, PAR_RUN 1177, FF_S1 1677+).
"""

from __future__ import annotations

from p7.data_tasks import par_eval_episodes

P10_PAR_SEED_BASE = 777 + 2000
P10_PAR_CELLS = (3, 4, 7, 8, 15, 16)


def build_par_battery(n_per_cell: int) -> list[dict]:
    """Balanced mixed-parity pool: n_per_cell episodes per k cell."""
    eps = []
    for k in P10_PAR_CELLS:
        eps.extend(par_eval_episodes(P10_PAR_SEED_BASE + k, k, n_per_cell))
    return eps


def battery_balance_check(eps: list[dict]) -> dict:
    even = sum(1 for e in eps if e["k"] % 2 == 0)
    odd = len(eps) - even
    ans_ok = all(e["answer"] == ("even" if e["k"] % 2 == 0 else "odd")
                 for e in eps)
    return {"n": len(eps), "even_k": even, "odd_k": odd,
            "answer_matches_parity": ans_ok,
            "cells": sorted({e["k"] for e in eps})}
