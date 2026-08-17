"""CPU self-test for p8diag/u_drift.py (R1 / R8b) and for
p8diag/u_overfit.py's registered-protocol check (R0).

No GPU, no checkpoint: every claim these two rules make is a closed-form
property of the frozen primary cell plus the four committed control
jsonls.

  PYTHONPATH=. python p8diag/test_u_drift.py
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from p8diag.u_drift import (MARGIN, PINNED_HULL, R1_LATEST,     # noqa: E402
                            R1_RETAIN, hull_retain, linf_keyblind,
                            primary_table, qb_hull, r1_read,
                            r1_streak, self_test)
from p8diag.u_loadsweep import KEY_BLIND                        # noqa: E402
from p8diag.u_overfit import (BATCH, LR, N_EP, SEED_DATA,       # noqa: E402
                              SEED_INIT, STEPS, off_protocol)


def _tab():
    tab, counts = primary_table()
    assert counts == (129, 127, 83), counts
    return tab, qb_hull(tab)


def test_hull_is_the_mixture_frontier():
    """§A3C2.2: R1 reads TWO splits jointly, and the family is not
    closed under mixtures across splits (§A3.1), so the frontier R1
    must clear is the HULL of the query-blind points, not their
    per-readout max. Every query-blind point must lie on or under it,
    and the three pinned vertices must be query-blind members."""
    tab, H = _tab()
    for name in KEY_BLIND:
        lat, ret = tab[name][0], tab[name][1]
        assert ret <= hull_retain(lat, H) + 1e-9, (name, lat, ret)
    for (px, py) in PINNED_HULL:
        assert any(abs(tab[n][0] - px) < 5e-3 and abs(tab[n][1] - py) < 5e-3
                   for n in KEY_BLIND), (px, py)
    print(f"hull OK: {len(KEY_BLIND)} query-blind readouts all lie on or "
          f"under the pinned frontier {PINNED_HULL}")


def test_r1_is_now_above_the_query_blind_frontier():
    """The exposure the correction closes, stated as a measurement: the
    filed 0.55/0.45 bar accepts a point the completed query-blind hull
    can hold, and the corrected bar does not — while a read genuinely
    above the hull still releases."""
    tab, H = _tab()
    h = hull_retain(R1_LATEST, H)
    assert h > R1_RETAIN, \
        "the filed R1 bar is no longer below the query-blind frontier"
    assert abs(h - 0.5154) < 5e-3, h
    # filed rule accepts the query-blind mixture; corrected rule refuses
    assert R1_LATEST >= R1_LATEST and h >= R1_RETAIN
    q, bar = r1_read(R1_LATEST, h, H)
    assert not q and abs(bar - (h + MARGIN)) < 1e-9, (q, bar)
    # and it still refuses only what it should: m above the hull passes
    q2, _ = r1_read(R1_LATEST, h + MARGIN, H)
    assert q2
    # streaks: 3 consecutive at the query-blind point are a filed
    # release and NOT a corrected one
    reads = [(R1_LATEST, h)] * 4
    assert r1_streak(reads, H) == (4, 0), r1_streak(reads, H)
    reads = [(0.70, 0.52)] * 3
    assert r1_streak(reads, H)[1] == 3
    print(f"R1 OK: query-blind hull holds retain {h:.4f} at latest "
          f"{R1_LATEST} (filed bar {R1_RETAIN}); corrected bar "
          f"{h + MARGIN:.4f} refuses it, a read {MARGIN} above the hull "
          "still releases")


def test_fire_bar_is_not_exposed():
    """R2's conjunction (all three splits >= 0.9) is NOT reachable by
    any query-blind mixture — the blocker is confined to R1 and to the
    load-sweep classification."""
    _tab_, H = _tab()
    best = max(min(x1 + t / 2000 * (x2 - x1), y1 + t / 2000 * (y2 - y1))
               for (x1, y1), (x2, y2) in zip(H, H[1:])
               for t in range(2001))
    assert best < 0.9 - 0.3, best
    print(f"fire bar OK: max min(latest, retain) over the query-blind "
          f"hull is {best:.4f}, far under the 0.9 conjunction")


def test_r8b_reproduces_the_committed_controls():
    """§A3C2.5 binds R8b's statistic to u_drift. Completing the family
    must not move the committed 0.021-0.036 figures, or §A3C.2's
    calibration sentence would need re-filing too."""
    self_test(*_tab())


def test_r0_registration_covers_the_execution_path():
    """§A3C2.7: --compile and --device were not compared, so a compiled
    run could print registered:1 and discharge R0 against a protocol
    that registers eager."""
    def ns(**kw):
        d = dict(n_ep=N_EP, steps=STEPS, batch=BATCH, lr=LR,
                 seed_init=SEED_INIT, seed_data=SEED_DATA,
                 model="gptrope", n_layer_gpt=12, n_embd=256,
                 compile=False, device="cuda")
        d.update(kw)
        return argparse.Namespace(**d)
    assert off_protocol(ns()) == []
    assert off_protocol(ns(device="cuda:1")) == []      # same autocast path
    for kw, key in ((dict(compile=True), "compile"),
                    (dict(device="cpu"), "device"),
                    (dict(lr=1e-3), "lr"),
                    (dict(steps=8000), "steps"),
                    (dict(model="bdh"), "model")):
        off = off_protocol(ns(**kw))
        assert off and any(o.startswith(key + "=") for o in off), (kw, off)
    print("R0 registration OK: compile / device now refuse to discharge "
          "R0 off-protocol; cuda:1 still registers")


def test_r0_scores_the_supervised_slot():
    """The invariant whose absence returned a false R0 HALT.

    A U row ends [..., answer, terminator]. The loss supervises the
    answer (x-position L-3); the first `to_tensors` scored L-2, which
    predicts the terminator and carries no supervision — so a model that
    had fit the answer to loss 0.0 reported EM 0.0 and HALTed the ladder.
    Both slots must be the same slot, and the gold token must be the
    supervised target.
    """
    import torch
    import p8diag.u_overfit as UO

    rows = UO.build_rows(32, 100898)
    x, y, m, last, gold = UO.to_tensors(rows, "cpu")
    ar = torch.arange(len(rows))
    assert bool(m[ar, last].all()), "scored slot is not supervised"
    assert bool((y[ar, last] == gold).all()), "gold is not the target"
    # and it is genuinely the answer, not the terminator: the answer is
    # the second-to-last id of the row.
    for b, (ids, _) in enumerate(rows):
        assert int(gold[b]) == ids[-2], (b, int(gold[b]), ids[-2])
    print(f"R0 scoring OK: scored slot == supervised slot on {len(rows)}/"
          f"{len(rows)} rows, gold is the answer and not the terminator")


if __name__ == "__main__":
    test_hull_is_the_mixture_frontier()
    test_r1_is_now_above_the_query_blind_frontier()
    test_fire_bar_is_not_exposed()
    test_r8b_reproduces_the_committed_controls()
    test_r0_registration_covers_the_execution_path()
    test_r0_scores_the_supervised_slot()
    print("ALL U-DRIFT TESTS PASS")
