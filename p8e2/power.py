"""8E.2 power lane: was the M3/M7 endpoint REACHABLE at the pre-registered
set sizes, and does the intervention that produced every headline zero
actually reach the readout?

Added by the 2026-08-16 correction pass, AFTER the battery ran and after
the record was first committed.  It is UNREGISTERED by construction and
is labelled as such everywhere it is reported: it changes no
pre-registered bar and scores no pre-registered clause.  It measures what
those bars were able to detect.

**P1 - POSITIVE CONTROL for `causal.with_rows('zero')`.**  Every headline
negative in this battery (`abl_m*`, `tp_m*`, `rand*`, `shuf_abl`,
`paper_abl`, `absent_abl`) is produced by that one function, and the
committed self-tests checked only that it clears rows *in the state*,
never that clearing rows moves the *readout*.  A silently inert
intervention would have produced exactly the committed table.  The
positive control drives the same call, on the same states, up to the
whole level, where EM must move; the m at which it first moves is
reported with every zero.

**P2 - REACHABILITY.**  Rank the level's addresses by an oracle that is
handed the answer -- the share of the *probed fact's own* read
contribution each address carries -- then ablate the top m and measure
Delta / Ceiling as a function of m.  Where the oracle curve sits below a
bar, no selection procedure of that set size could have cleared it, and a
negative at that size is a statement about how distributed the binding's
read mass is, not about the addresses a search nominated.

Caveat carried with every number this module produces: the oracles are
**privileged-information upper-bound ESTIMATES, not combinatorial
suprema**.  They use per-episode quantities no discovery procedure can
see (the probed fact's own write set; the actual probe query at l*), and
they rank addresses independently rather than searching subsets, so a
cleverer set of the same size is not excluded -- only a set found by
ranking on any statistic weaker than the truth.
"""

from __future__ import annotations

import numpy as np
import torch


# --------------------------------------------------------------- oracles
@torch.no_grad()
def fact_contrib(q_last, dS_fact):
    """Per-address contribution of the PROBED FACT's writes to the level's
    state read at the last probe token: contrib[h, n, :] = q[h, n] *
    dS_fact[h, n, :].  Summing over n gives the fact's whole contribution
    to the read, which is the object `delfact_l` (the Ceiling) removes."""
    return q_last.unsqueeze(-1) * dS_fact


@torch.no_grad()
def fact_oracle_scores(contrib):
    """Oracle ranking signal: ||contrib[h, n, :]||, i.e. how much of the
    probed fact's own read contribution address (h, n) carries.  This is
    the ordering a perfect concept-discovery procedure would nominate."""
    return contrib.norm(dim=-1).reshape(-1)


@torch.no_grad()
def read_oracle_scores(q_last, S_lvl):
    """Ranking signal for the most damaging ablation of the level's TOTAL
    state read: |q[h, n]| * ||S[h, n, :]||.  Reported alongside the fact
    oracle because it separates 'the set removes a lot of read mass' from
    'the set removes the fact'."""
    return (q_last.abs() * S_lvl.norm(dim=-1)).reshape(-1)


@torch.no_grad()
def units_to_hn(units, N):
    u = torch.as_tensor(units, dtype=torch.long)
    return u // N, u % N


@torch.no_grad()
def captured_share(contrib, hh, nn):
    """Fraction (in L2 of the summed read vector) of the probed fact's read
    contribution carried by the addresses (hh, nn)."""
    tot = contrib.sum(dim=1)
    sel = torch.zeros_like(contrib)
    sel[hh, nn] = contrib[hh, nn]
    d = float(tot.norm())
    return float(sel.sum(dim=1).norm() / d) if d > 0 else float("nan")


@torch.no_grad()
def removed_read_share(q_last, S_lvl, hh, nn):
    """Fraction (in L2) of the level's whole state read removed by zeroing
    the rows (hh, nn)."""
    full = torch.einsum("hn,hnd->hd", q_last, S_lvl)
    sel = torch.zeros_like(q_last)
    sel[hh, nn] = q_last[hh, nn]
    part = torch.einsum("hn,hnd->hd", sel, S_lvl)
    d = float(full.norm())
    return float(part.norm() / d) if d > 0 else float("nan")


# ------------------------------------------------------------- readings
def crossing(ms, ratios, frac):
    """Smallest m on the measured grid whose Delta/Ceiling ratio reaches
    `frac`.  Returns None when the grid never reaches it (report as
    '> max m', never as an extrapolation)."""
    for m, r in zip(ms, ratios):
        if r is not None and not np.isnan(r) and r >= frac:
            return int(m)
    return None


def ratio_curve(em_ctrl, em_abl_by_m, em_delfact, ms):
    """Delta/Ceiling as a function of m, with Delta and Ceiling measured
    against the SAME reference condition (see the record: at these set
    sizes the N3 control and noop differ by <= 0.001, and the power lane
    uses noop so that the reference stays fixed as m grows to the whole
    level, where a permutation control is no longer a small perturbation)."""
    ceil = em_ctrl - em_delfact
    out = []
    for m in ms:
        d = em_ctrl - em_abl_by_m[m]
        out.append(float(d / ceil) if ceil > 0 else float("nan"))
    return float(ceil), out
