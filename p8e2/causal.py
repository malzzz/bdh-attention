"""8E.2 causal leg: exact write-algebra interventions (§8 I1-I4) and the
depth-preserving control (§9 N3).

S is exactly linear in its writes and p7/ledger.py reconstructs it
exactly, so every condition below is arithmetic on an already-built
ledger, not an approximation.  p7 is imported read-only.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from p7.modeling import BDHState, rope as rope_fn
from p7.ledger import run_with_ledger, state_from_ledger

import os
DEV = os.environ.get("P8E2_DEV", "cuda")


# --------------------------------------------------------------- states
@torch.no_grad()
def base_state(model, ledger, T_ctx):
    st = BDHState(model.config.n_layer)
    for lv in range(model.config.n_layer):
        S, z = state_from_ledger(ledger, lv, list(range(T_ctx)))
        st.S[lv] = S.unsqueeze(0)
        st.z[lv] = z.unsqueeze(0) if model.config.norm == "denom" else None
    return st


def shallow_copy(st):
    out = BDHState(len(st.S))
    out.S = list(st.S)
    out.z = list(st.z)
    return out


@torch.no_grad()
def write_delta(ledger, lv, token_idx):
    """(dS, dz) contributed by `token_idx` at level lv."""
    K = ledger["K"][lv]
    Vs = ledger["V"][lv]
    sel = torch.as_tensor(token_idx, device=K.device, dtype=torch.long)
    k = K[:, sel, :]
    v = Vs[sel, :]
    return torch.einsum("hmn,md->hnd", k, v), k.sum(dim=1)


@torch.no_grad()
def with_rows(st, lv, hh, nn, mode, donor=None, perm_idx=None, denom=False):
    """State with the unit rows (hh[i], nn[i]) at level lv modified.

    mode: 'zero'    -- I1 synapse-row ablation
          'perm'    -- N3 depth-preserving control: the SAME rows permuted
                       across the set's addresses inside the same head,
                       so written mass and the row-norm multiset are
                       preserved exactly
          'donor'   -- I3 directed steering: rows copied from `donor`
    """
    out = shallow_copy(st)
    S = st.S[lv].clone()
    z = st.z[lv].clone() if (denom and st.z[lv] is not None) else None
    hh = torch.as_tensor(hh, device=S.device, dtype=torch.long)
    nn = torch.as_tensor(nn, device=S.device, dtype=torch.long)
    if mode == "zero":
        S[0, hh, nn, :] = 0.0
        if z is not None:
            z[0, hh, nn] = 0.0
    elif mode == "perm":
        src = torch.as_tensor(perm_idx, device=S.device, dtype=torch.long)
        vals = S[0, hh[src], nn[src], :].clone()
        S[0, hh, nn, :] = vals
        if z is not None:
            zv = z[0, hh[src], nn[src]].clone()
            z[0, hh, nn] = zv
    elif mode == "donor":
        S[0, hh, nn, :] = donor.S[lv][0, hh, nn, :]
        if z is not None:
            z[0, hh, nn] = donor.z[lv][0, hh, nn]
    else:
        raise ValueError(mode)
    out.S[lv] = S
    out.z[lv] = z if z is not None else st.z[lv]
    return out


@torch.no_grad()
def with_write_edit(st, lv, dS_sub=None, dz_sub=None, dS_add=None,
                    dz_add=None, denom=False):
    out = shallow_copy(st)
    S = st.S[lv].clone()
    if dS_sub is not None:
        S = S - dS_sub.unsqueeze(0)
    if dS_add is not None:
        S = S + dS_add.unsqueeze(0)
    out.S[lv] = S
    if denom and st.z[lv] is not None:
        z = st.z[lv].clone()
        if dz_sub is not None:
            z = z - dz_sub.unsqueeze(0)
        if dz_add is not None:
            z = z + dz_add.unsqueeze(0)
        out.z[lv] = z
    return out


# --------------------------------------------------------- probe read
@torch.no_grad()
def probe_read(model, st, probe_ids, pos0, q_zero=None, q_level=None,
               q_scale=None, capture_level=None):
    """Read the probe against `st` without persisting.  Reproduces
    model(x, state=st, write=False, pos0=pos0) exactly for T <= cfg.chunk
    (probes are <= 9 tokens), and additionally allows the READ query at
    one level to be masked while the write keys stay intact (I2).

    `capture_level=l` additionally returns the level-l READ QUERY of the
    LAST probe token, q[h, n] (shape [H, N]) -- the vector that contracts
    with S_l to produce the level's state read.  It is the ranking signal
    the power lane (p8e2/power.py) needs; the arithmetic of the forward is
    untouched, so `logits` is bit-identical with and without the capture
    (asserted in test_8e2.py::test_probe_read_capture)."""
    cfg = model.config
    ids = torch.tensor([probe_ids], device=DEV)
    T = ids.shape[1]
    assert T <= cfg.chunk
    x_seq = model.ln(model.embed(ids))
    r_phases = (torch.arange(pos0, pos0 + T, device=DEV).view(1, 1, -1, 1)
                .to(model.freqs.dtype) * model.freqs)
    tri = ~torch.tril(torch.ones(T, T, device=DEV, dtype=torch.bool),
                      diagonal=-1)
    use_den = cfg.norm == "denom"
    cap = None
    for lv in range(cfg.n_layer):
        x_latent = torch.einsum("btd,hdn->bhtn", x_seq, model.encoder)
        x_sparse = F.relu(x_latent)
        QR = rope_fn(r_phases, x_sparse.to(torch.float32)).to(x_sparse.dtype) \
            if cfg.rope else x_sparse
        Q = QR
        if q_zero is not None and lv == q_level:
            Q = QR.clone()
            if q_scale is None:
                Q[0, q_zero[0], :, q_zero[1]] = 0.0
            else:                                   # I4 activation clamp
                Q[0, q_zero[0], :, q_zero[1]] *= q_scale
        Vv = x_seq.unsqueeze(1).expand(-1, cfg.n_head, -1, -1)
        q = Q.to(torch.float32)
        k = QR.to(torch.float32)
        v = Vv.to(torch.float32)
        if capture_level is not None and lv == capture_level:
            cap = q[0, :, -1, :].clone()
        out = torch.matmul(q, st.S[lv])
        scores = torch.matmul(q, k.transpose(-1, -2)).masked_fill(tri, 0.0)
        out = out + torch.matmul(scores, v)
        if use_den:
            den = torch.matmul(q, st.z[lv].unsqueeze(-1)).squeeze(-1)
            den = den + scores.sum(-1)
            out = out / (den.unsqueeze(-1) + cfg.eps)
        yKV = model.ln(out.to(Vv.dtype))
        y_sparse = F.relu(yKV @ model.encoder_v)
        xy = x_sparse * y_sparse
        y = model.ln(xy.transpose(1, 2)
                     .reshape(1, 1, T, cfg.n_head * model.N) @ model.decoder)
        x_seq = model.ln(x_seq + y.squeeze(1))
    lg = model.lm_head(x_seq)[0, -1].float()
    return lg if capture_level is None else (lg, cap)


# ------------------------------------------------------ matched random
def within_head_perm(heads, seed):
    """N3 requires the shuffle to stay INSIDE a (level, head): a permutation
    that moved rows across heads would change each head's written mass."""
    rng = np.random.default_rng(seed)
    heads = np.asarray(heads)
    src = np.arange(len(heads))
    for h in np.unique(heads):
        w = np.nonzero(heads == h)[0]
        src[w] = w[rng.permutation(len(w))]
    return src.tolist()


def cross_addr_swap(heads, addrs, N, seed):
    """N3 AS PRE-REGISTERED: destination addresses for the m selected rows,
    drawn from the WHOLE address space of the same (level, head) rather
    than from the selected set itself.  Returns dst addrs aligned with
    `addrs`; sources and destinations are disjoint inside each head."""
    rng = np.random.default_rng(seed)
    heads = np.asarray(heads)
    addrs = np.asarray(addrs)
    dst = np.empty(len(heads), dtype=np.int64)
    for h in np.unique(heads):
        w = np.nonzero(heads == h)[0]
        src = set(int(a) for a in addrs[w])
        pool = np.array([a for a in range(N) if a not in src], dtype=np.int64)
        if len(pool) < len(w):
            raise ValueError("cross_addr_swap needs |head| > 2m")
        dst[w] = rng.choice(pool, size=len(w), replace=False)
    return dst.tolist()


@torch.no_grad()
def with_row_swap(st, lv, hh, nn, dh, dn, denom=False):
    """N3 AS PRE-REGISTERED (§9 N3): each selected row is transposed with a
    row at a DIFFERENT address of the same (level, head).  S's rows are
    permuted, so the level's written mass and its row-norm multiset are
    preserved exactly, and -- unlike the within-set permutation the
    battery actually ran -- the control is not the identity at m = 1."""
    out = shallow_copy(st)
    S = st.S[lv].clone()
    z = st.z[lv].clone() if (denom and st.z[lv] is not None) else None
    hh = torch.as_tensor(hh, device=S.device, dtype=torch.long)
    nn = torch.as_tensor(nn, device=S.device, dtype=torch.long)
    dh = torch.as_tensor(dh, device=S.device, dtype=torch.long)
    dn = torch.as_tensor(dn, device=S.device, dtype=torch.long)
    a = st.S[lv][0, hh, nn, :].clone()
    b = st.S[lv][0, dh, dn, :].clone()
    S[0, hh, nn, :] = b
    S[0, dh, dn, :] = a
    if z is not None:
        za = st.z[lv][0, hh, nn].clone()
        zb = st.z[lv][0, dh, dn].clone()
        z[0, hh, nn] = zb
        z[0, dh, dn] = za
    out.S[lv] = S
    out.z[lv] = z if z is not None else st.z[lv]
    return out


def decile_bins(x):
    q = np.quantile(x, np.linspace(0, 1, 11)[1:-1])
    return np.digitize(x, q)


def matched_random_sets(units, heads, addrs, elig_mask, bin_norm, bin_fire,
                        R, N, rng):
    """N2: R draws matching the target set's joint (head, norm-decile,
    rate-decile) histogram, drawn from eligible units at the same level."""
    key = {}
    for h, bn, bf in zip(heads, bin_norm[units], bin_fire[units]):
        key[(int(h), int(bn), int(bf))] = key.get((int(h), int(bn), int(bf)),
                                                  0) + 1
    all_u = np.nonzero(elig_mask)[0]
    ah = all_u // N
    pool, by_head = {}, {}
    for u, h in zip(all_u, ah):
        pool.setdefault((int(h), int(bin_norm[u]), int(bin_fire[u])),
                        []).append(int(u))
        by_head.setdefault(int(h), []).append(int(u))
    taken = set(int(u) for u in units)
    out, relaxed = [], 0
    for _ in range(R):
        got = []
        for (h, bn, bf), c in key.items():
            cand = [u for u in pool.get((h, bn, bf), []) if u not in taken]
            if len(cand) < c:
                relaxed += c - len(cand)
                pres = set(cand)
                extra = [u for u in by_head.get(h, [])
                         if u not in taken and u not in pres]
                rng.shuffle(extra)
                cand = cand + extra[:c - len(cand)]
            got.extend(rng.sample(cand, min(c, len(cand))))
        out.append(sorted(got))
    return out, relaxed


# ---------------------------------------------------------- statistics
def wilson(h, n):
    if n == 0:
        return (0.0, 0.0)
    p, z = h / n, 1.96
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


def boot_concept(values_by_concept, stat, n_boot=10000, seed=3, alpha=0.05):
    """Bootstrap CI CLUSTERED BY CONCEPT (§11): the concept is the unit of
    generalisation (n = 20 clusters), not the episode."""
    rng = np.random.default_rng(seed)
    keys = list(values_by_concept.keys())
    n = len(keys)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    point = stat([values_by_concept[k] for k in keys])
    draws = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[b] = stat([values_by_concept[keys[i]] for i in idx])
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)
