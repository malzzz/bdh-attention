"""8E.2 discovery side: activation capture, purity accumulators, the N4
max-statistic label-shuffled null, and CMU harvest.

Pre-registration: results/p8/prereg/battery_8e2.md §6.4 (selectivity
statistics), §6.5 (two-pass computation), §9 N4/N9.

p7 is imported read-only.  Nothing here writes to results/p7/.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from p7.modeling import BDH, BDHState, rope as rope_fn
from p7.data import V
from p8e2.corpora import (C_TOTAL, C_INTERNAL, C_NOT_PROBED, FAMILIES, OFF,
                          N_FAM, episode_labels, ctx_mask)

import os
DEV = os.environ.get("P8E2_DEV", "cuda")

# family -> (offset, n_declared, n_denominator) ; the IS_PROBED_FACT
# denominator carries the internal complement concept (corpora.py).
FAM_SPEC = []
for _n, _c in FAMILIES:
    if _n == "IS_PROBED_FACT":
        FAM_SPEC.append((_n, OFF[_n], _c, [OFF[_n], C_NOT_PROBED]))
    else:
        FAM_SPEC.append((_n, OFF[_n], _c, list(range(OFF[_n], OFF[_n] + _c))))


# ------------------------------------------------------------- capture
@torch.no_grad()
def level_sparse(model: BDH, ids: torch.Tensor, level: int) -> torch.Tensor:
    """x_sparse^{(level)} [nh, T, N] for one sequence (B=1), pos0=0.

    Exactly the pre-RoPE nonnegative code p7/battery.py::census measures
    and p7/ledger.py rotates into the write key (§6.1).
    """
    cfg = model.config
    assert ids.shape[0] == 1
    T = ids.shape[1]
    x_seq = model.ln(model.embed(ids))
    r_phases = (torch.arange(0, T, device=ids.device).view(1, 1, -1, 1)
                .to(model.freqs.dtype) * model.freqs)
    st = BDHState(cfg.n_layer)
    for lv in range(cfg.n_layer):
        x_latent = torch.einsum("btd,hdn->bhtn", x_seq, model.encoder)
        x_sparse = F.relu(x_latent)
        if lv == level:
            return x_sparse[0]
        QR = rope_fn(r_phases, x_sparse.to(torch.float32)).to(x_sparse.dtype) \
            if cfg.rope else x_sparse
        Vv = x_seq.unsqueeze(1).expand(-1, cfg.n_head, -1, -1).contiguous()
        yKV = model.ln(model.attend(QR, Vv, lv, st))
        y_sparse = F.relu(yKV @ model.encoder_v)
        xy = x_sparse * y_sparse
        y = model.ln(xy.transpose(1, 2)
                     .reshape(1, 1, T, cfg.n_head * model.N) @ model.decoder)
        x_seq = model.ln(x_seq + y.squeeze(1))
    raise ValueError(level)


def corpus_arrays(eps):
    """Flatten a labelled episode list into token-level arrays."""
    labs, ctx, ids, ep_id = [], [], [], []
    for i, ep in enumerate(eps):
        labs.extend(episode_labels(ep))
        ctx.extend(ctx_mask(ep))
        ids.append(V.enc(ep["toks"]))
        ep_id.extend([i] * len(ep["toks"]))
    return (np.asarray(labs, dtype=np.int32), np.asarray(ctx, dtype=bool),
            ids, np.asarray(ep_id, dtype=np.int32))


@torch.no_grad()
def collect_level(model, id_lists, level, out=None):
    """[T_total, nh*N] fp16 CPU matrix of x_sparse at `level`."""
    U = model.config.n_head * model.N
    T_tot = sum(len(x) for x in id_lists)
    if out is None:
        out = torch.empty((T_tot, U), dtype=torch.float16)
    p = 0
    for ids in id_lists:
        t = torch.tensor([ids], device=DEV)
        xs = level_sparse(model, t, level)            # [nh, T, N]
        n = len(ids)
        out[p:p + n] = xs.permute(1, 0, 2).reshape(n, U).to(torch.float16).cpu()
        p += n
    assert p == T_tot
    return out


# ------------------------------------------------------- accumulation
def onehot_block(lab_blk: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[T_blk, C_INTERNAL] float32 one-hot from int32 [T_blk, N_FAM]."""
    T = lab_blk.shape[0]
    L = torch.zeros((T, C_INTERNAL), device=lab_blk.device, dtype=torch.float32)
    L.scatter_(1, lab_blk.clamp_min(0).long(), valid.to(torch.float32))
    return L


def mass_matrix(A_cpu, lab, keep, blk=8192, dev=DEV):
    """M[c, u] = sum over kept tokens carrying label c of a_u(t)."""
    T, U = A_cpu.shape
    M = torch.zeros((C_INTERNAL, U), device=dev, dtype=torch.float32)
    for s in range(0, T, blk):
        e = min(T, s + blk)
        a = A_cpu[s:e].to(dev).float()
        lb = torch.from_numpy(lab[s:e]).to(dev)
        vd = (lb >= 0) & torch.from_numpy(keep[s:e]).to(dev).unsqueeze(1)
        L = onehot_block(lb, vd)
        M += L.t() @ a
        del a, L
    return M


def concept_counts(lab, keep):
    cnt = np.zeros(C_INTERNAL, dtype=np.float64)
    m = keep[:, None] & (lab >= 0)
    for f in range(N_FAM):
        v = lab[m[:, f], f]
        if v.size:
            cnt += np.bincount(v, minlength=C_INTERNAL)
    return cnt


def balanced_purity(M: torch.Tensor, cnt: torch.Tensor, eps=1e-12):
    """Concept-balanced purity (§6.4 / N9), per family.

    w[c,u] = M[c,u]/n_c ; pi[c,u] = w[c,u] / sum_{c' in family} w[c',u].
    Every concept carries equal weight mass, so a unit with no preference
    sits at 1/|family| -- 1/62 for KEY, the prereg's V-2 chance level.
    """
    w = M / cnt.clamp_min(1.0).unsqueeze(1)
    w = w * (cnt > 0).float().unsqueeze(1)
    pi = torch.zeros_like(w)
    for _name, o, n, den_ids in FAM_SPEC:
        den = w[den_ids].sum(0, keepdim=True)
        pi[o:o + n] = w[o:o + n] / den.clamp_min(eps)
    return pi


def family_moments(A_cpu, lab, keep, blk=8192, dev=DEV):
    """Per (family, unit) mean/sd of a_u over the family's labelled ctx
    positions, plus the family's labelled-position count n_f.

    These are the null moments the z-statistic (below) standardises with;
    they depend only on activations and label PRESENCE, never on which
    concept a position carries, so they are shuffle-invariant.
    """
    T, U = A_cpu.shape
    nf = np.zeros(N_FAM, dtype=np.float64)
    s1 = torch.zeros((N_FAM, U), device=dev, dtype=torch.float64)
    s2 = torch.zeros((N_FAM, U), device=dev, dtype=torch.float64)
    for s in range(0, T, blk):
        e = min(T, s + blk)
        a = A_cpu[s:e].to(dev).float()
        aa = a * a
        kp = torch.from_numpy(keep[s:e]).to(dev)
        lb = torch.from_numpy(lab[s:e]).to(dev)
        for f in range(N_FAM):
            msk = ((lb[:, f] >= 0) & kp).float().unsqueeze(1)
            nf[f] += float(msk.sum())
            # elementwise, never a TF32 matmul: the variance below is a
            # difference of near-equal quantities and TF32's 10-bit
            # mantissa turns it into noise (a blow-up seen in the pilot).
            s1[f] += (a * msk).sum(0).double()
            s2[f] += (aa * msk).sum(0).double()
        del a, aa
    nfd = torch.from_numpy(nf).to(dev).clamp_min(1.0).unsqueeze(1)
    mean = (s1 / nfd)
    var = (s2 / nfd - mean * mean).clamp_min(0.0)
    return mean.float(), var.sqrt().float(), nf


def zstat(M: torch.Tensor, cnt: torch.Tensor, mean, sd, nf, eps=1e-9):
    """Standardised selectivity z(u,c) = (w_c - mean_f) / sd_null(w_c).

    w_c = M[c,u]/n_c is the balanced per-concept weight; under a label
    shuffle it is the mean of a size-n_c simple random sample without
    replacement from the family's positions, so
    sd_null = sd_f/sqrt(n_c) * sqrt((n_f-n_c)/(n_f-1)).
    Comparable across concepts of very different size -- the raw purity
    of §6.4 is not, which is why it saturates at this budget.
    """
    z = torch.zeros_like(M)
    for f, (_name, o, n, _d) in enumerate(FAM_SPEC):
        nc = cnt[o:o + n].clamp_min(1.0)
        nfv = max(float(nf[f]), 2.0)
        fac = torch.sqrt(nc) / torch.sqrt(
            torch.clamp((nfv - nc) / (nfv - 1.0), min=1e-6))
        w = M[o:o + n] / nc.unsqueeze(1)
        mu = mean[f].unsqueeze(0)
        # relative sd floor: a unit whose family activation is numerically
        # constant has an unresolvable variance, not an infinite z.
        sdf = torch.maximum(sd[f].unsqueeze(0), 1e-4 * mu) + eps
        live = (mu > 0).float()
        z[o:o + n] = ((w - mu) / sdf) * fac.unsqueeze(1) * live
        z[o:o + n] *= (cnt[o:o + n] > 0).float().unsqueeze(1)
    return z


def family_maxima(pi: torch.Tensor, elig: torch.Tensor | None = None):
    """{family: max over (declared concept, unit)} plus the global max."""
    out = {}
    g = 0.0
    for name, o, n, _d in FAM_SPEC:
        blk = pi[o:o + n]
        if elig is not None:
            blk = blk[:, elig]
        v = float(blk.max()) if blk.numel() else 0.0
        out[name] = v
        g = max(g, v)
    out["_global"] = g
    return out


# ------------------------------------------------------------ N4 null
def make_perms(n_ctx, n_shuf, seed):
    rng = np.random.default_rng(seed)
    return [rng.permutation(n_ctx) for _ in range(n_shuf)]


def null_max_stats(A_cpu, lab, keep, cnt_t, perms, batch=8, blk=8192,
                   dev=DEV, elig=None, moments=None):
    """Max-statistic label-shuffled null (§9 N4).

    One permutation moves the whole label TUPLE across ctx-eligible token
    positions, preserving every per-concept marginal frequency and the
    joint family structure exactly.  For each draw the balanced purity is
    recomputed over the ENTIRE per-level budget and the maxima recorded,
    globally and per family, both over all units and over eligible units.
    """
    T, _U = A_cpu.shape
    ctx_idx = np.nonzero(keep)[0]
    n_shuf = len(perms)
    out = {"pi_all": [], "pi_elig": [], "z_all": [], "z_elig": []}
    for s0 in range(0, n_shuf, batch):
        bs = min(batch, n_shuf - s0)
        M = torch.zeros((bs, C_INTERNAL, A_cpu.shape[1]), device=dev,
                        dtype=torch.float32)
        labs_b = []
        for j in range(bs):
            lb = np.full_like(lab, -1)
            lb[ctx_idx] = lab[ctx_idx][perms[s0 + j]]
            labs_b.append(lb)
        for s in range(0, T, blk):
            e = min(T, s + blk)
            a = A_cpu[s:e].to(dev).float()
            kp = torch.from_numpy(keep[s:e]).to(dev).unsqueeze(1)
            for j in range(bs):
                lbj = torch.from_numpy(labs_b[j][s:e]).to(dev)
                L = onehot_block(lbj, (lbj >= 0) & kp)
                M[j] += L.t() @ a
                del L, lbj
            del a, kp
        for j in range(bs):
            pi = balanced_purity(M[j], cnt_t)
            out["pi_all"].append(family_maxima(pi))
            out["pi_elig"].append(family_maxima(pi, elig))
            del pi
            if moments is not None:
                z = zstat(M[j], cnt_t, *moments)
                out["z_all"].append(family_maxima(z))
                out["z_elig"].append(family_maxima(z, elig))
                del z
        del M
        if dev == "cuda":
            torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------ AUC (a)
@torch.no_grad()
def auc_by_concept(A_cpu, lab, keep, pairs, dev=DEV, sub=60000, seed=7,
                   chunk=512):
    """AUC(a_u ; 1[c]) for a list of (unit, concept) pairs.

    One shared sub-sample of ctx positions is drawn; per-unit midranks are
    computed once on it and reused for every concept, so the cost is one
    sort per candidate unit rather than one per (unit, concept).
    """
    ctx_idx = np.nonzero(keep)[0]
    rng = np.random.default_rng(seed)
    if ctx_idx.size > sub:
        ctx_idx = np.sort(rng.choice(ctx_idx, sub, replace=False))
    n = ctx_idx.size
    units = np.array(sorted({int(u) for u, _c in pairs}), dtype=np.int64)
    upos = {int(u): i for i, u in enumerate(units)}
    Asel = A_cpu[torch.from_numpy(ctx_idx)]
    R = torch.empty((len(units), n), device=dev, dtype=torch.float32)
    for c0 in range(0, len(units), chunk):
        uu = torch.from_numpy(units[c0:c0 + chunk])
        a = Asel[:, uu].to(dev).float()
        order = a.argsort(dim=0)
        srt = torch.gather(a, 0, order)
        newg = torch.ones_like(srt, dtype=torch.bool)
        newg[1:] = srt[1:] != srt[:-1]
        gid = (torch.cumsum(newg.float(), 0) - 1).long()
        ng = int(gid.max().item()) + 1
        rr = torch.arange(n, device=dev, dtype=torch.float32) \
            .unsqueeze(1).expand_as(srt).contiguous()
        s = torch.zeros((ng, a.shape[1]), device=dev)
        c = torch.zeros((ng, a.shape[1]), device=dev)
        s.scatter_add_(0, gid, rr)
        c.scatter_add_(0, gid, torch.ones_like(rr))
        mid = torch.gather(s / c.clamp_min(1), 0, gid)
        full = torch.empty_like(a)
        full.scatter_(0, order, mid)
        R[c0:c0 + len(uu)] = full.t()
        del a, order, srt, newg, gid, rr, s, c, mid, full
    del Asel
    labsub = lab[ctx_idx]
    by_c = {}
    for u, c in pairs:
        by_c.setdefault(int(c), []).append(int(u))
    out = {}
    for c, us in by_c.items():
        pm = torch.from_numpy((labsub == c).any(axis=1).astype(np.float32)) \
            .to(dev)
        npos = float(pm.sum())
        nneg = n - npos
        if npos < 2 or nneg < 2:
            for u in us:
                out[(u, c)] = float("nan")
            continue
        idx = torch.tensor([upos[u] for u in us], device=dev)
        rs = R[idx] @ pm
        auc = ((rs + npos - npos * (npos + 1) / 2) / (npos * nneg)).cpu().numpy()
        for u, v in zip(us, auc):
            out[(u, c)] = float(np.clip(v, 0.0, 1.0))
    del R
    return out


@torch.no_grad()
def auc_units(A_cpu, keep, units, pos_mask, dev=DEV, sub=40000, seed=7,
              chunk=1024):
    """Mann-Whitney AUC(a_u ; 1[c]) over ctx positions, midranks for ties.

    Sub-samples `sub` ctx negatives (all positives kept) for tractability.
    """
    units = np.asarray(units, dtype=np.int64)
    ctx_idx = np.nonzero(keep)[0]
    pos = ctx_idx[pos_mask[ctx_idx]]
    neg = ctx_idx[~pos_mask[ctx_idx]]
    if pos.size == 0 or neg.size == 0:
        return np.zeros(len(units))
    rng = np.random.default_rng(seed)
    if neg.size > sub:
        neg = rng.choice(neg, sub, replace=False)
    sel = np.concatenate([pos, neg])
    npos, nneg = float(pos.size), float(neg.size)
    lbl_t = torch.from_numpy(
        np.concatenate([np.ones(pos.size), np.zeros(neg.size)])).to(dev).float()
    Asel = A_cpu[torch.from_numpy(sel.astype(np.int64))]        # [n_sel, U]
    out = np.zeros(len(units))
    for c0 in range(0, len(units), chunk):
        uu = torch.from_numpy(units[c0:c0 + chunk])
        a = Asel[:, uu].to(dev).float()                          # [n_sel, k]
        order = a.argsort(dim=0)
        srt = torch.gather(a, 0, order)
        newgrp = torch.ones_like(srt, dtype=torch.bool)
        newgrp[1:] = srt[1:] != srt[:-1]
        gid = (torch.cumsum(newgrp.float(), dim=0) - 1).long()
        n_g = int(gid.max().item()) + 1
        rr = torch.arange(a.shape[0], device=dev, dtype=torch.float32) \
            .unsqueeze(1).expand_as(srt).contiguous()
        sums = torch.zeros((n_g, a.shape[1]), device=dev)
        cnts = torch.zeros((n_g, a.shape[1]), device=dev)
        sums.scatter_add_(0, gid, rr)
        cnts.scatter_add_(0, gid, torch.ones_like(rr))
        mid = torch.gather(sums / cnts.clamp_min(1), 0, gid)
        full = torch.empty_like(a)
        full.scatter_(0, order, mid)
        rsum = (full * lbl_t.unsqueeze(1)).sum(0)                # 0-based
        auc = (rsum + npos - npos * (npos + 1) / 2) / (npos * nneg)
        out[c0:c0 + len(uu)] = auc.cpu().numpy()
        del a, order, srt, newgrp, gid, rr, sums, cnts, mid, full
    del Asel
    return np.clip(out, 0.0, 1.0)
