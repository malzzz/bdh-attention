"""Write ledger: record every rank-1 write (k_t, v_t) into S, per level.

S is linear in its writes (S = sum_t k_t^T v_t per head), so any
counterfactual state is exact arithmetic over ledger entries. Identity
requirement: the reconstructed S must equal the forward's state to fp32
tolerance before any surgical number is reported (P7_DESIGN §5).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from p7.modeling import BDH, BDHState, rope as rope_fn


@torch.no_grad()
def run_with_ledger(model: BDH, ids: torch.Tensor, pos0: int = 0):
    """Mirror of BDH.forward for B=1 that records per-level:
      K[level]: [nh, T, N]  rotated codes (the write/read keys)
      V[level]: [T, D]      the value stream entering that level
    Returns (logits, state, ledger)."""
    cfg = model.config
    B, T = ids.shape
    assert B == 1
    state = BDHState(cfg.n_layer)
    x_seq = model.ln(model.embed(ids))
    r_phases = (torch.arange(pos0, pos0 + T, device=ids.device)
                .view(1, 1, -1, 1).to(model.freqs.dtype) * model.freqs)
    ledger = {"K": [], "V": []}
    for level in range(cfg.n_layer):
        x_latent = torch.einsum("btd,hdn->bhtn", x_seq, model.encoder)
        x_sparse = F.relu(x_latent)
        QR = rope_fn(r_phases, x_sparse.to(torch.float32)).to(x_sparse.dtype) \
            if cfg.rope else x_sparse
        ledger["K"].append(QR[0].to(torch.float32).clone())
        ledger["V"].append(x_seq[0].to(torch.float32).clone())
        Vv = x_seq.unsqueeze(1).expand(-1, cfg.n_head, -1, -1).contiguous()
        yKV = model.ln(model.attend(QR, Vv, level, state))
        y_sparse = F.relu(yKV @ model.encoder_v)
        xy = x_sparse * y_sparse
        y = model.ln(xy.transpose(1, 2).reshape(B, 1, T, cfg.n_head * model.N)
                     @ model.decoder)
        x_seq = model.ln(x_seq + y.squeeze(1))
    return model.lm_head(x_seq), state, ledger


@torch.no_grad()
def state_from_ledger(ledger, level: int, token_idx=None):
    """S' = sum over chosen tokens of k_t^T v_t; also returns z'."""
    K = ledger["K"][level]            # [nh, T, N]
    Vs = ledger["V"][level]           # [T, D]
    nh, T, N = K.shape
    if token_idx is None:
        token_idx = list(range(T))
    sel = torch.tensor(token_idx, device=K.device)
    k = K[:, sel, :]                  # [nh, m, N]
    v = Vs[sel, :]                    # [m, D]
    S = torch.einsum("hmn,md->hnd", k, v)
    z = k.sum(dim=1)                  # [nh, N]
    return S, z


@torch.no_grad()
def ledger_identity_check(model: BDH, ids: torch.Tensor) -> float:
    """Max relative error between forward state and ledger reconstruction."""
    _, state, ledger = run_with_ledger(model, ids)
    worst = 0.0
    for lv in range(model.config.n_layer):
        S_rec, z_rec = state_from_ledger(ledger, lv)
        S_ref = state.S[lv][0]
        err = (S_rec - S_ref).abs().max() / S_ref.abs().max().clamp_min(1e-9)
        worst = max(worst, float(err))
        if state.z[lv] is not None:
            errz = ((z_rec - state.z[lv][0]).abs().max()
                    / state.z[lv][0].abs().max().clamp_min(1e-9))
            worst = max(worst, float(errz))
    return worst
