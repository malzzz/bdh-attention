"""P7 BDH: n1/modeling_bdh.py with the Phase-6/preflight fixes.

Changes vs n1 (each motivated in P7_DESIGN / the proposal docs):
  - forward(..., pos0=) : RoPE phases start at the true absolute position
    (root cause of the Phase-6 mis-measurement was a bare arange(T)).
  - rope flag: rope=False skips rotation entirely ("pure Hebbian" arm).
  - norm in {raw, denom} honoured from config; no silent defaults.
  - n_layers actually configurable (trainer bug: n2 hard-coded 6 and
    recorded 12); depth override at call time for eval L-sweeps.
  - optional per-level gradient checkpointing (mult=128 memory).
  - config saved/reloaded via asdict round-trip; no vars(args) lies.

Weight layout and init match n1/modeling_bdh.py exactly (continuity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass
class BDHConfig:
    n_layer: int = 6
    n_embd: int = 256
    n_head: int = 8
    mlp_internal_dim_multiplier: int = 32
    vocab_size: int = 256
    dropout: float = 0.0
    norm: str = "denom"          # raw | denom
    rope: bool = True
    chunk: int = 128
    eps: float = 1e-3
    grad_ckpt: bool = False


def get_freqs(n, theta=2 ** 16, dtype=torch.float32):
    def quantize(t, q=2):
        return (t / q).floor() * q
    return (1.0 / (theta ** (quantize(torch.arange(0, n, 1, dtype=dtype)) / n))
            / (2 * math.pi))


def rope(phases, v):
    phases = (phases % 1) * (2 * math.pi)
    cos, sin = torch.cos(phases), torch.sin(phases)
    v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
    return (v * cos) + (v_rot * sin)


def rope_cs(cos, sin, v):
    """rope() with precomputed cos/sin (identical across levels)."""
    v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
    return (v * cos) + (v_rot * sin)


class BDHState:
    """Per-level Hebbian states S [B, nh, N, D] (+ denominator z [B, nh, N])."""

    def __init__(self, n_layer: int):
        self.S: list[torch.Tensor | None] = [None] * n_layer
        self.z: list[torch.Tensor | None] = [None] * n_layer

    def clone(self) -> "BDHState":
        st = BDHState(len(self.S))
        st.S = [s.clone() if s is not None else None for s in self.S]
        st.z = [z.clone() if z is not None else None for z in self.z]
        return st

    def scale(self, gamma: float) -> None:
        for i in range(len(self.S)):
            if self.S[i] is not None:
                self.S[i] = self.S[i] * gamma
            if self.z[i] is not None:
                self.z[i] = self.z[i] * gamma


class BDH(nn.Module):
    def __init__(self, config: BDHConfig):
        super().__init__()
        assert config.norm in ("raw", "denom")
        self.config = config
        nh, D = config.n_head, config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh
        self.N = N
        self.encoder = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))
        self.encoder_v = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))
        self.decoder = nn.Parameter(torch.zeros((nh * N, D)).normal_(std=0.02))
        self.ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        self.embed = nn.Embedding(config.vocab_size, D)
        self.drop = nn.Dropout(config.dropout)
        self.lm_head = nn.Linear(D, config.vocab_size, bias=False)
        self.register_buffer(
            "freqs", get_freqs(N, dtype=torch.float32).view(1, 1, 1, N),
            persistent=False)

    # -- chunked linear attention (training / prefill) ----------------------
    def attend(self, Q: torch.Tensor, V: torch.Tensor, layer: int,
               state: BDHState | None):
        cfg = self.config
        B, nh, T, N = Q.shape
        use_denom = cfg.norm == "denom"
        S_prev = state.S[layer] if state is not None else None
        if S_prev is None:
            S_prev = torch.zeros((B, nh, N, V.shape[-1]), device=Q.device,
                                 dtype=torch.float32)
        z_prev = None
        if use_denom:
            z_prev = state.z[layer] if state is not None else None
            if z_prev is None:
                z_prev = torch.zeros((B, nh, N), device=Q.device,
                                     dtype=torch.float32)
        outs = []
        C = cfg.chunk
        for i in range(0, T, C):
            q = Q[..., i:i + C, :].to(torch.float32)
            k = q
            v = V[..., i:i + C, :].to(torch.float32)
            L = q.shape[2]
            out = torch.matmul(q, S_prev)
            scores = torch.matmul(k, k.transpose(-1, -2))
            scores = scores.masked_fill(
                ~torch.tril(torch.ones(L, L, device=Q.device, dtype=torch.bool),
                            diagonal=-1), 0.0)
            out = out + torch.matmul(scores, v)
            if use_denom:
                den = torch.matmul(q, z_prev.unsqueeze(-1)).squeeze(-1)
                den = den + scores.sum(-1)
                out = out / (den.unsqueeze(-1) + cfg.eps)
            outs.append(out)
            S_prev = S_prev + torch.matmul(k.transpose(-1, -2), v)
            if use_denom:
                z_prev = z_prev + k.sum(dim=2)
        if state is not None:
            state.S[layer] = S_prev
            if use_denom:
                state.z[layer] = z_prev
        return torch.cat(outs, dim=2).to(V.dtype)

    def _level(self, x_seq: torch.Tensor, r_phases: torch.Tensor,
               level: int, state: BDHState | None):
        # state=None here means "do not persist" — attend still accumulates
        # across chunks internally, which is all a fresh-context pass needs.
        cfg = self.config
        B, T, D = x_seq.shape
        nh = cfg.n_head
        x_latent = torch.einsum("btd,hdn->bhtn", x_seq, self.encoder)
        x_sparse = F.relu(x_latent)
        if cfg.rope:
            QR = rope(r_phases, x_sparse.to(torch.float32)).to(x_sparse.dtype)
        else:
            QR = x_sparse
        Vv = x_seq.unsqueeze(1).expand(-1, nh, -1, -1).contiguous()
        yKV = self.attend(QR, Vv, level, state)
        yKV = self.ln(yKV)
        y_sparse = F.relu(yKV @ self.encoder_v)
        xy = self.drop(x_sparse * y_sparse)
        y = self.ln(xy.transpose(1, 2).reshape(B, 1, T, nh * self.N)
                    @ self.decoder)
        return self.ln(x_seq + y.squeeze(1))

    # -- fast functional path (training / batched eval; no state object) ----
    def _level_fast(self, x_seq: torch.Tensor, cos, sin,
                    mask: torch.Tensor):
        """One level, stateless: single-chunk masked linear attention,
        broadcast values, no explicit dtype casts (autocast governs).
        Mathematically identical to _level with a fresh state."""
        cfg = self.config
        B, T, D = x_seq.shape
        nh = cfg.n_head
        x_latent = torch.einsum("btd,hdn->bhtn", x_seq, self.encoder)
        x_sparse = F.relu(x_latent)
        QR = rope_cs(cos, sin, x_sparse) if cfg.rope else x_sparse
        scores = torch.matmul(QR, QR.transpose(-1, -2))
        scores = scores.masked_fill(mask, 0.0)
        out = torch.matmul(scores, x_seq.unsqueeze(1))     # V broadcast
        if cfg.norm == "denom":
            out = out / (scores.sum(-1, keepdim=True) + cfg.eps)
        yKV = self.ln(out)
        y_sparse = F.relu(yKV @ self.encoder_v)
        xy = self.drop(x_sparse * y_sparse)
        y = self.ln(xy.transpose(1, 2).reshape(B, 1, T, nh * self.N)
                    @ self.decoder)
        return self.ln(x_seq + y.squeeze(1))

    def _forward_fast(self, idx: torch.Tensor, pos0: int, L: int):
        x_seq = self.ln(self.embed(idx))
        T = idx.shape[1]
        r_phases = (torch.arange(pos0, pos0 + T, device=idx.device)
                    .view(1, 1, -1, 1).to(self.freqs.dtype) * self.freqs)
        ph = (r_phases % 1) * (2 * math.pi)
        cos, sin = torch.cos(ph), torch.sin(ph)
        mask = ~torch.tril(torch.ones(T, T, device=idx.device,
                                      dtype=torch.bool), diagonal=-1)
        for _ in range(L):
            if self.config.grad_ckpt and self.training \
                    and torch.is_grad_enabled():
                x_seq = checkpoint(self._level_fast, x_seq, cos, sin, mask,
                                   use_reentrant=False)
            else:
                x_seq = self._level_fast(x_seq, cos, sin, mask)
        return self.lm_head(x_seq), None

    def forward(self, idx: torch.Tensor, state: BDHState | None = None,
                write: bool = True, pos0: int = 0,
                n_layer_override: int | None = None,
                need_state: bool = True):
        if not need_state and state is None:
            L = n_layer_override if n_layer_override is not None \
                else self.config.n_layer
            return self._forward_fast(idx, pos0, L)
        return self._forward_stateful(idx, state, write, pos0,
                                      n_layer_override)

    def _forward_stateful(self, idx: torch.Tensor,
                          state: BDHState | None = None,
                          write: bool = True, pos0: int = 0,
                          n_layer_override: int | None = None):
        cfg = self.config
        B, T = idx.shape
        L = n_layer_override if n_layer_override is not None else cfg.n_layer
        if state is None:
            state = BDHState(L)
        elif not write:
            state = state.clone()
        assert len(state.S) == L, "state depth != requested depth"
        use_ckpt = cfg.grad_ckpt and self.training and torch.is_grad_enabled()
        if use_ckpt:
            # checkpoint recompute would re-read an already-updated state as
            # its starting state (silent corruption), so the ckpt path never
            # persists; training discards the returned state anyway.
            assert all(s is None for s in state.S), \
                "grad_ckpt forward cannot consume a prior state"
        x_seq = self.ln(self.embed(idx))
        r_phases = (torch.arange(pos0, pos0 + T, device=idx.device)
                    .view(1, 1, -1, 1).to(self.freqs.dtype) * self.freqs)
        for level in range(L):
            if use_ckpt:
                x_seq = checkpoint(self._level, x_seq, r_phases, level, None,
                                   use_reentrant=False)
            else:
                x_seq = self._level(x_seq, r_phases, level, state)
        return self.lm_head(x_seq), state

    def cfg_dict(self) -> dict:
        return asdict(self.config)
