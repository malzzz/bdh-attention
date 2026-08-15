"""Native BDH for N1, adapted from jploski/bdh-transformers and
pathwaycom/bdh (Apache-2.0, co-copyright Pathway Technology Inc.).

Layer loop identical to the official BDH-GPU skeleton: encoder -> ReLU
sparse codes; linear attention over codes (Q=K, RoPE, V=stream);
encoder_v -> ReLU; elementwise pre*post product; decoder; additive
residual. Encoder/decoder shared across levels (recurrent depth).

The Hebbian state S = sum K^T V is explicit (jploski's BDHCache idea):
training uses chunked linear attention (strict causal intra-chunk,
inter-chunk Q*S), eval generation uses the recurrent step
out = Q*S_prev ; S += K^T V.

Stabilization arms (N1_DESIGN.md):
  raw   - official unnormalized sums (control)
  denom - denominator state z += K, out = (Q S) / (Q z + eps)
  elu   - ELU+1 feature map on the latent codes (BDH-Explainer), with denom
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class BDHConfig:
    n_layer: int = 6
    n_embd: int = 256
    n_head: int = 4
    mlp_internal_dim_multiplier: int = 32
    vocab_size: int = 256
    dropout: float = 0.0
    norm: str = "denom"          # raw | denom | elu
    chunk: int = 128
    eps: float = 1e-3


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


class BDHState:
    """Per-layer Hebbian states [B, nh, N, D] (+ denominator [B, nh, N])."""

    def __init__(self, n_layer: int):
        self.S: list[torch.Tensor | None] = [None] * n_layer
        self.z: list[torch.Tensor | None] = [None] * n_layer

    def reset(self) -> None:
        for i in range(len(self.S)):
            self.S[i] = None
            self.z[i] = None


class BDH(nn.Module):
    def __init__(self, config: BDHConfig):
        super().__init__()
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

    # -- feature map ------------------------------------------------------
    def codes(self, x_latent: torch.Tensor) -> torch.Tensor:
        if self.config.norm == "elu":
            return F.elu(x_latent) + 1.0
        return F.relu(x_latent)

    # -- chunked linear attention (training / prefill) ----------------------
    def attend(self, Q: torch.Tensor, V: torch.Tensor, layer: int,
               state: BDHState | None):
        """Q [B,nh,T,N] (already RoPE'd, =K), V [B,nh,T,D] -> out [B,nh,T,D].
        Updates state in place when given."""
        cfg = self.config
        B, nh, T, N = Q.shape
        D = V.shape[-1]
        use_denom = cfg.norm in ("denom", "elu")
        S_prev = state.S[layer] if state is not None else None
        if S_prev is None:
            S_prev = torch.zeros((B, nh, N, D), device=Q.device,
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
            # per-chunk fp32 casts keep the full-sequence tensors in the
            # autocast dtype (memory); math runs in fp32 (stability)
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
                # intra-chunk: sum_{j<t} q_t.k_j == row sums of the
                # strict-causal score matrix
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

    # -- recurrent step (generation) ----------------------------------------
    def attend_step(self, q: torch.Tensor, v: torch.Tensor, layer: int,
                    state: BDHState, delta: bool = False):
        """q [B,nh,1,N] RoPE'd, v [B,nh,1,D]; updates state.
        delta=True: Infini Linear+Delta write S += K^T (V - retrieved)."""
        cfg = self.config
        use_denom = cfg.norm in ("denom", "elu")
        S = state.S[layer]
        if S is None:
            S = torch.zeros((q.shape[0], q.shape[1], self.N, v.shape[-1]),
                            device=q.device, dtype=torch.float32)
        qf, kf, vf = (q.to(torch.float32), q.to(torch.float32),
                      v.to(torch.float32))
        out = torch.matmul(qf, S)
        if use_denom:
            z = state.z[layer]
            if z is None:
                z = torch.zeros_like(kf).squeeze(-2)
            den = torch.matmul(qf, z.unsqueeze(-1)).squeeze(-1)
            out = out / (den.unsqueeze(-1) + cfg.eps)
        if delta:
            assert use_denom, "delta write needs the denominator state"
            retrieved = torch.matmul(kf, S)
            kden = torch.matmul(kf, z.unsqueeze(-1)).squeeze(-1)
            retrieved = retrieved / (kden.unsqueeze(-1) + cfg.eps)
            vf = vf - retrieved
        state.S[layer] = S + torch.matmul(kf.transpose(-1, -2), vf)
        if use_denom:
            state.z[layer] = z + kf.squeeze(-2)
        return out.to(v.dtype)

    # -- full forward ---------------------------------------------------------
    def forward(self, idx: torch.Tensor, state: BDHState | None = None,
                write: bool = True):
        cfg = self.config
        B, T = idx.shape
        D, nh = cfg.n_embd, cfg.n_head
        if state is None:
            state = BDHState(cfg.n_layer)
        x_seq = self.ln(self.embed(idx))
        for level in range(cfg.n_layer):
            x_latent = torch.einsum("btd,hdn->bhtn", x_seq, self.encoder)
            x_sparse = self.codes(x_latent)
            r_phases = (torch.arange(T, device=idx.device)
                        .view(1, 1, -1, 1).to(self.freqs.dtype) * self.freqs)
            QR = rope(r_phases, x_sparse.to(torch.float32)).to(x_sparse.dtype)
            V = x_seq.unsqueeze(1).expand(-1, nh, -1, -1).contiguous()
            if not write:
                # read-only pass: attend without persisting
                st = BDHState(cfg.n_layer)
                st.S = [s.clone() if s is not None else None for s in state.S]
                st.z = [z.clone() if z is not None else None for z in state.z]
                yKV = self.attend(QR, V, level, st)
            else:
                yKV = self.attend(QR, V, level, state)
            yKV = self.ln(yKV)
            y_sparse = F.relu(yKV @ self.encoder_v)
            xy = self.drop(x_sparse * y_sparse)
            y = self.ln(xy.transpose(1, 2).reshape(B, 1, T, nh * self.N)
                        @ self.decoder)
            x_seq = self.ln(x_seq + y.squeeze(1))
        return self.lm_head(x_seq), state

    @torch.no_grad()
    def step(self, tok_id: torch.Tensor, state: BDHState, pos: int,
             delta: bool = False):
        """Single-token recurrent forward for generation. `pos` is the
        absolute position (RoPE phase) of this token."""
        cfg = self.config
        B = tok_id.shape[0]
        nh = cfg.n_head
        tok_id = tok_id.view(B, 1)
        x_seq = self.ln(self.embed(tok_id))
        r_phases = (torch.full((1, 1, 1, 1), float(pos),
                               device=tok_id.device) * self.freqs)
        for level in range(cfg.n_layer):
            x_latent = torch.einsum("btd,hdn->bhtn", x_seq, self.encoder)
            x_sparse = self.codes(x_latent)
            QR = rope(r_phases, x_sparse.to(torch.float32)).to(x_sparse.dtype)
            V = x_seq.unsqueeze(1).expand(-1, nh, -1, -1).contiguous()
            yKV = self.attend_step(QR, V, level, state, delta=delta)
            yKV = self.ln(yKV)
            y_sparse = F.relu(yKV @ self.encoder_v)
            xy = x_sparse * y_sparse
            y = self.ln(xy.transpose(1, 2).reshape(B, 1, 1, nh * self.N)
                        @ self.decoder)
            x_seq = self.ln(x_seq + y.squeeze(1))
        return self.lm_head(x_seq), state
