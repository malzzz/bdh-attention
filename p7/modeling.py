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

P8 addition (P8_DESIGN §1/§4 B1a/B1b; frozen contract
results/p8/prereg/kernel_b1.md):
  - erase in {none, b1a, b1b}: the B1 delta-erase state transition
        S <- (I - s_t k_hat_t k_hat_t^T) S + k_t v_t^T,  k_hat = k/||k||
    with the NORMALIZED erase direction (rev_theory T2 == rev_ops O1) and
    the RAW write k; s_t = sigma(w.x_t) (b1a) or 2*sigma (b1b), per-head w
    shared across levels (T21). denom z stays UN-ERASED (T19).
  - fast path: chunked WY with the T20 reassociation (_level_erase /
    erase_scan), C = cfg.chunk; per-level grad-ckpt via erase_ckpt.
  - stateful path: token-sequential recurrence (_attend_erase; the O6
    dual implementation) carrying the erase-mass probe s_t*||k_hat^T S||
    (O7's ledger replacement) via forward(..., erase_mass=[]).
  - erase='none' is bit-identical to the pre-kernel BDH (golden test).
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
    erase: str = "none"          # none | b1a | b1b (B1 delta-erase)
    erase_ckpt: bool = False     # per-level grad-ckpt on the erase fast path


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


# B1 contract-check margin (kernel_b1.md): assert max s_t < smax - delta
# per chunk, smax = 1 (b1a) / 2 (b1b), on the fp32 gate. Trivially true by
# construction (sigmoid is strictly < 1 in exact arithmetic); a trip means
# the fp32 gate saturated to within delta of the open bound — the G2'
# implementation-divergence early-stop event, never a silent state.
ERASE_DELTA = 1e-6


def erase_scan(kn, c, v, s, S, z, chunk, eye, smax):
    """B1 chunked WY scan, repo orientation S in R^{N x D} (rev_theory
    T20). Per token: S <- (I - s_t k_hat k_hat^T) S + k v^T with k_hat
    the NORMALIZED erase direction and RAW write k = c * k_hat
    (P8_DESIGN §1). Within a chunk, with S0 the chunk-entry state:

        W  = (I + tril(diag(s) Kn Kn^T, -1))^{-1} (diag(c) V - diag(s) Kn S0)
        o  = diag(c) (Kn S0 + tril(Kn Kn^T, -1) W)   # raw strictly-causal read
        S  = S0 + Kn^T W

    The T20 reassociation: KK = Kn Kn^T and the cross-chunk read
    kS = Kn S0 are computed once and reused by the erase (inside W) and
    the output o — the erase term IS the strictly-causal read; no WY
    W-matrix or (I+A)^{-1} is ever materialized. This is the measured
    1.29x lever (results/p8/bench/delta_dtype.txt).

    Dtype contract (D1, pinned): matmuls in kn.dtype (bf16 under the
    training autocast, fp32 in the equivalence lanes), triangular solve
    fp32, S/z fp32 accumulators. c and s arrive fp32 (the contract assert
    and the solve's A use them un-rounded); per-chunk casts feed the
    matmuls.

    Args: kn normalized keys [B,nh,T,N] (work dtype); c raw ||k|| and
    s erase gate [B,nh,T] (fp32); v values [B,nh,T,D] (work dtype);
    S [B,nh,N,D] fp32; z [B,nh,N] fp32 or None (denom accumulator,
    UN-ERASED — T19); eye fp32 [chunk,chunk]; smax the arm's open bound.
    Returns (o [B,nh,T,D], den [B,nh,T] | None, S, z) — den is the raw
    un-erased denominator (caller divides), matching attend()'s
    strictly-causal den = q.z_prev + tril(scores,-1).sum(-1).
    """
    wdt = kn.dtype
    T = kn.shape[2]
    outs, dens = [], []
    for i in range(0, T, chunk):
        k = kn[:, :, i:i + chunk]
        L = k.shape[2]
        sc = s[:, :, i:i + chunk]                     # fp32
        torch._assert_async(
            (sc.max() < smax - ERASE_DELTA),
            "B1 erase invariant tripped: max s_t >= smax - delta "
            "(kernel_b1.md contract check; G2' early-stop)")
        cc = c[:, :, i:i + chunk]                     # fp32
        vw = v[:, :, i:i + chunk]
        sw = sc.to(wdt).unsqueeze(-1)
        cw = cc.to(wdt).unsqueeze(-1)
        KK = torch.matmul(k, k.transpose(-1, -2))     # normalized Gram
        A = torch.tril(sc.unsqueeze(-1) * KK.float(), -1)
        kS = torch.matmul(k, S.to(wdt))               # T20: reused below
        rhs = cw * vw - sw * kS
        W = torch.linalg.solve_triangular(
            eye[:L, :L] + A, rhs.float(), upper=False).to(wdt)
        outs.append(cw * (kS + torch.matmul(torch.tril(KK, -1), W)))
        if z is not None:
            dens.append(cw.squeeze(-1) * (
                torch.matmul(k, z.to(wdt).unsqueeze(-1)).squeeze(-1)
                + torch.matmul(torch.tril(KK, -1), cw).squeeze(-1)))
            z = z + torch.matmul(cc.unsqueeze(-2).to(wdt),
                                 k).squeeze(-2).float()
        S = S + torch.matmul(k.transpose(-1, -2), W).float()
    o = torch.cat(outs, dim=2)
    den = torch.cat(dens, dim=2) if z is not None else None
    return o, den, S, z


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
        assert config.erase in ("none", "b1a", "b1b")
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
        if config.erase != "none":
            # B1 per-head erase gate w, shared across levels (rev_theory
            # T21). Created after every pre-existing parameter so that
            # erase='none' models stay RNG- and state-dict-identical to
            # the pre-kernel BDH, and erase arms share their init draws
            # with B0 at matched --seed-init (paired analyses).
            self.erase_w = nn.Parameter(
                torch.zeros((nh, D)).normal_(std=0.02))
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

    # -- B1 delta-erase (P8_DESIGN §1; results/p8/prereg/kernel_b1.md) ------
    def _erase_gate(self, x_seq: torch.Tensor) -> torch.Tensor:
        """s_t = sigma(w.x_t) (b1a) / 2*sigma(w.x_t) (b1b), per head,
        computed fp32 regardless of autocast (the contract assert reads
        the un-rounded gate); w shared across levels (T21)."""
        with torch.amp.autocast("cuda", enabled=False):
            s = torch.sigmoid(torch.einsum("btd,hd->bht", x_seq.float(),
                                           self.erase_w.float()))
        if self.config.erase == "b1b":
            s = 2.0 * s
        return s

    def _attend_erase(self, Q: torch.Tensor, V: torch.Tensor, layer: int,
                      state: BDHState | None, s: torch.Tensor,
                      probe: list | None = None):
        """B1 token-sequential recurrence (eval instruments; the O6 dual
        implementation), fp32 throughout. Per token:
            a_t = k_hat_t^T S_{t-1}      (shared by erase, read and probe)
            o_t = ||k_t|| a_t            (= k_t^T S_{t-1}, the raw read)
            S_t = S_{t-1} + k_hat_t (||k_t|| v_t - s_t a_t)^T
            z_t = z_{t-1} + k_t          (denom only; UN-ERASED — T19)
        Erase-mass probe (O7's ledger replacement): s_t * ||a_t||_2
        appended to `probe` as one [B, nh, T] fp32 tensor per level."""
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
        smax = 2.0 if cfg.erase == "b1b" else 1.0
        torch._assert_async(
            (s.max() < smax - ERASE_DELTA),
            "B1 erase invariant tripped (sequential path)")
        Kf = Q.to(torch.float32)
        c = Kf.norm(dim=-1)                            # raw ||k|| [B,nh,T]
        kn = Kf / (c.unsqueeze(-1) + 1e-6)             # erase direction
        Vf = V.to(torch.float32)
        outs = torch.empty((B, nh, T, Vf.shape[-1]), device=Q.device,
                           dtype=torch.float32)
        pr = torch.empty((B, nh, T), device=Q.device,
                         dtype=torch.float32) if probe is not None else None
        for t in range(T):
            kt = kn[:, :, t]                           # [B,nh,N]
            ct = c[:, :, t].unsqueeze(-1)              # [B,nh,1]
            st = s[:, :, t].unsqueeze(-1)              # [B,nh,1]
            a = torch.einsum("bhn,bhnd->bhd", kt, S_prev)
            o = ct * a
            if use_denom:
                den = ct * torch.einsum("bhn,bhn->bh", kt,
                                        z_prev).unsqueeze(-1)
                o = o / (den + cfg.eps)
            outs[:, :, t] = o
            if pr is not None:
                pr[:, :, t] = st.squeeze(-1) * a.norm(dim=-1)
            u = ct * Vf[:, :, t] - st * a
            S_prev = S_prev + kt.unsqueeze(-1) * u.unsqueeze(-2)
            if use_denom:
                z_prev = z_prev + ct * kt
        if state is not None:
            state.S[layer] = S_prev
            if use_denom:
                state.z[layer] = z_prev
        if probe is not None:
            probe.append(pr)
        return outs.to(V.dtype)

    def _level(self, x_seq: torch.Tensor, r_phases: torch.Tensor,
               level: int, state: BDHState | None,
               erase_mass: list | None = None):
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
        if cfg.erase != "none":
            yKV = self._attend_erase(QR, Vv, level, state,
                                     self._erase_gate(x_seq), erase_mass)
        else:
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

    # -- B1 fast path: chunked WY, T20 reassociation (kernel_b1.md) ---------
    def _level_erase(self, x_seq: torch.Tensor, cos, sin):
        """One level, stateless, delta-erase: the erase_scan() WY chunk
        recurrence at C = cfg.chunk, epilogue identical to _level_fast.
        Dtype contract (D1): the pre/epilogue run under the ambient
        autocast; chunk math runs with autocast disabled — bf16 matmuls
        (work dtype = bf16 iff cuda autocast is on), fp32 solve, fp32
        S/z accumulators. This pins in code what autocast promotion
        already does (delta_dtype.txt §2) — a contract, not a speedup."""
        cfg = self.config
        B, T, D = x_seq.shape
        nh = cfg.n_head
        x_latent = torch.einsum("btd,hdn->bhtn", x_seq, self.encoder)
        x_sparse = F.relu(x_latent)
        QR = rope_cs(cos, sin, x_sparse) if cfg.rope else x_sparse
        s = self._erase_gate(x_seq)                    # fp32 [B,nh,T]
        smax = 2.0 if cfg.erase == "b1b" else 1.0
        Kf = QR.float()
        c = Kf.norm(dim=-1)                            # raw ||k||, fp32
        kn = Kf / (c.unsqueeze(-1) + 1e-6)             # erase direction
        wdt = torch.bfloat16 if torch.is_autocast_enabled("cuda") \
            else Kf.dtype
        knw = kn.to(wdt)
        vw = x_seq.unsqueeze(1).expand(-1, nh, -1, -1).to(wdt)
        eye = torch.eye(cfg.chunk, device=x_seq.device, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=False):
            S = torch.zeros((B, nh, self.N, D), device=x_seq.device,
                            dtype=torch.float32)
            z = (torch.zeros((B, nh, self.N), device=x_seq.device,
                             dtype=torch.float32)
                 if cfg.norm == "denom" else None)
            o, den, S, z = erase_scan(knw, c, vw, s, S, z, cfg.chunk,
                                      eye, smax)
            if den is not None:
                o = o / (den.unsqueeze(-1) + cfg.eps)
        yKV = self.ln(o.to(x_seq.dtype))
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
        if self.config.erase != "none":
            use_ckpt = ((self.config.erase_ckpt or self.config.grad_ckpt)
                        and self.training and torch.is_grad_enabled())
            for _ in range(L):
                if use_ckpt:
                    x_seq = checkpoint(self._level_erase, x_seq, cos, sin,
                                       use_reentrant=False)
                else:
                    x_seq = self._level_erase(x_seq, cos, sin)
            return self.lm_head(x_seq), None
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
                need_state: bool = True,
                erase_mass: list | None = None):
        if not need_state and state is None:
            assert erase_mass is None, \
                "erase-mass probe needs the stateful path"
            L = n_layer_override if n_layer_override is not None \
                else self.config.n_layer
            return self._forward_fast(idx, pos0, L)
        return self._forward_stateful(idx, state, write, pos0,
                                      n_layer_override, erase_mass)

    def _forward_stateful(self, idx: torch.Tensor,
                          state: BDHState | None = None,
                          write: bool = True, pos0: int = 0,
                          n_layer_override: int | None = None,
                          erase_mass: list | None = None):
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
                x_seq = self._level(x_seq, r_phases, level, state,
                                    erase_mass)
        return self.lm_head(x_seq), state

    def cfg_dict(self) -> dict:
        return asdict(self.config)
