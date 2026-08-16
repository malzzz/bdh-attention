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

P8 addition (P8_DESIGN §1/§4 B3; frozen contract
results/p8/prereg/kernel_b3.md):
  - gated=True: the B3 input-gated per-address diagonal decay (GLA form,
    the rev_theory T10 promotion; scalar-per-head variant NOT built)
        S <- diag(gamma_t) S + k_t v_t^T,  gamma_t = sigma(U x_t + b) in R^N
    per-head gate U (`gate_u`, [nh, D, N]) shared across levels; b =
    cfg.gated_bias (fixed scalar, default 2.2 -> gamma_init ~ 0.9). Under
    norm='denom' the denominator decays IDENTICALLY (z <- gamma*z + k):
    decay applies to scores BEFORE the denominator sum (rev_ops O10's
    ordering note) — the deliberate contrast with B1's un-erased z (T19).
  - fast path: the fp64-validated corrected GLA fold of
    results/p8/bench/bench_gla.py (§A1: the ONLY admissible production
    form) — fp32 log-space cumsum with per-chunk rebase in an
    autocast-disabled region (O10), q~/k~ rebased factors in the work
    dtype, fp32 S accumulator (gla_scan / _level_gated); fold-validity
    envelope (GATE_REBASE_MAX) checked host-side at gate cadence via the
    realized-rebase observable (kernel_b3.md Amendment 1). Per-level
    grad-ckpt via gated_ckpt (the VRAM form).
  - stateful path: token-sequential decay->strict-read->write recurrence
    (_attend_gated; the O6 dual implementation) with the per-step
    decay-weight log (log gamma, fp32, per level) via
    forward(..., decay_log=[]) — S_t stays a per-address-reweighted sum
    of writes, so ledger/surgery remain EXACT given the log
    (kernel_b3.md §3; the executable witness is
    test_gated_decay_ledger).
  - gated=False is bit-identical to the pre-kernel BDH (same golden
    test: the default config is erase='none' AND gated=False).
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
    gated: bool = False          # B3 per-address diagonal gated decay (GLA)
    gated_ckpt: bool = False     # per-level grad-ckpt on the gated fast path
    gated_bias: float = 2.2      # B3 gate logit bias b: gamma = sigma(Ux+b)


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


# B1 contract check (kernel_b1.md §1 as amended per the referee finding
# xcheck_b1_report.md F1): a SATURATED gate is a benign, reachable state —
# measured (xcheck §D): s = 1.0 is better-conditioned than s = 0.5,
# s = 2.0 equals s = 2 - 1e-6 to four significant figures, divergence
# begins strictly ABOVE 2 — and on the U/FF tasks complete erase is the
# optimal policy, so realized s at the closed bound is the arm WORKING.
# The invariant is therefore on the realized eigenvalue scale with a
# tolerance ABOVE the bound: max s_t <= smax + ERASE_TOL. Under the
# normalized-direction parameterization s_t IS beta_t*||k_t||^2, produced
# by an fp32 sigmoid (<= 1 exactly), so a violation is unreachable through
# the gate and means the implementation broke (mis-scaled beta, broken
# ||k|| guard — the rev_ops O1 case): the G2' early-stop event. The check
# is HOST-SIDE (no torch._assert_async, which lowers to a device-side
# assert that poisons the CUDA context and loses the message): erase_scan
# returns the realized max as a first-class value, the model folds it into
# the non-persistent buffer `erase_smax_real`, and train.py reads it at
# gate cadence (it syncs there anyway), logs it, and raises a clean
# SystemExit on violation. The sequential path checks host-side in place.
# ERASE_DELTA is the historical 92cdf16 margin, retained for the contract
# test surface (p7/test_erase_invariant.py); it no longer gates anything.
ERASE_DELTA = 1e-6
ERASE_TOL = 1e-3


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
    fp32, S/z fp32 accumulators. c and s arrive fp32 (the realized-max
    observable and the solve's A use them un-rounded); per-chunk casts
    feed the matmuls.

    Args: kn normalized keys [B,nh,T,N] (work dtype); c raw ||k|| and
    s erase gate [B,nh,T] (fp32); v values [B,nh,T,D] (work dtype);
    S [B,nh,N,D] fp32; z [B,nh,N] fp32 or None (denom accumulator,
    UN-ERASED — T19); eye fp32 [chunk,chunk]; smax the arm's open bound
    (recorded for callers; the bound check is HOST-SIDE — see the
    ERASE_TOL note above: the caller compares the returned realized max
    against smax + ERASE_TOL at gate cadence).
    Returns (o [B,nh,T,D], den [B,nh,T] | None, S, z, s_real) — den is
    the raw un-erased denominator (caller divides), matching attend()'s
    strictly-causal den = q.z_prev + tril(scores,-1).sum(-1); s_real is
    the realized max s_t (0-dim fp32, detached — the G2' observable).
    """
    wdt = kn.dtype
    T = kn.shape[2]
    s_real = s.detach().max()
    outs, dens = [], []
    for i in range(0, T, chunk):
        k = kn[:, :, i:i + chunk]
        L = k.shape[2]
        sc = s[:, :, i:i + chunk]                     # fp32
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
    return o, den, S, z, s_real


# B3 fold-validity bound (kernel_b3.md §2, mechanism amended alongside
# B1's F1 fix): the fold is valid only while max_n (base - c_t) <
# GATE_REBASE_MAX per chunk. The k~ factor is exp(base - c_t); fp32 and
# bf16 overflow at exp(~88.7), and the largest intermediate carrying the
# factor is the k~^T v write path (measured work-dtype coefficients
# k <= ~26, v <= ~16 at trained scale, so ~e^6 of magnitude rides on top
# of the exponential). 80 leaves exp(88.7 - 80) ~ 6000x headroom over
# the exponential alone (~15x over the measured k.v coefficient). Beyond
# the envelope the fold's arithmetic genuinely overflows (inf) — a trip
# marks invalid numbers, never a correct computation: the G2' early-stop
# event. The trip mechanism is HOST-SIDE (the former torch._assert_async
# lowered to a device-side assert that poisons the CUDA context and
# loses the message): gla_scan returns the realized max rebase as a
# first-class value, the model folds it into the non-persistent buffer
# `gate_rebase_real`, and train.py reads it at gate cadence, logs it,
# and raises a clean SystemExit on violation (detection latency <=
# --gate-every steps; every step since the trip is invalid — the run is
# dead either way, the host check makes it diagnosable). Measured
# landscape (kernel_b3.md §2 table): gamma~0.9 regimes peak at ~25-35 at
# C=128 (2.3x margin); gamma~0.7 regimes peak at 76-100 at C=128 (OUT of
# envelope — the per-address tail under common-direction residuals, not
# the mean, binds) and 40-52 at C=64. A trip's recorded remedy is
# halving cfg.chunk (the envelope scales with C; chunk-size invariance
# is a standing test); the sequential path has no envelope.
GATE_REBASE_MAX = 80.0


def gla_scan(qk, c, v, S, chunk):
    """B3 chunked gated-decay fold, repo orientation S in R^{N x Dv} —
    the fp64-validated corrected recurrence of
    results/p8/bench/bench_gla.py (P8_DESIGN §A1: the ONLY admissible
    production form; the v2 patch sketch's two bugs — chunk-boundary
    rebase double-count and double k~ scaling — are fixed here). Per
    token: S <- diag(gamma_t) S + k_t v_t^T with gamma_t in (0,1)^N and
    c_t = cumsum log gamma (fp32, O10). Within a chunk entered at state
    S0 with base = c of the previous chunk's last token:

        q~_i = k_i * exp(c_i - base)      (<= 1 factors, work dtype)
        k~_j = k_j * exp(base - c_j)      (>= 1 factors, work dtype)
        o    = q~ S0 + tril(q~ k~^T, -1) v   # decay-weighted strict read
        S    = diag(exp(c_last - base)) (S0 + k~^T v)   # fp32 fold

    so the read at i weighs write j by exp(c_i - c_j) = prod gamma over
    (j, i] — decay applied BEFORE any denominator sum (the ones-column
    of an augmented v carries the decayed denominator; rev_ops O10).

    Dtype contract: matmuls in qk.dtype (bf16 under the training
    autocast, fp32 in the equivalence lanes); c, exp/rebase arithmetic
    and the S accumulator fp32; per-chunk exp factors cast to the work
    dtype at the multiply.

    Args: qk keys [B,nh,T,N] (work dtype); c fp32 cumulative log-gamma
    [B,nh,T,N]; v values [B,nh,T,Dv] (work dtype; Dv = D+1 with the
    denom ones-column, D for raw); S fp32 [B,nh,N,Dv].
    Returns (o [B,nh,T,Dv] work dtype, S fp32, reb_real) — reb_real is
    the realized max per-chunk rebase max(base - c) (0-dim fp32,
    detached): the fold-validity observable, checked HOST-SIDE against
    GATE_REBASE_MAX at gate cadence (see the note above). Last-chunk
    state IS returned folded (unlike erase_scan the fold is one line),
    but the stateless caller discards it."""
    wdt = qk.dtype
    T = qk.shape[2]
    outs = []
    base = torch.zeros_like(c[:, :, :1])   # c at previous chunk's last token
    reb_real = c.new_zeros(())             # realized max rebase (>= 0)
    for i in range(0, T, chunk):
        cb = c[:, :, i:i + chunk]
        reb_real = torch.maximum(reb_real, (base - cb).detach().max())
        qc = qk[:, :, i:i + chunk]
        vc = v[:, :, i:i + chunk]
        qt = qc * (cb - base).exp().to(wdt)
        kt = qc * (base - cb).exp().to(wdt)
        scores = torch.tril(torch.matmul(qt, kt.transpose(-1, -2)), -1)
        outs.append(torch.matmul(qt, S.to(wdt))
                    + torch.matmul(scores, vc))
        decay_row = (cb[:, :, -1:] - base).exp().transpose(-1, -2)  # fp32
        S = decay_row * (S + torch.matmul(kt.transpose(-1, -2),
                                          vc).float())
        base = cb[:, :, -1:]
    return torch.cat(outs, dim=2), S, reb_real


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
        # unconditional raises, not asserts: the refusals must survive
        # python -O (referee finding REF-K12-1 — a stripped assert plus
        # the historic fast/stateful branch-order mismatch silently ran
        # DIFFERENT kernels on the two paths for an illegal config)
        if config.norm not in ("raw", "denom"):
            raise ValueError(f"norm must be raw|denom, got {config.norm!r}")
        if config.erase not in ("none", "b1a", "b1b"):
            raise ValueError(
                f"erase must be none|b1a|b1b, got {config.erase!r}")
        if config.gated and config.erase != "none":
            raise ValueError(
                "B1 x B3 composition is not pre-registered (kernel_b3.md §1)")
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
            # G2' observable (kernel_b1.md Amendment 1): realized max s_t
            # over the run, folded by both paths, read host-side by
            # train.py at gate cadence. Non-persistent: state dicts stay
            # identical to the pre-fix kernel; created AFTER erase_w so
            # RNG draws are untouched (buffers consume no RNG anyway).
            self.register_buffer(
                "erase_smax_real", torch.zeros((), dtype=torch.float32),
                persistent=False)
        if config.gated:
            # B3 per-head per-address decay gate U, shared across levels
            # (the T21 discipline: one parameter, per-level gamma via
            # each level's residual input). Created after every
            # pre-existing parameter for the same RNG/state-dict-identity
            # reasons as erase_w (paired analyses at matched --seed-init).
            self.gate_u = nn.Parameter(
                torch.zeros((nh, D, N)).normal_(std=0.02))
            # G2' observable (kernel_b3.md Amendment 1): realized max
            # per-chunk rebase max(base - c) over the run, folded by the
            # fast path, read host-side by train.py at gate cadence
            # against GATE_REBASE_MAX. Non-persistent, created after
            # gate_u (same identity reasoning as erase_smax_real).
            self.register_buffer(
                "gate_rebase_real", torch.zeros((), dtype=torch.float32),
                persistent=False)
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
        # G2' invariant, HOST-SIDE (kernel_b1.md Amendment 1): realized
        # s <= smax is reachable and benign (saturated gate = complete
        # erase, the U/FF optimum); s > smax + ERASE_TOL is unreachable
        # through the sigmoid gate => implementation broken. This path
        # is eval-only (never compiled), so a sync here is free and the
        # trip is a catchable Python exception with the context intact.
        s_real = s.detach().max()
        if float(s_real) > smax + ERASE_TOL:
            raise RuntimeError(
                "B1 erase invariant tripped (sequential path): realized "
                f"max s_t = {float(s_real):.6f} > smax + ERASE_TOL = "
                f"{smax + ERASE_TOL:.6f} — unreachable through the "
                "sigmoid gate; the implementation is broken (kernel_b1.md "
                "Amendment 1; G2' early-stop)")
        self.erase_smax_real.copy_(
            torch.maximum(self.erase_smax_real, s_real))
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

    # -- B3 gated decay (P8_DESIGN §1/§4; results/p8/prereg/kernel_b3.md) --
    def _gate_lgamma(self, x_seq: torch.Tensor) -> torch.Tensor:
        """log gamma_t = logsigmoid(U x_t + b) per head per address,
        computed fp32 regardless of autocast (rev_ops O10: bf16 log-decay
        corrupts exactly the strong-decay regime the arm probes); U
        (`gate_u`) shared across levels — per-level gamma via each
        level's residual. Returns fp32 [B, nh, T, N]."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.logsigmoid(
                torch.einsum("btd,hdn->bhtn", x_seq.float(),
                             self.gate_u.float())
                + self.config.gated_bias)

    def _attend_gated(self, Q: torch.Tensor, V: torch.Tensor, layer: int,
                      state: BDHState | None, lg: torch.Tensor,
                      decay_log: list | None = None):
        """B3 token-sequential recurrence (eval instruments; the O6 dual
        implementation), fp32 throughout. Per token, decay -> strict
        read -> write (the O10 ordering: gamma multiplies S AND z before
        the read, so the denominator normalizes by the decayed score
        mass):
            S'_t = diag(gamma_t) S_{t-1}     z'_t = gamma_t * z_{t-1}
            o_t  = k_t^T S'_t                (/ (k_t.z'_t + eps) denom)
            S_t  = S'_t + k_t v_t^T          z_t  = z'_t + k_t
        gamma_t = exp(lg_t) — shared rounding with the fold's log-domain
        form. Decay-weight log (kernel_b3.md §3, B3's surgery/ledger
        preservation): lg (fp32 log gamma, [B, nh, T, N]) appended to
        `decay_log`, one tensor per level — S_t stays the
        per-address-reweighted sum of writes, exactly reconstructible
        from the log."""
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
        Kf = Q.to(torch.float32)
        Vf = V.to(torch.float32)
        gam = lg.exp()                                 # fp32 [B,nh,T,N]
        outs = torch.empty((B, nh, T, Vf.shape[-1]), device=Q.device,
                           dtype=torch.float32)
        for t in range(T):
            kt = Kf[:, :, t]                           # [B,nh,N]
            gt = gam[:, :, t]                          # [B,nh,N]
            S_prev = gt.unsqueeze(-1) * S_prev
            o = torch.einsum("bhn,bhnd->bhd", kt, S_prev)
            if use_denom:
                z_prev = gt * z_prev
                den = torch.einsum("bhn,bhn->bh", kt,
                                   z_prev).unsqueeze(-1)
                o = o / (den + cfg.eps)
            outs[:, :, t] = o
            S_prev = S_prev + kt.unsqueeze(-1) * Vf[:, :, t].unsqueeze(-2)
            if use_denom:
                z_prev = z_prev + kt
        if state is not None:
            state.S[layer] = S_prev
            if use_denom:
                state.z[layer] = z_prev
        if decay_log is not None:
            decay_log.append(lg)
        return outs.to(V.dtype)

    def _level(self, x_seq: torch.Tensor, r_phases: torch.Tensor,
               level: int, state: BDHState | None,
               erase_mass: list | None = None,
               decay_log: list | None = None):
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
        elif cfg.gated:
            yKV = self._attend_gated(QR, Vv, level, state,
                                     self._gate_lgamma(x_seq), decay_log)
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
            o, den, S, z, s_real = erase_scan(knw, c, vw, s, S, z,
                                              cfg.chunk, eye, smax)
            # fold the G2' observable; train.py reads it at gate cadence
            self.erase_smax_real.copy_(
                torch.maximum(self.erase_smax_real, s_real))
            if den is not None:
                o = o / (den.unsqueeze(-1) + cfg.eps)
        yKV = self.ln(o.to(x_seq.dtype))
        y_sparse = F.relu(yKV @ self.encoder_v)
        xy = self.drop(x_sparse * y_sparse)
        y = self.ln(xy.transpose(1, 2).reshape(B, 1, T, nh * self.N)
                    @ self.decoder)
        return self.ln(x_seq + y.squeeze(1))

    # -- B3 fast path: the bench_gla.py fold (kernel_b3.md) ----------------
    def _level_gated(self, x_seq: torch.Tensor, cos, sin):
        """One level, stateless, B3 gated decay: the gla_scan() fold at
        C = cfg.chunk, epilogue identical to _level_fast. Dtype contract:
        pre/epilogue run under the ambient autocast; log-gate, cumsum,
        rebase arithmetic and the S accumulator are fp32 inside an
        autocast-disabled region (O10); q~/k~ factor matmuls run in the
        work dtype (bf16 iff cuda autocast is on — the bench_gla.py
        measurement regime). Under norm='denom' the value is augmented
        with a ones column whose decayed accumulation IS the denominator
        (decay before the sum — the O10 ordering)."""
        cfg = self.config
        B, T, D = x_seq.shape
        nh = cfg.n_head
        x_latent = torch.einsum("btd,hdn->bhtn", x_seq, self.encoder)
        x_sparse = F.relu(x_latent)
        QR = rope_cs(cos, sin, x_sparse) if cfg.rope else x_sparse
        lg = self._gate_lgamma(x_seq)                  # fp32 [B,nh,T,N]
        wdt = torch.bfloat16 if torch.is_autocast_enabled("cuda") \
            else QR.dtype
        qk = QR.to(wdt)
        Vv = x_seq.unsqueeze(1).expand(-1, nh, -1, -1)
        if cfg.norm == "denom":
            Vv = torch.cat([Vv, torch.ones_like(Vv[..., :1])], dim=-1)
        vw = Vv.to(wdt)
        with torch.amp.autocast("cuda", enabled=False):
            c = lg.cumsum(2)                           # fp32 cumsum (O10)
            S = torch.zeros((B, nh, self.N, vw.shape[-1]),
                            device=x_seq.device, dtype=torch.float32)
            o, _, reb_real = gla_scan(qk, c, vw, S, cfg.chunk)
            # fold the G2' observable; train.py reads it at gate cadence
            self.gate_rebase_real.copy_(
                torch.maximum(self.gate_rebase_real, reb_real))
            if cfg.norm == "denom":
                o = o[..., :D] / (o[..., D:] + cfg.eps)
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
        # kernel-selection order matches _level exactly (erase before
        # gated — referee finding REF-K12-1: differing precedence plus a
        # bypassed constructor guard silently ran DIFFERENT kernels on
        # the two paths; the constructor now raises unconditionally, and
        # identical ordering removes the divergence even under mutation)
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
        if self.config.gated:
            use_ckpt = ((self.config.gated_ckpt or self.config.grad_ckpt)
                        and self.training and torch.is_grad_enabled())
            for _ in range(L):
                if use_ckpt:
                    x_seq = checkpoint(self._level_gated, x_seq, cos, sin,
                                       use_reentrant=False)
                else:
                    x_seq = self._level_gated(x_seq, cos, sin)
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
                erase_mass: list | None = None,
                decay_log: list | None = None):
        if not need_state and state is None:
            assert erase_mass is None, \
                "erase-mass probe needs the stateful path"
            assert decay_log is None, \
                "decay-weight log needs the stateful path"
            L = n_layer_override if n_layer_override is not None \
                else self.config.n_layer
            return self._forward_fast(idx, pos0, L)
        return self._forward_stateful(idx, state, write, pos0,
                                      n_layer_override, erase_mass,
                                      decay_log)

    def _forward_stateful(self, idx: torch.Tensor,
                          state: BDHState | None = None,
                          write: bool = True, pos0: int = 0,
                          n_layer_override: int | None = None,
                          erase_mass: list | None = None,
                          decay_log: list | None = None):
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
                                    erase_mass, decay_log)
        return self.lm_head(x_seq), state

    def cfg_dict(self) -> dict:
        return asdict(self.config)
