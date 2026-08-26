"""MirrorBDH — certificate mirror of p7/modeling.py in fp64.

Why this exists (rev_residue R14): the bdh-investigation mirror
(`constructions/bdh_level.py`, READ-ONLY) is single-head and raw-norm;
the 8B arms are p7/modeling.py with n_head heads and either norm. The
certificate bracket needs a weight-injectable forward that is validated
against OUR trainer, not the official repo. This module reimplements the
level with:

  - n_head heads in the p7 weight layout: encoder (nh, D, N),
    encoder_v (nh, D, N), decoder (nh*N, D), head-major flatten;
  - norm in {raw, denom}, denom with p7's eps semantics
    (out = scores@v / (scores.sum(strictly causal) + eps));
  - optional K1 delta rule (B1a/B1b) as pre-registered in P8_DESIGN §1:
      S <- (I - s_t k̂_t k̂_tᵀ) S + k_t v_tᵀ,  k̂ = k/‖k‖, k = rotated code
    * NORMALIZED erase direction, RAW write k (T2 ≡ O1, option 1);
    * s_t = σ(w·x_t) (B1a) or 2σ(w·x_t) (B1b), w shared across levels,
      s_t re-evaluated on each level's residual (T21);
    * read is strictly causal and precedes the update — the erase term
      k̂(k̂ᵀS_{t-1}) never sees its own write (T20);
    * denom z is UN-ERASED (z += k always; T19 pre-registration);
    * fp64 token-sequential — the reference form (the production chunked
      kernel must later be equivalence-tested against exactly this).

Runtime invariants asserted per forward (P8_DESIGN §1): s_t within the
mode's range, erase direction unit-norm wherever ‖k‖ > 0. The per-token
erase mass s_t·‖k̂ᵀS_{t-1}‖ (rev_ops O7's delta analogue of the anti-write
probe) is a first-class traced quantity.

Gate: gate_mirror.py validates this module against p7/modeling.py's
stateful forward (both norms, RoPE on, random weights at nh ∈ {1,8} and
trained checkpoints) and against the pristine bdh-investigation mirror at
nh=1/raw. test_certs.py pins the delta path's s≡0 reduction to the
additive path.
"""

from __future__ import annotations

import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from p7.modeling import get_freqs  # noqa: E402  (identical to mirror's)


def ln(z: torch.Tensor) -> torch.Tensor:
    """Parameter-free LayerNorm over the last dim (eps 1e-5, matches both
    p7's nn.LayerNorm(elementwise_affine=False) and the mirror's ln)."""
    return F.layer_norm(z, z.shape[-1:])


def rope_rotate(v: torch.Tensor, freqs: torch.Tensor,
                positions: torch.Tensor) -> torch.Tensor:
    """Official RoPE, identical formula to p7.modeling.rope and the
    mirror's rope_rotate. v: (..., T, N); freqs: (N,); positions: (T,)."""
    phases = positions.view(-1, 1).to(freqs.dtype) * freqs.view(1, -1)
    phases = (phases % 1) * (2 * math.pi)
    v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
    return v * torch.cos(phases) + v_rot * torch.sin(phases)


class MirrorBDH:
    """Weight-injectable fp64 mirror of p7/modeling.py's BDH forward.

    E, Ev: (nh, d, n); Dc: (nh*n, d). All levels share weights (the p7
    regime); state is per level. delta=None reproduces the additive
    architecture exactly (B0); delta=dict(...) enables the K1 rule:

      delta = {
        "w": (nh, d) tensor  -> s_t = scale·σ(w_h·x_t) per head/level,
        "mode": "b1a"|"b1b"  -> scale 1 or 2,
        "s_override": float | (T,) tensor | None -> bypass σ (tests only),
      }
    """

    def __init__(self, E, Ev, Dc, n_layer=1, norm="raw", rope=True,
                 eps=1e-3, theta=2 ** 16, delta: dict | None = None):
        assert norm in ("raw", "denom")
        self.E = E.to(torch.float64)
        self.Ev = Ev.to(torch.float64)
        self.Dc = Dc.to(torch.float64)
        assert self.E.dim() == 3, "E must be (nh, d, n)"
        self.nh, self.d, self.n = self.E.shape
        assert self.Dc.shape == (self.nh * self.n, self.d)
        self.n_layer = n_layer
        self.norm = norm
        self.rope = rope
        self.eps = eps
        self.delta = delta
        self.freqs = get_freqs(self.n, theta=theta, dtype=torch.float64)

    # -- additive read (single pass, full score matrix) ------------------
    def _additive_read(self, QR: torch.Tensor, x: torch.Tensor):
        scores = torch.einsum("htn,hsn->hts", QR, QR).tril(diagonal=-1)
        read = torch.einsum("hts,sd->htd", scores, x)
        if self.norm == "denom":
            read = read / (scores.sum(-1, keepdim=True) + self.eps)
        return read, {}

    # -- K1 delta read (token-sequential fp64 reference) -----------------
    def _delta_read(self, QR: torch.Tensor, x: torch.Tensor):
        nh, T, n = QR.shape
        d = x.shape[1]
        dl = self.delta
        scale = {"b1a": 1.0, "b1b": 2.0}[dl.get("mode", "b1a")]
        ov = dl.get("s_override", None)
        if ov is None:
            w = dl["w"].to(torch.float64)
            s = scale * torch.sigmoid(torch.einsum("hd,td->ht", w, x))
        elif torch.is_tensor(ov):
            s = ov.to(torch.float64).view(1, T).expand(nh, T).clone()
        else:
            s = torch.full((nh, T), float(ov), dtype=torch.float64)
        assert (s >= 0).all() and (s <= scale).all(), \
            "runtime invariant: s_t outside the mode's range"
        S = torch.zeros(nh, n, d, dtype=torch.float64)
        z = torch.zeros(nh, n, dtype=torch.float64)
        read = torch.zeros(nh, T, d, dtype=torch.float64)
        erase_mass = torch.zeros(nh, T, dtype=torch.float64)
        k_norm = torch.zeros(nh, T, dtype=torch.float64)
        for t in range(T):
            q = QR[:, t, :]                                   # (nh, n)
            o = torch.einsum("hn,hnd->hd", q, S)              # causal read
            if self.norm == "denom":
                o = o / ((q * z).sum(-1, keepdim=True) + self.eps)
            read[:, t] = o
            kn = q.norm(dim=-1)                               # (nh,)
            k_norm[:, t] = kn
            khat = q / kn.clamp_min(1e-30).unsqueeze(-1)
            live = kn > 0
            if live.any():
                un = khat.norm(dim=-1)[live]
                assert (un - 1.0).abs().max().item() < 1e-9, \
                    "runtime invariant: erase direction not unit-norm"
            proj = torch.einsum("hn,hnd->hd", khat, S)        # k̂ᵀ S_{t-1}
            erase_mass[:, t] = s[:, t] * proj.norm(dim=-1)
            S = S - (s[:, t].view(nh, 1, 1)
                     * khat.unsqueeze(-1) * proj.unsqueeze(1))
            S = S + q.unsqueeze(-1) * x[t].view(1, 1, d)      # raw-k write
            z = z + q                                         # T19: un-erased
        return read, {"s": s, "erase_mass": erase_mass, "k_norm": k_norm,
                      "S_final": S}

    def forward(self, h: torch.Tensor, input_ln=True, pos0=0, trace=False):
        """h: (T, d) residual stream (token embeddings). Returns final
        residual (T, d) and, if trace, per-level internals (mirror keys
        plus delta quantities when the K1 rule is on)."""
        x = h.to(torch.float64)
        T = x.shape[0]
        if input_ln:
            x = ln(x)
        pos = torch.arange(pos0, pos0 + T, dtype=torch.float64)
        traces = []
        for _ in range(self.n_layer):
            x_sp = F.relu(torch.einsum("td,hdn->htn", x, self.E))
            QR = rope_rotate(x_sp, self.freqs, pos) if self.rope else x_sp
            if self.delta is None:
                read, dtr = self._additive_read(QR, x)
            else:
                read, dtr = self._delta_read(QR, x)
            yKV = ln(read)
            y_sp = F.relu(torch.einsum("htd,hdn->htn", yKV, self.Ev))
            xy = x_sp * y_sp                                  # (nh, T, n)
            flat = xy.permute(1, 0, 2).reshape(T, self.nh * self.n)
            y = ln(flat @ self.Dc)
            if trace:
                traces.append(dict(x_in=x.clone(), q=x_sp.clone(),
                                   read=yKV.clone(), u=y_sp.clone(),
                                   fire=xy.clone(), out=y.clone(), **dtr))
            x = ln(x + y)
        return (x, traces) if trace else x


def from_p7(model, norm=None, delta=None) -> "MirrorBDH":
    """Build a MirrorBDH carrying a p7 BDH's weights (fp64 copies)."""
    cfg = model.config
    return MirrorBDH(model.encoder.detach(), model.encoder_v.detach(),
                     model.decoder.detach(), n_layer=cfg.n_layer,
                     norm=norm or cfg.norm, rope=cfg.rope, eps=cfg.eps,
                     delta=delta)


def logits_from(model, mirror_out: torch.Tensor) -> torch.Tensor:
    """Apply a p7 model's lm_head to a mirror residual, in fp64."""
    return mirror_out @ model.lm_head.weight.detach().to(torch.float64).t()
