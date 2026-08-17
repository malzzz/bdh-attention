"""8E.2 WriteSAE leg (C2, prereg §7.4) and its N6 trivial-readout controls.

A top-k sparse autoencoder over the write-side codes x_sparse^{(l*,h)}.
An SAE feature is a sparse nonnegative combination of addresses, hence a
linear direction over rows of S, so it stays exactly ablatable by the same
write algebra as a native address.

Headline operating point, fixed in the prereg: M = 2N = 8192, k = 16, one
SAE per head at l*.  N6: identically configured SAEs on token-shuffled
writes and on an untrained model's writes must both fail M1.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from p7.modeling import rope as rope_fn

import os
DEV = os.environ.get("P8E2_DEV", "cuda")


class TopKSAE(nn.Module):
    def __init__(self, n_in, n_feat, k):
        super().__init__()
        self.k = k
        w = torch.randn(n_in, n_feat) / np.sqrt(n_in)
        self.W_enc = nn.Parameter(w.clone())
        self.b_enc = nn.Parameter(torch.zeros(n_feat))
        self.W_dec = nn.Parameter(w.t().contiguous().clone())
        self.b_dec = nn.Parameter(torch.zeros(n_in))
        self.normalize()

    @torch.no_grad()
    def normalize(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(
            1e-8)

    def encode(self, x):
        pre = F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)
        v, i = torch.topk(pre, self.k, dim=-1)
        out = torch.zeros_like(pre)
        return out.scatter_(-1, i, v)

    def forward(self, x):
        f = self.encode(x)
        return f @ self.W_dec + self.b_dec, f


def train_sae(A_head, n_feat=8192, k=16, steps=3000, bs=2048, lr=3e-4,
              seed=0, dev=DEV, log=None):
    """A_head: [T, N] fp16 CPU codes for ONE head."""
    torch.manual_seed(seed)
    T, N = A_head.shape
    sae = TopKSAE(N, n_feat, k).to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    var = None
    with torch.enable_grad():
        for s in range(steps):
            idx = torch.randint(0, T, (bs,), generator=g)
            x = A_head[idx].to(dev).float()
            if var is None:
                var = float(((x - x.mean(0)) ** 2).sum(-1).mean())
            r, _f = sae(x)
            loss = ((r - x) ** 2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sae.normalize()
            if log is not None and s % 500 == 0:
                log.append([s, float(loss.detach()) / max(var, 1e-9)])
    return sae, float(loss.detach()) / max(var, 1e-9)


@torch.no_grad()
def encode_corpus(saes, A_cpu, N, out=None, dev=DEV, blk=8192):
    """[T, nh*M] fp16 feature-activation matrix from the native [T, nh*N]."""
    nh = len(saes)
    M = saes[0].W_dec.shape[0]
    T = A_cpu.shape[0]
    if out is None:
        out = torch.empty((T, nh * M), dtype=torch.float16)
    for s in range(0, T, blk):
        e = min(T, s + blk)
        a = A_cpu[s:e].to(dev).float()
        cols = []
        for h in range(nh):
            cols.append(saes[h].encode(a[:, h * N:(h + 1) * N]).half())
        out[s:e] = torch.cat(cols, dim=1).cpu()
        del a, cols
    return out


@torch.no_grad()
def sae_write_delta(saes, x_sparse, feats, r_phases, Vs, N, rope=True):
    """dS[h] = sum_t RoPE_t(sum_{f in F_h} a_f(t) D[f]) v_t^T -- the exact
    write contribution of a set of SAE features at one level."""
    nh = x_sparse.shape[0]
    M = saes[0].W_dec.shape[0]
    dS = torch.zeros((nh, N, Vs.shape[-1]), device=x_sparse.device,
                     dtype=torch.float32)
    for h in range(nh):
        fh = [f % M for f in feats if f // M == h]
        if not fh:
            continue
        x = x_sparse[h].float()                       # [T, N]
        f = saes[h].encode(x)[:, fh]                  # [T, |F|]
        rec = f @ saes[h].W_dec[fh]                   # [T, N]
        if rope:
            rec = rope_fn(r_phases[0, 0, :, :], rec.unsqueeze(0)).squeeze(0)
        dS[h] = rec.t() @ Vs
    return dS
