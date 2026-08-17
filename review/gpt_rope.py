"""The control the repo does not have: the same nanoGPT baseline with RoPE
(relative positions) instead of learned absolute position embeddings.

BDH addresses its linear-attention state with RoPE phases, so a fixed-distance
read is a phase-difference match -- available essentially for free. The GPT
control has learned ABSOLUTE position embeddings, which must synthesize a
relative offset. If swapping only that makes the transformer learn the same
task, then the N2 'D' contrast is about positional encoding, not about
plasticity / recurrent state.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RoPEGPTConfig:
    n_layer: int = 12
    n_embd: int = 256
    n_head: int = 8
    block_size: int = 513
    vocab_size: int = 705
    window: int | None = None
    theta: float = 10000.0


def build_rope(hs, T, theta, device, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, hs, 2, device=device).float() / hs))
    t = torch.arange(T, device=device).float()
    f = torch.outer(t, inv)
    return torch.cos(f).to(dtype), torch.sin(f).to(dtype)


def apply_rope(x, cos, sin):
    # x: [B, nh, T, hs]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.n_head, self.n_embd, self.window = cfg.n_head, cfg.n_embd, cfg.window
        self.theta = cfg.theta

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        cos, sin = build_rope(hs, T, self.theta, x.device, q.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) / (hs ** 0.5)
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        if self.window is not None:
            idx = torch.arange(T, device=x.device)
            mask = mask & ((idx.unsqueeze(1) - idx.unsqueeze(0)) <= self.window)
        att = att.masked_fill(~mask, float('-inf'))
        y = F.softmax(att, dim=-1) @ v
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = Attn(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(nn.Linear(cfg.n_embd, 4 * cfg.n_embd), nn.GELU(),
                                 nn.Linear(4 * cfg.n_embd, cfg.n_embd))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class RoPEGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.lnf = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

    def forward(self, idx, targets=None):
        x = self.lnf(self.blocks(self.wte(idx)))
        return self.head(x), None
