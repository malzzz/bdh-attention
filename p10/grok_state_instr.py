"""P10 grok-wave — BDH state instrumentation across the grokking transition.

Hypothesis under test (entry 018 stretch): the late competence transition
is when the address geometry becomes organized enough for the recurrent
memory operator to work. Measures, per checkpoint, per level:

  1. state-retrieval margin: read the post-fact state S with each fact's
     own key, compare the retrieved direction to the stored value
     (cosine) and to the best OTHER stored value (margin). A pure MEMORY
     read — no LM head, no generation.
  2. address participation ratio of the write-address code
     (how distributed writes are across the N addresses).
  3. address-code sparsity (fraction of near-zero address dims).
  4. state norm ||S|| and denominator norm ||z||.

Hooks BDH._level to capture per-level keys (QR) and the accumulated
state, then computes the metrics. Runs the FACTS-only prefix through the
stateful forward (write=True), so S holds the stored bindings.

Usage:
  python -m p10.grok_state_instr --ckpt <ckpt.pt> --n-ep 32 --out <json>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from p7.data import make_episode                            # noqa: E402
from p7.data_tasks import V31                               # noqa: E402
from p7.modeling import BDH, BDHConfig, BDHState            # noqa: E402


def load_model(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg_d = dict(ck["cfg"])
    cfg_d.pop("grad_ckpt", None)
    model = BDH(BDHConfig(**cfg_d)).to(device)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if unexpected:
        raise ValueError(f"unexpected keys: {unexpected[:5]}")
    model.eval()
    return model


def participation_ratio(a: torch.Tensor) -> float:
    """a: [N] non-negative activations. PR = (sum a)^2 / sum(a^2)."""
    a = a.float().clamp_min(0)
    s = a.sum()
    s2 = (a * a).sum()
    return float((s * s / (s2 + 1e-12)))


@torch.no_grad()
def instrument_episode(model, ep: dict, device: str):
    """Run the facts-only prefix through the stateful forward, capturing
    per-level keys + state; return per-level metrics."""
    # facts-only prefix = ctx up to (and including) the last fact value.
    # fact_val_pos are positions within ctx of each VALUE token.
    ctx = ep["ctx"]
    last_fact_val = max(ep["fact_val_pos"])
    prefix_tokens = ctx[:last_fact_val + 1]           # facts only
    idx = torch.tensor([V31.enc(prefix_tokens)], device=device)  # [1,T]
    T = idx.shape[1]
    # fact key/value positions within the prefix
    key_pos = [p - 2 for p in ep["fact_val_pos"]]     # KEY is 2 before VALUE
    val_pos = list(ep["fact_val_pos"])

    captured = {"QR": {}, "x_seq": {}, "S": {}, "z": {}}
    L = model.config.n_layer

    orig_level = model._level

    def hooked_level(x_seq, r_phases, level, state, erase_mass=None,
                     decay_log=None):
        # capture the input x_seq and the keys QR for this level
        captured["x_seq"][level] = x_seq.detach().clone()
        cfg = model.config
        x_latent = torch.einsum("btd,hdn->bhtn", x_seq, model.encoder)
        x_sparse = F.relu(x_latent)
        if cfg.rope:
            from p7.modeling import rope
            QR = rope(r_phases, x_sparse.to(torch.float32)).to(x_sparse.dtype)
        else:
            QR = x_sparse
        captured["QR"][level] = QR.detach().clone()
        out = orig_level(x_seq, r_phases, level, state, erase_mass,
                         decay_log)
        if state is not None:
            captured["S"][level] = state.S[level].detach().clone()
            if state.z[level] is not None:
                captured["z"][level] = state.z[level].detach().clone()
        return out

    model._level = hooked_level
    try:
        state = BDHState(L)
        _logits, state = model(idx, state=state, write=True, need_state=True)
    finally:
        model._level = orig_level

    # per-level metrics
    per_level = []
    for lev in range(L):
        S = captured["S"].get(lev)
        QR = captured["QR"].get(lev)
        z = captured["z"].get(lev)
        if S is None or QR is None:
            continue
        # S: [1, nh, N, D]; QR: [1, nh, T, N]
        S_l = S[0].float()                       # [nh, N, D]
        QR_l = QR[0].float()                     # [nh, T, N]
        z_l = z[0].float() if z is not None else None   # [nh, N]
        nh, N, D = S_l.shape

        # state-retrieval: for each fact, read S with the fact's key.
        # S stores level-`lev` input representations (Vv = x_seq), so the
        # correct value reference is the captured x_seq at the value
        # position, NOT model.embed (which is level-0 space).
        x_seq_l = captured["x_seq"][lev][0].float()     # [T, D]
        margins = []
        retrievals = []
        for fi in range(len(key_pos)):
            kp = key_pos[fi]
            key_vec = QR_l[:, kp, :]             # [nh, N]  (fact key)
            # read: key @ S -> [nh, D]; S_l is [nh, N, D]
            retr = torch.einsum("hn,hnd->hd", key_vec, S_l)
            if z_l is not None:
                den = torch.einsum("hn,hn->h", key_vec, z_l)  # [nh]
                retr = retr / (den.unsqueeze(-1) + 1e-6)
            retr = retr.mean(0)                   # [D] average over heads
            retrievals.append(retr)
        # retrieval margin: cosine(retrieval_i, value_i) minus best
        # cosine(retrieval_i, value_j, j != i). Value reference = the
        # captured level-`lev` input at each fact's value position.
        vdir = torch.stack([x_seq_l[val_pos[fi]] for fi in range(len(val_pos))])
        vdir = F.normalize(vdir, dim=-1)          # [K, D]
        for fi in range(len(retrievals)):
            r_i = F.normalize(retrievals[fi], dim=-1)   # [D]
            sims = vdir @ r_i                      # [K]
            correct_sim = sims[fi].item()
            others = [sims[j].item() for j in range(len(sims)) if j != fi]
            margin = correct_sim - max(others)
            margins.append(margin)

        # address participation ratio + sparsity from the address code
        # at the fact KEY positions
        addr = QR_l[:, key_pos, :].abs()          # [nh, K, N]
        addr_flat = addr.reshape(-1, N)           # [nh*K, N]
        pr = float(torch.mean(torch.tensor(
            [participation_ratio(addr_flat[r]) for r in range(addr_flat.shape[0])]
        )).item())
        sparsity = float((addr_flat < 1e-3).float().mean().item())
        state_norm = float(S_l.norm().item())
        z_norm = float(z_l.norm().item()) if z_l is not None else 0.0

        per_level.append({
            "level": lev,
            "retrieval_margin": float(sum(margins) / len(margins)),
            "participation_ratio": pr,
            "addr_sparsity": sparsity,
            "state_norm": state_norm,
            "z_norm": z_norm,
        })
    return per_level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n-ep", type=int, default=32)
    ap.add_argument("--seed", type=int, default=781)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = load_model(args.ckpt, args.device)
    rng = random.Random(args.seed)
    agg = {}
    n_used = 0
    for e in range(args.n_ep):
        ep = make_episode(rng, 4, pool="heldout", gap_hi=8, long_tail=True)
        per_level = instrument_episode(model, ep, args.device)
        for pl in per_level:
            lev = pl["level"]
            agg.setdefault(lev, {k: [] for k in
                                 ["retrieval_margin", "participation_ratio",
                                  "addr_sparsity", "state_norm", "z_norm"]})
            for k in agg[lev]:
                agg[lev][k].append(pl[k])
        n_used += 1

    out = {"ckpt": args.ckpt, "n_ep": n_used, "levels": {}}
    for lev in sorted(agg):
        out["levels"][str(lev)] = {
            k: round(sum(v) / len(v), 5) for k, v in agg[lev].items()}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[grok_state_instr] {args.ckpt} -> {args.out} ({n_used} eps)")
    for lev in sorted(agg):
        m = out["levels"][str(lev)]
        print(f"  L{lev}: retr_margin={m['retrieval_margin']:+.4f} "
              f"PR={m['participation_ratio']:.1f} "
              f"sparsity={m['addr_sparsity']:.3f} "
              f"|S|={m['state_norm']:.1f}")


if __name__ == "__main__":
    main()
