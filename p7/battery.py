"""P7 eval battery (P7_DESIGN §5). One JSON per checkpoint.

Co-primary endpoints per arm:
  - clean EM x eval-K on held-out pairings (answer never in context)
  - key-sensitivity: in-context key sweep (argmax must track the probed key)
  - wrong-key leakage (emitting a stored value for an absent key)
  - distribution scores (gold logprob, stored-value mass, margin,
    prior-fallback rate)
BDH extras: state isolation (full/reset/nofact, position-correct reads,
identity-gated), counterfactual probe position sweep, activation census,
eval depth sweep.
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
from p7.data import V, eval_episodes, make_episode, KEY_NOUNS, FILLER, _tok
from p7.modeling import BDH, BDHConfig, BDHState

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "review"))
from gpt_rope import RoPEGPT, RoPEGPTConfig

DEV = "cuda"


def load(ck_path: str):
    sd = torch.load(ck_path, map_location="cpu", weights_only=False)
    a = sd["args"]
    if a["model"] == "bdh":
        cfg = BDHConfig(**sd["cfg"])
        m = BDH(cfg)
    else:
        cfg = RoPEGPTConfig(**sd["cfg"])
        m = RoPEGPT(cfg)
    m.load_state_dict(sd["model"])
    return m.to(DEV).eval(), a, sd


def wilson(h: int, n: int):
    if n == 0:
        return (0.0, 0.0)
    p, z = h / n, 1.96
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


@torch.no_grad()
def probe_logits(model, a, ctx_ids, probe_ids):
    ids = ctx_ids + probe_ids
    if a.get("trunc"):
        ids = ids[-a["trunc"]:]
    x = torch.tensor([ids], device=DEV)
    return model(x)[0][0, -1].float()


@torch.no_grad()
def core_table(model, a, n=200, seed=1000):
    out = {}
    for K in (1, 2, 4, 6, 8):
        eps = eval_episodes(seed + K, K, n, pool="heldout")
        hits = 0
        gold_lp, stored_mass, margins, fallback = [], [], [], 0
        by_dist = {}
        for ep in eps:
            lg = probe_logits(model, a, V.enc(ep["ctx"]), V.enc(ep["probe"]))
            p = F.softmax(lg, dim=-1)
            gold = V.stoi[ep["answer"]]
            stored = [V.stoi[v] for v in ep["vals"]]
            am = int(lg.argmax())
            hit = am == gold
            hits += hit
            gold_lp.append(float(torch.log(p[gold] + 1e-12)))
            stored_mass.append(float(p[stored].sum()))
            others = [s for s in stored if s != gold]
            margins.append(float(lg[gold] - (lg[others].max() if others
                                             else lg[gold] - 99.0)))
            if am not in stored:
                fallback += 1
            b = min(ep["dist"] // 50, 7)
            by_dist.setdefault(b, [0, 0])
            by_dist[b][0] += hit
            by_dist[b][1] += 1
        lo, hi = wilson(hits, n)
        out[f"K{K}"] = {
            "em": hits / n, "ci": [round(lo, 3), round(hi, 3)],
            "gold_logprob": sum(gold_lp) / n,
            "stored_mass": sum(stored_mass) / n,
            "margin": sum(margins) / n,
            "fallback_rate": fallback / n,
            "em_by_dist50": {k: [v[0] / v[1], v[1]]
                             for k, v in sorted(by_dist.items())},
        }
    return out


@torch.no_grad()
def key_sensitivity(model, a, n=100, seed=2000):
    """K=4 contexts; probe all 4 in-context keys + 2 absent keys."""
    eps = eval_episodes(seed, 4, n, pool="heldout")
    rng = random.Random(seed)
    track_all, per_probe_hits, per_probe_tot = 0, 0, 0
    same_answer, wrong_key_stored = 0, 0
    for ep in eps:
        ctx = V.enc(ep["ctx"])
        stored = [V.stoi[v] for v in ep["vals"]]
        answers = []
        ok = True
        for i, k in enumerate(ep["keys"]):
            q = _tok(f"the word for {k} is")
            lg = probe_logits(model, a, ctx, V.enc(q))
            am = int(lg.argmax())
            answers.append(am)
            per_probe_tot += 1
            if am == stored[i]:
                per_probe_hits += 1
            else:
                ok = False
        track_all += ok
        if len(set(answers)) == 1:
            same_answer += 1
        absent = rng.sample([k for k in KEY_NOUNS if k not in ep["keys"]], 2)
        for k in absent:
            q = _tok(f"the word for {k} is")
            lg = probe_logits(model, a, ctx, V.enc(q))
            if int(lg.argmax()) in stored:
                wrong_key_stored += 1
    return {"per_probe_em": per_probe_hits / per_probe_tot,
            "all4_track_rate": track_all / n,
            "query_blind_rate": same_answer / n,
            "wrongkey_stored_leak": wrong_key_stored / (2 * n)}


@torch.no_grad()
def state_isolation(model, a, n=200, seed=3000, K=4):
    """BDH only: full vs reset vs nofact, position-correct reads."""
    eps = eval_episodes(seed, K, n, pool="heldout")
    rng = random.Random(seed)
    res = {c: 0 for c in ("full", "reset", "nofact")}
    ident = 0.0
    for i, ep in enumerate(eps):
        ctx = V.enc(ep["ctx"])
        q = V.enc(ep["probe"])
        gold = V.stoi[ep["answer"]]
        x_ctx = torch.tensor([ctx], device=DEV)
        x_q = torch.tensor([q], device=DEV)
        _, st = model(x_ctx)
        lg_full, _ = model(x_q, state=st, write=False, pos0=len(ctx))
        if i < 20:   # identity gate on a subsample
            lg_one = model(torch.tensor([ctx + q], device=DEV))[0]
            ident = max(ident, float((lg_one[0, -1] - lg_full[0, -1])
                                     .abs().max()))
        res["full"] += int(lg_full[0, -1].argmax()) == gold
        lg_r, _ = model(x_q, state=None, pos0=len(ctx))
        res["reset"] += int(lg_r[0, -1].argmax()) == gold
        filler_toks: list[str] = []
        while len(filler_toks) < len(ctx):
            filler_toks.extend(_tok(rng.choice(FILLER)))
        filler_ids = V.enc(filler_toks[:len(ctx)])
        _, st_nf = model(torch.tensor([filler_ids], device=DEV))
        lg_nf, _ = model(x_q, state=st_nf, write=False, pos0=len(filler_ids))
        res["nofact"] += int(lg_nf[0, -1].argmax()) == gold
    return {"identity_max_dlogit": ident,
            **{k: v / n for k, v in res.items()}}


@torch.no_grad()
def counterfactual_pos(model, a, n=50, seed=4000, K=4):
    """EM as a function of the RoPE position the probe is read at."""
    eps = eval_episodes(seed, K, n, pool="heldout")
    positions = list(range(0, 480, 40))
    hits = {p: 0 for p in positions}
    true_hits = 0
    for ep in eps:
        ctx = V.enc(ep["ctx"])
        _, st = model(torch.tensor([ctx], device=DEV))
        q = torch.tensor([V.enc(ep["probe"])], device=DEV)
        gold = V.stoi[ep["answer"]]
        for p0 in positions:
            lg, _ = model(q, state=st, write=False, pos0=p0)
            hits[p0] += int(lg[0, -1].argmax()) == gold
        lg, _ = model(q, state=st, write=False, pos0=len(ctx))
        true_hits += int(lg[0, -1].argmax()) == gold
    return {"true_pos_em": true_hits / n,
            "by_pos": {p: h / n for p, h in hits.items()}}


@torch.no_grad()
def census(model, n=30, seed=5000):
    """Activation densities at the probe's last token, per level."""
    eps = eval_episodes(seed, 4, n, pool="heldout")
    cfg = model.config
    dens = {"x": [0.0] * cfg.n_layer, "y": [0.0] * cfg.n_layer,
            "gate": [0.0] * cfg.n_layer}
    for ep in eps:
        ids = torch.tensor([V.enc(ep["ctx"] + ep["probe"])], device=DEV)
        x_seq = model.ln(model.embed(ids))
        T = ids.shape[1]
        r_phases = (torch.arange(T, device=DEV).view(1, 1, -1, 1)
                    .to(model.freqs.dtype) * model.freqs)
        st = BDHState(cfg.n_layer)
        for lv in range(cfg.n_layer):
            x_latent = torch.einsum("btd,hdn->bhtn", x_seq, model.encoder)
            x_sp = F.relu(x_latent)
            from p7.modeling import rope as rope_fn
            QR = rope_fn(r_phases, x_sp.to(torch.float32)).to(x_sp.dtype) \
                if cfg.rope else x_sp
            Vv = x_seq.unsqueeze(1).expand(-1, cfg.n_head, -1, -1).contiguous()
            yKV = model.ln(model.attend(QR, Vv, lv, st))
            y_sp = F.relu(yKV @ model.encoder_v)
            g = x_sp * y_sp
            dens["x"][lv] += float((x_sp[0, :, -1] > 0).float().mean()) / n
            dens["y"][lv] += float((y_sp[0, :, -1] > 0).float().mean()) / n
            dens["gate"][lv] += float((g[0, :, -1] > 0).float().mean()) / n
            xy = g.transpose(1, 2).reshape(1, 1, T, cfg.n_head * model.N)
            x_seq = model.ln(x_seq + model.ln(xy @ model.decoder).squeeze(1))
    return dens


@torch.no_grad()
def depth_sweep(model, a, n=100, seed=6000):
    out = {}
    for L in (1, 2, 3, 4, 6, 8, 12, 18, 24):
        hits = {1: 0, 4: 0}
        for K in (1, 4):
            eps = eval_episodes(seed + K, K, n, pool="heldout")
            for ep in eps:
                ids = torch.tensor([V.enc(ep["ctx"] + ep["probe"])],
                                   device=DEV)
                lg, _ = model(ids, n_layer_override=L)
                hits[K] += int(lg[0, -1].argmax()) == V.stoi[ep["answer"]]
        out[L] = {"em_k1": hits[1] / n, "em_k4": hits[4] / n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    model, a, sd = load(args.ckpt)
    is_bdh = a["model"] == "bdh"
    tag = a["tag"]
    n = 50 if args.fast else args.n
    rep = {"ckpt": args.ckpt, "tag": tag, "step": sd.get("step"),
           "n_params": sd.get("n_params"), "cfg": sd.get("cfg")}
    rep["core"] = core_table(model, a, n=n)
    rep["key_sensitivity"] = key_sensitivity(model, a, n=max(50, n // 2))
    if is_bdh:
        rep["state_isolation"] = state_isolation(model, a, n=n)
        rep["counterfactual_pos"] = counterfactual_pos(model, a,
                                                       n=max(25, n // 4))
        rep["census"] = census(model)
        rep["depth_sweep"] = depth_sweep(model, a, n=max(50, n // 2))
    out = args.out or f"results/p7/battery_{tag}.json"
    with open(out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in ("tag", "core", "key_sensitivity")},
                     indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
