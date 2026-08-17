"""P7-C: state anatomy by exact write surgery (P7_RESEARCH §4, mechanist E1).

S is linear in its writes, so counterfactual states are exact arithmetic:
  delete   — S' = S - sum_{t in fact} k_t v_t^T   (z likewise)
  filler-  — same count of random filler writes (surgery artifact control)
  by-level — deletion at one level only
  channels — zero rotating vs quasi-static channels within the fact writes
  transplant — add fact writes into a filler-only state, probe there,
               optionally re-rotated by delta positions
Every condition is gated by the no-op identity test (rebuild-all == plain
forward, <= 1e-3 rel) per episode. n episodes per condition; EM + gold
logit drop reported.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p7.data import V, make_episode, _tok, FILLER
from p7.modeling import BDHState, rope as rope_fn
from p7.ledger import run_with_ledger, state_from_ledger
from p7.battery import load

DEV = "cuda"


def rotating_mask(model, period_thresh=512):
    """Boolean [N]: channels completing >= 1 period within period_thresh."""
    f = model.freqs.view(-1)
    return (1.0 / f) < period_thresh


@torch.no_grad()
def build_state(model, ledger, remove=None, only_level=None,
                zero_channels=None, T_ctx=None):
    """Full-context state minus `remove` token indices (all levels or one),
    with optional channel zeroing applied to the *removed-then-readded*
    fact writes. Returns BDHState with batch dim."""
    cfg = model.config
    st = BDHState(cfg.n_layer)
    for lv in range(cfg.n_layer):
        keep = list(range(T_ctx))
        if remove is not None and (only_level is None or lv == only_level):
            keep = [t for t in keep if t not in remove]
        S, z = state_from_ledger(ledger, lv, keep)
        if zero_channels is not None and remove is not None and \
                (only_level is None or lv == only_level):
            rm = sorted(remove)
            K = ledger["K"][lv][:, rm, :].clone()
            K[:, :, zero_channels] = 0.0
            Vs = ledger["V"][lv][rm, :]
            S = S + torch.einsum("hmn,md->hnd", K, Vs)
            z = z + K.sum(dim=1)
        st.S[lv] = S.unsqueeze(0)
        st.z[lv] = z.unsqueeze(0) if cfg.norm == "denom" else None
    return st


@torch.no_grad()
def probe_em(model, st, probe_ids, pos0, gold):
    x = torch.tensor([probe_ids], device=DEV)
    lg, _ = model(x, state=st, write=False, pos0=pos0)
    return int(lg[0, -1].argmax()) == gold, float(lg[0, -1, gold])


@torch.no_grad()
def run(model, n=100, seed=11000, K=2):
    rng = random.Random(seed)
    rot = rotating_mask(model)
    conds = ["noop", "del_fact", "del_filler", "keep_static_only",
             "keep_rot_only", "transplant"]
    conds += [f"del_fact_L{l}" for l in range(model.config.n_layer)]
    res = {c: {"em": 0, "glogit": 0.0} for c in conds}
    used = 0
    for _ in range(n):
        ep = make_episode(rng, K, pool="any", gap_hi=8, long_tail=False)
        ctx_ids = V.enc(ep["ctx"])
        probe_ids = V.enc(ep["probe"])
        gold = V.stoi[ep["answer"]]
        full = torch.tensor([V.enc(ep["ctx"] + ep["probe"])], device=DEV)
        lg_ref = model(full)[0][0, -1]
        _, _, led = run_with_ledger(model, full)
        # fact token span of the probed fact (7 template tokens)
        vpos = ep["fact_val_pos"][ep["probe_i"]]
        fact_span = set(range(vpos - 5, vpos + 2))
        # matched filler tokens (same count, outside every fact span)
        all_fact = set()
        for vp in ep["fact_val_pos"]:
            all_fact |= set(range(vp - 5, vp + 2))
        filler_pool = [t for t in range(len(ctx_ids)) if t not in all_fact]
        if len(filler_pool) < len(fact_span):
            continue
        used += 1
        fill_span = set(rng.sample(filler_pool, len(fact_span)))
        T_ctx = len(ctx_ids)
        pos0 = T_ctx

        def score(c, st):
            em, gl = probe_em(model, st, probe_ids, pos0, gold)
            res[c]["em"] += em
            res[c]["glogit"] += gl

        st = build_state(model, led, T_ctx=T_ctx)
        em0, gl0 = probe_em(model, st, probe_ids, pos0, gold)
        ident = abs(gl0 - float(lg_ref[gold]))
        assert ident < max(1e-3 * abs(float(lg_ref[gold])), 1e-2), \
            f"identity test failed: {ident}"
        res["noop"]["em"] += em0
        res["noop"]["glogit"] += gl0
        score("del_fact", build_state(model, led, remove=fact_span,
                                      T_ctx=T_ctx))
        score("del_filler", build_state(model, led, remove=fill_span,
                                        T_ctx=T_ctx))
        # channel split: remove fact writes, re-add with channels zeroed
        score("keep_static_only",
              build_state(model, led, remove=fact_span,
                          zero_channels=rot, T_ctx=T_ctx))
        score("keep_rot_only",
              build_state(model, led, remove=fact_span,
                          zero_channels=~rot, T_ctx=T_ctx))
        for lv in range(model.config.n_layer):
            score(f"del_fact_L{lv}",
                  build_state(model, led, remove=fact_span, only_level=lv,
                              T_ctx=T_ctx))
        # transplant: fact writes alone on top of a filler-only context
        donor_toks: list[str] = []
        while len(donor_toks) < T_ctx:
            donor_toks.extend(_tok(rng.choice(FILLER)))
        donor = torch.tensor([V.enc(donor_toks[:T_ctx])], device=DEV)
        _, _, led_d = run_with_ledger(model, donor)
        std = BDHState(model.config.n_layer)
        fs = sorted(fact_span)
        for lv in range(model.config.n_layer):
            Sd, zd = state_from_ledger(led_d, lv, list(range(T_ctx)))
            Kf = led["K"][lv][:, fs, :]
            Vf = led["V"][lv][fs, :]
            Sd = Sd + torch.einsum("hmn,md->hnd", Kf, Vf)
            zd = zd + Kf.sum(dim=1)
            std.S[lv] = Sd.unsqueeze(0)
            std.z[lv] = zd.unsqueeze(0) if model.config.norm == "denom" \
                else None
        score("transplant", std)
    return {c: {"em": v["em"] / used, "gold_logit": v["glogit"] / used}
            for c, v in res.items()}, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model, a, sd = load(args.ckpt)
    assert a["model"] == "bdh"
    out, used = run(model, n=args.n, K=args.k)
    rep = {"ckpt": args.ckpt, "tag": a["tag"], "K": args.k, "n_used": used,
           "conditions": out}
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
