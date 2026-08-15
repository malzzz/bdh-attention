"""N1 eval battery (N1_DESIGN.md §conditions). Runs a trained checkpoint
through the conditions table and scores exact-match on decoded bytes.

Conditions:
  bdh-full   recurrent state over facts+filler (the memory claim)
  bdh-reset  state zeroed before the probe (no-memory floor)
  bdh-nofact state built from a filler-only episode (specificity control)
  bdh-delta  eval-time Infini Linear+Delta writes (update arm ablation)
  gpt-full   GPT baseline, full attention (upper bound)
  gpt-win    GPT baseline, hard window 128 (floor)
  dict       byte n-gram table over the episode (boring baseline)
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from n1.data import eval_episodes
from n1.modeling_bdh import BDH, BDHConfig, BDHState
from n1.modeling_gpt import GPT, GPTConfig

DEVICE = "cuda"


def load_bdh(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    cfg = BDHConfig(n_layer=a["n_layer"], n_embd=a["n_embd"],
                    n_head=a["n_head"],
                    mlp_internal_dim_multiplier=a["mult"], norm=a["norm"])
    m = BDH(cfg).to(DEVICE).eval()
    m.load_state_dict(ck["model"])
    return m, cfg


def load_gpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    cfg = GPTConfig(n_layer=a["n_layer"], n_embd=a["n_embd"],
                    n_head=a["n_head"], block_size=a["block"] + 1,
                    window=a.get("window"))
    m = GPT(cfg).to(DEVICE).eval()
    m.load_state_dict(ck["model"])
    return m


def em_score(gen_bytes: bytes, value: str) -> bool:
    vb = value.encode("ascii")
    return gen_bytes[:len(vb)] == vb


@torch.no_grad()
def bdh_generate(model, cfg, context: list[int], probe: list[int],
                 value: str, reset: bool = False, delta: bool = False,
                 max_extra: int = 6):
    state = BDHState(cfg.n_layer)
    pos = 0
    for t in context:
        _, state = model.step(torch.tensor([t], device=DEVICE), state, pos,
                              delta=delta)
        pos += 1
    if reset:
        state.reset()
        pos = 0
    logits = None
    for i, t in enumerate(probe):
        logits, state = model.step(torch.tensor([t], device=DEVICE), state,
                                   pos, delta=delta)
        pos += 1
    gen = []
    for _ in range(len(value.encode()) + max_extra):
        nxt = int(logits[0, -1].argmax())
        gen.append(nxt)
        logits, state = model.step(torch.tensor([nxt], device=DEVICE),
                                   state, pos, delta=delta)
        pos += 1
    return bytes(gen)


@torch.no_grad()
def gpt_generate(model, context: list[int], probe: list[int], value: str,
                 max_extra: int = 6):
    ids = torch.tensor([context + probe], device=DEVICE)
    out = model.generate_from(ids, len(value.encode()) + max_extra)
    return bytes(out[0, len(context) + len(probe):].tolist())


def dict_answer(context: list[int], probe: list[int], value: str,
                max_n: int = 8, max_extra: int = 6):
    table = {}
    full = context
    for t in range(len(full) - 1):
        for n in range(1, max_n + 1):
            if t + 1 < n:
                break
            table.setdefault(tuple(full[t + 1 - n:t + 1]), {})
            d = table[tuple(full[t + 1 - n:t + 1])]
            d[full[t + 1]] = d.get(full[t + 1], 0) + 1
    stream = list(context) + list(probe)
    gen = []
    for _ in range(len(value.encode()) + max_extra):
        nxt = None
        for n in range(min(max_n, len(stream)), 0, -1):
            counts = table.get(tuple(stream[-n:]))
            if counts:
                nxt = max(counts, key=counts.get)
                break
        if nxt is None:
            break
        gen.append(nxt)
        stream.append(nxt)
    return bytes(gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bdh-ckpt", required=True)
    ap.add_argument("--gpt-full-ckpt", required=True)
    ap.add_argument("--gpt-win-ckpt", required=True)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--revision-seed", type=int, default=888)
    ap.add_argument("--out", default="results/n1/battery.jsonl")
    args = ap.parse_args()

    model, cfg = load_bdh(args.bdh_ckpt)
    gpt_full = load_gpt(args.gpt_full_ckpt)
    gpt_win = load_gpt(args.gpt_win_ckpt)

    eps = eval_episodes(args.seed, k=8, filler_sentences=6, n_episodes=8)
    eps_nofact = eval_episodes(args.seed, k=8, filler_sentences=6,
                               n_episodes=8, with_facts=False)
    eps_rev = eval_episodes(args.revision_seed, k=4, filler_sentences=8,
                            n_episodes=8, with_revision=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def run_set(tag, episodes, targets_key="probes"):
        conds = ("bdh-full", "bdh-reset", "bdh-nofact",
                 "gpt-full", "gpt-win", "dict")
        agg = {c: [] for c in conds}
        agg_form = {(c, f): [] for c in conds for f in ("same", "reform")}
        for i, ep in enumerate(episodes):
            ctx = ep["context"]
            nf = eps_nofact[i]["context"] if tag == "main" else ctx
            for key, qtext, value in ep["probes"]:
                form = "same" if qtext.startswith("the word for") else "reform"
                qb = list(qtext.encode("ascii"))
                scores = {
                    "bdh-full": em_score(
                        bdh_generate(model, cfg, ctx, qb, value), value),
                    "bdh-reset": em_score(
                        bdh_generate(model, cfg, ctx, qb, value, reset=True),
                        value),
                    "bdh-nofact": em_score(
                        bdh_generate(model, cfg, nf, qb, value), value),
                    "gpt-full": em_score(
                        gpt_generate(gpt_full, ctx, qb, value), value),
                    "gpt-win": em_score(
                        gpt_generate(gpt_win, ctx, qb, value), value),
                    "dict": em_score(dict_answer(ctx, qb, value), value),
                }
                for c, s in scores.items():
                    agg[c].append(s)
                    agg_form[(c, form)].append(s)
        rec = {"set": tag,
               **{c: round(sum(v) / len(v), 3) for c, v in agg.items()},
               "by_form": {f"{c}/{f}": round(sum(v) / len(v), 3)
                           for (c, f), v in agg_form.items() if v}}
        print(rec, flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")

    run_set("main", eps)

    # update arm: additive vs delta on revision episodes (delta needs the
    # denominator state, i.e. norm != raw; reported null on the raw arm)
    use_delta = cfg.norm != "raw"
    agg = {"bdh-full-add": [], "bdh-full-delta": []}
    for ep in eps_rev:
        ctx = ep["context"]
        for key, qtext, value in ep["probes"]:
            qb = list(qtext.encode("ascii"))
            agg["bdh-full-add"].append(em_score(
                bdh_generate(model, cfg, ctx, qb, value), value))
            if use_delta:
                agg["bdh-full-delta"].append(em_score(
                    bdh_generate(model, cfg, ctx, qb, value, delta=True),
                    value))
    rec = {"set": "update",
           "bdh-full-add": round(sum(agg["bdh-full-add"])
                                 / len(agg["bdh-full-add"]), 3),
           "bdh-full-delta": (round(sum(agg["bdh-full-delta"])
                                    / len(agg["bdh-full-delta"]), 3)
                              if use_delta else None)}
    print(rec, flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("battery done")


if __name__ == "__main__":
    main()
