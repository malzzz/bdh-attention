"""P10 grok-wave — rec forced-choice scorer with a pairing-pool axis.

Scores a checkpoint's recall binding on episodes whose key->value
pairings come from either the TRAIN grid (pool='train') or the
pre-registered held-out grid (pool='heldout', crc32(key|val)%10==0).
Comparing train-FC vs heldout-FC across dense checkpoints discriminates
grokking (train early, heldout late) from a late-acquisition transition
(both together). Reuses p10.fc_gate's checkpoint loader and the E1b
candidate-set FC mechanism.

Usage:
  python -m p10.grok_score --ckpt <ckpt.pt> --pool train --n 256 \
      --seed 100781 --out <out.json>
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from p7.gates import _pad_tensors                          # noqa: E402
from p7.data import eval_episodes                          # noqa: E402
from p7.data_tasks import V31                              # noqa: E402
from p9.e1b_forced_choice import candidates_for, wilson_ci  # noqa: E402
from p10.fc_gate import load_checkpoint                    # noqa: E402


@torch.no_grad()
def rec_fc(model, is_bdh, pool: str, n: int, seed: int, batch: int,
           device: str):
    eps = eval_episodes(seed, 4, n, pool=pool)
    rows, row_last, row_cand, row_ep, row_str = [], [], [], [], []
    for idx, ep in enumerate(eps):
        cands = candidates_for(ep, "rec")
        prefix = V31.enc(ep["ctx"] + ep["probe"])
        for c in cands:
            rows.append(prefix + [V31.stoi[c]])
            row_last.append(len(prefix) - 1)
            row_cand.append(V31.stoi[c])
            row_str.append(c)
            row_ep.append(idx)
    fn = (lambda xb: model(xb, need_state=False)[0]) if is_bdh \
        else (lambda xb: model(xb)[0])
    scores = []
    for g in range(0, len(rows), batch):
        sub = rows[g:g + batch]
        x, _l, cand = _pad_tensors(sub, row_cand[g:g + batch], device)
        last = torch.tensor(row_last[g:g + batch], device=device)
        lg = fn(x)
        lp = torch.log_softmax(
            lg[torch.arange(x.size(0), device=device), last].float(), -1)
        scores.append(lp[torch.arange(x.size(0), device=device),
                         cand].cpu())
    scores = torch.cat(scores).tolist()
    per_ep: dict[int, dict] = {}
    for r, idx in enumerate(row_ep):
        d = per_ep.setdefault(idx, {"ans": eps[idx]["answer"], "lp": {}})
        d["lp"][row_str[r]] = scores[r]
    correct = 0
    margins = []
    for idx, d in per_ep.items():
        ans, lp = d["ans"], d["lp"]
        best_other = max(v for c, v in lp.items() if c != ans)
        correct += int(lp[ans] > best_other)
        margins.append(lp[ans] - best_other)
    n_scored = len(per_ep)
    return {
        "fc": correct / n_scored if n_scored else None,
        "fc_ci": list(wilson_ci(correct, n_scored)),
        "n_scored": n_scored,
        "chance": 1.0 / 4,   # K=4 closed candidate set
        "mean_margin": sum(margins) / len(margins) if margins else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pool", choices=["train", "heldout"], required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, is_bdh, cfg_d = load_checkpoint(args.ckpt, args.device)
    res = rec_fc(model, is_bdh, args.pool, args.n, args.seed, args.batch,
                 args.device)
    res.update({"ckpt": args.ckpt, "pool": args.pool, "seed": args.seed,
                "is_bdh": is_bdh, "step": None})
    # recover step if present in the checkpoint payload
    try:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        res["step"] = ck.get("step")
    except Exception:
        pass
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[grok_score] pool={args.pool} step={res['step']} "
          f"fc={res['fc']:.4f} ci={[round(x, 4) for x in res['fc_ci']]}")


if __name__ == "__main__":
    main()
