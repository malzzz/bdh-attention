"""N2 trainer: masked-loss curriculum for GPT (stage 0) and BDH (stage 1)."""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from n2.data import V, Streamer, eval_episodes, KEY_NOUNS
from n1.modeling_gpt import GPT, GPTConfig
from n1.modeling_bdh import BDH, BDHConfig

DEVICE = "cuda"


@torch.no_grad()
def gate_eval(model, kind, seed, k, filler_n, pool="eval", nonce_n=400,
              n=8, mode="content"):
    """Held-out binding EM (exact@1: argmax after the query = value)."""
    model.eval()
    eps = eval_episodes(seed, k, filler_n, pool=pool, n=n,
                        nonce_n=nonce_n, mode=mode)
    hits = tot = 0
    for ids, probes in eps:
        ctx = torch.tensor([ids], device=DEVICE)
        for key, val, q in probes:
            qids = torch.tensor([V.enc(q)], device=DEVICE)
            full = torch.cat([ctx, qids], dim=1)
            logits, _ = model(full)
            nxt = int(logits[0, -1].argmax())
            tot += 1
            if nxt == V.stoi[val]:
                hits += 1
    return hits / max(1, tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gpt", "bdh"], default="gpt")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--filler-lo", type=int, default=0)
    ap.add_argument("--filler-hi", type=int, default=0)
    ap.add_argument("--n-layer", type=int, default=12)
    ap.add_argument("--n-embd", type=int, default=256)
    ap.add_argument("--mode", choices=["content", "positional",
                     "symbolic"], default="content")
    ap.add_argument("--nonce-n", type=int, default=400)
    ap.add_argument("--gate-pool", choices=["eval", "train"], default="eval")
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--gate-every", type=int, default=500)
    ap.add_argument("--outdir", default="results/n2")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    if args.model == "gpt":
        cfg = GPTConfig(n_layer=args.n_layer, n_embd=args.n_embd,
                        n_head=8, block_size=args.block + 1,
                        vocab_size=V.size)
        model = GPT(cfg).to(DEVICE)
    else:
        cfg = BDHConfig(n_layer=6, n_embd=256, n_head=8,
                        mlp_internal_dim_multiplier=32, vocab_size=V.size)
        model = BDH(cfg).to(DEVICE)
    if args.resume:
        sd = torch.load(args.resume, map_location="cpu",
                        weights_only=False)["model"]
        model.load_state_dict(sd)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params/1e6:.2f}M", flush=True)

    stream = Streamer(args.seed + 1,
                      {"k": args.k, "filler": (args.filler_lo, args.filler_hi),
                       "nonce_n": args.nonce_n, "mode": args.mode})
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.1)
    warmup = min(200, args.steps // 10)

    def get_lr(it):
        if it < warmup:
            return args.lr * (it + 1) / warmup
        ratio = (it - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * ratio)))

    log_path = os.path.join(
        args.outdir,
        f"train_{args.model}_k{args.k}_f{args.filler_lo}-{args.filler_hi}"
        f"_s{args.seed}.jsonl")
    t0 = time.time()
    for it in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = get_lr(it)
        xb, yb, mb = stream.batch(args.batch, args.block, DEVICE)
        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(xb)
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                 yb.view(-1), reduction="none")
            denom = mb.sum().clamp_min(1)
            loss = (ce * mb.view(-1)).sum() / denom
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % args.gate_every == 0 or it == args.steps - 1:
            em = gate_eval(model, args.model, 777, max(1, args.k),
                           args.filler_hi, pool=args.gate_pool,
                           nonce_n=args.nonce_n, mode=args.mode)
            rec = {"it": it, "loss": float(loss), "gate_em": em,
                   "dt": time.time() - t0}
            print(rec, flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    ckpt = os.path.join(
        args.outdir,
        f"ckpt_{args.model}_k{args.k}_{args.mode[:4]}"
        f"_f{args.filler_lo}-{args.filler_hi}_s{args.seed}.pt")
    torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt)
    print("saved", ckpt, flush=True)


if __name__ == "__main__":
    main()
