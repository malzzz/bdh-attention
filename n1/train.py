"""N1 training loop (nanoGPT-style), BDH or GPT, bf16 AMP.

Logs val loss AND a quick recall-EM probe every eval_freq (bdh-poc
lesson: endpoint-only evaluation misses mid-training signal).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from n1.data import EpisodeStreamer, eval_episodes
from n1.modeling_bdh import BDH, BDHConfig, BDHState
from n1.modeling_gpt import GPT, GPTConfig

DEVICE = "cuda"


def build_model(args):
    if args.model == "bdh":
        cfg = BDHConfig(n_layer=args.n_layer, n_embd=args.n_embd,
                        n_head=args.n_head,
                        mlp_internal_dim_multiplier=args.mult,
                        norm=args.norm, dropout=args.dropout)
        return BDH(cfg), cfg
    cfg = GPTConfig(n_layer=args.n_layer, n_embd=args.n_embd,
                    n_head=args.n_head, block_size=args.block + 1,
                    window=args.window)
    return GPT(cfg), cfg


def n_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def quick_recall_em(model, args, seed=777, n_ep=4):
    """Fraction of first-query exact matches, bdh-full condition."""
    eps = eval_episodes(seed, k=4, filler_sentences=6, n_episodes=n_ep)
    hits = 0
    total = 0
    for ep in eps:
        ctx = torch.tensor([ep["context"]], device=DEVICE)
        if args.model == "bdh":
            state = BDHState(model.config.n_layer)
            model(ctx, state)
            key, qtext, value = ep["probes"][0]
            qb = torch.tensor(list(qtext.encode("ascii")), device=DEVICE)
            pos = len(ep["context"])
            gen = []
            for t in qb:
                logits, state = model.step(t.view(1, 1), state, pos)
                pos += 1
            for _ in range(len(value.encode()) + 4):
                nxt = logits[0, -1].argmax(-1)
                gen.append(int(nxt))
                logits, state = model.step(nxt.view(1, 1), state, pos)
                pos += 1
            out = bytes(gen).decode("ascii", "replace")
            total += 1
            if out[:len(value)] == value:
                hits += 1
        else:
            total += 1  # GPT recall handled in the battery, not here
    return hits / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["bdh", "gpt"], default="bdh")
    ap.add_argument("--norm", default="denom")
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=128)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--mult", type=int, default=32)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-freq", type=int, default=250)
    ap.add_argument("--outdir", default="results/n1")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    model, cfg = build_model(args)
    model = model.to(DEVICE)
    print(f"params: {n_params(model)/1e6:.2f}M", flush=True)

    train_stream = EpisodeStreamer(args.seed + 1, block_size=args.block)
    val_stream = EpisodeStreamer(args.seed + 2, block_size=args.block)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.1)
    warmup = min(100, args.steps // 10)

    def get_lr(it):
        if it < warmup:
            return args.lr * (it + 1) / warmup
        ratio = (it - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * ratio)))

    log_path = os.path.join(args.outdir,
                            f"train_{args.model}_{args.norm}_s{args.seed}.jsonl")
    t0 = time.time()
    for it in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = get_lr(it)
        blocks = [train_stream.next_block() for _ in range(args.batch)]
        xb = torch.tensor([blk[:-1] for blk in blocks],
                          device=DEVICE, dtype=torch.long)
        yb = torch.tensor([blk[1:] for blk in blocks],
                          device=DEVICE, dtype=torch.long)
        model.train()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if args.model == "bdh":
                logits, _ = model(xb)
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), yb.view(-1))
            else:
                _, loss = model(xb, yb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % args.eval_freq == 0 or it == args.steps - 1:
            model.eval()
            vblocks = [val_stream.next_block() for _ in range(4)]
            vb = torch.tensor([blk[:-1] for blk in vblocks],
                              device=DEVICE, dtype=torch.long)
            vbb = torch.tensor([blk[1:] for blk in vblocks],
                               device=DEVICE, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), \
                    torch.no_grad():
                if args.model == "bdh":
                    vl, _ = model(vb)
                    vloss = torch.nn.functional.cross_entropy(
                        vl.view(-1, vl.size(-1)), vbb.view(-1))
                else:
                    _, vloss = model(vb, vbb)
            em = None
            if args.model == "bdh" and it % (args.eval_freq * 2) == 0:
                em = quick_recall_em(model, args)
            rec = {"it": it, "loss": float(loss), "vloss": float(vloss),
                   "em": em, "dt": time.time() - t0}
            print(rec, flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    ckpt = os.path.join(
        args.outdir,
        f"ckpt_{args.model}_{args.norm}"
        + (f"_w{args.window}" if args.window else "")
        + f"_s{args.seed}.pt")
    torch.save({"model": model.state_dict(), "args": vars(args)}, ckpt)
    print("saved", ckpt, flush=True)


if __name__ == "__main__":
    main()
