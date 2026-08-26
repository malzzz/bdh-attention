"""n2/train.py with two knobs the original lacks, to test whether the D
cross-architecture gap is architectural or a recipe artifact.

  --answer-only : mask the filler LM episodes out of the loss, so that 100% of
                  loss-carrying tokens are binding answers. This is what
                  amendment A3-2 ('the binding target IS the loss') describes;
                  the committed recipe delivers ~1% instead.
  --steps       : already exists upstream; used here for compute-matching.

Everything else (data, model, optimizer, schedule, gate) is byte-identical to
the committed trainer.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention')
import n2.data as D
from n2.data import V, Streamer
from n2.train import gate_eval
from n1.modeling_gpt import GPT, GPTConfig
sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention/review')
from gpt_rope import RoPEGPT, RoPEGPTConfig
from n1.modeling_bdh import BDH, BDHConfig

DEVICE = 'cuda'

_orig_lm_episode = D.lm_episode


def lm_episode_noloss(rng, V, n):
    ids, mask, p = _orig_lm_episode(rng, V, n)
    return ids, [0] * len(mask), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['gpt', 'bdh', 'gptrope'], default='gpt')
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--block', type=int, default=512)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--k', type=int, default=1)
    ap.add_argument('--filler-lo', type=int, default=12)
    ap.add_argument('--filler-hi', type=int, default=16)
    ap.add_argument('--n-layer', type=int, default=12)
    ap.add_argument('--n-embd', type=int, default=256)
    ap.add_argument('--mode', default='content')
    ap.add_argument('--nonce-n', type=int, default=64)
    ap.add_argument('--gate-pool', default='train')
    ap.add_argument('--gate-every', type=int, default=1000)
    ap.add_argument('--answer-only', action='store_true')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--outdir', default='/data/alchemical-rabbit/bdh-attention/results/review')
    args = ap.parse_args()

    if args.answer_only:
        D.lm_episode = lm_episode_noloss

    torch.manual_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    if args.model == 'gptrope':
        model = RoPEGPT(RoPEGPTConfig(n_layer=args.n_layer, n_embd=args.n_embd,
                                      n_head=8, block_size=args.block + 1,
                                      vocab_size=V.size)).to(DEVICE)
    elif args.model == 'gpt':
        model = GPT(GPTConfig(n_layer=args.n_layer, n_embd=args.n_embd, n_head=8,
                              block_size=args.block + 1, vocab_size=V.size)).to(DEVICE)
    else:
        model = BDH(BDHConfig(n_layer=6, n_embd=256, n_head=8,
                              mlp_internal_dim_multiplier=32,
                              vocab_size=V.size)).to(DEVICE)
    print(f'params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M '
          f'answer_only={args.answer_only} steps={args.steps}', flush=True)

    stream = Streamer(args.seed + 1,
                      {'k': args.k, 'filler': (args.filler_lo, args.filler_hi),
                       'nonce_n': args.nonce_n, 'mode': args.mode})
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    warmup = min(200, args.steps // 10)

    def get_lr(it):
        if it < warmup:
            return args.lr * (it + 1) / warmup
        r = (it - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r)))

    log_path = os.path.join(args.outdir, f'{args.tag}.jsonl')
    t0 = time.time()
    best = (-1.0, -1)
    for it in range(args.steps):
        for g in opt.param_groups:
            g['lr'] = get_lr(it)
        xb, yb, mb = stream.batch(args.batch, args.block, DEVICE)
        model.train()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(xb)
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1),
                                 reduction='none')
            denom = mb.sum().clamp_min(1)
            loss = (ce * mb.view(-1)).sum() / denom
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % args.gate_every == 0 or it == args.steps - 1:
            em = gate_eval(model, args.model, 777, max(1, args.k), args.filler_hi,
                           pool=args.gate_pool, nonce_n=args.nonce_n, mode=args.mode,
                           n=32)   # n=32 episodes, not the upstream n=8
            rec = {'it': it, 'loss': float(loss.detach()), 'gate_em': em,
                   'mask_tokens': int(mb.sum().item()), 'dt': time.time() - t0}
            print(rec, flush=True)
            with open(log_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            if em > best[0]:
                best = (em, it)
                torch.save({'model': model.state_dict(), 'args': vars(args),
                            'it': it, 'gate': em},
                           os.path.join(args.outdir, f'{args.tag}_best.pt'))
    torch.save({'model': model.state_dict(), 'args': vars(args)},
               os.path.join(args.outdir, f'{args.tag}_final.pt'))
    print(f'best gate {best[0]} @ it {best[1]}', flush=True)


if __name__ == '__main__':
    main()
