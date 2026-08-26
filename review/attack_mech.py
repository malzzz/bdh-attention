"""Mechanism localization for the N2 'D' positive and the 'K=1 = recency' claim.

The repo says: (i) BDH's recurrent state performs 'persistent-state transport'
of 'the recency variable' beyond the window; (ii) 'the K=1 algorithm is recency
(emit the latest fact's value, ignore query identity)'.

Test 1 (fact-position sweep, total length held constant): move the single fact
through a fixed-length filler stream. Recency predicts monotone improvement as
the fact approaches the query. A learned fixed-offset positional read predicts a
peak at the training distance and failure elsewhere.

Test 2 (two-nonce competition): put two facts at different distances and see
WHICH value is emitted. Recency => always the later one. Fixed offset => the one
sitting at the trained distance, even when it is not the most recent.
"""
from __future__ import annotations
import argparse, random, sys
import torch

sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention')
from n2.data import V, KEY_NOUNS, _nonces, fact_tokens, _tok, FILLER
from n1.modeling_gpt import GPT, GPTConfig
from n1.modeling_bdh import BDH, BDHConfig

DEV = 'cuda'
TRAIN_NONCES = _nonces(400, 1234)[:64]


def load(ckpt):
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)
    a = sd['args']
    if a['model'] == 'gpt':
        m = GPT(GPTConfig(n_layer=a.get('n_layer', 12), n_embd=a.get('n_embd', 256),
                          n_head=8, block_size=a['block'] + 1, vocab_size=V.size))
    else:
        m = BDH(BDHConfig(n_layer=6, n_embd=256, n_head=8,
                          mlp_internal_dim_multiplier=32, vocab_size=V.size))
    m.load_state_dict(sd['model'])
    return m.to(DEV).eval(), a


def _fw(m, ids):
    return m(torch.tensor([ids], device=DEV))


@torch.no_grad()
def argmax_next(m, ids):
    lg, _ = m(torch.tensor([ids], device=DEV))
    return int(lg[0, -1].argmax())


def filler_toks(rng, n):
    out = []
    for _ in range(n):
        out.extend(_tok(rng.choice(FILLER)))
    return out


def test1(m, tag, n=100, total_filler=14, seed=4242):
    """Single fact, total context length ~fixed, fact position swept."""
    print(f"\n[T1] {tag}: single fact at varying distance, total filler={total_filler}")
    print(f"  {'filler AFTER fact':>18s} {'EM':>7s}   (fact->query token distance)")
    for after in range(0, total_filler + 1, 2):
        before = total_filler - after
        rng = random.Random(seed)
        hits = tot = 0
        dists = []
        for _ in range(n):
            key = rng.choice(KEY_NOUNS)
            val = rng.choice(TRAIN_NONCES)
            ctx = filler_toks(rng, before) + fact_tokens(key, val) + filler_toks(rng, after)
            q = _tok(f'the word for {key} is')
            dists.append(len(ctx) + len(q) - (len(filler_toks(random.Random(seed), before))
                                              if False else 0))
            ids = V.enc(ctx + q)
            # distance from the value token to the prediction point
            val_pos = len(V.enc(filler_toks(random.Random(0), 0))) if False else None
            hits += argmax_next(m, ids) == V.stoi[val]
            tot += 1
        # representative distance: recompute once
        rng2 = random.Random(seed)
        key = rng2.choice(KEY_NOUNS); val = rng2.choice(TRAIN_NONCES)
        pre = filler_toks(rng2, before); ft = fact_tokens(key, val); post = filler_toks(rng2, after)
        q = _tok(f'the word for {key} is')
        d = len(post) + len(q) + 1   # tokens between the value token and the prediction point
        print(f"  {after:>18d} {hits/tot:>7.3f}   d≈{d}")


def test2(m, tag, n=200, seed=99, gap_a=14, gap_b=0):
    """Two facts. Which value wins: the more recent one, or the one at the
    trained offset?"""
    print(f"\n[T2] {tag}: two facts, {gap_a} filler sentences between them, "
          f"{gap_b} after the second")
    rng = random.Random(seed)
    counts = {'first(far)': 0, 'second(near)': 0, 'other': 0}
    for _ in range(n):
        k1, k2 = rng.sample(KEY_NOUNS, 2)
        v1, v2 = rng.sample(TRAIN_NONCES, 2)
        ctx = (fact_tokens(k1, v1) + filler_toks(rng, gap_a)
               + fact_tokens(k2, v2) + filler_toks(rng, gap_b))
        q = _tok('the word for ' + rng.choice([k1, k2]) + ' is')
        got = argmax_next(m, V.enc(ctx + q))
        if got == V.stoi[v1]:
            counts['first(far)'] += 1
        elif got == V.stoi[v2]:
            counts['second(near)'] += 1
        else:
            counts['other'] += 1
    tot = sum(counts.values())
    for k, v in counts.items():
        print(f"  {k:14s} {v/tot:.3f}  ({v}/{tot})")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--total-filler', type=int, default=14)
    ap.add_argument('--t2-gaps', default='14,0')
    args = ap.parse_args()
    m, a = load(args.ckpt)
    print(f"=== {args.tag} ({a['model']}, trained filler {a['filler_lo']}-{a['filler_hi']}, "
          f"k={a['k']}, mode={a.get('mode')}, seed={a['seed']}) ===")
    test1(m, args.tag, total_filler=args.total_filler)
    for spec in args.t2_gaps.split(';'):
        ga, gb = (int(x) for x in spec.split(','))
        test2(m, args.tag, gap_a=ga, gap_b=gb)
