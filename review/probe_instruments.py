"""Three instrument checks on the N2 harness, run against committed checkpoints.

  gate-leak  n2/train.py::gate_eval passes the WHOLE episode as context, and a
             recall episode ends with [query, answer] per probe. Measure the
             same probes with and without those trailing pairs to see whether
             the leak is exploited. (It is not: it shifts the fact-to-query
             distance out of the learned band and SUPPRESSES the score.)

  denom      N1 pre-registered raw/denom/elu stabilization arms and selected
             `raw`; n2/train.py silently uses the BDHConfig default `denom`.
             Check whether that is a numerical no-op on trained weights.

  errmode    When the positional read misses, WHAT does the model emit? If the
             mechanism were a raw positional copy the argmax should track
             whatever token sits at the trained offset.

Usage:  python review/probe_instruments.py [gate-leak|denom|errmode|all]
"""
from __future__ import annotations
import collections, random, sys
import torch

sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention')
from n2.data import V, KEY_NOUNS, _nonces, fact_tokens, _tok, FILLER
from n1.modeling_gpt import GPT, GPTConfig
from n1.modeling_bdh import BDH, BDHConfig

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TRAIN = _nonces(400, 1234)[:64]
R = '/data/alchemical-rabbit/bdh-attention/results/n2/'


def load(ck, norm='denom', n_layer=None):
    sd = torch.load(ck, map_location='cpu', weights_only=False)
    a = sd['args']
    if a['model'] == 'bdh':
        m = BDH(BDHConfig(n_layer=n_layer or 6, n_embd=256, n_head=8,
                          mlp_internal_dim_multiplier=32, vocab_size=V.size,
                          norm=norm))
    else:
        m = GPT(GPTConfig(n_layer=a.get('n_layer', 12), n_embd=a.get('n_embd', 256),
                          n_head=8, block_size=a['block'] + 1, vocab_size=V.size))
    m.load_state_dict(sd['model'])
    return m.to(DEV).eval(), a


def fill(rng, n):
    o = []
    for _ in range(n):
        o.extend(_tok(rng.choice(FILLER)))
    return o


@torch.no_grad()
def gate_leak(n=200, filler=16, seed=777):
    print('--- gate leak: is the answer-in-context exploited? ---')
    print(f'{"checkpoint":34s} {"gate (leaked)":>14s} {"clean":>8s} {"delta":>8s}')
    for ck, tag in ((R + 'ckpt_gpt_k1_cont_f12-16_s0.pt', 'GPT 10M (D phase)'),
                    (R + 'ckpt_bdh_k1_cont_f12-16_s0.pt', 'BDH seed0'),
                    (R + 'ckpt_bdh_k1_cont_f12-16_s1.pt', 'BDH seed1'),
                    (R + 'ckpt_gpt_wide384_f12-16_s0.pt', 'GPT 22M wide')):
        m, _ = load(ck)
        rng = random.Random(seed)
        lk = cl = 0
        for _ in range(n):
            k, v = rng.choice(KEY_NOUNS), rng.choice(TRAIN)
            f = fill(rng, filler)
            q = _tok(f'what is the word for {k} ? answer :')
            facts = fact_tokens(k, v)
            for ids, which in ((facts + f + q + [v] + ['<eos>'] + q, 'l'),
                               (facts + f + q, 'c')):
                lg, _ = m(torch.tensor([V.enc(ids)], device=DEV))
                ok = int(lg[0, -1].argmax()) == V.stoi[v]
                lk, cl = (lk + ok, cl) if which == 'l' else (lk, cl + ok)
        print(f'{tag:34s} {lk/n:>14.3f} {cl/n:>8.3f} {lk/n - cl/n:>+8.3f}')
        del m
        torch.cuda.empty_cache()


@torch.no_grad()
def denom(n=50, filler=14, seed=31337):
    print('\n--- denom vs raw on the same trained weights ---')
    ck = R + 'ckpt_bdh_k1_cont_f12-16_s0.pt'
    a, _ = load(ck, norm='denom')
    b, _ = load(ck, norm='raw')
    rng = random.Random(seed)
    hits = {'denom': 0, 'raw': 0}
    mx = 0.0
    for _ in range(n):
        k, v = rng.choice(KEY_NOUNS), rng.choice(TRAIN)
        ids = torch.tensor([V.enc(fact_tokens(k, v) + fill(rng, filler)
                                  + _tok(f'the word for {k} is'))], device=DEV)
        la, _ = a(ids)
        lb, _ = b(ids)
        mx = max(mx, (la - lb).abs().max().item())
        hits['denom'] += int(la[0, -1].argmax()) == V.stoi[v]
        hits['raw'] += int(lb[0, -1].argmax()) == V.stoi[v]
    print(f'  n={n} episodes, filler={filler}')
    print(f'  max |logit difference| : {mx:.4f}')
    print(f'  EM denom {hits["denom"]/n:.3f} | EM raw {hits["raw"]/n:.3f}')
    print('  -> not a no-op on trained weights (cf. near-identity at random init)')


@torch.no_grad()
def errmode(n=150, seed=606):
    print('\n--- what is emitted when the positional read misses? ---')
    m, _ = load(R + 'ckpt_bdh_k1_cont_f12-16_s0.pt')
    print(f'{"before":>7s} {"after":>6s} {"EM(value)":>10s} {"emits a nonce":>14s}   '
          f'distance-back of the emitted token')
    for before, after in ((0, 14), (0, 4), (4, 0), (14, 0), (8, 6), (0, 30), (20, 14)):
        rng = random.Random(seed)
        hit = nz = 0
        offs = collections.Counter()
        for _ in range(n):
            k, v = rng.choice(KEY_NOUNS), rng.choice(TRAIN)
            toks = (fill(rng, before) + fact_tokens(k, v) + fill(rng, after)
                    + _tok(f'the word for {k} is'))
            lg, _ = m(torch.tensor([V.enc(toks)], device=DEV))
            gw = V.itos.get(int(lg[0, -1].argmax()), '?')
            hit += gw == v
            nz += gw in TRAIN
            pos = [len(toks) - i for i, t in enumerate(toks) if t == gw]
            offs[min(pos) if pos else -1] += 1
        top = ' '.join(f'{d}:{c}' for d, c in offs.most_common(4))
        print(f'{before:>7d} {after:>6d} {hit/n:>10.3f} {nz/n:>14.3f}   {top}')
    print('  (-1 = the emitted token is nowhere in the context: prior fallback)')


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if which in ('gate-leak', 'all'):
        gate_leak()
    if which in ('denom', 'all'):
        denom()
    if which in ('errmode', 'all'):
        errmode()
