"""Test the repo's central mechanistic claim -- 'the K=1 algorithm is recency
(emit the latest fact's value, ignore query identity)' -- on the very
checkpoint it was derived from (L1b, ckpt_gpt_k1_f0-0_s0.pt, gate 1.0).

Uses the OldV vocab shim from n2/analyze_collapse.py (that checkpoint predates
the 8 template tokens added for the positional/symbolic modes).

RECENCY is distance-invariant: 'emit the most recent nonce' works no matter how
far back the fact is. A LEARNED FIXED OFFSET (~0 tokens for a filler-0 recipe)
decays as soon as filler is inserted. The two hypotheses are indistinguishable
at the training distance and maximally separated by a distance sweep.
"""
from __future__ import annotations
import random, sys
import torch

sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention')
from n2.data import (KEY_NOUNS, _nonces, _tok, FILLER, fact_tokens,
                     TEMPLATE_WORDS, PUNCT, recall_episode)
from n1.modeling_gpt import GPT, GPTConfig

DEV = 'cuda'
NONCES = _nonces(400, 1234)[:64]
CKPT = '/data/alchemical-rabbit/bdh-attention/results/n2/ckpt_gpt_k1_f0-0_s0.pt'


class OldV:
    def __init__(self, size):
        tmpl = TEMPLATE_WORDS[:-8]
        words = ['<pad>', '<eos>'] + tmpl + KEY_NOUNS + PUNCT + _nonces(400, 1234)
        self.stoi = {w: i for i, w in enumerate(words)}
        n = len(words)
        self.eval_nonces = [w for w in _nonces(400, 9999) if w not in self.stoi][:128]
        for i, w in enumerate(self.eval_nonces):
            self.stoi[w] = n + i
        self.itos = {i: w for w, i in self.stoi.items()}
        self.size = n + len(self.eval_nonces)
        assert self.size == size, (self.size, size)

    def enc(self, t):
        return [self.stoi[x] for x in t]


sd = torch.load(CKPT, map_location='cpu', weights_only=False)
a = sd['args']
VS = sd['model']['wte.weight'].shape[0]
V = OldV(VS)
m = GPT(GPTConfig(n_layer=a.get('n_layer', 12), n_embd=a.get('n_embd', 256),
                  n_head=8, block_size=a['block'] + 1, vocab_size=VS)).to(DEV).eval()
m.load_state_dict(sd['model'])
print(f'loaded L1b: {a["model"]} k={a["k"]} filler={a["filler_lo"]}-{a["filler_hi"]} '
      f'steps={a["steps"]} vocab={VS}')


@torch.no_grad()
def nxt(ids):
    lg, _ = m(torch.tensor([ids], device=DEV))
    return int(lg[0, -1].argmax())


def filler_toks(rng, n):
    o = []
    for _ in range(n):
        o.extend(_tok(rng.choice(FILLER)))
    return o


print('\n[1] single fact, distance sweep (n=200). Recency is distance-invariant.')
print(f"  {'filler sents':>12s} {'~tokens back':>13s} {'EM':>7s}")
for f in (0, 1, 2, 3, 5, 8, 14, 20):
    rng = random.Random(555)
    h = t = 0
    for _ in range(200):
        key = rng.choice(KEY_NOUNS); val = rng.choice(NONCES)
        post = filler_toks(rng, f)
        ids = V.enc(fact_tokens(key, val) + post + _tok(f'the word for {key} is'))
        h += nxt(ids) == V.stoi[val]; t += 1
    rng2 = random.Random(555); rng2.choice(KEY_NOUNS); rng2.choice(NONCES)
    d = len(filler_toks(rng2, f)) + 6
    print(f'  {f:>12d} {d:>13d} {h/t:>7.3f}')

print('\n[2] two facts, which value is emitted? (n=200, query picks one at random)')
print(f"  {'gap between':>12s} {'gap after':>10s} {'first(far)':>11s} {'second(near)':>13s} {'other':>7s}")
for ga, gb in ((0, 0), (2, 0), (0, 2), (2, 2), (5, 0), (0, 5)):
    rng = random.Random(77)
    c = [0, 0, 0]
    for _ in range(200):
        k1, k2 = rng.sample(KEY_NOUNS, 2)
        v1, v2 = rng.sample(NONCES, 2)
        ctx = (fact_tokens(k1, v1) + filler_toks(rng, ga)
               + fact_tokens(k2, v2) + filler_toks(rng, gb))
        q = _tok('the word for ' + rng.choice([k1, k2]) + ' is')
        g = nxt(V.enc(ctx + q))
        c[0 if g == V.stoi[v1] else 1 if g == V.stoi[v2] else 2] += 1
    print(f'  {ga:>12d} {gb:>10d} {c[0]/200:>11.3f} {c[1]/200:>13.3f} {c[2]/200:>7.3f}')

print('\n[3] wrong-key probe at the training distance (n=200)')
for f in (0, 2):
    rng = random.Random(31)
    h = 0
    for _ in range(200):
        key = rng.choice(KEY_NOUNS); val = rng.choice(NONCES)
        wrong = rng.choice([x for x in KEY_NOUNS if x != key])
        ids = V.enc(fact_tokens(key, val) + filler_toks(rng, f)
                    + _tok(f'the word for {wrong} is'))
        h += nxt(ids) == V.stoi[val]
    print(f'  filler={f}: emits the bound value for a NON-bound key {h/200:.3f}')

print('\n[4] factorial reproduction: L1b at evalK=2 (n=48 episodes)')
for derange in (True, False):
    rng = random.Random(9001 + 200 + 1 + derange)
    per = {0: [0, 0], 1: [0, 0]}
    hits = tot = 0
    for _ in range(48):
        keys = rng.sample(KEY_NOUNS, 2); vals = rng.sample(NONCES, 2)
        toks = []
        for k, v in zip(keys, vals):
            toks += fact_tokens(k, v)
        order = [1, 0] if derange else [0, 1]
        for i in order:
            q = _tok(f'the word for {keys[i]} is')
            g = nxt(V.enc(toks + q))
            ok = g == V.stoi[vals[i]]
            hits += ok; tot += 1
            per[i][0] += ok; per[i][1] += 1
    print(f'  derange={derange}: EM {hits/tot:.3f}  '
          f'first {per[0][0]/per[0][1]:.3f}  second {per[1][0]/per[1][1]:.3f}')
