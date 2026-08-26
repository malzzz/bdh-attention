"""Clean binding evaluation for any of the three model types.

The N2 gate (n2/train.py::gate_eval) passes eval_episodes' FULL episode as
context -- and a recall episode ends with [query, answer] for every probe. So
the gate asks the model to predict a token that is already in its context,
immediately after a verbatim copy of the query. Every N2 gate number is that
leaked task.

This evaluator builds the context the way n2/eval_table.py does -- facts +
filler only, answer never present -- and reports:
  * a distance sweep (the fact-to-query gap)
  * a wrong-key probe (is the read conditioned on the queried noun at all?)
"""
from __future__ import annotations
import argparse, random, sys
import torch

sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention')
sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention/review')
from n2.data import V, KEY_NOUNS, _nonces, fact_tokens, _tok, FILLER
from n1.modeling_gpt import GPT, GPTConfig
from n1.modeling_bdh import BDH, BDHConfig
from gpt_rope import RoPEGPT, RoPEGPTConfig

DEV = 'cuda'
TRAIN = _nonces(400, 1234)[:64]


def load(ck):
    sd = torch.load(ck, map_location='cpu', weights_only=False)
    a = sd['args']
    kind = a['model']
    if kind == 'bdh':
        m = BDH(BDHConfig(n_layer=6, n_embd=256, n_head=8,
                          mlp_internal_dim_multiplier=32, vocab_size=V.size))
    elif kind == 'gptrope':
        m = RoPEGPT(RoPEGPTConfig(n_layer=a.get('n_layer', 12),
                                  n_embd=a.get('n_embd', 256), n_head=8,
                                  block_size=a['block'] + 1, vocab_size=V.size))
    else:
        m = GPT(GPTConfig(n_layer=a.get('n_layer', 12), n_embd=a.get('n_embd', 256),
                          n_head=8, block_size=a['block'] + 1, vocab_size=V.size))
    m.load_state_dict(sd['model'])
    return m.to(DEV).eval(), a, kind


def fill(rng, n):
    o = []
    for _ in range(n):
        o.extend(_tok(rng.choice(FILLER)))
    return o


@torch.no_grad()
def run(m, filler_n, n=200, seed=31337, wrong_key=False, reform=False):
    rng = random.Random(seed)
    h = 0
    for _ in range(n):
        k = rng.choice(KEY_NOUNS)
        v = rng.choice(TRAIN)
        qk = k if not wrong_key else rng.choice([x for x in KEY_NOUNS if x != k])
        ctx = fact_tokens(k, v) + fill(rng, filler_n)
        q = (_tok(f'what is the word for {qk} ? answer :') if reform
             else _tok(f'the word for {qk} is'))
        lg, _ = m(torch.tensor([V.enc(ctx + q)], device=DEV))
        h += int(lg[0, -1].argmax()) == V.stoi[v]
    return h / n


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--n', type=int, default=200)
    args = ap.parse_args()
    fillers = (0, 2, 4, 8, 14, 20, 30)
    print(f'clean binding EM (answer never in context), n={args.n} per cell\n')
    print(f"{'model':34s} {'form':7s} " + ' '.join(f'f={f:<5d}' for f in fillers)
          + '  wrongkey@14')
    for ck in args.ckpts:
        m, a, kind = load(ck)
        name = ck.split('/')[-1].replace('.pt', '')[:33]
        for reform in (False, True):
            row = [run(m, f, args.n, reform=reform) for f in fillers]
            wk = run(m, 14, args.n, wrong_key=True, reform=reform)
            print(f"{name:34s} {'reform' if reform else 'same':7s} "
                  + ' '.join(f'{x:<7.3f}' for x in row) + f'  {wk:.3f}')
        del m
        torch.cuda.empty_cache()
