"""Is BDH's 'persistent-state transport' a RoPE-phase address?

BDH.forward rotates the sparse codes by RoPE phases before the linear-attention
read, so the read Q.S = sum_j (Q.K_j) V_j weights each stored key by a function
of the phase difference. If the model has learned 'emit the token at offset ~d',
that offset must live in the phase difference -- which we can manipulate
directly, because the query's absolute position is an argument we control while
the context stays fixed.

Sweep: build a context of a given filler length, then read the SAME query at a
counterfactual absolute position pos0. If accuracy is a function of
(pos0 - position_of_the_value_token) and peaks at the trained offset, the
'recurrent state transport' is a positional address, not an associative recall.
Corollary test: at a filler length where the model fails, lying about the
query's position should restore it.
"""
from __future__ import annotations
import random, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention')
from n2.data import V, KEY_NOUNS, _nonces, fact_tokens, _tok, FILLER
from n1.modeling_bdh import BDH, BDHConfig, BDHState, rope

DEV = 'cuda'
TRAIN = _nonces(400, 1234)[:64]


def load(ck):
    sd = torch.load(ck, map_location='cpu', weights_only=False)
    m = BDH(BDHConfig(n_layer=6, n_embd=256, n_head=8,
                      mlp_internal_dim_multiplier=32, vocab_size=V.size))
    m.load_state_dict(sd['model'])
    return m.to(DEV).eval()


def clone(st):
    s = BDHState(len(st.S))
    s.S = [x.clone() if x is not None else None for x in st.S]
    s.z = [x.clone() if x is not None else None for x in st.z]
    return s


def fwd_at(m, idx, state, pos0):
    cfg = m.config
    B, T = idx.shape
    x = m.ln(m.embed(idx))
    for lv in range(cfg.n_layer):
        xs = m.codes(torch.einsum('btd,hdn->bhtn', x, m.encoder))
        ph = ((torch.arange(T, device=idx.device) + pos0)
              .view(1, 1, -1, 1).to(m.freqs.dtype) * m.freqs)
        QR = rope(ph, xs.to(torch.float32)).to(xs.dtype)
        Vv = x.unsqueeze(1).expand(-1, cfg.n_head, -1, -1).contiguous()
        y = m.ln(m.attend(QR, Vv, lv, state))
        ys = F.relu(y @ m.encoder_v)
        xy = xs * ys
        d = m.ln(xy.transpose(1, 2).reshape(B, 1, T, cfg.n_head * m.N) @ m.decoder)
        x = m.ln(x + d.squeeze(1))
    return m.lm_head(x)


@torch.no_grad()
def sweep(m, filler_n, pos_list, n=100, seed=808):
    """Returns {pos0: EM} plus the true continuation position and value index."""
    rng = random.Random(seed)
    eps = []
    for _ in range(n):
        key = rng.choice(KEY_NOUNS); val = rng.choice(TRAIN)
        ft = fact_tokens(key, val)
        fill = []
        for _ in range(filler_n):
            fill.extend(_tok(rng.choice(FILLER)))
        ctx = ft + fill
        q = _tok(f'the word for {key} is')
        eps.append((V.enc(ctx), V.enc(q), V.stoi[val], len(ft) - 2, len(ctx)))
    out = {}
    states, meta = [], []
    for ctx, q, vid, vpos, clen in eps:
        _, st = m(torch.tensor([ctx], device=DEV))
        states.append(st); meta.append((q, vid, vpos, clen))
    for p in pos_list:
        h = 0
        for st, (q, vid, vpos, clen) in zip(states, meta):
            lg = fwd_at(m, torch.tensor([q], device=DEV), clone(st), p)
            h += int(lg[0, -1].argmax()) == vid
        out[p] = h / len(eps)
    true_pos = sum(m_[3] for m_ in meta) / len(meta)
    vpos = sum(m_[2] for m_ in meta) / len(meta)
    return out, true_pos, vpos


if __name__ == '__main__':
    R = '/data/alchemical-rabbit/bdh-attention/results/n2/'
    for tag, ck in (('seed0', R + 'ckpt_bdh_k1_cont_f12-16_s0.pt'),
                    ('seed1', R + 'ckpt_bdh_k1_cont_f12-16_s1.pt')):
        m = load(ck)
        print(f'\n########## BDH {tag} (trained at filler 12-16) ##########')
        for fl in (14, 4, 30):
            pos = list(range(0, 401, 10))
            em, tp, vp = sweep(m, fl, pos, n=100)
            print(f'\nfiller={fl}: value token at pos ~{vp:.0f}, '
                  f'true query position = {tp:.0f}')
            best = max(em, key=em.get)
            print(f'  best counterfactual query position: {best} '
                  f'(EM {em[best]:.3f})   -> offset from value = {best - vp:.0f}')
            print('  ' + '  '.join(f'{p}:{em[p]:.2f}' for p in pos if em[p] > 0.05)
                  or '  (nothing above 0.05)')
            print(f'  EM at the TRUE position ({int(tp)}): '
                  f'{em[min(pos, key=lambda x: abs(x-tp))]:.3f}')
