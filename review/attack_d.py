"""Adversarial re-analysis of N2 experiment D (the repo's only positive).

Attacks:
  A. reproduce the committed four-way table exactly (seed0/seed1)
  B. n=200 instead of n=24 (CIs)
  C. position-corrected transport: the repo reads the query with RoPE phases
     restarted at 0 (BDH.forward always uses arange(T)); the physically
     correct read continues the phases from len(ctx). Chunked linear attention
     is chunk-size invariant, so pos-correct split == single forward exactly.
  D. wrong-key probe (is it a binding or just "emit the nonce you saw"?)
  E. held-out nonce pool (the committed table uses the TRAIN pool)
  F. distance sweep incl. filler=0 -> is gpt-full a calibration failure rather
     than a window/distance failure?
"""
from __future__ import annotations
import argparse, math, random, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention')
from n2.data import V, KEY_NOUNS, _nonces, fact_tokens, _tok, FILLER
from n1.modeling_gpt import GPT, GPTConfig
from n1.modeling_bdh import BDH, BDHConfig, BDHState, rope

DEV = 'cuda'
TRAIN_NONCES = _nonces(400, 1234)[:64]
NLAYER_OVERRIDE = None


def clone_state(state):
    st = BDHState(len(state.S))
    st.S = [s.clone() if s is not None else None for s in state.S]
    st.z = [z.clone() if z is not None else None for z in state.z]
    return st


def bdh_forward_at(bdh, idx, state, pos0):
    """BDH.forward but with RoPE phases starting at absolute position pos0."""
    cfg = bdh.config
    B, T = idx.shape
    nh = cfg.n_head
    x_seq = bdh.ln(bdh.embed(idx))
    for level in range(cfg.n_layer):
        x_latent = torch.einsum('btd,hdn->bhtn', x_seq, bdh.encoder)
        x_sparse = bdh.codes(x_latent)
        r_phases = ((torch.arange(T, device=idx.device) + pos0)
                    .view(1, 1, -1, 1).to(bdh.freqs.dtype) * bdh.freqs)
        QR = rope(r_phases, x_sparse.to(torch.float32)).to(x_sparse.dtype)
        Vv = x_seq.unsqueeze(1).expand(-1, nh, -1, -1).contiguous()
        yKV = bdh.attend(QR, Vv, level, state)
        yKV = bdh.ln(yKV)
        y_sparse = F.relu(yKV @ bdh.encoder_v)
        xy = x_sparse * y_sparse
        y = bdh.ln(xy.transpose(1, 2).reshape(B, 1, T, nh * bdh.N) @ bdh.decoder)
        x_seq = bdh.ln(x_seq + y.squeeze(1))
    return bdh.lm_head(x_seq), state


def build_ep(rng, filler_n, nonces, nofact=False, wrong_key=False):
    """Identical to n2/eval_table.build_ep for k=1, plus a wrong-key variant."""
    keys = rng.sample(KEY_NOUNS, 1)
    vals = rng.sample(nonces, 1)
    facts = []
    for key, val in zip(keys, vals):
        facts.extend(fact_tokens(key, val))
    filler = []
    for _ in range(filler_n):
        filler.extend(_tok(rng.choice(FILLER)))
    qkeys = keys
    if wrong_key:
        qkeys = [rng.choice([n for n in KEY_NOUNS if n != keys[0]])]
    probes = [(qk, val, _tok(f'the word for {qk} is'))
              for qk, val in zip(qkeys, vals)]
    ctx = (facts + filler) if not nofact else filler
    return V.enc(ctx), probes


def load_models(gpt_ckpt, bdh_ckpt):
    gsd = torch.load(gpt_ckpt, map_location='cpu', weights_only=False)
    ga = gsd['args']
    mk = lambda w: GPT(GPTConfig(n_layer=ga.get('n_layer', 12),
                                 n_embd=ga.get('n_embd', 256), n_head=8,
                                 block_size=ga['block'] + 1,
                                 vocab_size=V.size, window=w)).to(DEV).eval()
    gpt, gpt_win = mk(None), mk(128)
    gpt.load_state_dict(gsd['model']); gpt_win.load_state_dict(gsd['model'])
    bsd = torch.load(bdh_ckpt, map_location='cpu', weights_only=False)
    ba = bsd['args']
    nl = NLAYER_OVERRIDE if NLAYER_OVERRIDE else ba.get('n_layer', 6)
    bdh = BDH(BDHConfig(n_layer=nl, n_embd=ba.get('n_embd', 256),
                        n_head=ba.get('n_head', 8),
                        mlp_internal_dim_multiplier=ba.get('mlp_internal_dim_multiplier', 32),
                        vocab_size=V.size)).to(DEV).eval()
    bdh.load_state_dict(bsd['model'])
    print(f"  gpt cfg: n_layer={ga.get('n_layer',12)} n_embd={ga.get('n_embd',256)} "
          f"block={ga['block']} params={sum(p.numel() for p in gpt.parameters())/1e6:.2f}M")
    print(f"  bdh n_layer(as run)={ba.get('n_layer', 6)} -> used {nl}")
    print(f"  bdh params={sum(p.numel() for p in bdh.parameters())/1e6:.2f}M "
          f"norm={bdh.config.norm}")
    return gpt, gpt_win, bdh


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def run_table(gpt, gpt_win, bdh, filler, n, nonces, seed=31337, wrong_key=False):
    rng = random.Random(seed)
    eps = [build_ep(rng, filler, nonces, wrong_key=wrong_key) for _ in range(n)]
    eps_nf = [build_ep(rng, filler, nonces, nofact=True) for _ in range(n)]
    conds = ('gpt-full', 'gpt-win', 'bdh-full[reset-pos]', 'bdh-full[true-pos]',
             'bdh-1pass', 'bdh-reset', 'bdh-nofact')
    sc = {c: [] for c in conds}
    with torch.no_grad():
        for (ctx, probes), (ctx_nf, _) in zip(eps, eps_nf):
            ctx_t = torch.tensor([ctx], device=DEV)
            has_nf = len(ctx_nf) > 0
            ctx_nf_t = torch.tensor([ctx_nf], device=DEV, dtype=torch.long) if has_nf else None
            _, st_full0 = bdh(ctx_t)
            st_nf0 = bdh(ctx_nf_t)[1] if has_nf else None
            for key, val, q in probes:
                vid = V.stoi[val]
                q_t = torch.tensor([V.enc(q)], device=DEV)
                full = torch.cat([ctx_t, q_t], 1)
                for name, m in (('gpt-full', gpt), ('gpt-win', gpt_win)):
                    lg, _ = m(full)
                    sc[name].append(int(lg[0, -1].argmax()) == vid)
                # repo's condition: query re-based to RoPE position 0
                lg, _ = bdh(q_t, clone_state(st_full0))
                sc['bdh-full[reset-pos]'].append(int(lg[0, -1].argmax()) == vid)
                # physically correct: continue phases from len(ctx)
                lg, _ = bdh_forward_at(bdh, q_t, clone_state(st_full0), ctx_t.shape[1])
                sc['bdh-full[true-pos]'].append(int(lg[0, -1].argmax()) == vid)
                # single forward over ctx+query (no state split at all)
                lg, _ = bdh(full)
                sc['bdh-1pass'].append(int(lg[0, -1].argmax()) == vid)
                lg, _ = bdh(q_t, None)
                sc['bdh-reset'].append(int(lg[0, -1].argmax()) == vid)
                if st_nf0 is not None:
                    lg, _ = bdh(q_t, clone_state(st_nf0))
                    sc['bdh-nofact'].append(int(lg[0, -1].argmax()) == vid)
    out = {}
    for c in conds:
        v = sc[c]
        if not v:
            out[c] = (float('nan'), 0, 0, float('nan'), float('nan'))
            continue
        lo, hi = wilson(sum(v), len(v))
        out[c] = (sum(v) / len(v), sum(v), len(v), lo, hi)
    return out


def show(title, tab):
    print(f"\n{title}")
    print(f"  {'condition':22s} {'EM':>6s}  {'k/n':>9s}   95% CI")
    for c, (em, k, n, lo, hi) in tab.items():
        print(f"  {c:22s} {em:6.3f}  {k:4d}/{n:<4d}  [{lo:.3f}, {hi:.3f}]")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpt-ckpt', default='/data/alchemical-rabbit/bdh-attention/results/n2/ckpt_gpt_k1_cont_f12-16_s0.pt')
    ap.add_argument('--bdh-ckpt', default='/data/alchemical-rabbit/bdh-attention/results/n2/ckpt_bdh_k1_cont_f12-16_s0.pt')
    ap.add_argument('--tag', default='seed0')
    ap.add_argument('--n-layer', type=int, default=0)
    args = ap.parse_args()

    globals()['NLAYER_OVERRIDE'] = args.n_layer or None
    print(f"=== {args.tag} ===")
    gpt, gpt_win, bdh = load_models(args.gpt_ckpt, args.bdh_ckpt)

    show('A. committed protocol (filler=14, n=24, TRAIN nonce pool)',
         run_table(gpt, gpt_win, bdh, 14, 24, TRAIN_NONCES))
    show('B. same, n=200',
         run_table(gpt, gpt_win, bdh, 14, 200, TRAIN_NONCES))
    show('E. n=200, HELD-OUT nonce pool',
         run_table(gpt, gpt_win, bdh, 14, 200, V.eval_nonces))
    show('D. n=200, WRONG-KEY probe (fact bound to another noun)',
         run_table(gpt, gpt_win, bdh, 14, 200, TRAIN_NONCES, wrong_key=True))

    print('\nF. distance sweep (n=100, train pool)')
    hdr = ('filler', 'gpt-full', 'gpt-win', 'bdh-full[reset-pos]',
           'bdh-full[true-pos]', 'bdh-1pass', 'bdh-nofact')
    print('  ' + ''.join(f'{h:>22s}' if i else f'{h:>7s}' for i, h in enumerate(hdr)))
    for filler in (0, 2, 4, 8, 14, 20, 30):
        t = run_table(gpt, gpt_win, bdh, filler, 100, TRAIN_NONCES)
        row = f"  {filler:>7d}"
        for h in hdr[1:]:
            row += f"{t[h][0]:>22.3f}"
        print(row, flush=True)
