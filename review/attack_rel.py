"""Is the learned address RELATIVE (phase difference) or ABSOLUTE?
Hold the fact->query gap fixed at the trained value (14 filler sentences) and
slide the whole episode later by prepending filler BEFORE the fact."""
import random, sys, torch
sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention')
from n2.data import V, KEY_NOUNS, _nonces, fact_tokens, _tok, FILLER
from n1.modeling_bdh import BDH, BDHConfig
DEV='cuda'; TRAIN=_nonces(400,1234)[:64]
def load(ck):
    sd=torch.load(ck,map_location='cpu',weights_only=False)
    m=BDH(BDHConfig(n_layer=6,n_embd=256,n_head=8,mlp_internal_dim_multiplier=32,vocab_size=V.size))
    m.load_state_dict(sd['model']); return m.to(DEV).eval()
def fill(rng,n):
    o=[]
    for _ in range(n): o.extend(_tok(rng.choice(FILLER)))
    return o
@torch.no_grad()
def run(m,before,after=14,n=100,seed=1212):
    rng=random.Random(seed); h=0; fp=0
    for _ in range(n):
        k=rng.choice(KEY_NOUNS); v=rng.choice(TRAIN)
        pre=fill(rng,before); ft=fact_tokens(k,v); post=fill(rng,after)
        ids=V.enc(pre+ft+post+_tok(f'the word for {k} is'))
        lg,_=m(torch.tensor([ids],device=DEV))
        h+=int(lg[0,-1].argmax())==V.stoi[v]; fp+=len(pre)+len(ft)-2
    return h/n, fp/n
for tag,ck in (('seed0','/data/alchemical-rabbit/bdh-attention/results/n2/ckpt_bdh_k1_cont_f12-16_s0.pt'),
               ('seed1','/data/alchemical-rabbit/bdh-attention/results/n2/ckpt_bdh_k1_cont_f12-16_s1.pt')):
    m=load(ck)
    print(f"\n{tag}: gap fixed at 14 filler sentences (~134 tokens); episode slid later")
    print(f"  {'filler BEFORE fact':>18s} {'value abs pos':>14s} {'EM':>7s}")
    for b in (0,4,8,14,20,28):
        em,fp=run(m,b)
        print(f"  {b:>18d} {fp:>14.0f} {em:>7.3f}")
