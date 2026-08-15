"""N2 mode-collapse analysis: is the collapsed nonce the empirical mode,
an early random winner, or a learned unconditional prior?

For L1b (not collapsed) and L2b (collapsed):
  freq   : empirical nonce frequency in the K=2 training stream;
  prior  : model's nonce distribution at the answer position with NO
           facts (filler-only context + query)  -> P(y);
  post   : model's nonce distribution WITH facts -> P(y | x, ctx);
Checks: (i) do collapsed nonces top the prior? (ii) does post ~= prior
(query ignored)? (iii) rank of the correct value in prior/post.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter

import torch

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from n2.data import (V as NEW_V, KEY_NOUNS, _nonces, _tok, FILLER,
                     fact_tokens, TEMPLATE_WORDS, PUNCT)
from n1.modeling_gpt import GPT, GPTConfig

DEVICE = "cuda"
NONCES = _nonces(400, 1234)[:64]


class OldV:
    """Vocab layout as of the L1b/L2b checkpoints (before the
    positional/symbolic tokens were inserted)."""

    def __init__(self, size):
        # old layout = current TEMPLATE minus the 8 tokens appended for
        # positional/symbolic modes (last 8 entries); original internal
        # duplicates kept, since the old Vocab assigned them unused ids
        tmpl = TEMPLATE_WORDS[:-8]
        words = (["<pad>", "<eos>"] + tmpl
                 + KEY_NOUNS + PUNCT + _nonces(400, 1234))
        self.stoi = {w: i for i, w in enumerate(words)}
        n = len(words)
        self.eval_nonces = [w for w in _nonces(400, 9999)
                            if w not in self.stoi][:128]
        for i, w in enumerate(self.eval_nonces):
            self.stoi[w] = n + i
        self.itos = {i: w for i, w in enumerate(words)}
        self.size = n + len(self.eval_nonces)
        assert self.size == size, (self.size, size)

    def enc(self, tokens):
        return [self.stoi[t] for t in tokens]


def stream_freq(n_episodes=400, k=2):
    rng = random.Random(7)
    c = Counter()
    tot = 0
    for _ in range(n_episodes):
        vals = rng.sample(NONCES, k)
        for v in vals:
            c[v] += 1
            tot += 1
    return c, tot


def nonce_dist(model, with_facts, n=64):
    rng = random.Random(1234)
    agg = torch.zeros(V.size, device=DEVICE)
    for _ in range(n):
        key = rng.choice(KEY_NOUNS)
        val = rng.choice(NONCES)
        toks = []
        if with_facts:
            toks += fact_tokens(key, val)
        for _ in range(4):
            toks += _tok(rng.choice(FILLER))
        q = _tok(f'the word for {key} is')
        ctx = torch.tensor([V.enc(toks)], device=DEVICE)
        qt = torch.tensor([V.enc(q)], device=DEVICE)
        with torch.no_grad():
            logits, _ = model(torch.cat([ctx, qt], 1))
        agg += torch.softmax(logits[0, -1], -1)
    return agg / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="model")
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = sd["args"]
    global V
    V = OldV(sd["model"]["wte.weight"].shape[0])
    m = GPT(GPTConfig(n_layer=a.get("n_layer", 12),
                      n_embd=a.get("n_embd", 256),
                      n_head=a.get("n_head", 8),
                      block_size=a["block"] + 1,
                      vocab_size=V.size)).to(DEVICE).eval()
    m.load_state_dict(sd["model"])

    freq, tot = stream_freq()
    prior = nonce_dist(m, with_facts=False)
    post = nonce_dist(m, with_facts=True)

    nids = {w: V.stoi[w] for w in NONCES}
    freq_top = [w for w, _ in freq.most_common(5)]
    prior_top = [V.itos[int(i)] for i in torch.topk(
        prior * torch.tensor([1.0 if i in nids.values() else 0.0
                              for i in range(V.size)], device=DEVICE),
        5).indices]
    post_top = [V.itos[int(i)] for i in torch.topk(
        post * torch.tensor([1.0 if i in nids.values() else 0.0
                             for i in range(V.size)], device=DEVICE),
        5).indices]
    tv = torch.topk(post, 3).indices.tolist()
    print(f"== {args.tag}")
    print("  freq top5 :", freq_top, [freq[w] for w in freq_top])
    print("  prior top5:", prior_top)
    print("  post  top5:", post_top)
    print("  post top3 any-token:", [V.itos[int(i)] for i in tv])
    # overlap metrics
    print("  |prior5 ∩ post5| =", len(set(prior_top) & set(post_top)))
    print("  |prior5 ∩ freq5| =", len(set(prior_top) & set(freq_top)))
    # KL(post || prior) over nonce subset
    import torch.nn.functional as F
    ids = list(nids.values())
    p = F.normalize(post[ids], p=1, dim=0)
    q = F.normalize(prior[ids], p=1, dim=0)
    kl = float((p * (p.log() - q.log() + 1e-9)).sum())
    print(f"  KL(post||prior) over nonces = {kl:.4f}")


if __name__ == "__main__":
    main()
