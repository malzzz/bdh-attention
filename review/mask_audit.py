"""Audit A3-2: what fraction of loss-carrying tokens are binding answers?"""
import sys, random, math
sys.path.insert(0, '/data/alchemical-rabbit/bdh-attention')
import torch
import n2.data as D
from n2.data import V, KEY_NOUNS, _nonces, recall_episode, lm_episode, FILLER, _tok

class TaggedStreamer(D.Streamer):
    """Byte-identical rng usage to Streamer, but also tracks a per-token tag."""
    def __init__(self, seed, stage, recall_frac=0.5):
        super().__init__(seed, stage, recall_frac)
        self.buf_tag = []
    def _refill(self, need):
        while len(self.buf_ids) < need:
            if self.rng.random() < self.recall_frac:
                mode = self.stage.get("mode", "content")
                if mode == "positional":
                    ids, mask, _ = D.positional_episode(self.rng, V, self.stage["k"],
                                                        self.rng.randint(*self.stage["filler"]))
                elif mode == "symbolic":
                    ids, mask, _ = D.symbolic_episode(self.rng, V, self.stage["k"],
                                                      self.rng.randint(*self.stage["filler"]))
                else:
                    ids, mask, _ = recall_episode(self.rng, V, KEY_NOUNS, self.nonces,
                                                  self.stage["k"],
                                                  self.rng.randint(*self.stage["filler"]),
                                                  derange=self.stage.get("derange", True))
                tag = ['A' if m else 'r' for m in mask]     # A = answer token
            else:
                ids, mask, _ = lm_episode(self.rng, V, self.rng.randint(4, 16))
                tag = ['L' if m else 'l' for m in mask]     # L = LM filler token
            self.buf_ids.extend(ids); self.buf_mask.extend(mask); self.buf_tag.extend(tag)
    def batch(self, B, T, device='cpu'):
        self._refill(B*(T+1))
        xs, ys, ms, ts = [], [], [], []
        for b in range(B):
            s = self.rng.randint(0, len(self.buf_ids)-T-2)
            xs.append(self.buf_ids[s:s+T]); ys.append(self.buf_ids[s+1:s+T+1])
            ms.append(self.buf_mask[s+1:s+T+1]); ts.append(self.buf_tag[s+1:s+T+1])
        self.buf_ids = self.buf_ids[B*T:]; self.buf_mask = self.buf_mask[B*T:]
        self.buf_tag = self.buf_tag[B*T:]
        return xs, ys, ms, ts

def audit(stage, steps=200, B=16, T=512, label=""):
    # sanity: identical stream to the real Streamer
    s_real = D.Streamer(1, dict(stage)); s_tag = TaggedStreamer(1, dict(stage))
    for _ in range(3):
        xr, yr, mr = s_real.batch(B, T, 'cpu')
        xt, yt, mt, tt = s_tag.batch(B, T)
        assert xr.tolist() == xt, "rng divergence!"
        assert mr.tolist() == [[float(v) for v in row] for row in mt]
    s = TaggedStreamer(1, dict(stage))
    nA = nL = 0; ntok = 0
    for _ in range(steps):
        _, _, ms, ts = s.batch(B, T)
        for mrow, trow in zip(ms, ts):
            for m, t in zip(mrow, trow):
                ntok += 1
                if m:
                    if t == 'A': nA += 1
                    elif t == 'L': nL += 1
                    else: raise AssertionError(t)
    tot = nA + nL
    print(f"{label}: stage={stage}")
    print(f"   target tokens seen      : {ntok}")
    print(f"   loss-carrying (mask==1) : {tot}  ({100*tot/ntok:.2f}% of tokens)")
    print(f"   ...binding-answer tokens: {nA}  ({100*nA/tot:.3f}% of loss tokens)")
    print(f"   ...LM filler tokens     : {nL}  ({100*nL/tot:.3f}% of loss tokens)")
    print(f"   ratio LM:answer         = {nL/max(nA,1):.1f} : 1")
    return nA, nL

audit({"k":1,"filler":(0,0),"nonce_n":64,"mode":"content"}, label="L1/L1b  (k=1, no filler)")
audit({"k":2,"filler":(0,0),"nonce_n":64,"mode":"content"}, label="L2/L2b  (k=2, no filler)")
audit({"k":2,"filler":(0,0),"nonce_n":64,"mode":"positional"}, label="posK2   (k=2, positional)")
audit({"k":2,"filler":(0,0),"nonce_n":64,"mode":"symbolic"}, label="symK2   (k=2, symbolic)")
audit({"k":1,"filler":(12,16),"nonce_n":64,"mode":"content"}, label="L1f2/D  (k=1, filler 12-16)")
audit({"k":1,"filler":(20,30),"nonce_n":64,"mode":"content"}, label="L1f     (k=1, filler 20-30)")

# theoretical LM floor: entropy of choosing 1 of 13 filler sentences / mean len
lens = [len(_tok(s)) for s in FILLER]
print(f"\nfiller sentence lengths: {lens}  mean={sum(lens)/len(lens):.2f}")
print(f"ideal LM loss floor per filler token = ln(13)/mean_len = {math.log(13)/(sum(lens)/len(lens)):.4f} nats")
print(f"answer-token loss if value unpredictable = ln(64) = {math.log(64):.4f} nats")
