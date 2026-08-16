"""P7 data: vocab v3 + randomized-geometry content-recall episodes (F1).

Design: P7_DESIGN.md §1. Differences from n2/data.py, all deliberate:
  - vocab v3: dedup'd template words, every id reachable, no dead entries,
    no untrained eval-nonce pool (held-out axis = PAIRINGS, not tokens).
  - one probe per episode, probed fact uniform over K — no derangement
    shortcut, no cross-probe leakage.
  - per-gap randomized filler => fact->probe distance unpredictive.
  - Streamer emits sequential non-overlapping windows (no duplicated
    gradient from overlapping draws).
New checkpoints only; never mix with n2 vocab checkpoints.
"""

from __future__ import annotations

import random
import re
import zlib

# Reuse the n2 word lists verbatim (continuity), dedup'd at vocab build.
from n2.data import TEMPLATE_WORDS, KEY_NOUNS, PUNCT, FILLER, _nonces

PAD, EOS = 0, 1


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-z]+|[.,?:\"]", text.lower())


class VocabV3:
    def __init__(self):
        words: list[str] = ["<pad>", "<eos>"]
        seen = set(words)
        for w in TEMPLATE_WORDS + KEY_NOUNS + PUNCT + _nonces(400, 1234):
            if w not in seen:
                seen.add(w)
                words.append(w)
        self.stoi = {w: i for i, w in enumerate(words)}
        self.itos = {i: w for w, i in self.stoi.items()}
        self.size = len(words)
        self.nonces = _nonces(400, 1234)

    def enc(self, tokens: list[str]) -> list[int]:
        return [self.stoi[t] for t in tokens]


V = VocabV3()

for _s in FILLER:
    assert all(w in V.stoi for w in _tok(_s)), f"vocab missing filler word in: {_s}"


def held_out(key: str, val: str) -> bool:
    """Pre-registered held-out pairing predicate (P7_DESIGN §1)."""
    return zlib.crc32(f"{key}|{val}".encode()) % 10 == 0


def fact_tokens(key: str, val: str) -> list[str]:
    return _tok(f"the word for {key} is {val} .")


def probe_tokens(rng: random.Random, key: str) -> list[str]:
    if rng.random() < 0.5:
        return _tok(f"the word for {key} is")
    return _tok(f"what is the word for {key} ? answer :")


def _filler(rng: random.Random, n_sent: int) -> list[str]:
    out: list[str] = []
    for _ in range(n_sent):
        out.extend(_tok(rng.choice(FILLER)))
    return out


MAX_EP_TOKENS = 460


def make_episode(rng: random.Random, K: int, pool: str = "train",
                 gap_hi: int = 8, long_tail: bool = True,
                 force_gap_k: int | None = None):
    """One F1 episode. pool: 'train' excludes held-out pairings,
    'heldout' uses only them. Returns dict with token lists (strings),
    probe index, and per-fact metadata."""
    for _attempt in range(20):
        keys = rng.sample(KEY_NOUNS, K)
        vals = rng.sample(V.nonces, K)
        if pool == "any":
            pass
        elif pool == "train":
            if any(held_out(k, v) for k, v in zip(keys, vals)):
                continue
        else:
            if not all(held_out(k, v) for k, v in zip(keys, vals)):
                # resample values per-key to land in the held-out grid
                vals = []
                for k in keys:
                    cand = [v for v in V.nonces if held_out(k, v)
                            and v not in vals]
                    if not cand:
                        break
                    vals.append(rng.choice(cand))
                if len(vals) < K:
                    continue
        gaps = [rng.randint(0, gap_hi) for _ in range(K + 1)]
        if long_tail and rng.random() < 0.25:
            gaps[K] = rng.randint(gap_hi, 30)
        if force_gap_k is not None:
            gaps[K] = force_gap_k
        probe_i = rng.randrange(K)
        toks: list[str] = []
        fact_val_pos: list[int] = []      # token index of each value token
        toks.extend(_filler(rng, gaps[0]))
        for i, (k, v) in enumerate(zip(keys, vals)):
            ft = fact_tokens(k, v)
            fact_val_pos.append(len(toks) + ft.index(v))
            toks.extend(ft)
            toks.extend(_filler(rng, gaps[i + 1]))
        q = probe_tokens(rng, keys[probe_i])
        if len(toks) + len(q) + 2 > MAX_EP_TOKENS:
            continue
        return {
            "ctx": toks,                  # facts + filler, no probe
            "probe": q,                   # query tokens
            "answer": vals[probe_i],
            "keys": keys, "vals": vals, "probe_i": probe_i,
            "fact_val_pos": fact_val_pos,
            "dist": len(toks) + len(q) - fact_val_pos[probe_i],
        }
    raise RuntimeError("episode resample budget exceeded")


def lm_episode(rng: random.Random) -> tuple[list[int], list[int]]:
    toks: list[str] = []
    for _ in range(rng.randint(4, 16)):
        toks.extend(_tok(rng.choice(FILLER)))
    toks.append("<eos>")
    ids = V.enc(toks)
    mask = [1] * (len(ids) - 1) + [0]
    return ids, mask


def recall_episode_packed(rng: random.Random, k_hi: int = 4):
    K = rng.randint(1, k_hi)
    ep = make_episode(rng, K, pool="train")
    toks = ep["ctx"] + ep["probe"] + [ep["answer"], "<eos>"]
    ids = V.enc(toks)
    mask = [0] * len(ids)
    mask[-2] = 1                          # the answer token only
    return ids, mask


F2_K_WEIGHTS = ([1] * 1 + [2] * 2 + [3] * 3 + [4] * 4)
F3_K_WEIGHTS = ([2] * 3 + [3] * 3 + [4] * 4)


def recall_episode_packed_f3(rng: random.Random, gap_hi: int,
                             long_tail: bool):
    """Amendment F3: single probe, K>=2 only, curriculum-controlled gaps."""
    K = rng.choice(F3_K_WEIGHTS)
    ep = make_episode(rng, K, pool="train", gap_hi=gap_hi,
                      long_tail=long_tail)
    toks = ep["ctx"] + ep["probe"] + [ep["answer"], "<eos>"]
    ids = V.enc(toks)
    mask = [0] * len(ids)
    mask[-2] = 1
    return ids, mask


def recall_episode_packed_f2(rng: random.Random, k_hi: int = 4):
    """Amendment F2.1/F2.2: all K facts probed in random order, every
    answer carries loss. TRAINING ONLY — eval stays single-probe."""
    K = rng.choice([k for k in F2_K_WEIGHTS if k <= k_hi])
    ep = make_episode(rng, K, pool="train")
    toks = list(ep["ctx"])
    mask = [0] * len(toks)
    order = list(range(K))
    rng.shuffle(order)
    for i in order:
        q = probe_tokens(rng, ep["keys"][i])
        toks.extend(q)
        mask.extend([0] * len(q))
        toks.append(ep["vals"][i])
        mask.append(1)
    toks.append("<eos>")
    mask.append(0)
    return V.enc(toks), mask


class Streamer:
    """Sequential non-overlapping (x, y, mask) windows over a packed
    50/50 recall/LM stream.

    P8 loss-mask fix (rev_ops O2, results/p8/prereg/loss_mask.md): windows
    sever episodes at boundaries; a supervised token whose episode START
    precedes its window start is unanswerable (context amputated, training
    is stateless per window) and its loss mask is zeroed in batch().
    buf_dist[i] = distance of token i from its episode start, invariant
    under front-deletion. Training-distribution change vs P7 (P8_DESIGN §2)."""

    def __init__(self, seed: int, k_hi: int = 4, recall_frac: float = 0.5,
                 trunc: int | None = None, recipe: str = "f1"):
        self.rng = random.Random(seed)
        self.k_hi = k_hi
        self.recall_frac = 0.75 if recipe in ("f2", "f3") else recall_frac
        self.trunc = trunc
        self.recipe = recipe
        self.gap_hi = 8            # F3 curriculum overrides via set_stage
        self.long_tail = True
        self.buf_ids: list[int] = []
        self.buf_mask: list[int] = []
        self.buf_dist: list[int] = []

    def set_stage(self, gap_hi: int, long_tail: bool) -> None:
        self.gap_hi = gap_hi
        self.long_tail = long_tail

    def _draw_episode(self):
        """One packed-stream episode as (ids, mask) — the P8 extension
        point (data_tasks.MixedStreamer overrides this; returning None
        routes an episode to an aligned queue instead of the packed
        buffer). Baseline behavior and rng call order are unchanged."""
        if self.rng.random() < self.recall_frac:
            if self.recipe == "f3":
                return recall_episode_packed_f3(
                    self.rng, self.gap_hi, self.long_tail)
            if self.recipe == "f2":
                return recall_episode_packed_f2(self.rng, self.k_hi)
            return recall_episode_packed(self.rng, self.k_hi)
        return lm_episode(self.rng)

    def _refill(self, need: int) -> None:
        while len(self.buf_ids) < need:
            out = self._draw_episode()
            if out is None:            # routed out of the packed stream
                continue
            ids, mask = out
            self.buf_ids.extend(ids)
            self.buf_mask.extend(mask)
            self.buf_dist.extend(range(len(ids)))

    def batch(self, B: int, T: int, device: str):
        import torch
        self._refill(B * (T + 1) + 1)
        xs, ys, ms = [], [], []
        for b in range(B):
            s = b * T
            xs.append(self.buf_ids[s:s + T])
            ys.append(self.buf_ids[s + 1:s + T + 1])
            # zero supervision where the episode start precedes the window
            # start (target at buffer pos s+1+j is answerable only if its
            # episode start s+1+j-dist >= s, i.e. dist <= j+1) — O2 fix
            ms.append([0 if d > j + 1 else m for j, (m, d) in enumerate(
                zip(self.buf_mask[s + 1:s + T + 1],
                    self.buf_dist[s + 1:s + T + 1]))])
        del self.buf_ids[:B * T]
        del self.buf_mask[:B * T]
        del self.buf_dist[:B * T]
        x = torch.tensor(xs, device=device)
        y = torch.tensor(ys, device=device)
        m = torch.tensor(ms, device=device, dtype=torch.float32)
        if self.trunc is not None:
            x = x[:, -self.trunc:].contiguous()
            y = y[:, -self.trunc:].contiguous()
            m = m[:, -self.trunc:].contiguous()
        return x, y, m


def eval_episodes(seed: int, K: int, n: int, pool: str = "heldout",
                  gap_hi: int = 8, long_tail: bool = True,
                  force_gap_k: int | None = None):
    rng = random.Random(seed)
    return [make_episode(rng, K, pool=pool, gap_hi=gap_hi,
                         long_tail=long_tail, force_gap_k=force_gap_k)
            for _ in range(n)]
