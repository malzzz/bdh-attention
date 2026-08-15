"""N2 data: word-level token vocabulary, episodes with loss masks.

Amendment A3-1: small token vocab (nonce bindings are single tokens, so
exact@1 is a clean EM). Amendment A3-2: recall episodes carry loss only
on answer tokens; LM episodes full loss.
"""

from __future__ import annotations

import random
import re

PAD, EOS = 0, 1

TEMPLATE_WORDS = [
    "the", "word", "for", "is", "now", "update", "what", "answer", "in",
    "veldran", "language", "office", "reviewed", "quarterly", "summary",
    "and", "noted", "steady", "progress", "several", "working", "units",
    "presented", "their", "updated", "schedules", "budget", "desk",
    "confirmed", "expenditures", "remained", "within", "limits", "members",
    "agreed", "to", "revisit", "proposal", "at", "following", "meeting",
    "chair", "thanked", "participants", "closed", "session", "formally",
    "audit", "covered", "documented", "procedures", "each", "delegate",
    "received", "folder", "containing", "agenda", "revision", "clarified",
    "definitions", "used", "throughout", "document", "progress", "was",
    "measured", "against", "baseline", "established", "last", "year",
    "feedback", "collected", "standard", "comment", "procedure", "final",
    "version", "incorporates", "editorial", "changes", "only", "schedule",
    "accounts", "holidays", "maintenance", "windows", "overview",
    "highlights", "main", "figures", "without", "additional", "comment",
    "meaning", "of", "means", "a", "was", "through", "first",
    "second", "what", "=", "alpha", "beta", "gamma", "delta",
]

KEY_NOUNS = [
    "dog", "cat", "sun", "water", "stone", "fire", "river", "mountain",
    "bird", "fish", "tree", "cloud", "moon", "wind", "snow", "grass",
    "horse", "wolf", "bear", "fox", "snake", "frog", "whale", "eagle",
    "bread", "salt", "iron", "gold", "glass", "paper", "rope", "wheel",
    "door", "bridge", "boat", "lamp", "bell", "drum", "flute", "crown",
    "shield", "arrow", "sword", "gate", "tower", "market", "garden",
    "forest", "valley", "island", "desert", "meadow", "harbor", "village",
    "apple", "honey", "milk", "egg", "corn", "rice", "onion", "carrot",
]

CONSONANTS = "bdgklmnprstvfz"
VOWELS = "aeiou"
PUNCT = ["." , ",", "?", ":", '"']


def _nonces(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    seen = set()
    out = []
    while len(out) < n:
        w = "".join(rng.choice(CONSONANTS) + rng.choice(VOWELS)
                    for _ in range(rng.randint(2, 3)))
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


class Vocab:
    def __init__(self):
        words = ([ "<pad>", "<eos>"] + TEMPLATE_WORDS + KEY_NOUNS
                 + PUNCT + _nonces(400, 1234) )
        self.stoi = {w: i for i, w in enumerate(words)}
        self.itos = {i: w for w, i in self.stoi.items()}
        n = len(words)
        self.eval_nonces = [w for w in _nonces(400, 9999)
                            if w not in self.stoi][:128]
        for i, w in enumerate(self.eval_nonces):
            self.stoi[w] = n + i
            self.itos[n + i] = w
        self.size = n + len(self.eval_nonces)

    def enc(self, tokens: list[str]) -> list[int]:
        return [self.stoi[t] for t in tokens]


V = Vocab()


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-z]+|[.,?:\"]", text.lower())


FILLER = [
    "the office reviewed the quarterly summary and noted steady progress .",
    "several working units presented their updated schedules .",
    "the budget desk confirmed expenditures remained within limits .",
    "members agreed to revisit the proposal at the following meeting .",
    "the chair thanked the participants and closed the session formally .",
    "the audit covered the documented procedures .",
    "each delegate received a folder containing the agenda .",
    "the revision clarified the definitions used throughout the document .",
    "progress was measured against the baseline established last year .",
    "feedback was collected through the standard comment procedure .",
    "the final version incorporates editorial changes only .",
    "the schedule accounts for the holidays and maintenance windows .",
    "the overview highlights the main figures without additional comment .",
]

_missing = sorted({w for s in FILLER for w in _tok(s)} - set(V.stoi))
assert not _missing, f"vocab missing: {_missing}"


def fact_tokens(key, nonce):
    return _tok(f'the word for {key} is {nonce} .')


def recall_episode(rng, V, keys_pool, nonces_pool, k, filler_n,
                   derange=True, reform=False):
    keys = rng.sample(keys_pool, k)
    vals = rng.sample(nonces_pool, k)
    toks, mask = [], []

    def add(ts, m):
        toks.extend(ts)
        mask.extend(m)

    for key, val in zip(keys, vals):
        add(fact_tokens(key, val), [0] * (len(fact_tokens(key, val))))
    for _ in range(filler_n):
        s = _tok(rng.choice(FILLER))
        add(s, [0] * len(s))
    order = list(range(k))
    if derange and k > 1:
        while order == list(range(k)):
            rng.shuffle(order)
    probes = []
    for i in order:
        key, val = keys[i], vals[i]
        if reform or rng.random() < 0.5:
            q = _tok(f'what is the word for {key} ? answer :')
        else:
            q = _tok(f'the word for {key} is')
        add(q, [0] * len(q))
        add([val], [1])          # answer token carries the loss
        probes.append((key, val, q))
    add(["<eos>"], [0])
    return V.enc(toks), mask, probes


def lm_episode(rng, V, n):
    toks, mask = [], []
    for _ in range(n):
        s = _tok(rng.choice(FILLER))
        toks.extend(s)
        mask.extend([1] * len(s))
    toks.append("<eos>")
    mask.append(0)
    return V.enc(toks), mask, []


class Streamer:
    """Flat packed stream of (ids, mask) windows."""

    def __init__(self, seed, stage, recall_frac=0.5):
        self.rng = random.Random(seed)
        self.stage = stage          # dict(k=, filler=(lo,hi), derange=, nonce_n=)
        self.recall_frac = recall_frac
        self.nonces = _nonces(400, 1234)[:stage.get("nonce_n", 400)]
        self.buf_ids, self.buf_mask = [], []

    def _refill(self, need):
        while len(self.buf_ids) < need:
            if self.rng.random() < self.recall_frac:
                mode = self.stage.get("mode", "content")
                if mode == "positional":
                    ids, mask, _ = positional_episode(
                        self.rng, V, self.stage["k"],
                        self.rng.randint(*self.stage["filler"]))
                elif mode == "symbolic":
                    ids, mask, _ = symbolic_episode(
                        self.rng, V, self.stage["k"],
                        self.rng.randint(*self.stage["filler"]))
                else:
                    ids, mask, _ = recall_episode(
                        self.rng, V, KEY_NOUNS,
                        self.nonces, self.stage["k"],
                        self.rng.randint(*self.stage["filler"]),
                        derange=self.stage.get("derange", True))
            else:
                ids, mask, _ = lm_episode(self.rng, V,
                                          self.rng.randint(4, 16))
            self.buf_ids.extend(ids)
            self.buf_mask.extend(mask)

    def batch(self, B, T, device):
        import torch
        self._refill(B * (T + 1))
        xs, ys, ms = [], [], []
        for b in range(B):
            s = self.rng.randint(0, len(self.buf_ids) - T - 2)
            xs.append(self.buf_ids[s:s + T])
            ys.append(self.buf_ids[s + 1:s + T + 1])
            ms.append(self.buf_mask[s + 1:s + T + 1])
            # consume to keep the stream moving
        self.buf_ids = self.buf_ids[B * T:]
        self.buf_mask = self.buf_mask[B * T:]
        return (torch.tensor(xs, device=device),
                torch.tensor(ys, device=device),
                torch.tensor(ms, device=device, dtype=torch.float32))


def positional_episode(rng, V, k, filler_n):
    keys = rng.sample(KEY_NOUNS, k)
    vals = rng.sample(_nonces(400, 1234)[:64], k)
    toks, mask = [], []
    def add(ts, m):
        toks.extend(ts); mask.extend(m)
    for key, val in zip(keys, vals):
        add(fact_tokens(key, val), [0] * len(fact_tokens(key, val)))
    for _ in range(filler_n):
        f = _tok(rng.choice(FILLER)); add(f, [0] * len(f))
    probes = []
    for pos in range(k):
        q = _tok(f'what was the {"first" if pos == 0 else "second"} '
                 f'veldran word ? answer :')
        add(q, [0] * len(q))
        add([vals[pos]], [1])
        probes.append((keys[pos], vals[pos], q))
    add(["<eos>"], [0])
    return V.enc(toks), mask, probes


def symbolic_episode(rng, V, k, filler_n):
    syms = rng.sample(["alpha", "beta", "gamma", "delta"], k)
    vals = rng.sample(_nonces(400, 1234)[:64], k)
    toks, mask = [], []
    def add(ts, m):
        toks.extend(ts); mask.extend(m)
    for sym, val in zip(syms, vals):
        ts = _tok(f'{sym} = {val} .')
        add(ts, [0] * len(ts))
    for _ in range(filler_n):
        f = _tok(rng.choice(FILLER)); add(f, [0] * len(f))
    probes = []
    for sym, val in zip(syms, vals):
        q = _tok(f'{sym} ?')
        add(q, [0] * len(q))
        add([val], [1])
        probes.append((sym, val, q))
    add(["<eos>"], [0])
    return V.enc(toks), mask, probes


def eval_episodes(seed, k, filler_n, reform_mix=True, pool="eval", n=8,
                  nonce_n=400, mode="content"):
    rng = random.Random(seed)
    if pool == "eval":
        nonces = V.eval_nonces
    else:
        nonces = _nonces(400, 1234)[:nonce_n]
    eps = []
    for _ in range(n):
        if mode == "positional":
            ids, mask, probes = positional_episode(rng, V, k, filler_n)
        elif mode == "symbolic":
            ids, mask, probes = symbolic_episode(rng, V, k, filler_n)
        else:
            ids, mask, probes = recall_episode(
                rng, V, KEY_NOUNS, nonces, k, filler_n, derange=True,
                reform=reform_mix)
        eps.append((ids, probes))
    return eps
