"""Byte-level episode corpus for N1 (N1_DESIGN.md §curriculum).

Train/eval pools are disjoint (keys and nonce values). Training streams
are long byte buffers (episodes concatenated with a SEP byte); eval
episodes are constructed exactly and scored on decoded bytes.
"""

from __future__ import annotations

import random

SEP = 1  # control byte between episodes

KEY_NOUNS = [
    "dog", "cat", "sun", "water", "stone", "fire", "river", "mountain",
    "bird", "fish", "tree", "cloud", "moon", "wind", "snow", "grass",
    "horse", "wolf", "bear", "fox", "snake", "frog", "whale", "eagle",
    "bread", "salt", "iron", "gold", "glass", "paper", "rope", "wheel",
    "door", "bridge", "boat", "lamp", "bell", "drum", "flute", "crown",
    "shield", "arrow", "sword", "gate", "tower", "market", "garden",
    "forest", "valley", "island", "desert", "meadow", "harbor", "village",
    "apple", "honey", "milk", "egg", "corn", "rice", "onion", "carrot",
    "plum", "cherry",
]
KEYS_TRAIN, KEYS_EVAL = KEY_NOUNS[:48], KEY_NOUNS[48:]

FILLER = [
    "the office reviewed the quarterly summary and noted steady progress.",
    "several working units presented their updated schedules for approval.",
    "the budget desk confirmed that expenditures remained within limits.",
    "a summary of the discussion will be circulated before the next session.",
    "members agreed to revisit the proposal at the following meeting.",
    "the secretariat recorded the attendance and distributed the minutes.",
    "participants raised questions about the timeline and the milestones.",
    "the draft was amended to reflect the comments received in writing.",
    "a follow-up review is planned for the beginning of the next period.",
    "the chair thanked the participants and closed the session formally.",
    "the audit covered the documented procedures and the recorded outcomes.",
    "each delegate received a folder containing the agenda and annexes.",
    "the revision clarified the definitions used throughout the document.",
    "progress was measured against the baseline established last year.",
    "the subcommittee will coordinate with the regional offices directly.",
    "feedback was collected through the standard comment procedure.",
    "the final version incorporates the agreed editorial changes only.",
    "copies of the signed record were archived according to policy.",
    "the schedule accounts for the holidays and the maintenance windows.",
    "the overview highlights the main figures without additional comment.",
]

CONSONANTS = "bdgklmnprstvfz"
VOWELS = "aeiou"


def nonce(rng: random.Random) -> str:
    n = rng.randint(2, 3)
    return "".join(rng.choice(CONSONANTS) + rng.choice(VOWELS)
                   for _ in range(n))


def b(s: str) -> list[int]:
    return list(s.encode("ascii"))


def fact_line(key: str, value: str) -> str:
    return f'the word for "{key}" is "{value}". '


def revision_line(key: str, value: str) -> str:
    return f'update: the word for "{key}" is now "{value}". '


def probe_same(key: str) -> str:
    return f'the word for "{key}" is "'


def probe_reform(key: str) -> str:
    return f'what is the word for "{key}"? answer: '


def filler_text(rng: random.Random, n_sentences: int) -> str:
    return " ".join(rng.choice(FILLER) for _ in range(n_sentences))


def make_vocab(rng: random.Random, keys: list[str]) -> dict:
    return {k: nonce(rng) for k in keys}


def derangement(rng: random.Random, n: int) -> list[int]:
    p = list(range(n))
    while True:
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


class EpisodeStreamer:
    """Infinite byte stream of training episodes."""

    def __init__(self, seed: int, block_size: int = 1024,
                 recall_frac: float = 0.5):
        self.rng = random.Random(seed)
        self.block_size = block_size
        self.recall_frac = recall_frac
        self.buf: list[int] = []

    def _recall_episode(self) -> list[int]:
        rng = self.rng
        k = rng.choice([2, 4, 8])
        keys = rng.sample(KEYS_TRAIN, k)
        vocab = make_vocab(rng, keys)
        facts = "".join(fact_line(key, vocab[key]) for key in keys)
        filler = filler_text(rng, rng.randint(2, 12))
        parts = [facts, filler]
        order = derangement(rng, k) if rng.random() < 0.5 else list(range(k))
        for i in order:
            key = keys[i]
            if rng.random() < 0.5:
                parts.append(probe_same(key) + vocab[key] + '". ')
            else:
                parts.append(probe_reform(key) + vocab[key] + " ")
        return b(" ".join(parts))

    def _lm_episode(self) -> list[int]:
        return b(filler_text(self.rng, self.rng.randint(4, 16)))

    def next_block(self) -> list[int]:
        while len(self.buf) < self.block_size + 1:
            if self.rng.random() < self.recall_frac:
                ep = self._recall_episode()
            else:
                ep = self._lm_episode()
            self.buf.extend(ep + [SEP])
        block = self.buf[:self.block_size + 1]
        self.buf = self.buf[len(block) - 1:]  # overlap by 1 for continuity
        return block


def eval_episodes(seed: int, k: int = 8, filler_sentences: int = 12,
                  n_episodes: int = 8, with_revision: bool = False,
                  with_facts: bool = True):
    """Exact eval episodes. Returns list of dicts with byte tensors and
    scoring metadata (disjoint eval pools)."""
    rng = random.Random(seed)
    eps = []
    for _ in range(n_episodes):
        keys = rng.sample(KEYS_EVAL, k)
        vocab = make_vocab(rng, keys)
        facts = "".join(fact_line(key, vocab[key]) for key in keys)
        filler = filler_text(rng, filler_sentences)
        parts = [facts, filler] if with_facts else [filler]
        if with_revision:
            new_vocab = {key: nonce(rng) for key in keys}
            parts.append("".join(
                revision_line(key, new_vocab[key]) for key in keys))
            parts.append(filler_text(rng, 2))
        else:
            new_vocab = vocab
        order = derangement(rng, k)
        probes = []
        for i in order:
            key = keys[i]
            form = probe_same if rng.random() < 0.5 else probe_reform
            probes.append((key, form(key), new_vocab[key]))
        text = " ".join(parts)
        eps.append({
            "context": b(text),
            "probes": probes,
            "all_values": list(vocab.values()) + list(new_vocab.values()),
        })
    return eps
