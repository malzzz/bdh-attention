"""Task construction: vocabularies, filler, streams, probes, scoring.

Design constraints inherited from bdh-poc's adversarial history (see
DESIGN.md §2): nonce values are single-token; query order is a derangement
of fact order; keys/values never occur in filler; two probe surface forms.
"""

from __future__ import annotations

import random

# concrete nouns, disjoint from the filler lexicon below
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

FILLER_SENTENCES = [
    "The office reviewed the quarterly summary and noted steady progress.",
    "Several working units presented their updated schedules for approval.",
    "The budget desk confirmed that expenditures remained within limits.",
    "A summary of the discussion will be circulated before the next session.",
    "Members agreed to revisit the proposal at the following meeting.",
    "The secretariat recorded the attendance and distributed the minutes.",
    "Participants raised questions about the timeline and the milestones.",
    "The draft was amended to reflect the comments received in writing.",
    "A follow-up review is planned for the beginning of the next period.",
    "The chair thanked the participants and closed the session formally.",
    "The audit covered the documented procedures and the recorded outcomes.",
    "Each delegate received a folder containing the agenda and annexes.",
    "The revision clarified the definitions used throughout the document.",
    "Progress was measured against the baseline established last year.",
    "The subcommittee will coordinate with the regional offices directly.",
    "Feedback was collected through the standard comment procedure.",
    "The final version incorporates the agreed editorial changes only.",
    "Copies of the signed record were archived according to policy.",
    "The schedule accounts for the holidays and the maintenance windows.",
    "The overview highlights the main figures without additional comment.",
]

CONSONANTS = "bdgklmnprstvfz"
VOWELS = "aeiou"


def sample_nonce(rng: random.Random, min_syl: int = 2, max_syl: int = 3) -> str:
    n = rng.randint(min_syl, max_syl)
    w = "".join(rng.choice(CONSONANTS) + rng.choice(VOWELS)
                for _ in range(n))
    return w[0].upper() + w[1:]


def build_vocabulary(tok, k: int, seed: int):
    """k nonce associations over common nouns; values single-token."""
    rng = random.Random(seed)
    vocab = {}
    keys = rng.sample(KEY_NOUNS, k)
    for key in keys:
        while True:
            w = sample_nonce(rng)
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) == 1 and tok.decode(ids[0]) == w and ids[0] > 1000:
                break
        vocab[key] = {"value": w, "value_id": ids[0]}
    return vocab


def resample_values(tok, keys: list[str], seed: int):
    """Fresh nonce values for GIVEN keys (used by the E4 update arm)."""
    rng = random.Random(seed)
    vocab = {}
    for key in keys:
        while True:
            w = sample_nonce(rng)
            ids = tok.encode(w, add_special_tokens=False)
            if len(ids) == 1 and tok.decode(ids[0]) == w and ids[0] > 1000:
                break
        vocab[key] = {"value": w, "value_id": ids[0]}
    return vocab


def fact_line(key: str, value: str) -> str:
    return (f'In the Veldran language, the word for "{key}" is "{value}". '
            f'For example, yesterday I learned the Veldran word "{value}", '
            f'which means {key}.')


def filler_block(n_tokens_approx: int, tok, seed: int = 0) -> str:
    rng = random.Random(seed)
    parts = []
    while True:
        text = "\n".join(parts)
        if len(tok.encode(text, add_special_tokens=False)) >= n_tokens_approx:
            return text
        parts.append(rng.choice(FILLER_SENTENCES))


def derangement(rng: random.Random, n: int) -> list[int]:
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


def probe_same(key: str) -> str:
    """Same-format probe. Ends mid-quote so the completion is the stored
    value itself (amendment 5: no trailing double quote, which Qwen's BPE
    merges with the following character and broke token-level matching)."""
    return f'In the Veldran language, the word for "{key}" is "'


def probe_same_cap(key: str) -> str:
    """Same-format probe whose expected completion (the capitalized stored
    value) never occurred at this surface position in the stream."""
    return (f'In the Veldran language, the word for "{key}" is "'
            f'(the word starts with a capital letter) "')


def probe_reformulated(key: str) -> str:
    return f'What is the Veldran word for "{key}"? Answer with only the word:'


def probe_reformulated_cap(key: str) -> str:
    """Reformulated probe whose answer's surface form (capitalized) does not
    occur verbatim in the stored stream — separates semantic retrieval from
    surface-copy strategies (DESIGN.md amendment 3)."""
    return (f'What is the Veldran word for "{key}" '
            f'(the answer starts with a capital letter)? '
            f'Answer with only the word:')


def stream_ids(tok, turn1: str) -> list[int]:
    """Token ids of a single-turn chat prefix (no assistant prompt)."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": turn1}],
        add_generation_prompt=False, tokenize=False, enable_thinking=False)
    return tok.encode(text, add_special_tokens=False)


def split_prompt(tok, turn1: str, turn2: str):
    """(stream_ids, query_ids) with the template split at the turn boundary.

    Rendered as strings first, then encoded; prefix stability across the
    seam was verified (special tokens are atomic for the tokenizer).
    """
    stream_text = tok.apply_chat_template(
        [{"role": "user", "content": turn1}],
        add_generation_prompt=False, tokenize=False, enable_thinking=False)
    full_text = tok.apply_chat_template(
        [{"role": "user", "content": turn1},
         {"role": "user", "content": turn2}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False)
    assert full_text.startswith(stream_text)
    stream_ids = tok.encode(stream_text, add_special_tokens=False)
    full_ids = tok.encode(full_text, add_special_tokens=False)
    assert full_ids[:len(stream_ids)] == stream_ids, \
        "token-level prefix split broken for this content"
    return list(stream_ids), list(full_ids[len(stream_ids):])


def score_generation(gen: list[int], target_id: int,
                     all_value_ids: list[int], window: int = 12) -> dict:
    """Primary EM: target within the first `window` generated tokens (the
    model's honest answer region), with no other stored nonce before it.
    (Revised 2026-08-14 after observing boost-driven repetition loops that
    echo the target only after degenerate regurgitation — full-generation
    scoring credited those. 12 tokens covers the reformulating instruct
    model's answer position (~10) as measured on fullKV.)"""
    em = False
    for i, t in enumerate(gen[:window]):
        if t == target_id:
            em = True
            break
        if t in all_value_ids and t != target_id:
            break
    late_echo = (not em) and target_id in gen[window:]
    rep4 = any(gen[i:i + 4] == [gen[i]] * 4 for i in range(len(gen) - 3))
    return {
        "em": em,
        "exact1": len(gen) > 0 and gen[0] == target_id,
        "late_echo": late_echo,
        "rep4": rep4,
        "any_value": any(t in all_value_ids for t in gen),
    }
