"""8E.2 corpora, concept inventory and token labelling.

Pre-registration: results/p8/prereg/battery_8e2.md §6.2 (corpora), §6.3
(concept inventory / declared search budget), §7.3 (level-0 theorem).

Everything imported from p7 is READ-ONLY (file-ownership constraint).
"""

from __future__ import annotations

import random
import zlib

from p7.data import (V, KEY_NOUNS, FILLER, _tok, fact_tokens, probe_tokens,
                     held_out)

# ---------------------------------------------------------------- concepts
# §6.3: TOKEN 573 | KEY 62 | VAL 400 | ROLE 7 | POSITION/RECENCY 8 |
#       IS_PROBED_FACT 1  => C = 1051 concepts, x 196 608 unit-sites
#       = 2.066e8 declared tests.
ROLES = ["fact_template", "key_tok", "val_tok", "filler",
         "probe_template", "probe_key", "probe_last"]
R_FACT_TMPL, R_KEY, R_VAL, R_FILL, R_PTMPL, R_PKEY, R_PLAST = range(7)

N_TOKEN, N_KEY, N_VAL, N_ROLE, N_POS, N_REC, N_PROBED = 573, 62, 400, 7, 4, 4, 1
FAMILIES = [("TOKEN", N_TOKEN), ("KEY", N_KEY), ("VAL", N_VAL),
            ("ROLE", N_ROLE), ("POSITION", N_POS), ("RECENCY", N_REC),
            ("IS_PROBED_FACT", N_PROBED)]
OFF = {}
_o = 0
for _n, _c in FAMILIES:
    OFF[_n] = _o
    _o += _c
C_TOTAL = _o
assert C_TOTAL == 1051, C_TOTAL
N_FAM = len(FAMILIES)

# IS_PROBED_FACT is a ONE-concept family, so a family-balanced purity over
# it is identically 1 for every unit (degenerate).  An internal complement
# concept (id C_TOTAL, NOT part of the declared 1051-test budget and never
# scored) supplies the denominator, making its chance level 1/2.  Recorded
# in the result file as a boundary case the prereg does not fix.
C_NOT_PROBED = C_TOTAL
C_INTERNAL = C_TOTAL + 1

KEY_IDX = {k: i for i, k in enumerate(KEY_NOUNS)}
VAL_IDX = {v: i for i, v in enumerate(V.nonces)}

# ctx-eligible roles for pi_ctx (§6.4): positions whose SURFACE token is
# uninformative about a binding concept -- shared fact-template words,
# filler, probe template. key_tok / val_tok / probe_key are excluded.
CTX_ROLES = frozenset({R_FACT_TMPL, R_FILL, R_PTMPL, R_PLAST})


# ------------------------------------------------------- discovery / eval
def disc(key: str, val: str) -> bool:
    """§6.2 second pre-registered predicate. True => discovery half D."""
    return zlib.crc32(f"{key}|{val}|8e2".encode()) % 2 == 0


def build_pools():
    """{'disc': {key: [vals]}, 'eval': {key: [vals]}} over held-out pairings."""
    d, e = {}, {}
    for k in KEY_NOUNS:
        d[k] = [v for v in V.nonces if held_out(k, v) and disc(k, v)]
        e[k] = [v for v in V.nonces if held_out(k, v) and not disc(k, v)]
    return {"disc": d, "eval": e}


POOLS = build_pools()

# §7.1 frozen 20 concepts: key nouns with the largest evaluation-pool
# pairing counts, ties alphabetical.  Recomputed here, asserted against
# the pre-registered list so a data drift cannot slip through.
CONCEPTS20 = sorted(KEY_NOUNS, key=lambda k: (-len(POOLS["eval"][k]), k))[:20]
_PREREG20 = ["grass", "bread", "crown", "market", "moon", "wheel", "cat",
             "gate", "river", "shield", "apple", "glass", "eagle", "gold",
             "mountain", "rope", "bird", "dog", "iron", "onion"]
assert CONCEPTS20 == _PREREG20, (CONCEPTS20, _PREREG20)


def _filler_toks(rng: random.Random, n_sent: int) -> list[str]:
    out: list[str] = []
    for _ in range(n_sent):
        out.extend(_tok(rng.choice(FILLER)))
    return out


MAX_EP_TOKENS = 460


def build_episode(rng: random.Random, K: int, split: str,
                  force_key: str | None = None, gap_hi: int = 8,
                  long_tail: bool = True, avoid_keys=(),
                  force_val: str | None = None):
    """One labelled K-fact episode drawn from the `split` pairing half.

    If force_key is given it is present AND probed.  avoid_keys are never
    drawn (used to build concept-ABSENT episodes for M4).
    Returns a dict with token strings, per-token label columns and spans.
    """
    pool = POOLS[split]
    avoid = set(avoid_keys)
    for _ in range(200):
        cand = [k for k in KEY_NOUNS if k not in avoid and len(pool[k]) >= 1]
        if force_key is not None:
            cand = [k for k in cand if k != force_key]
            if len(cand) < K - 1:
                continue
            keys = [force_key] + rng.sample(cand, K - 1)
            rng.shuffle(keys)
            probe_i = keys.index(force_key)
        else:
            if len(cand) < K:
                continue
            keys = rng.sample(cand, K)
            probe_i = rng.randrange(K)
        vals, ok = [], True
        for i, k in enumerate(keys):
            c = [v for v in pool[k] if v not in vals]
            if force_val is not None and i == probe_i:
                if force_val in c:
                    vals.append(force_val)
                    continue
                ok = False
                break
            if not c:
                ok = False
                break
            vals.append(rng.choice(c))
        if not ok:
            continue
        gaps = [rng.randint(0, gap_hi) for _ in range(K + 1)]
        if long_tail and rng.random() < 0.25:
            gaps[K] = rng.randint(gap_hi, 30)
        toks: list[str] = []
        role: list[int] = []
        fact_of: list[int] = []          # enclosing fact index or -1
        last_fact: list[int] = []        # index of most recent fact seen, -1
        spans: list[tuple[int, int]] = []
        val_pos: list[int] = []
        cur = -1

        def add_filler(n):
            nonlocal cur
            ft = _filler_toks(rng, n)
            toks.extend(ft)
            role.extend([R_FILL] * len(ft))
            fact_of.extend([-1] * len(ft))
            last_fact.extend([cur] * len(ft))

        add_filler(gaps[0])
        for i, (k, v) in enumerate(zip(keys, vals)):
            ft = fact_tokens(k, v)       # the word for <k> is <v> .
            s = len(toks)
            spans.append((s, s + len(ft)))
            val_pos.append(s + ft.index(v))
            toks.extend(ft)
            rr = [R_FACT_TMPL] * len(ft)
            rr[ft.index(k)] = R_KEY
            rr[ft.index(v)] = R_VAL
            role.extend(rr)
            fact_of.extend([i] * len(ft))
            cur = i
            last_fact.extend([i] * len(ft))
            add_filler(gaps[i + 1])
        ctx_len = len(toks)
        q = probe_tokens(rng, keys[probe_i])
        qk = q.index(keys[probe_i])
        toks.extend(q)
        rr = [R_PTMPL] * len(q)
        rr[qk] = R_PKEY
        rr[-1] = R_PLAST
        role.extend(rr)
        fact_of.extend([-1] * len(q))
        last_fact.extend([cur] * len(q))
        if len(toks) + 2 > MAX_EP_TOKENS:
            continue
        return {
            "toks": toks, "ctx_len": ctx_len, "probe_len": len(q),
            "keys": keys, "vals": vals, "probe_i": probe_i,
            "answer": vals[probe_i], "role": role, "fact_of": fact_of,
            "last_fact": last_fact, "spans": spans, "val_pos": val_pos,
            "probe_span": (ctx_len, len(toks)),
            "probe_key_pos": ctx_len + qk,
        }
    raise RuntimeError("episode resample budget exceeded")


def episode_labels(ep) -> list[list[int]]:
    """Per-token absolute concept ids, one column per family (-1 = none).

    Column order = FAMILIES order.  Definitions (recorded in the result
    file because the prereg fixes the families and counts but not every
    boundary case):
      TOKEN   surface id.
      KEY     enclosing fact's key; at probe positions the PROBED key.
      VAL     enclosing fact's value; -1 at probe positions (the value is
              not present there -- assigning it would make VAL a synonym
              of "probe position").
      ROLE    the 7 roles above.
      POSITION absolute-position quartile within the episode.
      RECENCY  index of the most recently seen fact (0..3); -1 before the
               first fact.  With gaps randomised this is not a function of
               POSITION.
      IS_PROBED_FACT  token lies inside the probed fact.
    """
    T = len(ep["toks"])
    ids = V.enc(ep["toks"])
    K = len(ep["keys"])
    out = []
    for t in range(T):
        r = ep["role"][t]
        fi = ep["fact_of"][t]
        key = -1
        val = -1
        if fi >= 0:
            key = KEY_IDX[ep["keys"][fi]]
            val = VAL_IDX[ep["vals"][fi]]
        elif r in (R_PTMPL, R_PKEY, R_PLAST):
            key = KEY_IDX[ep["keys"][ep["probe_i"]]]
        lf = ep["last_fact"][t]
        rec = -1 if lf < 0 else min(lf, N_REC - 1)
        pos = min(int(N_POS * t / T), N_POS - 1)
        if fi < 0:
            probed = -1
        elif fi == ep["probe_i"]:
            probed = OFF["IS_PROBED_FACT"]
        else:
            probed = C_NOT_PROBED
        out.append([
            OFF["TOKEN"] + ids[t],
            OFF["KEY"] + key if key >= 0 else -1,
            OFF["VAL"] + val if val >= 0 else -1,
            OFF["ROLE"] + r,
            OFF["POSITION"] + pos,
            OFF["RECENCY"] + rec if rec >= 0 else -1,
            probed,
        ])
    return out


def ctx_mask(ep) -> list[bool]:
    return [r in CTX_ROLES for r in ep["role"]]
