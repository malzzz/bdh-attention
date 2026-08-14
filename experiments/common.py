"""Shared harness for the E0–E6 batteries."""

from __future__ import annotations

import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bdh_kv.memory import HebbianMemory, NgramDict          # noqa: E402
from bdh_kv.stream import MemoryInjector, StreamSession      # noqa: E402
from bdh_kv.tasks import (build_vocabulary, fact_line, filler_block,  # noqa: E402
                          probe_reformulated, probe_same,
                          score_generation, split_prompt, stream_ids)

MODEL = os.environ.get("BDH_KV_MODEL", "Qwen/Qwen3-0.6B")
# Qwen3-0.6B bf16 KV per token: 2 (K,V) * 28 layers * 8 kv-heads * 128 dim * 2B
KV_BYTES_PER_TOKEN = 2 * 28 * 8 * 128 * 2

_LOADED = {}


def load():
    if _LOADED:
        return _LOADED["model"], _LOADED["tok"]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    _LOADED["model"] = model
    _LOADED["tok"] = tok
    return model, tok


INSTRUCTION = "Complete the final sentence with exactly one word."


def make_trial(tok, k: int, trial_seed: int, filler_tokens: int):
    """Vocabulary + turn1 (facts + filler) for one independent trial."""
    voc = build_vocabulary(tok, k, seed=trial_seed)
    filler = filler_block(filler_tokens, tok, seed=trial_seed + 100000)
    facts_text = "\n".join(fact_line(key, v["value"]) for key, v in voc.items())
    turn1 = ("I will teach you some words of the Veldran language.\n"
             + facts_text + "\n\nNow please read this report.\n" + filler)
    return voc, facts_text, turn1


def deranged_keys(voc: dict, seed: int) -> list[str]:
    keys = list(voc.keys())
    rng = random.Random(seed)
    while True:
        p = keys[:]
        rng.shuffle(p)
        if all(p[i] != keys[i] for i in range(len(keys))):
            return p


def rag_retrieve(tok, facts_text: str, query_text: str) -> str:
    """Generic inverse-document-frequency token-overlap retrieval of one
    fact line. No answer peeking: only the query text and stored lines."""
    lines = facts_text.split("\n")
    q = set(tok.encode(query_text.lower(), add_special_tokens=False))
    from collections import Counter
    df = Counter()
    line_toks = []
    for ln in lines:
        ts = set(tok.encode(ln.lower(), add_special_tokens=False))
        line_toks.append(ts)
        for t in ts:
            df[t] += 1
    best, best_score = lines[0], -1.0
    for ln, ts in zip(lines, line_toks):
        score = sum(1.0 / df[t] for t in (q & ts))
        if score > best_score:
            best, best_score = ln, score
    return best


def rag_search_doc(voc: dict) -> str:
    """Paraphrased copy of the fact block for the RAG condition: same
    information, different surface (DESIGN.md amendment 3.4)."""
    return "\n".join(
        f'"{v["value"]}" is how speakers of Veldran refer to {key}.'
        for key, v in voc.items())


CONDITIONS = ["fullKV", "winKV", "winKV+bdh", "winKV+bdh-shuf",
              "winKV+bdh-rk", "winKV+dict", "winKV+rag"]


def run_condition(model, tok, cond: str, turn1: str, facts_text: str,
                  probes: list[tuple[str, str]], voc: dict, beta: float,
                  kv_budget: int | None, trial_seed: int,
                  n_neurons: int = 8192, damping: float = 1.0,
                  normalize_rows: bool = True, max_new: int = 16,
                  empty_memory: bool = False, boost_gate: int = 10):
    """probes: list of (key, query_text). Prefills turn1 once; each probe
    decodes from a fresh clone of the end-of-stream cache. Returns
    (records, storage, stream_len)."""
    use_bdh = cond in ("winKV+bdh", "winKV+bdh-shuf", "winKV+bdh-rk")
    use_dict = cond == "winKV+dict"
    budget = None if cond == "fullKV" else kv_budget

    mem = HebbianMemory(model.config.hidden_size, n_neurons=n_neurons,
                        damping=damping, seed=trial_seed, device="cuda") \
        if use_bdh else None
    tail_skip = set(range(151643, 151670))  # Qwen3 special/template tokens
    inj = MemoryInjector(model, mem, beta=beta, normalize_rows=normalize_rows,
                         tail_skip_ids=tail_skip) if use_bdh else None

    s_ids = stream_ids(tok, turn1)
    sess = StreamSession(model, tok, inj, kv_budget=budget, chunk=512)
    sess.prefill_stream(s_ids)

    if cond == "winKV+bdh-shuf":
        mem.corrupt_shuffle(seed=trial_seed + 1)
    if cond == "winKV+bdh-rk":
        mem.corrupt_random_keys(seed=trial_seed + 2)
    if empty_memory and mem is not None:
        mem.reset()

    inj_d = None
    if use_dict:
        nd = NgramDict(max_n=8)
        nd.build(s_ids)
        inj_d = MemoryInjector(model, nd, beta=beta, tail_skip_ids=tail_skip)
        inj_d.boost_gate = boost_gate
    else:
        nd = None
    if inj is not None:
        inj.boost_gate = boost_gate

    all_value_ids = [v["value_id"] for v in voc.values()]
    out = []
    for key, query_text in probes:
        ventry = voc.get(key)
        target_id = ventry["value_id"] if ventry else None
        turn2 = f"{INSTRUCTION}\n{query_text}"
        _, query_ids = split_prompt(tok, turn1, turn2)

        cache, pos, ids = sess.clone_cache()
        if cond == "winKV+rag":
            hit = rag_retrieve(tok, rag_search_doc(voc), query_text)
            rag_ids = tok.encode("\n" + hit, add_special_tokens=False)
            pos = sess.forward_chunk_into(cache, pos, ids, rag_ids)
            ids = ids + rag_ids

        active_inj = inj_d if use_dict else inj
        r = StreamSession(model, tok, active_inj, kv_budget=budget,
                          chunk=512).decode_query(
            query_ids, max_new=max_new, cache=cache, pos=pos, ids=ids,
            target_first_id=target_id)
        if target_id is not None:
            sc = score_generation(r["gen"], target_id, all_value_ids)
        else:  # lure probes: no target exists; score hallucination only
            sc = {"em": False, "exact1": False, "late_echo": False,
                  "rep4": any(r["gen"][i:i+4] == [r["gen"][i]]*4
                              for i in range(len(r["gen"])-3)),
                  "any_value": any(t in all_value_ids for t in r["gen"])}
        out.append({
            "cond": cond,
            "key": key,
            "target": ventry["value"] if ventry else None,
            "query": query_text,
            "gen": tok.decode(r["gen"]),
            "gen_ids": r["gen"],
            "em": sc["em"],
            "exact1": sc["exact1"],
            "any_value": sc.get("any_value", False),
            "late_echo": sc.get("late_echo", False),
            "rep4": sc.get("rep4", False),
            "first": r["steps"][0] if r["steps"] else {},
            "mean_kl": sum(s["kl"] for s in r["steps"]) / max(1, len(r["steps"])),
        })
    if inj is not None:
        inj.remove()
    if inj_d is not None:
        inj_d.remove()
    storage = {"stream_tokens": len(s_ids),
               "kv_evicted_bytes": max(0, len(s_ids) - (kv_budget or len(s_ids)))
               * KV_BYTES_PER_TOKEN}
    if mem is not None:
        storage["mem_bytes"] = mem.size_bytes()
        storage["mem_entries"] = mem.n_entries()
    if nd is not None:
        storage["dict_bytes"] = nd.size_bytes()
        storage["dict_entries"] = nd.n_entries()
    return out, storage


def write_jsonl(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
