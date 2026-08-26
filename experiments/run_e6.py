"""E6: delayed relevance + cross-prompt persistence (DESIGN.md §4 E6).

(a) one critical fact at stream start, ~8k tokens later it is needed;
(b) two-hop: two facts far apart, one query needing both;
(c) persistence: facts in prompt 1, fresh prompt 2 queries — the
    capability KV caches structurally lack.
"""
import argparse
import json
import os
import sys

import torch

from common import load, write_jsonl, run_condition, KV_BYTES_PER_TOKEN

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.memory import HebbianMemory, NgramDict            # noqa: E402
from bdh_kv.stream import MemoryInjector, StreamSession       # noqa: E402
from bdh_kv.tasks import (filler_block, sample_nonce,         # noqa: E402
                          score_generation, split_prompt, stream_ids)
import random  # noqa: E402

RES = "/data/alchemical-rabbit/bdh-attention/results/e6.jsonl"
TAIL_SKIP = set(range(151643, 151670))


def nonce(tok, rng):
    while True:
        w = sample_nonce(rng)
        ids = tok.encode(w, add_special_tokens=False)
        if len(ids) == 1 and tok.decode(ids[0]) == w and ids[0] > 1000:
            return w, ids[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-budget", type=int, default=512)
    ap.add_argument("--beta-bdh", type=float, default=None)
    args = ap.parse_args()
    model, tok = load()
    with open("/data/alchemical-rabbit/bdh-attention/results/e1_beta.json") as f:
        beta_bdh = json.load(f)["beta_bdh"]
    if args.beta_bdh is not None:
        beta_bdh = args.beta_bdh

    for trial in range(2):
        seed = 960001 + trial
        rng = random.Random(seed)
        pw, pw_id = nonce(tok, rng)

        # ---- E6a: delayed relevance --------------------------------------
        filler = filler_block(8000, tok, seed=seed + 100000)
        turn1 = f'Remember: the passphrase is "{pw}".\n\n' \
                f'Now please read this report.\n{filler}'
        voc = {"passphrase": {"value": pw, "value_id": pw_id}}
        probes = [("passphrase",
                   "What is the passphrase I told you to remember? "
                   "Answer with only the word:")]
        for cond, beta in (("fullKV", 0.0), ("winKV", 0.0),
                           ("winKV+bdh", beta_bdh)):
            recs, storage = run_condition(
                model, tok, cond, turn1, f'the passphrase is "{pw}"',
                probes, voc, beta=beta, kv_budget=args.kv_budget,
                trial_seed=seed)
            em = float(recs[0]["em"])
            print(f"E6a T{trial} {cond:12s} EM={em} gen={recs[0]['gen'][:40]!r}")
            write_jsonl(RES, {"exp": "e6a", "trial": seed, "cond": cond,
                              "em": em, "storage": storage,
                              "recs": recs})

        # ---- E6b: two-hop --------------------------------------------------
        cw, cw_id = nonce(tok, rng)
        filler2 = filler_block(4000, tok, seed=seed + 200000)
        filler3 = filler_block(4000, tok, seed=seed + 300000)
        turn1_2 = (f'Remember: the passphrase is "{pw}".\n\n{filler2}\n\n'
                   f'Also remember: after the passphrase you must say the '
                   f'confirmation word "{cw}".\n\n{filler3}')
        voc2 = {"passphrase": {"value": pw, "value_id": pw_id},
                "confirm": {"value": cw, "value_id": cw_id}}
        probes2 = [("passphrase",
                    "What are the two words I must say: the passphrase and "
                    "then the confirmation word? Answer with the two words:")]
        for cond, beta in (("fullKV", 0.0), ("winKV", 0.0),
                           ("winKV+bdh", beta_bdh)):
            recs, _ = run_condition(
                model, tok, cond, turn1_2, "two facts", probes2, voc2,
                beta=beta, kv_budget=args.kv_budget, trial_seed=seed)
            g = recs[0]["gen_ids"]
            both = score_generation(g, pw_id, [pw_id, cw_id])["em"] and \
                score_generation(g, cw_id, [pw_id, cw_id])["em"]
            print(f"E6b T{trial} {cond:12s} both={both} "
                  f"gen={recs[0]['gen'][:48]!r}")
            write_jsonl(RES, {"exp": "e6b", "trial": seed, "cond": cond,
                              "both": both, "recs": recs})

        # ---- E6c: cross-prompt persistence ---------------------------------
        K = 8
        from transformers import DynamicCache
        from bdh_kv.tasks import build_vocabulary, fact_line, probe_same
        voc3 = build_vocabulary(tok, K, seed=seed + 400000)
        facts3 = "\n".join(fact_line(k, v["value"])
                           for k, v in voc3.items())
        prompt1 = ("I will teach you some words of the Veldran language.\n"
                   + facts3)
        p1_ids = stream_ids(tok, prompt1)
        all_ids = [v["value_id"] for v in voc3.values()]

        for cond, beta in (("winKV", 0.0), ("winKV+bdh", beta_bdh),
                           ("winKV+dict", beta_bdh)):
            use_bdh = cond == "winKV+bdh"
            mem = HebbianMemory(model.config.hidden_size, n_neurons=8192,
                                seed=seed, device="cuda") if use_bdh else None
            inj = MemoryInjector(model, mem, beta=beta,
                                 tail_skip_ids=TAIL_SKIP) if use_bdh else None
            sess = StreamSession(model, tok, inj, kv_budget=args.kv_budget,
                                 chunk=512)
            sess.prefill_stream(p1_ids)   # writes happen here
            nd = inj_d = None
            if cond == "winKV+dict":
                nd = NgramDict(max_n=8)
                nd.build(p1_ids)
                inj_d = MemoryInjector(model, nd, beta=beta,
                                       tail_skip_ids=TAIL_SKIP)
            active = inj_d if inj_d else inj
            if active is not None:
                active.boost_gate = 10
            # fresh prompt 2: brand-new chat, no facts in it, fresh cache —
            # only the external store (memory/dict) spans the boundary
            ems = []
            for k in voc3.keys():
                prompt2_text = tok.apply_chat_template(
                    [{"role": "user", "content": probe_same(k)}],
                    add_generation_prompt=True, tokenize=False)
                q_ids = tok.encode(prompt2_text, add_special_tokens=False)
                sub = StreamSession(model, tok, active, kv_budget=None,
                                    chunk=512)
                r = sub.decode_query(q_ids, max_new=16, cache=DynamicCache(),
                                     pos=0, ids=[],
                                     target_first_id=voc3[k]["value_id"])
                sc = score_generation(r["gen"], voc3[k]["value_id"], all_ids)
                ems.append(sc["em"])
            em = sum(ems) / len(ems)
            print(f"E6c T{trial} {cond:12s} EM={em:.2f}")
            write_jsonl(RES, {"exp": "e6c", "trial": seed, "cond": cond,
                              "em": em, "per_key": ems})
            if inj is not None:
                inj.remove()
            if inj_d is not None:
                inj_d.remove()
    print("E6 done")


if __name__ == "__main__":
    main()
