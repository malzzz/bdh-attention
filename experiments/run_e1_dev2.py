"""Supplementary DEV sweep (pre-registered stop-rule follow-up): bdh at
active beta across ALL probe forms, since the main DEV sweep only covered
same-format and the TEST bdh arm ran at the (vacuous) picked beta=0.
Also records the Hebbian retrieval rank/margin diagnostic per probe."""
import json
import os
import sys

import torch

from common import load, make_trial, deranged_keys, run_condition, write_jsonl

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.memory import HebbianMemory                       # noqa: E402
from bdh_kv.stream import MemoryInjector, StreamSession       # noqa: E402
from bdh_kv.tasks import (probe_same, probe_same_cap,         # noqa: E402
                          probe_reformulated,
                          probe_reformulated_cap, stream_ids,
                          split_prompt)

RES = "/data/alchemical-rabbit/bdh-attention/results/e1_dev2.jsonl"
TAIL_SKIP = set(range(151643, 151670))


def retrieval_diag(model, tok, turn1, probes, voc, trial_seed):
    """Rank + margin of the target under pure Hebbian retrieval."""
    mem = HebbianMemory(model.config.hidden_size, n_neurons=8192,
                        seed=trial_seed, device="cuda")
    inj = MemoryInjector(model, mem, beta=0.0)
    sess = StreamSession(model, tok, inj, kv_budget=None, chunk=512)
    sess.prefill_stream(stream_ids(tok, turn1))
    out = []
    for key, qtext in probes:
        tid = voc[key]["value_id"]
        turn2 = ("Complete the final sentence with exactly one word.\n"
                 + qtext)
        _, q_ids = split_prompt(tok, turn1, turn2)
        cache, pos, ids = sess.clone_cache()
        L = cache.get_seq_length()
        o = model(input_ids=torch.tensor([q_ids], device="cuda"),
                  position_ids=torch.arange(pos, pos + len(q_ids),
                                            device="cuda").unsqueeze(0),
                  cache_position=torch.arange(L, L + len(q_ids),
                                              device="cuda"),
                  past_key_values=cache, use_cache=True,
                  output_hidden_states=True)
        h = o.hidden_states[-1][0, -1]
        ids_r, scores = mem.read(h, normalize_rows=True, center=True)
        tgt_mask = ids_r == tid
        if tgt_mask.any():
            ts = float(scores[tgt_mask][0])
            rank = int((scores > ts).sum()) + 1
            margin = ts - float(scores[scores != ts].max()) \
                if (scores != ts).any() else float('nan')
        else:
            rank, margin = None, None
        out.append({"key": key, "rank": rank, "margin": margin})
    inj.remove()
    return out


def main():
    model, tok = load()
    trial_seed = 900001
    K, FILLER, BUDGET = 16, 4000, 512
    voc, facts_text, turn1 = make_trial(tok, K, trial_seed, FILLER)
    keys = deranged_keys(voc, trial_seed + 7)
    probe_sets = {
        "same": [(k, probe_same(k)) for k in keys],
        "same_cap": [(k, probe_same_cap(k)) for k in keys],
        "reform": [(k, probe_reformulated(k)) for k in keys],
        "cap": [(k, probe_reformulated_cap(k)) for k in keys],
    }

    for pform, probes in probe_sets.items():
        diag = retrieval_diag(model, tok, turn1, probes, voc, trial_seed)
        ranks = [d["rank"] for d in diag if d["rank"] is not None]
        margins = [d["margin"] for d in diag if d["margin"] is not None]
        print(f"retrieval[{pform}]: mean rank "
              f"{sum(ranks)/len(ranks):.1f} (median "
              f"{sorted(ranks)[len(ranks)//2]}), mean margin "
              f"{sum(margins)/len(margins):.4f}")
        write_jsonl(RES, {"kind": "retrieval", "probe": pform,
                          "diag": diag})

    for beta in (16.0, 32.0, 64.0, 96.0):
        for cond in ("winKV+bdh", "winKV+bdh-shuf"):
            for pform, probes in probe_sets.items():
                recs, _ = run_condition(
                    model, tok, cond, turn1, facts_text, probes, voc,
                    beta=beta, kv_budget=BUDGET, trial_seed=trial_seed)
                em_all = sum(r["em"] for r in recs) / len(recs)
                rep = sum(1 for r in recs
                          if any(r["gen_ids"][i:i+4] == [r["gen_ids"][i]]*4
                                 for i in range(len(r["gen_ids"])-3))) \
                    / len(recs)
                print(f"{cond:16s} beta={beta:<4g} {pform:9s} "
                      f"EM(all)={em_all:.3f} rep4={rep:.2f}")
                write_jsonl(RES, {"kind": "sweep", "cond": cond,
                                  "beta": beta, "probe": pform,
                                  "em_all": em_all, "rep4": rep})
    print("dev2 done")


if __name__ == "__main__":
    main()
