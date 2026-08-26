"""Diagnose the E1 DEV null: does the memory retrieve at all at 4k filler?
Prints retrieval top-k, dict matches, target ranks and generations."""
import sys

from common import load, make_trial, deranged_keys, run_condition

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.tasks import probe_same, stream_ids, split_prompt  # noqa: E402
import torch  # noqa: E402


def main():
    model, tok = load()
    trial_seed = 900001
    K, FILLER, BUDGET = 8, 4000, 512
    voc, facts_text, turn1 = make_trial(tok, K, trial_seed, FILLER)
    keys = deranged_keys(voc, trial_seed + 7)
    key = keys[0]
    target = voc[key]
    print("query key:", key, "target:", target["value"], target["value_id"])

    # --- what does the Hebbian memory retrieve for the query hidden state?
    from bdh_kv.memory import HebbianMemory
    from bdh_kv.stream import MemoryInjector, StreamSession
    mem = HebbianMemory(model.config.hidden_size, n_neurons=8192,
                        seed=trial_seed, device="cuda")
    inj = MemoryInjector(model, mem, beta=0.0)
    s_ids = stream_ids(tok, turn1)
    sess = StreamSession(model, tok, inj, kv_budget=BUDGET, chunk=512)
    sess.prefill_stream(s_ids)
    print("memory entries:", mem.n_entries())

    turn2 = "Complete the final sentence with exactly one word.\n" + probe_same(key)
    _, q_ids = split_prompt(tok, turn1, turn2)
    cache, pos, ids = sess.clone_cache()
    # run the query chunk WITHOUT boost to get the query hidden state
    inj.beta = 0.0
    out = model(input_ids=torch.tensor([q_ids], device="cuda"),
                position_ids=torch.arange(pos, pos + len(q_ids),
                                          device="cuda").unsqueeze(0),
                cache_position=torch.arange(cache.get_seq_length(),
                                            cache.get_seq_length() + len(q_ids),
                                            device="cuda"),
                past_key_values=cache, use_cache=True,
                output_hidden_states=True)
    h_last = out.hidden_states[-1][0, -1]
    ids_r, scores = mem.read(h_last, normalize_rows=True, center=True)
    top = torch.topk(scores, 8)
    print("BDH retrieval top-8:")
    for s, i in zip(top.values, top.indices):
        tid = int(ids_r[i])
        print(f"   {s:+.4f}  {tid:>7d}  {tok.decode([tid])!r}"
              + ("   <-- TARGET" if tid == target["value_id"] else ""))
    tgt_mask = ids_r == target["value_id"]
    if tgt_mask.any():
        print("target score:", float(scores[tgt_mask][0]),
              " rank:", int((scores > scores[tgt_mask][0]).sum()) + 1)

    # --- dict match at the query tail
    from bdh_kv.memory import NgramDict
    nd = NgramDict(max_n=8)
    nd.build(s_ids)
    tail = list(ids) + q_ids
    dids, dscores = nd.read_tail(tail)
    print("DICT match:", [(tok.decode([int(i)]), float(s))
                          for i, s in zip(dids[:5], dscores[:5])])

    # --- generations under each condition
    probes = [(key, probe_same(key))]
    for cond, beta in [("winKV", 0.0), ("winKV+bdh", 32.0),
                       ("winKV+dict", 16.0), ("winKV+bdh", 96.0)]:
        recs, _ = run_condition(model, tok, cond, turn1, facts_text, probes,
                                voc, beta=beta, kv_budget=BUDGET,
                                trial_seed=trial_seed)
        r = recs[0]
        print(f"{cond} beta={beta}: EM={r['em']} "
              f"tgt_rank={r['first'].get('tgt_rank')} "
              f"tgt_p_boost={r['first'].get('tgt_p_boost', 0):.2e} "
              f"gen={r['gen']!r}")
    inj.remove()


if __name__ == "__main__":
    main()
