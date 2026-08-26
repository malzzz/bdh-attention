"""Plumbing probe: validate streaming prefill + crop + hooks BEFORE any
experiment is interpreted (bdh-poc lesson: instrument validation first).

Checks:
1. model loads, chat template splits cleanly into stream + query parts;
2. chunked prefill with KV cropping keeps the right cache length and
   absolute positions (in-window information must still be usable);
3. the injector hooks fire, write, and move logits (channel live);
4. cloned caches decode deterministically.
"""
import sys
import torch

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.memory import HebbianMemory
from bdh_kv.stream import MemoryInjector, StreamSession
from bdh_kv.tasks import split_prompt, build_vocabulary, fact_line

MODEL = "Qwen/Qwen3-0.6B"


def build(tok, turn1: str, turn2: str):
    return split_prompt(tok, turn1, turn2)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    print("vocab", tok.vocab_size, "layers", model.config.num_hidden_layers)

    voc = build_vocabulary(tok, k=3, seed=7)
    qkey = next(iter(voc))
    qval = voc[qkey]
    facts = " ".join(fact_line(k, v["value"]) for k, v in voc.items())
    filler = ("The committee reviewed the quarterly report and noted the "
              "steady progress of the working groups. ") * 12
    turn1 = facts + "\n\n" + filler
    turn2 = f'In the Veldran language, the word for "{qkey}" is "'
    stream_ids, query_ids = build(tok, turn1, turn2)
    print("stream tokens:", len(stream_ids), "query tokens:", len(query_ids))
    target = qval["value_id"]
    print("target:", qkey, "->", qval["value"], target)

    mem = HebbianMemory(model.config.hidden_size, n_neurons=1024, device="cuda")
    inj = MemoryInjector(model, mem, beta=0.0)

    # --- budget small enough that facts are evicted -------------------------
    sess = StreamSession(model, tok, inj, kv_budget=128, chunk=64)
    sess.prefill_stream(stream_ids)
    print("cache len after crop:", sess.cache.get_seq_length(),
          "pos:", sess.pos, "memory entries:", mem.n_entries())
    assert sess.cache.get_seq_length() <= 128
    assert mem.n_entries() > 0, "no writes happened"

    r = sess.decode_query(query_ids, max_new=8, target_first_id=target)
    print("winKV gen:", repr(tok.decode(r["gen"])),
          "tgt rank:", r["steps"][0].get("tgt_rank"))

    inj.beta = 24.0
    r2 = sess.decode_query(query_ids, max_new=8, target_first_id=target)
    print("winKV+bdh gen:", repr(tok.decode(r2["gen"])),
          "tgt rank:", r2["steps"][0].get("tgt_rank"),
          "tgt_p_boost:", r2["steps"][0].get("tgt_p_boost"))
    kl = sum(s["kl"] for s in r2["steps"]) / len(r2["steps"])
    print("mean KL at beta=24:", kl)
    assert kl > 0.0, "injection channel dead"

    # --- full KV -------------------------------------------------------------
    inj.beta = 0.0
    sess2 = StreamSession(model, tok, inj, kv_budget=None, chunk=64)
    sess2.prefill_stream(stream_ids)
    r3 = sess2.decode_query(query_ids, max_new=8, target_first_id=target)
    print("fullKV gen:", repr(tok.decode(r3["gen"])),
          "tgt rank:", r3["steps"][0].get("tgt_rank"))

    # --- clone determinism ----------------------------------------------------
    cache_a, pos_a, ids_a = sess2.clone_cache()
    cache_b, pos_b, ids_b = sess2.clone_cache()
    a = sess2.decode_query(query_ids, max_new=8, cache=cache_a, pos=pos_a, ids=ids_a)
    b = sess2.decode_query(query_ids, max_new=8, cache=cache_b, pos=pos_b, ids=ids_b)
    assert a["gen"] == b["gen"], "cloned cache not deterministic"

    # --- in-window sanity: facts inside the budget must still be usable ------
    sess3 = StreamSession(model, tok, inj, kv_budget=4096, chunk=64)
    sess3.prefill_stream(stream_ids)
    r4 = sess3.decode_query(query_ids, max_new=8, target_first_id=target)
    print("big-window gen:", repr(tok.decode(r4["gen"])),
          "tgt rank:", r4["steps"][0].get("tgt_rank"))

    inj.remove()
    print("PROBE OK")


if __name__ == "__main__":
    main()
