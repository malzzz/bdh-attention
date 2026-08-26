"""Round 2: compare a single un-chunked forward with cache against the
chunked path, on identical token prefixes (no crop involved)."""
import sys
import torch

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.stream import StreamSession
from bdh_kv.tasks import split_prompt

MODEL = "Qwen/Qwen3-0.6B"


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    turn1 = ("The committee reviewed the quarterly report and noted the "
             "steady progress of the working groups. ") * 30
    turn2 = "Please continue the previous paragraph:"
    stream_ids, query_ids = split_prompt(tok, turn1, turn2)
    ids = stream_ids + query_ids
    T = len(ids)
    print("total tokens:", T)

    # A) one-shot forward with cache
    cache_a = DynamicCache()
    out_a = model(input_ids=torch.tensor([ids], device="cuda"),
                  position_ids=torch.arange(T, device="cuda").unsqueeze(0),
                  cache_position=torch.arange(T, device="cuda"),
                  past_key_values=cache_a, use_cache=True)
    tok_a = int(out_a.logits[0, -1].argmax())

    # B) chunked by 64
    sess = StreamSession(model, tok, None, kv_budget=None, chunk=64)
    sess.prefill_stream(stream_ids)
    r = sess.decode_query(query_ids, max_new=1)
    tok_b = r["gen"][0]
    print("one-shot next:", tok_a, repr(tok.decode([tok_a])))
    print("chunked next:", tok_b, repr(tok.decode([tok_b])))

    # C) compare logits at the last position
    diff = (out_a.logits[0, -1].float() -
            (r["steps"][0] and 0) if False else None)  # noqa
    # (logits from decode path not returned; compare via probs instead)
    print("agree:", tok_a == tok_b)

    # D) chunked by 64 but with a DIFFERENT chunk phase: 100 then 64s
    sess2 = StreamSession(model, tok, None, kv_budget=None, chunk=100)
    sess2.prefill_stream(stream_ids)
    r2 = sess2.decode_query(query_ids, max_new=1)
    print("chunk-100 next:", r2["gen"][0],
          repr(tok.decode([r2["gen"][0]])))

    # E) two-chunk split at an arbitrary point, single continue
    split = 300
    sess3 = StreamSession(model, tok, None, kv_budget=None, chunk=split)
    sess3.prefill_stream(stream_ids[:split])
    sess3.prefill_stream(stream_ids[split:])
    r3 = sess3.decode_query(query_ids, max_new=1)
    print("manual-2chunk next:", r3["gen"][0],
          repr(tok.decode([r3["gen"][0]])))


if __name__ == "__main__":
    main()
