"""Isolate the garbage-generation bug: is it the crop itself, the chunked
prefill, or the post-crop position handling?"""
import sys
import torch

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from bdh_kv.stream import StreamSession
from bdh_kv.tasks import split_prompt

MODEL = "Qwen/Qwen3-0.6B"


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    turn1 = ("The committee reviewed the quarterly report and noted the "
             "steady progress of the working groups. ") * 30
    turn2 = "Please continue the previous paragraph:"
    stream_ids, query_ids = split_prompt(tok, turn1, turn2)
    print("stream:", len(stream_ids), "query:", len(query_ids))

    for budget, label in [(None, "no-budget"), (1024, "budget-1024-never-crops"),
                          (256, "budget-256-crops"), (128, "budget-128-crops")]:
        sess = StreamSession(model, tok, None, kv_budget=budget, chunk=64)
        sess.prefill_stream(stream_ids)
        r = sess.decode_query(query_ids, max_new=12)
        print(f"[{label}] cache={sess.cache.get_seq_length()} "
              f"gen={tok.decode(r['gen'])!r}")

    # crop-at-end variant: prefill with no budget, crop once, then decode
    sess = StreamSession(model, tok, None, kv_budget=None, chunk=64)
    sess.prefill_stream(stream_ids)
    sess._crop_to(sess.cache, 128)
    sess.pos = sess.pos  # absolute pos unchanged
    r = sess.decode_query(query_ids, max_new=12)
    print(f"[crop-at-end-128] cache={sess.cache.get_seq_length()} "
          f"gen={tok.decode(r['gen'])!r}")


if __name__ == "__main__":
    main()
