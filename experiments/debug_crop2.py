"""Round 3: does the same crop degeneracy appear on plain English text with
no template special tokens in the window?"""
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

    plain = stream_ids + query_ids  # no decode boundary yet
    # crop the raw full sequence to its last N tokens, decode in one shot
    from transformers import DynamicCache
    for N in (512, 200, 128, 64):
        tail = plain[-N:]
        Neff = len(tail)
        cache = DynamicCache()
        start = len(plain) - Neff
        out = model(input_ids=torch.tensor([tail], device="cuda"),
                    position_ids=torch.arange(start, start + Neff,
                                              device="cuda").unsqueeze(0),
                    cache_position=torch.arange(Neff, device="cuda"),
                    past_key_values=cache, use_cache=True)
        t1 = int(out.logits[0, -1].argmax())
        # continue 8 tokens greedily
        gen = [t1]
        for i in range(8):
            out = model(input_ids=torch.tensor([[gen[-1]]], device="cuda"),
                        position_ids=torch.tensor(
                            [[start + Neff + i]], device="cuda"),
                        cache_position=torch.tensor(
                            [Neff + i], device="cuda"),
                        past_key_values=cache, use_cache=True)
            gen.append(int(out.logits[0, -1].argmax()))
        print(f"[fresh-tail-{N}] pos0={start} "
              f"gen={tok.decode(gen)!r}")


if __name__ == "__main__":
    main()
