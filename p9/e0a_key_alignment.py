"""E0a — is the conditioning bound binding? Measure realized key alignment.

E0 reported a worst-case conditioning growth of 10^32..10^108 over 128
tokens for inverting the Gated DeltaNet transport, and flagged it as an
UPPER BOUND: it assumes every subsequent key k_j aligns with the
direction k_i whose provenance you are trying to recover. This measures
the alignment that actually occurs, which is the only thing standing
between that bound and a realized number.

Why it matters. Event i's contribution is transported by prod_{j>i} A_j
with A_j = g_j (I - beta_j k_j k_j^T). Acting on the k_i direction:

    A_j k_i = g_j ( k_i - beta_j k_j (k_j . k_i) )

so the extra shrink beyond the scalar decay g_j is governed by
cos^2(k_j, k_i). Two regimes:

  * keys near-orthogonal — cos^2 ~ 1/d = 1/128 = 0.0078 for random unit
    vectors in d=128. Then beta_j cos^2 is ~0.004 at a typical beta, the
    projector barely touches k_i, and ATTENUATION (prod g) is the binding
    constraint while conditioning is not.
  * keys concentrated — cos^2 approaching 1 at some lags. Then the
    projector repeatedly attacks the same direction and the conditioning
    bound is close to realized.

The random-vector baseline is the control: E[cos^2] = 1/d exactly, so any
excess over 1/128 is real structure and is reported as a ratio.

Run:
  flock -w 7200 .gpu.lock -c 'PYTHONPATH=. python p9/e0a_key_alignment.py \
      --model /data/alchemical-rabbit/qwen38-qua-moe/models/Qwen3.8-27B \
      --n-seq 4 --seq-len 512 --out results/p9/e0a_key_alignment.json'
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--parquet", default="/data/alchemical-rabbit/qwen38-qua-moe/data/"
                    "external/wikitext/wikitext-2-raw-v1/"
                    "train-00000-of-00001.parquet")
    ap.add_argument("--n-seq", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9.e0_gdn_provenance import load_text
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    ids, doc_meta = load_text(args.parquet, args.n_seq, args.seq_len, tok)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto",
        max_memory={0: "20GiB", "cpu": "200GiB"})
    model.eval()
    print(f"loaded in {time.time()-t0:.0f}s", flush=True)

    CUR = {"layer": None}
    # layer -> {lag: [sum_cos2, count]}, plus beta means for the product
    ACC = {}

    def make_wrapper(orig):
        def wrapped(query, key, value, g, beta, *a, **kw):
            li = CUR["layer"]
            if li is not None:
                # key is [B, T, H, D] pre-kernel; the kernel L2-normalises
                k = torch.nn.functional.normalize(
                    key.detach().float(), dim=-1, eps=1e-6)
                b = beta.detach().float()          # [B, T, H]
                d = ACC.setdefault(li, {"lags": {l: [0.0, 0] for l in LAGS},
                                        "beta_sum": 0.0, "beta_n": 0,
                                        "dim": k.shape[-1]})
                T = k.shape[1]
                for lag in LAGS:
                    if lag >= T:
                        continue
                    # cos between k_t and k_{t+lag}, over all heads/batch
                    c = (k[:, :-lag] * k[:, lag:]).sum(-1)     # [B, T-lag, H]
                    d["lags"][lag][0] += float((c * c).sum())
                    d["lags"][lag][1] += c.numel()
                d["beta_sum"] += float(b.sum())
                d["beta_n"] += b.numel()
            return orig(query, key, value, g, beta, *a, **kw)
        return wrapped

    M.torch_chunk_gated_delta_rule = make_wrapper(M.torch_chunk_gated_delta_rule)
    M.torch_recurrent_gated_delta_rule = make_wrapper(
        M.torch_recurrent_gated_delta_rule)
    n = 0
    for mod in model.modules():
        if type(mod).__name__ == "Qwen3_5GatedDeltaNet":
            n += 1
            mod.register_forward_pre_hook(
                lambda m, inp: CUR.__setitem__("layer", m.layer_idx))
    print(f"hooked {n} layers", flush=True)

    with torch.no_grad():
        for s in range(ids.shape[0]):
            model(input_ids=ids[s:s + 1].to("cuda"), use_cache=False)
            print(f"  seq {s+1}/{ids.shape[0]} t={time.time()-t0:.0f}s",
                  flush=True)

    layers = {}
    for li in sorted(ACC):
        a = ACC[li]
        dim = a["dim"]
        baseline = 1.0 / dim
        beta_mean = a["beta_sum"] / max(a["beta_n"], 1)
        lags = {}
        for lag, (s2, c) in a["lags"].items():
            if c == 0:
                continue
            mc2 = s2 / c
            lags[lag] = {"mean_cos2": mc2,
                         "excess_over_random": mc2 / baseline,
                         "mean_extra_shrink_per_step": beta_mean * mc2}
        layers[li] = {"dim": dim, "random_baseline_cos2": baseline,
                      "beta_mean": beta_mean, "by_lag": lags}

    def across(lag, field):
        v = [layers[li]["by_lag"][lag][field] for li in layers
             if lag in layers[li]["by_lag"]]
        return {"min": min(v), "median": statistics.median(v), "max": max(v)}

    summary = {}
    for lag in LAGS:
        if any(lag in layers[li]["by_lag"] for li in layers):
            summary[f"lag_{lag}"] = {
                "mean_cos2": across(lag, "mean_cos2"),
                "excess_over_random": across(lag, "excess_over_random"),
                "extra_shrink_per_step": across(
                    lag, "mean_extra_shrink_per_step")}

    out = {"experiment": "E0a — realized key alignment vs the conditioning bound",
           "prereg": "results/p9/e0_provenance.md §3 (the flagged upper bound)",
           "model": args.model, "n_gdn_layers": n,
           "corpus": {"parquet": args.parquet, "docs": doc_meta,
                      "n_seq": args.n_seq, "seq_len": args.seq_len},
           "note": ("random unit vectors in d dims have E[cos^2]=1/d exactly; "
                    "excess_over_random is the measured mean_cos2 divided by "
                    "that baseline, so 1.0 means indistinguishable from "
                    "orthogonal."),
           "summary": summary, "per_layer": layers,
           "wall_seconds": time.time() - t0}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, sort_keys=True)
    print(json.dumps(summary, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
