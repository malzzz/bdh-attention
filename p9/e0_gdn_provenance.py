"""E0 — the empirical provenance-transport profile of Qwen3.8-27B's Gated
DeltaNet layers.

Phase 9, first measurement. Pre-registered in P9_REFRAME.md Amendment 1
(§9.7): "One hooked forward pass over the frozen 27B: the empirical joint
distribution of beta_t and g_t across GDN layers and token regimes, and
the induced Pi g attenuation and Pi 1/(1-beta) conditioning profiles
versus event age."

WHY THIS IS THE CHEAPEST EXPERIMENT IN THE PROGRAM

Amendment 1 replaced a binary claim ("the delta rule destroys the event
basis") with two CONTINUOUS provenance-loss channels, both of which are
properties of the trained weights and the input distribution rather than
of the algebra:

  S_t = g_t * (I - beta_t k_t k_t^T) * S_{t-1} + beta_t k_t v_t^T
        (modeling_qwen3_5.py:364-374; beta = sigmoid(b) at :497,
         g = exp(-exp(A_log)*softplus(a+dt_bias)) at :499, k L2-normalised
         at :344 / use_qk_l2norm_in_kernel=True at :514)

  A_t = g_t (I - beta_t k_t k_t^T),  eigenvalues g_t(1-beta_t) along k_t
                                     and g_t on its complement.

  1. ATTENUATION. Event i's contribution is scaled by prod_{j>i} g_j.
     Provenance is lost when that falls under the representation's noise
     floor. BF16 has an 8-bit mantissa, so ~2^-8 = 3.9e-3 relative is the
     scale at which a contribution stops being separable from rounding.
  2. ILL-CONDITIONING. Recovering the contribution by inverting the
     transport costs a factor 1/(1-beta_j) per aligned step. A_t is
     invertible for every input by construction (both gates are strictly
     inside (0,1)), so "recoverable in principle" and "recoverable in
     BF16" separate at a measurable point rather than an algebraic one.

Neither number is knowable from the architecture. Both are one forward
pass away. They decide whether the ledger in the production model is
cheaply recoverable or numerically gone BEFORE any reconstruction harness
(E0b) is built.

WHAT THIS DOES NOT DO

It measures the transport operators, not a reconstruction. It does not
delete an event, does not compare transport against replay, and licenses
no claim about where a fact is stored. That is E0b.

Run (local 4090, model CPU-offloaded, under the repo GPU lock):
  flock -w 7200 .gpu.lock -c 'PYTHONPATH=. python p9/e0_gdn_provenance.py \
      --model /data/alchemical-rabbit/qwen38-qua-moe/models/Qwen3.8-27B \
      --n-seq 8 --seq-len 512 --out results/p9/e0_gdn_provenance.json'
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import torch

# BF16 has 8 explicit mantissa bits: a relative contribution below ~2^-8
# is not separable from rounding in a BF16 accumulation.
BF16_REL_EPS = 2.0 ** -8
FP32_REL_EPS = 2.0 ** -24


def load_text(parquet, n_seq, seq_len, tokenizer, min_chars=2048):
    """Deterministic: the first n_seq documents at least min_chars long,
    each truncated to exactly seq_len tokens. Same corpus and the same
    'skip short documents, take in source order' rule the sibling track
    used, so the token regime is comparable to its captures."""
    import pyarrow.parquet as pq
    tbl = pq.read_table(parquet)
    col = tbl.column("text").to_pylist()
    out, meta = [], []
    for i, t in enumerate(col):
        if len(out) >= n_seq:
            break
        if t is None or len(t) < min_chars:
            continue
        ids = tokenizer(t, return_tensors="pt").input_ids[0]
        if ids.numel() < seq_len:
            continue
        out.append(ids[:seq_len])
        meta.append({"doc_index": i, "chars": len(t), "tokens": seq_len})
    if len(out) < n_seq:
        sys.exit(f"only found {len(out)}/{n_seq} documents >= {seq_len} tokens")
    return torch.stack(out), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--parquet", default="/data/alchemical-rabbit/qwen38-qua-moe/data/"
                    "external/wikitext/wikitext-2-raw-v1/"
                    "train-00000-of-00001.parquet")
    ap.add_argument("--n-seq", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    ids, doc_meta = load_text(args.parquet, args.n_seq, args.seq_len, tok)
    print(f"corpus: {ids.shape} from {os.path.basename(args.parquet)}",
          flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto",
        max_memory={0: "20GiB", "cpu": "200GiB"})
    model.eval()
    print(f"loaded in {time.time()-t0:.0f}s", flush=True)

    # ---- capture: wrap the kernels, tag with the layer the pre-hook set
    CUR = {"layer": None}
    CAP = {}                      # layer_idx -> list of (beta, g) cpu fp32

    def make_wrapper(orig):
        def wrapped(query, key, value, g, beta, *a, **kw):
            li = CUR["layer"]
            if li is not None:
                CAP.setdefault(li, []).append(
                    (beta.detach().float().cpu(), g.detach().float().cpu()))
            return orig(query, key, value, g, beta, *a, **kw)
        return wrapped

    M.torch_chunk_gated_delta_rule = make_wrapper(
        M.torch_chunk_gated_delta_rule)
    M.torch_recurrent_gated_delta_rule = make_wrapper(
        M.torch_recurrent_gated_delta_rule)

    n_gdn = 0
    for mod in model.modules():
        if type(mod).__name__ == "Qwen3_5GatedDeltaNet":
            n_gdn += 1
            mod.register_forward_pre_hook(
                lambda m, inp: CUR.__setitem__("layer", m.layer_idx))
    print(f"hooked {n_gdn} Gated DeltaNet layers", flush=True)
    if n_gdn == 0:
        sys.exit("no GDN layers found — wrong model class?")

    with torch.no_grad():
        for s in range(ids.shape[0]):
            x = ids[s:s + 1].to(model.device if hasattr(model, "device")
                                else "cuda")
            model(input_ids=x, use_cache=False)
            print(f"  seq {s+1}/{ids.shape[0]}  t={time.time()-t0:.0f}s",
                  flush=True)

    # ---- reduce
    layers = {}
    for li in sorted(CAP):
        betas = torch.cat([b.reshape(-1) for b, _ in CAP[li]])
        # g as stored is log-decay (negative); the kernel uses exp(g)
        gl = torch.cat([g.reshape(-1) for _, g in CAP[li]])
        gexp = gl.exp()

        def q(t, p):
            return float(torch.quantile(t.float(), p))

        mean_log_g = float(gl.mean())
        med_log_g = q(gl, 0.5)
        # tokens until prod g crosses a floor, at the MEDIAN per-step decay
        def lag_to(floor, log_g):
            if log_g >= -1e-12:
                return float("inf")
            return math.log(floor) / log_g
        # conditioning: log10 growth of prod 1/(1-beta) per step
        one_m = (1.0 - betas).clamp_min(1e-12)
        log10_cond_step = float((-one_m.log10()).mean())

        layers[li] = {
            "n_samples": int(betas.numel()),
            "beta": {"mean": float(betas.mean()), "p50": q(betas, 0.5),
                     "p95": q(betas, 0.95), "p99": q(betas, 0.99),
                     "max": float(betas.max()),
                     "frac_gt_0.9": float((betas > 0.9).float().mean()),
                     "frac_gt_0.99": float((betas > 0.99).float().mean())},
            "g": {"mean": float(gexp.mean()), "p50": q(gexp, 0.5),
                  "p05": q(gexp, 0.05), "min": float(gexp.min()),
                  "mean_log": mean_log_g, "p50_log": med_log_g},
            "attenuation_lag_tokens": {
                "to_bf16_eps": lag_to(BF16_REL_EPS, med_log_g),
                "to_fp32_eps": lag_to(FP32_REL_EPS, med_log_g),
                "half_life": lag_to(0.5, med_log_g)},
            "conditioning": {
                "log10_per_step": log10_cond_step,
                "log10_over_128_tokens": log10_cond_step * 128.0},
        }

    def agg(*path):
        """Path is an explicit key tuple — never split on '.', because
        several keys (frac_gt_0.99) contain one."""
        vals = []
        for li in layers:
            d = layers[li]
            for k in path:
                d = d[k]
            if d == float("inf") or d != d:
                continue
            vals.append(d)
        return {"min": min(vals), "median": statistics.median(vals),
                "max": max(vals)} if vals else None

    out = {
        "experiment": "E0 — GDN provenance-transport profile",
        "prereg": "P9_REFRAME.md Amendment 1 §9.7",
        "model": args.model,
        "corpus": {"parquet": args.parquet, "docs": doc_meta,
                   "n_seq": args.n_seq, "seq_len": args.seq_len},
        "n_gdn_layers": n_gdn,
        "constants": {"bf16_rel_eps": BF16_REL_EPS,
                      "fp32_rel_eps": FP32_REL_EPS},
        "summary": {
            "beta_p50": agg("beta", "p50"), "beta_p99": agg("beta", "p99"),
            "beta_max": agg("beta", "max"),
            "beta_frac_gt_0.99": agg("beta", "frac_gt_0.99"),
            "g_p50": agg("g", "p50"),
            "attenuation_half_life_tokens": agg(
                "attenuation_lag_tokens", "half_life"),
            "attenuation_to_bf16_eps_tokens": agg(
                "attenuation_lag_tokens", "to_bf16_eps"),
            "conditioning_log10_over_128": agg(
                "conditioning", "log10_over_128_tokens"),
        },
        "per_layer": layers,
        "wall_seconds": time.time() - t0,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(json.dumps(out["summary"], indent=1))
    print(f"\nwrote {args.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
