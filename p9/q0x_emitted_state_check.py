"""Integrity check: does replaying (k, beta, g, v) reproduce the MODEL's own
emitted recurrent state?

WHY THIS IS NOT REDUNDANT. q0x_decomposition.py already agrees with an
independently written forward recurrence to 4e-15. Both implementations share
one assumption: that the captured exp(g) is the PER-STEP decay factor. The
kernel does `g = g.cumsum(dim=-1)` at modeling_qwen3_5.py:291 -- AFTER the
capture hook reads its arguments -- so a misreading of that would be invisible
to any number of agreeing replays. The model's own emitted state is the first
witness that does not share the replay's semantics.

It is also the first check on the kernel ACTUALLY EXECUTED: the function is
decorated `use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule",
"fla")`, so the torch source read during review may not be what runs.

Integrity test, not an estimand. Expect fp32-level agreement (~1e-5 relative),
not float64 closure -- the model computes in fp32 with a chunked algorithm.

Run:  PYTHONPATH=. python p9/q0x_emitted_state_check.py --docs 1 --layers 0 57
"""
import argparse
import json
import os
import sys

import torch


def replay(K, Bt, G, V):
    """S_t = g_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T, from S=0."""
    H, T, Dk = K.shape
    Dv = V.shape[-1]
    S = torch.zeros((H, Dk, Dv), dtype=torch.float64)
    for t in range(T):
        kt, bt, gt, vt = K[:, t], Bt[:, t], G[:, t], V[:, t]
        S = gt[:, None, None] * (S - bt[:, None, None] *
                                 kt.unsqueeze(-1) * (kt.unsqueeze(1) @ S))
        S = S + bt[:, None, None] * kt.unsqueeze(-1) * vt.unsqueeze(1)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/alchemical-rabbit/qwen38-qua-moe/models/Qwen3.8-27B")
    ap.add_argument("--parquet", default="/data/alchemical-rabbit/qwen38-qua-moe/data/external/"
                    "wikitext/wikitext-2-raw-v1/train-00000-of-00001.parquet")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--min-chars", type=int, default=1024)
    ap.add_argument("--docs", type=int, default=2)
    ap.add_argument("--prefixes", type=int, nargs="*", default=[128, 320, 512],
                    help="truncate the input to each length and re-check. The "
                         "semantic assumption under test (per-step vs "
                         "cumulative g) is prefix-invariant, so a single length "
                         "cannot distinguish an off-by-chunk error.")
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 57])
    ap.add_argument("--out", default="results/p9/q0x_emitted_state_check.json")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9.q0x_capture import select_docs
    from p9.q0x_protocol import provenance as _provenance
    PROV = _provenance(inputs={"parquet": args.parquet})

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    tok = AutoTokenizer.from_pretrained(args.model)
    ids, meta = select_docs(args.parquet, args.seq_len, tok,
                            args.min_chars, args.docs)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto",
        max_memory={0: "20GiB", "cpu": "200GiB"})
    model.eval()

    want, CUR, BUF, EMIT = set(args.layers), {"layer": None}, {}, {}

    def wrap(orig):
        def f(query, key, value, g, beta, *a, **kw):
            li = CUR["layer"]
            if li not in want:
                return orig(query, key, value, g, beta, *a, **kw)
            kw = dict(kw)
            kw["output_final_state"] = True        # un-null the emitted state
            out = orig(query, key, value, g, beta, *a, **kw)
            BUF[li] = (M.l2norm(key.detach(), dim=-1, eps=1e-6).float().cpu(),
                       beta.detach().float().cpu(),
                       g.detach().float().exp().cpu(),
                       value.detach().float().cpu())
            if isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                EMIT[li] = out[1].detach().float().cpu()
            return out
        return f

    M.torch_chunk_gated_delta_rule = wrap(M.torch_chunk_gated_delta_rule)
    M.torch_recurrent_gated_delta_rule = wrap(M.torch_recurrent_gated_delta_rule)
    for mod in model.modules():
        if type(mod).__name__ == "Qwen3_5GatedDeltaNet":
            mod.register_forward_pre_hook(
                lambda m, i: CUR.__setitem__("layer", m.layer_idx))

    rows = {}
    with torch.no_grad():
        combos = [(d, seq, pl) for d, seq in enumerate(ids)
                  for pl in args.prefixes if pl <= len(seq)]
        for d, seq, plen in combos:
            BUF.clear(); EMIT.clear()
            model(input_ids=seq[None, :plen].to("cuda"), use_cache=False)
            for li in args.layers:
                if li not in EMIT:
                    rows[f"doc{d}_L{li}_T{plen}"] = {"emitted": False}
                    print(f"  doc{d} L{li} T{plen}: emitted state NOT reachable"); continue
                k, b, g, v = BUF[li]
                S = replay(k[0].permute(1, 0, 2).double(),
                           b[0].permute(1, 0).double(),
                           g[0].permute(1, 0).double(),
                           v[0].permute(1, 0, 2).double())
                E = EMIT[li][0].double()                 # [H,Dk,Dv]
                num = (S - E).flatten(1).norm(dim=1)
                den = E.flatten(1).norm(dim=1).clamp_min(1e-300)
                rel = (num / den)
                rows[f"doc{d}_L{li}_T{plen}"] = {
                    "emitted": True, "shape": list(E.shape),
                    "rel_max": float(rel.max()), "rel_median": float(rel.median()),
                    "emitted_norm_median": float(den.median())}
                print(f"  doc{d} L{li} T{plen}: rel err  median={rel.median():.3e}  "
                      f"max={rel.max():.3e}   shape={tuple(E.shape)}", flush=True)

    ok = [r for r in rows.values() if r.get("emitted")]
    verdict = bool(ok) and max(r["rel_max"] for r in ok) < 1e-3
    from p9.q0x_protocol import DESIGN as _P
    out = {"design": {"protocol_sha": _P.sha(), "tolerance": 1e-3,
                      "layers": args.layers, "docs": args.docs,
                      "prefixes": args.prefixes,
                      "kind": "integrity check, not an estimand"},
           "provenance": PROV, "rows": rows,
           "tolerance": 1e-3,
           "note": "fp32 chunked kernel vs float64 sequential replay. A "
                   "relative discrepancy of ~1e-6 is CONSISTENT WITH expected "
                   "fp32/chunking numerical differences; it is not a measured "
                   "round-off attribution. What it establishes is semantic: at "
                   "this magnitude the captured exp(g) cannot be anything but "
                   "the PER-STEP decay factor, and the kernel that actually "
                   "executed matches the reviewed source.",
           "PASS": verdict}
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nEMITTED-STATE CHECK -> {'PASS' if verdict else 'FAIL/UNREACHABLE'}")
    print(f"wrote {args.out}")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
