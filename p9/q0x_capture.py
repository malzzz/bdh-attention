"""Q-0x capture — PER-DOCUMENT (k, beta, g) streams, never concatenated.

Replaces the capture half of `q02_counterfactual_replay.py`, whose

    "k": torch.cat([c[0] for c in chunks], dim=1)     # [B,T,H,Dk]

concatenated every document along the TIME axis into one 2048-token
stream. Writes near the end of document 1 then transported through
operators belonging to document 2 — operators the model never applied to
that write, since each document starts from a fresh state. Q-02 disclosed
that as contamination affecting 6 of 48 layer-0 measurements. The protocol
(`results/p9/q0x_freeze_and_protocol.md` S3) replaces it with the correct
treatment: a write whose contribution has not crossed threshold when its
own document ends is RIGHT-CENSORED there.

So: one forward per document, one stream per document, no cat.

WHAT IS STORED, AND WHAT IS NOT
-------------------------------
`v` is NOT stored, because the half-life cannot depend on it. Writing the
transported write as M_t and the initial write as M_0 = beta_0 k_0 v_0^T,
the recurrence

    M <- g (M - beta k (k^T M))

acts only on the LEFT factor: with M_t = u_t v_0^T,

    k^T M_t = (k . u_t) v_0^T   =>   u_{t+1} = g (u_t - beta (k . u_t) k)

so M_t = u_t v_0^T for all t and ||M_t||_F = ||u_t|| ||v_0||. The ratio
||M_t|| / ||M_0|| = ||u_t|| / ||u_0|| is therefore independent of v
entirely. Verified numerically against the old matrix recurrence to
4.3e-15 (5 heads x 3 starts x 60 steps).

Consequences: storage halves, and the replay becomes a 128-vector
recurrence instead of a 128x128 matrix one — which is what makes a
properly powered run (thousands of units instead of 24) cheap.

CORPUS
------
wikitext-2-raw-v1, the same corpus as E0 / E0a / Q-02, so the rebuilt
measurement is comparable to the ones it replaces. The selection rule is
"every document in source order that tokenises to >= seq_len tokens" —
there are exactly 35 of them, so this is the WHOLE corpus at this length,
not a sample. min_chars is only a cheap pre-filter; the binding test is
the token count.

Run (GPU, under the lock):
  flock -w 7200 /data/alchemical-rabbit/bdh-attention/.gpu.lock -c \
    'PYTHONPATH=. python p9/q0x_capture.py --model <dir> \
       --out results/p9/q0x_streams.pt'
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

LAYERS = [0, 1, 28, 57]          # span the measured retention range, as Q-02


def select_docs(parquet, seq_len, tok, min_chars, limit):
    """Deterministic, content-blind: source order, keep what is long enough.

    Selecting on token length only. No filtering on topic, and no
    stopping early at a round number unless --limit says so.
    """
    import pyarrow.parquet as pq
    col = pq.read_table(parquet).column("text").to_pylist()
    ids, meta = [], []
    for i, t in enumerate(col):
        if limit and len(ids) >= limit:
            break
        if t is None or len(t) < min_chars:
            continue
        e = tok(t, return_tensors="pt").input_ids[0]
        if e.numel() < seq_len:
            continue
        ids.append(e[:seq_len])
        meta.append({"doc_index": i, "chars": len(t),
                     "tokens_full": int(e.numel()), "tokens_used": seq_len})
    return ids, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/alchemical-rabbit/qwen38-qua-moe/models/Qwen3.8-27B")
    ap.add_argument("--parquet", default="/data/alchemical-rabbit/qwen38-qua-moe/data/"
                    "external/wikitext/wikitext-2-raw-v1/"
                    "train-00000-of-00001.parquet")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--min-chars", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="0 = all qualifying")
    ap.add_argument("--layers", type=int, nargs="*", default=LAYERS)
    ap.add_argument("--waive-workspace", action="store_true",
                    help="permit a canonical capture from a dirty tracked tree "
                         "or with unexpected untracked files. Explicit, logged "
                         "in provenance, never silent.")
    ap.add_argument("--with-v", action="store_true",
                    help="also capture the VALUE stream. Off by default: the\n                         half-life cannot depend on v. Required for the exact\n                         per-event decomposition, where the cross terms\n                         <C_i,C_j>_F = <u_i,u_j><v_i,v_j> do depend on it.")
    ap.add_argument("--out", default="results/p9/q0x_streams.pt")
    args = ap.parse_args()

    from p9.q0x_protocol import DESIGN as PROTO
    from p9.q0x_protocol import provenance as _provenance
    from p9.q0x_protocol import assert_clean_workspace

    # SAMPLED FIRST, before this process can create or rotate any file of its
    # own. Sampling at payload-assembly time would let the capture observe its
    # own output (or a *.pt.prev rotation) as untracked workspace state -- a
    # tree that is clean until the artifact writer looks at it.
    PROV = _provenance(inputs={"parquet": args.parquet})
    if not args.waive_workspace:
        assert_clean_workspace(PROV)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    tok = AutoTokenizer.from_pretrained(args.model)
    print("selecting documents ...", flush=True)
    doc_ids, meta = select_docs(args.parquet, args.seq_len, tok,
                                args.min_chars, args.limit)
    print(f"  {len(doc_ids)} documents tokenise to >= {args.seq_len} tokens",
          flush=True)
    if not doc_ids:
        sys.exit("no qualifying documents")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto",
        max_memory={0: "20GiB", "cpu": "200GiB"})
    model.eval()

    want = set(args.layers)
    WANT_V = bool(args.with_v)
    CUR = {"layer": None}
    BUF = {}

    def wrap(orig):
        def f(query, key, value, g, beta, *a, **kw):
            li = CUR["layer"]
            if li in want:
                # Normalise EXACTLY as the kernel does. The model calls
                # l2norm(key) INSIDE this function (use_qk_l2norm_in_kernel
                # =True), so the hook sees the RAW key and must reproduce
                # x*rsqrt(||x||^2+eps) at the model's dtype -- not
                # F.normalize(x.float()), which is x/max(||x||,eps) in fp32.
                # The two differ by ~2e-3 per vector (bf16 epsilon), which
                # measured out at <0.02% on RMST but is a real fidelity gap.
                # `value` is NOT touched by use_qk_l2norm_in_kernel -- that
                # path normalises query and key only (verified in
                # modeling_qwen3_next.py), and the write is
                # v_beta = value * beta, so the raw hook value is exactly
                # the v of B_t = beta_t k_t v_t^T.
                BUF.setdefault(li, []).append((
                    M.l2norm(key.detach(), dim=-1, eps=1e-6).float().cpu(),
                    beta.detach().float().cpu(),
                    g.detach().float().exp().cpu(),      # store exp(g)
                    value.detach().float().cpu() if WANT_V else None))
            return orig(query, key, value, g, beta, *a, **kw)
        return f

    M.torch_chunk_gated_delta_rule = wrap(M.torch_chunk_gated_delta_rule)
    M.torch_recurrent_gated_delta_rule = wrap(M.torch_recurrent_gated_delta_rule)
    for mod in model.modules():
        if type(mod).__name__ == "Qwen3_5GatedDeltaNet":
            mod.register_forward_pre_hook(
                lambda m, i: CUR.__setitem__("layer", m.layer_idx))

    docs = []
    t0 = time.time()
    with torch.no_grad():
        for d, ids in enumerate(doc_ids):
            BUF.clear()                      # <- one document, one state
            model(input_ids=ids[None].to("cuda"), use_cache=False)
            rec = {}
            for li in args.layers:
                chunks = BUF.get(li)
                if not chunks:
                    sys.exit(f"layer {li} produced no capture on doc {d}")
                if len(chunks) != 1:
                    # more than one call per layer per forward would mean the
                    # stream is internally chunked; concatenating along time
                    # WITHIN one document is correct, across documents is not.
                    k = torch.cat([c[0] for c in chunks], dim=1)
                    b = torch.cat([c[1] for c in chunks], dim=1)
                    g = torch.cat([c[2] for c in chunks], dim=1)
                    v = (torch.cat([c[3] for c in chunks], dim=1)
                         if WANT_V else None)
                else:
                    k, b, g, v = chunks[0]
                assert k.shape[0] == 1, f"expected batch 1, got {k.shape}"
                assert k.shape[1] == args.seq_len, \
                    f"doc {d} layer {li}: T={k.shape[1]} != {args.seq_len}"
                rec[li] = {"k": k[0].clone(), "beta": b[0].clone(),
                           "g": g[0].clone()}          # [T,H,Dk] / [T,H]
                if WANT_V:
                    assert v.shape[1] == args.seq_len, \
                        f"doc {d} layer {li}: v T={v.shape[1]}"
                    rec[li]["v"] = v[0].clone()         # [T,H,Dv]
            docs.append(rec)
            if (d + 1) % 5 == 0 or d == len(doc_ids) - 1:
                print(f"  doc {d+1}/{len(doc_ids)}  "
                      f"{time.time()-t0:.0f}s", flush=True)

    H = docs[0][args.layers[0]]["k"].shape[1]
    payload = {
        "format": "per-document",           # explicitly NOT concatenated
        "concatenated": False,
        "layers": args.layers,
        "n_docs": len(docs),
        "seq_len": args.seq_len,
        "n_heads": H,
        "docs": docs,
        "corpus": meta,
        "model": args.model,
        "parquet": args.parquet,
        "provenance": {**PROV, "workspace_waived": bool(args.waive_workspace)},
        "has_v": bool(args.with_v),
        "note": ("v CAPTURED for the exact per-event decomposition; the\n                 v-independence lemma holds for a SINGLE write and does\n                 NOT survive summation."
                 if args.with_v else
                 "v is intentionally not captured: the transported write is "
                 "u_t v_0^T, so the norm ratio ||M_t||/||M_0|| = "
                 "||u_t||/||u_0|| does not depend on v."),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(payload, args.out)
    sz = os.path.getsize(args.out) / 2**30
    print(f"\nwrote {args.out}  ({sz:.2f} GiB)")
    print(f"  {len(docs)} documents x {H} heads x {len(args.layers)} layers, "
          f"T={args.seq_len}, kept SEPARATE")
    print(f"  units available per (layer, arm) with 4 starts: "
          f"{len(docs) * H * 4}")
    print(f"  capture wall time {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
