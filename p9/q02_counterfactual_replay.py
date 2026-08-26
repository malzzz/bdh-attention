"""Q-02 — counterfactual recurrence replay on the REAL captured streams.

The experiment that can kill the alignment account outright.

E0c showed, on a synthetic layer calibrated to measured statistics, that
sweeping key concentration while holding beta, g and values fixed moves
the provenance half-life 5-10x. That is causality inside a cone model.
This asks the same question of Qwen's actual keys.

Capture the true (k, v, beta, g) streams ONCE from a hooked forward, then
replay the recurrence offline on CPU under counterfactual key geometries
with everything else held fixed:

  observed      the captured keys, unchanged                  [baseline]
  centred       keys minus their per-(layer,head) mean, renormalised
                -> removes a shared mean DIRECTION but keeps the subspace
  whitened      ZCA-whitened by the per-(layer,head) key covariance,
                renormalised -> removes the SUBSPACE structure too
  shuffled      keys permuted in time; marginal distribution and geometry
                preserved exactly, temporal ordering destroyed
  isotropic     fresh random unit vectors -> the E0c isotropic arm, on
                real beta/g/values

Predictions, stated before running (idle_queue.md Q-02):
  (a) whitening/isotropising lifts the median half-life from ~6.5 tokens
      to tens or hundreds  -> "the learned key geometry closes the ledger"
      becomes causal FOR QWEN, not for a cone model.
  (b) all geometries give ~6 tokens -> E0a/E0c's mechanism story dies
      immediately and the cause is elsewhere (beta magnitude, or the decay
      gate after all). THIS IS THE OUTCOME THAT KILLS THE CURRENT
      EXPLANATION, and it is why the experiment goes first.
  (c) partial movement -> geometry is one contributor among several and
      the decomposition is the result.

The `shuffled` arm is the sharp control E0c could not run: it preserves
every static property of the key set — norms, covariance, mean direction,
pairwise angle distribution — and destroys only the ORDER. If observed
and shuffled agree, temporal structure is irrelevant and only the static
geometry matters. If they differ, alignment is not a static property and
both E0a's lag-flat cos^2 and E0c's cone model are missing something.

Two stages so the GPU is held only for the capture:
  capture:  PYTHONPATH=. python p9/q02_counterfactual_replay.py capture \
              --model <dir> --out results/p9/q02_streams.pt
  replay:   PYTHONPATH=. python p9/q02_counterfactual_replay.py replay \
              --streams results/p9/q02_streams.pt \
              --out results/p9/q02_counterfactual_replay.json
"""
import argparse
import json
import math
import os
import statistics
import sys

import torch

LAYERS = [0, 1, 28, 57]        # span the measured retention range
GEOMS = ["observed", "centred", "whitened", "shuffled", "isotropic"]


# ----------------------------------------------------------------- capture
def capture(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9.e0_gdn_provenance import load_text

    tok = AutoTokenizer.from_pretrained(args.model)
    ids, meta = load_text(args.parquet, args.n_seq, args.seq_len, tok)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto",
        max_memory={0: "20GiB", "cpu": "200GiB"})
    model.eval()

    CUR = {"layer": None}
    BUF = {li: [] for li in LAYERS}

    def wrap(orig):
        def f(query, key, value, g, beta, *a, **kw):
            li = CUR["layer"]
            if li in BUF:
                BUF[li].append((
                    torch.nn.functional.normalize(
                        key.detach().float(), dim=-1, eps=1e-6).cpu(),
                    value.detach().float().cpu(),
                    beta.detach().float().cpu(),
                    g.detach().float().exp().cpu()))   # store exp(g)
            return orig(query, key, value, g, beta, *a, **kw)
        return f

    M.torch_chunk_gated_delta_rule = wrap(M.torch_chunk_gated_delta_rule)
    M.torch_recurrent_gated_delta_rule = wrap(M.torch_recurrent_gated_delta_rule)
    for mod in model.modules():
        if type(mod).__name__ == "Qwen3_5GatedDeltaNet":
            mod.register_forward_pre_hook(
                lambda m, i: CUR.__setitem__("layer", m.layer_idx))

    with torch.no_grad():
        for s in range(ids.shape[0]):
            model(input_ids=ids[s:s + 1].to("cuda"), use_cache=False)
            print(f"  seq {s+1}/{ids.shape[0]}", flush=True)

    out = {}
    for li, chunks in BUF.items():
        if not chunks:
            continue
        out[li] = {
            "k": torch.cat([c[0] for c in chunks], dim=1),   # [B,T,H,Dk]
            "v": torch.cat([c[1] for c in chunks], dim=1),
            "beta": torch.cat([c[2] for c in chunks], dim=1),
            "g": torch.cat([c[3] for c in chunks], dim=1),
        }
        print(f"  layer {li}: k{tuple(out[li]['k'].shape)}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"layers": out, "corpus": meta, "model": args.model}, args.out)
    print(f"wrote {args.out}")


# ------------------------------------------------------------------ replay
def whitening(Kpool):
    """ZCA basis from a POOLED key set. Estimating the covariance from a
    single 512-step sequence in 128 dims (ratio 4) over-whitens: the
    synthetic check drove all-pairs cos^2 to 0.0042, BELOW the 1/128 =
    0.0078 isotropic baseline, which would make the whitened arm an
    unfair comparison rather than a neutral one. Pooling every sequence
    for a given (layer, head) raises the ratio and is the statistically
    honest estimate. Returns (mean, W)."""
    mu = Kpool.mean(0, keepdim=True)
    X = Kpool - mu
    C = (X.T @ X) / max(X.shape[0] - 1, 1)
    ev, U = torch.linalg.eigh(C.double())
    ev = ev.clamp_min(1e-10)
    return mu, (U @ torch.diag(ev.rsqrt()) @ U.T).to(Kpool.dtype)


def transform(K, geom, gen, wh=None):
    """K: [T, D] unit rows. Returns unit rows under the counterfactual.
    `wh` is the pooled (mean, W) from whitening(); required for whitened."""
    T, D = K.shape
    if geom == "observed":
        return K
    if geom == "centred":
        return torch.nn.functional.normalize(K - K.mean(0, keepdim=True), dim=-1)
    if geom == "whitened":
        if wh is None:
            raise ValueError("whitened arm needs a pooled basis")
        mu, W = wh
        return torch.nn.functional.normalize((K - mu) @ W, dim=-1)
    if geom == "shuffled":
        return K[torch.randperm(T, generator=gen)]
    if geom == "isotropic":
        return torch.nn.functional.normalize(
            torch.randn(T, D, generator=gen, dtype=K.dtype), dim=-1)
    raise ValueError(geom)


def half_life(K, beta, g, v0, start=0, thresh=0.5):
    """Transport the write at `start` through the real chain; return the
    number of steps until its Frobenius norm falls below `thresh`."""
    T = K.shape[0]
    M = beta[start] * torch.outer(K[start], v0)
    n0 = M.norm()
    if n0 == 0:
        return None
    for t in range(start + 1, T):
        k = K[t]
        M = g[t] * (M - beta[t] * torch.outer(k, k @ M))
        if M.norm() / n0 < thresh:
            return t - start
    return None


def replay(args):
    d = torch.load(args.streams, weights_only=False)
    res = {}
    for li, S in d["layers"].items():
        K, V, B, G = (S["k"].double(), S["v"].double(),
                      S["beta"].double(), S["g"].double())
        Bn, T, H, Dk = K.shape
        heads = list(range(0, H, max(1, H // args.n_heads)))[:args.n_heads]
        per_geom = {gm: [] for gm in GEOMS}
        for b in range(min(Bn, args.n_seq)):
            for h in heads:
                Kh, Vh = K[b, :, h], V[b, :, h]
                Bh, Gh = B[b, :, h], G[b, :, h]
                # pooled over every sequence for this (layer, head)
                wh = whitening(K[:min(Bn, args.n_seq), :, h].reshape(-1, Dk))
                for gm in GEOMS:
                    gen = torch.Generator().manual_seed(
                        7000 + 31 * li + 7 * h + b)
                    Kc = transform(Kh, gm, gen, wh=wh)
                    for st in args.starts:
                        if st >= T - 8:
                            continue
                        hl = half_life(Kc, Bh, Gh, Vh[st], start=st)
                        per_geom[gm].append(hl if hl is not None else T - st)
        res[li] = {gm: {"median": statistics.median(v),
                        "mean": sum(v) / len(v), "n": len(v),
                        "censored": sum(1 for x in v if x >= T - max(args.starts) - 1)}
                   for gm, v in per_geom.items() if v}
        obs = res[li]["observed"]["median"]
        print(f"\nlayer {li}  (n={res[li]['observed']['n']} per arm)")
        for gm in GEOMS:
            m = res[li][gm]["median"]
            print(f"  {gm:10s} median half-life {m:7.1f}  "
                  f"{m/max(obs,1e-9):6.2f}x observed")

    # verdict against the pre-stated predictions
    ratios = []
    for li, r in res.items():
        ratios.append(max(r["whitened"]["median"], r["isotropic"]["median"])
                      / max(r["observed"]["median"], 1e-9))
    verdict = ("a_geometry_causal_in_qwen" if min(ratios) >= 3.0 else
               "b_mechanism_dead" if max(ratios) < 1.5 else
               "c_partial_contributor")
    print("\n" + "=" * 66)
    print(f"VERDICT: {verdict}   ratios {[round(r,2) for r in ratios]}")
    print("(a) >=3x on every layer: the learned key geometry closes the")
    print("    ledger IN QWEN, not merely in a cone model.")
    print("(b) <1.5x anywhere: E0a/E0c's mechanism dies; cause is elsewhere.")
    print("(c) otherwise: geometry is one contributor; report the split.")
    print("=" * 66)
    out = {"experiment": "Q-02 counterfactual recurrence replay (real streams)",
           "prereg": "results/p9/idle_queue.md Q-02",
           "model": d.get("model"), "geometries": GEOMS,
           "starts": args.starts, "per_layer": res,
           "ratios_whitened_or_iso_over_observed": ratios,
           "verdict": verdict}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, sort_keys=True)
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--model", required=True)
    c.add_argument("--parquet", default="/data/alchemical-rabbit/qwen38-qua-moe/data/"
                   "external/wikitext/wikitext-2-raw-v1/train-00000-of-00001.parquet")
    c.add_argument("--n-seq", type=int, default=4)
    c.add_argument("--seq-len", type=int, default=512)
    c.add_argument("--out", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--streams", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n-heads", type=int, default=6)
    r.add_argument("--n-seq", type=int, default=4)
    r.add_argument("--starts", type=int, nargs="*", default=[0, 64, 128, 256])
    a = ap.parse_args()
    (capture if a.cmd == "capture" else replay)(a)


if __name__ == "__main__":
    main()
