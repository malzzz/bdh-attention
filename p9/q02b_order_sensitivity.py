"""Q-02b — at what TEMPORAL SCALE does destroying order change lineage
transport, and is that scale layer-dependent?

Q-02 found that the `shuffled` arm differs from `observed` with a
layer-dependent sign. That is the finding that says a static summary of
the key distribution cannot determine transport, because

    prod_t ( I - beta_t k_t k_t^T )

does not commute. This sweeps the scale at which that matters.

A CONFOUND IN Q-02's SHUFFLED ARM, FIXED HERE
---------------------------------------------
Q-02's `transform()` permuted K alone and left beta and g in place, so
step j got key k_perm(j) paired with beta_j and g_j — an operator the
model never formed. That conflates "order changed" with "the (k, beta, g)
pairing was broken". This runs BOTH:

  ops    permute the operator TRIPLE (k, beta, g) jointly  -> pure order
  keys   permute k only, beta/g fixed  -> Q-02's arm, kept to quantify
         how much of its effect was the pairing break rather than order

The write itself is always held fixed: the transported object is
beta_i k_i v_i^T from the ORIGINAL step i, and only the operators AFTER i
are reordered. So this isolates "does the order of what comes after
matter" from "which write is it".

ORDERINGS
---------
  observed      identity
  reverse       the post-i operator sequence reversed
  random x N    N independent full permutations
  block-b       partition post-i into blocks of size b, permute BLOCK
                order, preserve order WITHIN a block. b=1 is a full
                shuffle; b -> T approaches identity. The b at which the
                observed horizon is recovered is the temporal scale at
                which ordering matters.
  cyclic-s      rotate post-i by offset s. Preserves EVERY local
                adjacency except the wrap point, while changing which
                operators fall early vs late relative to the write.
                Separates local sequential motifs from absolute placement.

REPORTING
---------
Q-02 showed medians hide the layer-57 tail, so this reports p25 / median /
p75 and the full retention curve, not a single number.

Run (CPU):
  PYTHONPATH=. python p9/q02b_order_sensitivity.py \
     --streams results/p9/q02_streams.pt \
     --out results/p9/q02b_order_sensitivity.json
"""
import argparse
import json
import os
import statistics
import sys

import torch

BLOCKS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
SHIFTS = [1, 4, 16, 64]
N_RANDOM = 5


def perm_for(kind, n, gen, param=None):
    """A permutation of range(n) for the post-write operator sequence."""
    idx = torch.arange(n)
    if kind == "observed":
        return idx
    if kind == "reverse":
        return idx.flip(0)
    if kind == "random":
        return torch.randperm(n, generator=gen)
    if kind == "block":
        b = max(1, int(param))
        nb = (n + b - 1) // b
        order = torch.randperm(nb, generator=gen)
        out = []
        for bi in order.tolist():
            out.append(idx[bi * b:(bi + 1) * b])
        return torch.cat(out) if out else idx
    if kind == "cyclic":
        s = int(param) % max(n, 1)
        return torch.roll(idx, -s)
    raise ValueError(kind)


def half_life(k_seq, b_seq, g_seq, k0, b0, v0, thresh=0.5, cap=None):
    """Transport the fixed write (b0, k0, v0) through the given operator
    sequence. Returns steps until the Frobenius norm falls below thresh."""
    M = b0 * torch.outer(k0, v0)
    n0 = M.norm()
    if n0 == 0:
        return None
    lim = len(k_seq) if cap is None else min(cap, len(k_seq))
    for t in range(lim):
        k = k_seq[t]
        M = g_seq[t] * (M - b_seq[t] * torch.outer(k, k @ M))
        if M.norm() / n0 < thresh:
            return t + 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--starts", type=int, nargs="*", default=[0, 128, 256])
    ap.add_argument("--cap", type=int, default=480,
                    help="max transport steps; also bounds document-boundary reach")
    args = ap.parse_args()

    d = torch.load(args.streams, weights_only=False)
    out = {"experiment": "Q-02b order sensitivity",
           "note": ("orderings apply to the operators AFTER the write; the write "
                    "itself is held fixed. 'ops' permutes (k,beta,g) jointly "
                    "(pure order); 'keys' permutes k only, reproducing Q-02's "
                    "arm, which also breaks the (k,beta,g) pairing."),
           "blocks": BLOCKS, "shifts": SHIFTS, "n_random": N_RANDOM,
           "cap": args.cap, "starts": args.starts, "per_layer": {}}

    for li, S in d["layers"].items():
        K, V, B, G = (S["k"].double(), S["v"].double(),
                      S["beta"].double(), S["g"].double())
        Bn, T, H, Dk = K.shape
        heads = list(range(0, H, max(1, H // args.n_heads)))[:args.n_heads]
        arms = {}

        def record(name, mode, kind, param=None):
            vals = []
            for h in heads:
                Kh, Vh, Bh, Gh = K[0, :, h], V[0, :, h], B[0, :, h], G[0, :, h]
                for st in args.starts:
                    n = min(args.cap, T - st - 1)
                    if n < 8:
                        continue
                    gen = torch.Generator().manual_seed(
                        4200 + 31 * int(li) + 7 * h + st + (int(param or 0)))
                    p = perm_for(kind, n, gen, param)
                    base = st + 1
                    ks = Kh[base:base + n][p]
                    if mode == "ops":
                        bs, gs = Bh[base:base + n][p], Gh[base:base + n][p]
                    else:                       # keys-only: Q-02's arm
                        bs, gs = Bh[base:base + n], Gh[base:base + n]
                    hl = half_life(ks, bs, gs, Kh[st], Bh[st], Vh[st], cap=n)
                    vals.append(hl if hl is not None else n)
            if vals:
                q = statistics.quantiles(vals, n=4) if len(vals) >= 4 else [0, statistics.median(vals), 0]
                arms[name] = {"p25": q[0], "median": q[1], "p75": q[2],
                              "mean": sum(vals) / len(vals), "n": len(vals),
                              "censored": sum(1 for v in vals if v >= args.cap - 1)}

        record("observed", "ops", "observed")
        record("reverse", "ops", "reverse")
        for r in range(N_RANDOM):
            record(f"random-{r}", "ops", "random", r)
        for b in BLOCKS:
            record(f"block-{b}", "ops", "block", b)
        for s in SHIFTS:
            record(f"cyclic-{s}", "ops", "cyclic", s)
        record("keysonly-random", "keys", "random", 99)
        out["per_layer"][li] = arms

        obs = arms["observed"]["median"]
        rnd = statistics.median([arms[f"random-{r}"]["median"] for r in range(N_RANDOM)])
        print(f"\nlayer {li}   observed median {obs:.1f}  (p25 "
              f"{arms['observed']['p25']:.1f} / p75 {arms['observed']['p75']:.1f})")
        print(f"  {'arm':16s} {'p25':>7s} {'median':>8s} {'p75':>7s} {'/observed':>10s}")
        for nm in (["reverse"] + [f"block-{b}" for b in BLOCKS]
                   + [f"cyclic-{s}" for s in SHIFTS] + ["keysonly-random"]):
            a = arms[nm]
            print(f"  {nm:16s} {a['p25']:7.1f} {a['median']:8.1f} {a['p75']:7.1f} "
                  f"{a['median']/max(obs,1e-9):9.2f}x")
        print(f"  {'random (med of ' + str(N_RANDOM) + ')':16s} {'':7s} {rnd:8.1f} "
              f"{'':7s} {rnd/max(obs,1e-9):9.2f}x")
        # the scale question: smallest block size whose median is within 10% of observed
        rec = None
        for b in BLOCKS:
            if abs(arms[f"block-{b}"]["median"] - obs) <= 0.10 * max(obs, 1e-9):
                rec = b
                break
        out["per_layer"][li]["_recovery_block"] = rec
        out["per_layer"][li]["_D_order"] = (obs - rnd) / max(obs, 1e-9)
        print(f"  -> smallest block recovering observed (within 10%): {rec}")
        print(f"  -> D_order = (H_obs - H_random)/H_obs = "
              f"{(obs - rnd)/max(obs,1e-9):+.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, sort_keys=True)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
