"""Q-0x geometry re-run — the ONE properly powered asking of the question.

Consumes the per-document capture from `p9/q0x_capture.py` and produces,
for every (layer, arm), a survival dataset of (time, event, document) that
`p9/q0x_survival.py` turns into the pre-registered verdict.

PRE-REGISTERED, and none of it may move after data is seen
----------------------------------------------------------
`results/p9/q0x_freeze_and_protocol.md` S8 + S9:

  primary statistic   RMST(384) ratio, arm / observed, per layer
  important           95 % CI wholly above 2.0
  small               95 % CI wholly inside [0.80, 1.25]
  unresolved          anything else                 <- a real finding
  secondary           survival at h in {2,8,32,128,256}; important if the
                      CI excludes +-15 pp at h=32 or h=128, small if inside
                      +-5 pp at both
  primary interval    CLUSTER bootstrap over whole documents
  starts              {8, 16, 32, 64} -> windows 503/495/479/447, so 384
                      is inside every unit's window and RMST(384) is
                      supported by evidence for every unit

PRIMARY ARM: `isotropic`. S8 said "the geometry-removed arm" without
naming one; isotropic is the arm that removes ALL key geometry and is the
one E0c's synthetic predicted 5.4-10.1x for, so it is the arm the
prediction attaches to. Fixed here before the capture was read. The other
arms are secondary and descriptive.

ARMS
----
  observed    captured keys, unchanged                        [baseline]
  centred     minus the pooled per-(layer,head) mean, renormalised
  whitened    ZCA by the pooled per-(layer,head) key covariance,
              renormalised -> removes subspace structure too
  isotropic   fresh random unit keys -> all geometry gone     [PRIMARY]
  shuffled    the post-write operator TRIPLE (k, beta, g) permuted WITHIN
              the document -> pure temporal order, no pairing break.
              Q-02 permuted k alone, which also broke the (k,beta,g)
              pairing; Q-02b showed that confound matters, so it is not
              repeated here.

Pooling for `centred` / `whitened` is ACROSS documents within a
(layer, head): 35 x 512 = 17,920 samples in 128 dims. Q-02 used a
per-sequence estimate over 512 samples, which over-whitened below the
isotropic baseline; pooling is the fix, and there is now 35x the data for
it.

Transport uses the VECTOR recurrence, valid because the transported write
is u_t v_0^T so the norm ratio is independent of v (see q0x_capture.py):

    u <- g_t (u - beta_t (k_t . u) k_t),   u_0 = beta_s k_s

Event = first step where ||u|| / ||u_0|| < 0.5. A write that has not
crossed when its own document ends is RIGHT-CENSORED at the window edge —
never imputed, never transported across a document boundary.

Run (CPU):
  PYTHONPATH=. python p9/q0x_geometry.py \
      --streams results/p9/q0x_streams.pt \
      --out results/p9/q0x_geometry.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

STARTS = (8, 16, 32, 64)
ARMS = ("observed", "centred", "whitened", "isotropic", "shuffled")
PRIMARY_ARM = "isotropic"
THRESH = 0.5
TAU = 384
EQUIV_LO, EQUIV_HI = 0.80, 1.25
IMPORTANT = 2.0


def pooled_stats(K):
    """Mean and ZCA whitening matrix per head, pooled across documents.

    K: [D, T, H, Dk] -> mean [H, Dk], W [H, Dk, Dk]
    """
    D, T, H, Dk = K.shape
    X = K.permute(2, 0, 1, 3).reshape(H, D * T, Dk).double()
    mu = X.mean(dim=1)                                    # [H, Dk]
    Xc = X - mu[:, None, :]
    C = torch.einsum("hnd,hne->hde", Xc, Xc) / (D * T - 1)
    C = C + 1e-8 * torch.eye(Dk, dtype=C.dtype)[None]
    evals, evecs = torch.linalg.eigh(C)
    evals = evals.clamp_min(1e-12)
    W = torch.einsum("hde,he,hfe->hdf", evecs, evals.rsqrt(), evecs)
    return mu, W


def make_arm(K, arm, mu, W, gen):
    """Return transformed keys [D,T,H,Dk], unit-normalised."""
    if arm == "observed":
        return K
    Kd = K.double()
    if arm == "centred":
        out = Kd - mu[None, None, :, :]
    elif arm == "whitened":
        # out[d,t,h,f] = sum_e Kc[d,t,h,e] W[h,f,e]; W is symmetric (ZCA).
        out = torch.einsum("dthe,hfe->dthf", Kd - mu[None, None, :, :], W)
    elif arm == "isotropic":
        out = torch.randn(Kd.shape, generator=gen, dtype=Kd.dtype)
    else:
        raise ValueError(arm)
    n = out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (out / n).to(K.dtype)


def transport(K, Bt, G, start, window, thresh=THRESH, perm=None):
    """Vectorised over (doc, head). Returns (times, events) arrays.

    K [D,T,H,Dk], Bt/G [D,T,H]. The write is (beta_s, k_s) at `start`;
    operators are steps start+1 .. start+window, optionally permuted
    within the document by `perm` (a [window] index array applied to the
    post-write positions, jointly to k, beta and g).
    """
    D, T, H, Dk = K.shape
    idx = torch.arange(start + 1, start + 1 + window)
    if perm is not None:
        idx = idx[perm]
    k = K[:, idx].permute(1, 0, 2, 3).double()            # [W,D,H,Dk]
    b = Bt[:, idx].permute(1, 0, 2).double()              # [W,D,H]
    g = G[:, idx].permute(1, 0, 2).double()

    u = (Bt[:, start].double()[..., None] * K[:, start].double())  # [D,H,Dk]
    n0 = u.norm(dim=-1)                                            # [D,H]
    alive = n0 > 0
    times = torch.full((D, H), float(window))
    events = torch.zeros((D, H), dtype=torch.int64)
    done = ~alive                                        # zero writes: excluded

    for t in range(window):
        proj = (k[t] * u).sum(-1, keepdim=True)          # [D,H,1]
        u = g[t][..., None] * (u - b[t][..., None] * proj * k[t])
        r = u.norm(dim=-1) / n0.clamp_min(1e-300)
        hit = (~done) & (r < thresh)
        if hit.any():
            times[hit] = t + 1
            events[hit] = 1
            done = done | hit
        if bool(done.all()):
            break
    return times, events, alive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams.pt")
    ap.add_argument("--out", default="results/p9/q0x_geometry.json")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--thresh", type=float, default=THRESH,
                    help="robustness only; the pre-registered value is 0.5")
    ap.add_argument("--seed", type=int, default=20260820)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9 import q0x_survival as S

    d = torch.load(args.streams, weights_only=False)
    assert d.get("concatenated") is False, "streams must be per-document"
    docs, layers = d["docs"], d["layers"]
    D, T, Hn = d["n_docs"], d["seq_len"], d["n_heads"]
    print(f"{D} documents x {Hn} heads, T={T}, layers {layers}")
    print(f"starts {STARTS} -> windows {[T-1-s for s in STARTS]}, tau={TAU}\n")

    out = {"design": {"starts": list(STARTS), "tau": TAU, "thresh": args.thresh,
                      "arms": list(ARMS), "primary_arm": PRIMARY_ARM,
                      "equivalence": [EQUIV_LO, EQUIV_HI],
                      "important_above": IMPORTANT,
                      "n_docs": D, "n_heads": Hn, "seq_len": T,
                      "interval": "cluster bootstrap over documents"},
           "model": d.get("model"), "corpus": d.get("corpus"),
           "layers": {}}

    for li in layers:
        K = torch.stack([docs[i][li]["k"] for i in range(D)])      # [D,T,H,Dk]
        Bt = torch.stack([docs[i][li]["beta"] for i in range(D)])
        G = torch.stack([docs[i][li]["g"] for i in range(D)])
        mu, W = pooled_stats(K)
        gen = torch.Generator().manual_seed(args.seed + 101 * li)

        per_arm = {}
        for arm in ARMS:
            if arm == "shuffled":
                Ka = K
            else:
                Ka = make_arm(K, arm, mu, W, gen)
            times, events, clusters = [], [], []
            for st in STARTS:
                win = T - 1 - st
                perm = None
                if arm == "shuffled":
                    perm = torch.randperm(win, generator=gen)
                tt, ee, alive = transport(Ka, Bt, G, st, win, perm=perm,
                                          thresh=args.thresh)
                for di in range(D):
                    for h in range(Hn):
                        if not bool(alive[di, h]):
                            continue
                        times.append(float(tt[di, h]))
                        events.append(int(ee[di, h]))
                        clusters.append(di)
            per_arm[arm] = {"times": np.array(times),
                            "events": np.array(events),
                            "clusters": np.array(clusters)}
            cr = 1 - per_arm[arm]["events"].mean()
            print(f"  L{li:2d} {arm:10s} n={len(times):5d}  censored {cr:5.1%}")

        # ---- reporting block per arm, cluster intervals
        lay = {"arms": {}, "ratio_vs_observed": {}}
        for arm in ARMS:
            a = per_arm[arm]
            # clusters= is REQUIRED: without it the per-arm quantile and
            # survival intervals are iid over 6720 correlated units and are
            # overconfident. The KM curve is KEPT -- discarding it made the
            # distribution-shape question unanswerable from the artifact.
            lay["arms"][arm] = S.summarise(
                a["times"], a["events"], tau=TAU, B=args.boot,
                seed=args.seed, with_ci=True, clusters=a["clusters"])

        base = per_arm["observed"]
        for arm in ARMS:
            if arm == "observed":
                continue
            a = per_arm[arm]
            assert np.array_equal(a["clusters"], base["clusters"])
            ci_cluster = S.ratio_bootstrap(
                base["times"], base["events"], a["times"], a["events"],
                lambda t, s: S.rmst(t, s, tau=TAU).value, B=args.boot,
                seed=args.seed, clusters=base["clusters"])
            ci_iid = S.ratio_bootstrap(
                base["times"], base["events"], a["times"], a["events"],
                lambda t, s: S.rmst(t, s, tau=TAU).value, B=args.boot,
                seed=args.seed)
            pt = (S.rmst(*S.kaplan_meier(a["times"], a["events"])[:2], tau=TAU).value
                  / S.rmst(*S.kaplan_meier(base["times"], base["events"])[:2],
                           tau=TAU).value)
            verdict = "unresolved"
            if ci_cluster.get("estimable"):
                if ci_cluster["lo"] >= IMPORTANT:
                    verdict = "important"
                elif ci_cluster["lo"] >= EQUIV_LO and ci_cluster["hi"] <= EQUIV_HI:
                    verdict = "small"
            # NOT a conventional (variance-ratio) design effect -- this is a
            # CI WIDTH inflation factor. Named accordingly so it cannot be
            # read as Kish's deff.
            wi = None
            if ci_cluster.get("estimable") and ci_iid.get("estimable"):
                wi = ((ci_cluster["hi"] - ci_cluster["lo"])
                      / max(ci_iid["hi"] - ci_iid["lo"], 1e-12))
            lay["ratio_vs_observed"][arm] = {
                "point": pt, "ci_cluster": ci_cluster, "ci_iid": ci_iid,
                "ci_width_inflation": wi, "verdict": verdict}
            tag = " <-- PRIMARY" if arm == PRIMARY_ARM else ""
            c = ci_cluster
            cs = (f"[{c['lo']:.2f}, {c['hi']:.2f}]" if c.get("estimable")
                  else "inestimable")
            print(f"       {arm:10s} RMST ratio {pt:5.2f}x  cluster CI {cs:>16s}"
                  f"  {verdict.upper():10s}{tag}")
        out["layers"][str(li)] = lay
        print()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
