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

from p9.q0x_protocol import DESIGN as PROTO, ARM_REGISTRY, check_arms
from p9 import q0x_envelope as ENV
from p9 import q0x_boot as SBoot


SWEEP_THRESHOLDS = (0.25, 0.50, 0.75)   # C6: swept for EVERY arm, not just primary
STARTS = PROTO.STARTS
ARMS = PROTO.ARMS + ("nogeom",)   # nogeom is POST-HOC, not pre-registered
N_ISO = 16          # independent isotropic realisations; the draw is a
                    # variance component and must be propagated, not fixed.
PRIMARY_ARM = PROTO.PRIMARY_ARM
THRESH = PROTO.THRESH
TAU = PROTO.TAU
EQUIV_LO, EQUIV_HI = PROTO.EQUIV_LO, PROTO.EQUIV_HI
IMPORTANT = PROTO.IMPORTANT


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


def transport(K, Bt, G, start, window, thresh=THRESH, pidx=None, Bops=None,
              decompose=False, horizons=None):
    """Vectorised over (doc, head). Returns (times, events, alive).

    K [D,T,H,Dk], Bt/G [D,T,H]. The write is (beta_s, k_s) at `start`.

    pidx  optional [D,H,W] LongTensor of ABSOLUTE positions giving each
          unit its OWN post-write operator order. The previous code drew
          ONE permutation per (layer, start) and shared it across all
          35 docs x 48 heads, so the whole `shuffled` arm rested on four
          draws per layer and its interval treated that draw as fixed.
    Bops  optional beta override for the OPERATORS only (the write keeps
          its own beta). Bops = 0 removes the delta-rule projection
          exactly, leaving pure gate decay -- geometry removal with no
          random draw at all.
    """
    D, T, H, Dk = K.shape
    Bo = Bt if Bops is None else Bops
    if pidx is None:
        idx = torch.arange(start + 1, start + 1 + window)
        k = K[:, idx].permute(1, 0, 2, 3).double()
        b = Bo[:, idx].permute(1, 0, 2).double()
        g = G[:, idx].permute(1, 0, 2).double()

        def step(t):
            return k[t], b[t], g[t]
    else:
        dar = torch.arange(D)[:, None]
        har = torch.arange(H)[None, :]

        def step(t):
            q = pidx[:, :, t]
            return (K[dar, q, har].double(), Bo[dar, q, har].double(),
                    G[dar, q, har].double())

    # LOG-DOMAIN, RENORMALISED. The previous version propagated `u` in the
    # raw norm domain and UNDERFLOWED TO EXACTLY ZERO in float64 -- first at
    # step 54/102/81/268 on layers 0/1/28/57, and by t=300 for 36 % of L1
    # units. Once ||u|| < 1e-30 the direct recurrence disagreed with the
    # exact value by 0.5-1.1 nats. That never touched RMST(384) (those units
    # crossed the 0.5 threshold hundreds of steps earlier) but it is fatal
    # for any estimand that reads the trajectory PAST the crossing.
    #
    # Carry the unit direction uhat plus the accumulated log-norm L:
    #     w = uhat - beta (k.uhat) k ,  rho = ||w||
    #     uhat <- w / rho ,  L <- L + log g + log rho
    # so log(||u_t|| / ||u_0||) = sum log g + sum log rho exactly, with no
    # dynamic range problem. The two sums are the gate term and the geometry
    # term, and they are exactly orthogonal in log space.
    u0 = (Bt[:, start].double()[..., None] * K[:, start].double())
    n0 = u0.norm(dim=-1)
    alive = n0 > 0
    uhat = u0 / n0.clamp_min(1e-300)[..., None]
    L = torch.zeros((D, H), dtype=torch.float64)
    A = torch.zeros((D, H), dtype=torch.float64)   # gate work, sum log g
    B = torch.zeros((D, H), dtype=torch.float64)   # geometry work, sum log rho
    # MULTI-THRESHOLD IN ONE INTEGRATION. The threshold only decides when a
    # trajectory is declared "gone"; it does not change the trajectory. In
    # log space we already carry the whole path, so every threshold's
    # crossing can be read off the same pass. That is what makes an
    # all-arm sweep affordable instead of 3x the cost -- and the sweep is
    # mandatory (obligation C6), so affordability is the difference between
    # doing it and skipping it.
    scalar_thr = np.isscalar(thresh)
    thrs = [float(thresh)] if scalar_thr else [float(x) for x in thresh]
    logthr = torch.tensor([np.log(x) for x in thrs], dtype=torch.float64)
    nT = len(thrs)
    times = torch.full((D, H, nT), float(window))
    events = torch.zeros((D, H, nT), dtype=torch.int64)
    done = (~alive)[..., None].repeat(1, 1, nT)
    dead = ~alive.clone()
    hsnap = [h for h in (horizons or ()) if h <= window]
    Ah = torch.full((D, H, len(hsnap)), float("nan"), dtype=torch.float64)
    Bh = torch.full((D, H, len(hsnap)), float("nan"), dtype=torch.float64)

    for t in range(window):
        kt, bt, gt = step(t)
        w = uhat - bt[..., None] * (kt * uhat).sum(-1, keepdim=True) * kt
        rho = w.norm(dim=-1)
        # rho == 0 is EXACT rank-1 annihilation (beta == 1 and k parallel to
        # uhat). Measured at full frame: beta hits exactly 1.0 on 39 of 48
        # layers, 0.0869 % of 41.3M head-steps (q0x_annihilation.json), so
        # this branch is reachable, not hypothetical.
        # `done` = crossed the reporting threshold. `dead` = ANNIHILATED
        # (rho == 0), the only state in which integration cannot continue.
        # In decompose mode we keep integrating past the crossing, because
        # the whole point of the decomposition is to read the trajectory
        # BEYOND it; stopping at the crossing is what made the first
        # version of this return gamma-at-crossing rather than gamma(h).
        # `done` is now per (unit, threshold); the INTEGRATION state is per
        # unit. Keep integrating while any threshold is still pending, and in
        # decompose mode until annihilation, since the point there is to read
        # the trajectory past every crossing.
        active = (~dead) if decompose else (~done.all(dim=-1))
        ann = active & (rho <= 0)
        live = active & ~ann
        if ann.any():
            newly = ann[..., None] & ~done
            times[newly] = t + 1
            events[newly] = 1
            L[ann] = float("-inf")
            done = done | ann[..., None]
            dead = dead | ann
        if live.any():
            safe = rho.clamp_min(1e-300)
            dA = torch.log(gt.clamp_min(1e-300))
            dB = torch.log(safe)
            A = torch.where(live, A + dA, A)
            B = torch.where(live, B + dB, B)
            L = torch.where(live, L + dA + dB, L)
            uhat = torch.where(live[..., None], w / safe[..., None], uhat)
        hit = (~done) & (L[..., None] < logthr)
        if hit.any():
            times[hit] = t + 1
            events[hit] = 1
            done = done | hit
        if decompose:
            for j, h in enumerate(hsnap):
                if t + 1 == h:
                    Ah[..., j], Bh[..., j] = A, B
            if bool(dead.all()):
                break
        elif bool(done.all()):
            break
    if scalar_thr:
        times, events = times[..., 0], events[..., 0]
    if decompose:
        return times, events, alive, A, B, Ah, Bh, hsnap
    return times, events, alive


def unit_perm_index(D, H, start, window, gen):
    """A DISTINCT post-write permutation for every (doc, head) unit."""
    base = torch.arange(start + 1, start + 1 + window)
    out = torch.empty((D, H, window), dtype=torch.long)
    for d in range(D):
        for h in range(H):
            out[d, h] = base[torch.randperm(window, generator=gen)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams.pt")
    ap.add_argument("--out", default="results/p9/q0x_geometry.json")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--thresh", type=float, default=THRESH,
                    help="robustness only; the pre-registered value is 0.5")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--article-map", default="results/p9/q0x_article_map.json")
    ap.add_argument("--seed", type=int, default=20260820)
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9 import q0x_survival as S

    # Reject at start-up any arm whose randomisation is drawn above the
    # resampling unit -- the defect that made the shuffled arm's four
    # permutations invisible to every interval it reported.
    check_arms(ARMS)

    d = torch.load(args.streams, weights_only=False)
    assert d.get("concatenated") is False, "streams must be per-document"
    docs = d["docs"]
    layers = args.layers if args.layers else d["layers"]
    D, T, Hn = d["n_docs"], d["seq_len"], d["n_heads"]

    # THE INDEPENDENT UNIT IS THE ARTICLE, NOT THE PARQUET ROW. Two pairs of
    # the 35 rows are paragraphs of one article, so document-level clustering
    # overstated independence by two clusters in every published interval.
    amap = json.load(open(args.article_map))
    order = [str(m["doc_index"]) for m in d["corpus"]]
    titles = sorted({amap["doc_to_article"][x] for x in order})
    doc_cluster = np.array([titles.index(amap["doc_to_article"][x]) for x in order])
    n_art = len(titles)
    assert doc_cluster.shape[0] == D
    print(f"{D} documents ({n_art} distinct ARTICLES = clusters) x {Hn} heads, "
          f"T={T}, layers {layers}")
    print(f"starts {STARTS} -> windows {[T-1-s for s in STARTS]}, tau={TAU}, "
          f"iso realisations={N_ISO}\n")

    out = {"design": {"starts": list(STARTS), "tau": TAU, "thresh": args.thresh,
                      "arms": list(ARMS), "primary_arm": PRIMARY_ARM,
                      "equivalence": [EQUIV_LO, EQUIV_HI],
                      "important_above": IMPORTANT,
                      "n_docs": D, "n_heads": Hn, "seq_len": T,
                      "n_articles": n_art, "n_iso_realisations": N_ISO,
                      "protocol_sha": PROTO.sha(),
                      "seed": args.seed, "boot": args.boot,
                      "arms_declared": {a: {"draw_scope": ARM_REGISTRY[a].draw_scope,
                                            "preregistered": ARM_REGISTRY[a].preregistered,
                                            "breaks": sorted(ARM_REGISTRY[a].breaks)}
                                        for a in ARMS},
                      "flag_sensitivity": {
                          "extrapolated":
                              "STRUCTURALLY INSENSITIVE in this design: a true "
                              "positive needs a censored unit at a time below "
                              "tau, but censoring is only ever assigned at the "
                              "window edge (>= 447 > tau = 384). The flag is "
                              "correct but cannot fire here; it is retained "
                              "for designs with interior censoring."},
                      "interval": "cluster bootstrap over ARTICLES; the "
                                  "isotropic draw and the shuffle permutation "
                                  "are resampled as variance components"},
           "model": d.get("model"), "corpus": d.get("corpus"),
           # D7: carry EVERY upstream identity forward, including the ones a
           # previous version of this line silently dropped.
           "parquet": d.get("parquet"),
           "upstream_provenance": d.get("provenance"),
           "provenance": PROTO.provenance(
               inputs={"streams": args.streams,
                       "article_map": args.article_map}),
           "layers": {}}

    for li in layers:
        K = torch.stack([docs[i][li]["k"] for i in range(D)])      # [D,T,H,Dk]
        Bt = torch.stack([docs[i][li]["beta"] for i in range(D)])
        G = torch.stack([docs[i][li]["g"] for i in range(D)])
        mu, W = pooled_stats(K)
        gen = torch.Generator().manual_seed(args.seed + 101 * li)

        per_arm = {}

        # THR[0] is the pre-registered threshold; the rest are the sweep.
        THR = (args.thresh,) + tuple(x for x in SWEEP_THRESHOLDS
                                     if x != args.thresh)

        def run(Ka, Bops=None, per_unit_perm=False, g=None):
            """One realisation of one arm.

            Returns (times, events, clusters, start_id, per_threshold), where
            per_threshold[j] is (times, events) at THR[j]. All thresholds come
            from ONE integration -- the threshold decides when a trajectory is
            called gone, not what the trajectory is.
            """
            t_, e_, c_, s_ = [], [], [], []
            alt = [([], []) for _ in THR[1:]]
            for st in STARTS:
                win = T - 1 - st
                pidx = (unit_perm_index(D, Hn, st, win, g)
                        if per_unit_perm else None)
                tt, ee, alive = transport(Ka, Bt, G, st, win, pidx=pidx,
                                          Bops=Bops, thresh=THR)
                for di in range(D):
                    for h in range(Hn):
                        if not bool(alive[di, h]):
                            continue
                        t_.append(float(tt[di, h, 0]))
                        e_.append(int(ee[di, h, 0]))
                        c_.append(doc_cluster[di])
                        s_.append(st)
                        for j in range(len(THR) - 1):
                            alt[j][0].append(float(tt[di, h, j + 1]))
                            alt[j][1].append(int(ee[di, h, j + 1]))
            per_thr = [(np.array(t_), np.array(e_))] + [
                (np.array(a[0]), np.array(a[1])) for a in alt]
            return (np.array(t_), np.array(e_), np.array(c_), np.array(s_),
                    per_thr)

        for arm in ARMS:
            if arm == "isotropic":
                # N_ISO INDEPENDENT DRAWS. A single draw made the primary
                # arm's Monte-Carlo variability invisible to every interval.
                reals = [run(make_arm(K, "isotropic", mu, W, gen))
                         for _ in range(N_ISO)]
                r0 = reals[0]
                per_arm[arm] = {"times": r0[0], "events": r0[1],
                                "clusters": r0[2], "start_id": r0[3],
                                "per_thr": r0[4],
                                "reals": [(r[0], r[1]) for r in reals]}
            else:
                if arm == "shuffled":
                    r0 = run(K, per_unit_perm=True, g=gen)
                elif arm == "nogeom":
                    # EXACT geometry removal: beta=0 on the operators leaves
                    # pure gate decay. Deterministic - no draw to propagate.
                    r0 = run(K, Bops=torch.zeros_like(Bt))
                else:
                    r0 = run(make_arm(K, arm, mu, W, gen))
                per_arm[arm] = {"times": r0[0], "events": r0[1],
                                "clusters": r0[2], "start_id": r0[3],
                                "per_thr": r0[4]}
            cr = 1 - per_arm[arm]["events"].mean()
            extra = (f"  x{N_ISO} draws" if arm == "isotropic" else "")
            print(f"  L{li:2d} {arm:10s} n={len(per_arm[arm]['times']):5d}  "
                  f"censored {cr:5.1%}{extra}")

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
            stat = lambda t, s: S.rmst(t, s, tau=TAU).value
            # ONE engine. A list of realisations is resampled inside the
            # loop, so an arm's own draw is a variance component.
            armb = a["reals"] if "reals" in a else (a["times"], a["events"])
            ci_cluster = S.ratio_bootstrap(
                base["times"], base["events"],
                armb if isinstance(armb, list) else armb[0],
                None if isinstance(armb, list) else armb[1],
                stat, B=args.boot, seed=args.seed, clusters=base["clusters"])
            ci_iid = S.ratio_bootstrap(
                base["times"], base["events"], a["times"], a["events"],
                lambda t, s: S.rmst(t, s, tau=TAU).value, B=args.boot,
                seed=args.seed)
            pt = (S.rmst(*S.kaplan_meier(a["times"], a["events"])[:2], tau=TAU).value
                  / S.rmst(*S.kaplan_meier(base["times"], base["events"])[:2],
                           tau=TAU).value)
            # ONE spelling of the decision rule, repo-wide.
            verdict = (PROTO.verdict(ci_cluster["lo"], ci_cluster["hi"])
                       if ci_cluster.get("estimable") else "unresolved")
            # NOT a conventional (variance-ratio) design effect -- this is a
            # CI WIDTH inflation factor. Named accordingly so it cannot be
            # read as Kish's deff.
            wi = None
            if ci_cluster.get("estimable") and ci_iid.get("estimable"):
                wi = ((ci_cluster["hi"] - ci_cluster["lo"])
                      / max(ci_iid["hi"] - ci_iid["lo"], 1e-12))
            # B3: THE PRE-REGISTERED SECONDARY ENDPOINT, implemented.
            # S8 defines it and the runner docstring restated it, but it had
            # no implementation and serialised no verdict -- so it was a
            # prose rule, not a pre-registered one. Paired cluster bootstrap
            # on the survival DIFFERENCE in percentage points.
            sec_ci, sec_pt = {}, {}
            for h in PROTO.SEC_HORIZONS:
                stat_h = SBoot.Statistic(
                    f"S{h}", lambda t, s, h=h: S.km_at(t, s, h))
                armb2 = a["reals"] if "reals" in a else (a["times"], a["events"])
                ci_h = SBoot.resample(
                    ((base["times"], base["events"]), armb2), stat_h,
                    clusters=base["clusters"], B=args.boot, seed=args.seed,
                    combine=lambda vs: 100.0 * (vs[1] - vs[0]))
                sec_ci[h] = ([ci_h["lo"], ci_h["hi"]]
                             if ci_h.get("estimable") else None)
                sec_pt[h] = 100.0 * (
                    S.km_at(*S.kaplan_meier(a["times"], a["events"])[:2], h)
                    - S.km_at(*S.kaplan_meier(base["times"], base["events"])[:2], h))
            sec_verdict = PROTO.secondary_verdict(sec_ci)

            # ARCH 6: a verdict never ships without its envelope.
            env = ENV.build(
                arm, (base["times"], base["events"]),
                (a["times"], a["events"]), a["start_id"], base["clusters"],
                THR, base["per_thr"], a["per_thr"], TAU,
                S.kaplan_meier, S.rmst, S.km_quantile,
                boot=max(400, args.boot // 4), seed=args.seed)
            lay["ratio_vs_observed"][arm] = {
                "point": pt, "ci_cluster": ci_cluster, "ci_iid": ci_iid,
                "ci_width_inflation": wi, "verdict": verdict,
                "secondary": {
                    "rule": (f"important if the CI excludes "
                             f"+-{PROTO.SEC_IMPORTANT_PP} pp at either of "
                             f"h={list(PROTO.SEC_HORIZONS)}; small if inside "
                             f"+-{PROTO.SEC_EQUIV_PP} pp at both"),
                    "delta_pp": {str(h): sec_pt[h] for h in sec_pt},
                    "ci_pp": {str(h): sec_ci[h] for h in sec_ci},
                    "verdict": sec_verdict},
                "envelope": env}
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
