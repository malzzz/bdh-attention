"""8E.2 driver.  Stages checkpoint to results/p8/8e2/ so the battery runs
as many short lock-scoped invocations rather than one long GPU hold.

  python p8e2/run_8e2.py o3    --arm i1
  python p8e2/run_8e2.py disc  --arm i1 --levels 0,1,2
  python p8e2/run_8e2.py norms --arm i1
  python p8e2/run_8e2.py causal --arm i1 --c0 0 --c1 5
  python p8e2/run_8e2.py sae   --arm i1

Pre-registration: results/p8/prereg/battery_8e2.md
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from p7.modeling import BDH, BDHConfig
from p7.ledger import run_with_ledger, ledger_identity_check
from p7.data import V
from p7.battery import load as _load

import p8e2.causal as CA
import p8e2.monosem as MS
from p8e2 import corpora as CO

OUT = "results/p8/8e2"
DEV = CA.DEV

ARMS = {
    "i1": "results/p8/fleet/ckpt_m128_i1.pt",
    "i2": "results/p8/fleet/ckpt_m128_i2.pt",
    "s0": "results/p7/ckpt_bdh128d_f3_s0.pt",     # V-1 instrument gate
    "untr": None,                                  # N5 untrained arm
}
# §6.2 corpora
D_SEED, E_SEED = 81000, 82000
N_DISC_EP = 1000          # deviation from the registered 2000, see record
N_SHUF = 200              # §9 N4
TOPK = 1024
M_CURVE = [1, 4, 16, 32, 128, 512]
M_BAR = 32
R_RAND = 20               # §9 N2
FIRE_MIN = 0.01           # §6.4 "fires on >= 1% of balanced-corpus positions"


def load_arm(arm):
    if arm == "untr":
        base = torch.load(ARMS["i1"], map_location="cpu", weights_only=False)
        cfg = BDHConfig(**base["cfg"])
        torch.manual_seed(20260816)
        m = BDH(cfg).to(DEV).eval()
        return m, {"tag": "untrained_m128"}, {"cfg": base["cfg"], "step": 0}
    m, a, sd = _load(ARMS[arm])
    return m, a, sd


def discovery_corpus(n=N_DISC_EP):
    rng = random.Random(D_SEED)
    return [CO.build_episode(rng, 4, "disc") for _ in range(n)]


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


# ------------------------------------------------------------------ O3
def stage_o3(args):
    model, a, sd = load_arm(args.arm)
    rng = random.Random(999)
    eps = [CO.build_episode(rng, 4, "eval") for _ in range(args.n)]
    errs = []
    for ep in eps:
        ids = torch.tensor([V.enc(ep["toks"])], device=DEV)
        errs.append(ledger_identity_check(model, ids))
    rep = {"arm": args.arm, "ckpt": ARMS[args.arm], "n": len(errs),
           "max_rel_err": max(errs), "mean_rel_err": float(np.mean(errs)),
           "gate": 1e-3, "pass": bool(max(errs) <= 1e-3),
           "norm": model.config.norm, "cfg": sd.get("cfg")}
    save_json(f"{OUT}/o3_exactness_{args.arm}.json", rep)
    print(json.dumps(rep, indent=1))


# ---------------------------------------------------------------- disc
def stage_disc(args):
    t00 = time.time()
    model, a, sd = load_arm(args.arm)
    U = model.config.n_head * model.N
    Nn = model.N
    eps = discovery_corpus()
    lab, keep, ids, epid = MS.corpus_arrays(eps)
    nctx = int(keep.sum())
    all_keep = np.ones_like(keep)
    cnt = MS.concept_counts(lab, keep)
    cnt_all = MS.concept_counts(lab, all_keep)
    cnt_t = torch.from_numpy(cnt).to(DEV).float()
    cnt_all_t = torch.from_numpy(cnt_all).to(DEV).float()
    perms = MS.make_perms(nctx, N_SHUF, seed=8121)
    ctx_idx = np.nonzero(keep)[0]
    c20 = [CO.OFF["KEY"] + CO.KEY_IDX[k] for k in CO.CONCEPTS20]

    meta_path = f"{OUT}/disc_{args.arm}_meta.json"
    meta = {"arm": args.arm, "n_ep": len(eps), "T": int(lab.shape[0]),
            "n_ctx": nctx, "n_shuf": N_SHUF, "d_seed": D_SEED,
            "fire_min": FIRE_MIN, "U_per_level": U,
            "concept_counts_ctx": {n: [int((cnt[o:o + k] > 0).sum()),
                                       float(cnt[o:o + k][cnt[o:o + k] > 0]
                                             .min()) if (cnt[o:o + k] > 0).any()
                                       else 0.0]
                                   for n, o, k, _ in MS.FAM_SPEC}}
    save_json(meta_path, meta)

    for lv in args.levels:
        p = f"{OUT}/disc_{args.arm}_l{lv}.npz"
        # the JSON is written LAST, so its presence -- not the npz's --
        # is what marks a level complete for a resumed invocation
        if os.path.exists(f"{OUT}/disc_{args.arm}_l{lv}.json") \
                and not args.force:
            print("skip", p)
            continue
        t0 = time.time()
        A = MS.collect_level(model, ids, lv)
        # firing rate over ctx positions
        fire = torch.zeros(U)
        for s in range(0, A.shape[0], 8192):
            e = min(A.shape[0], s + 8192)
            aa = A[s:e].to(DEV)
            kk = torch.from_numpy(keep[s:e]).to(DEV).unsqueeze(1)
            fire += ((aa > 0) & kk).sum(0).float().cpu()
            del aa
        fire /= nctx
        elig = (fire >= FIRE_MIN).to(DEV)
        mom = MS.family_moments(A, lab, keep)
        M = MS.mass_matrix(A, lab, keep)
        Mall = MS.mass_matrix(A, lab, all_keep)
        pi = MS.balanced_purity(M, cnt_t)
        piraw = MS.balanced_purity(Mall, cnt_all_t)
        z = MS.zstat(M, cnt_t, *mom)
        real = {"pi_all": MS.family_maxima(pi),
                "pi_elig": MS.family_maxima(pi, elig),
                "z_all": MS.family_maxima(z),
                "z_elig": MS.family_maxima(z, elig),
                "pi_raw_all": MS.family_maxima(piraw)}
        # per-unit argmax over the 1051 DECLARED concepts
        dmask = torch.zeros(pi.shape[0], dtype=torch.bool, device=DEV)
        for _n, o, k, _d in MS.FAM_SPEC:
            dmask[o:o + k] = True
        pid = pi[dmask]
        zd = z[dmask]
        best_pi, best_c = pid.max(0)
        best_z, best_zc = zd.max(0)
        praw_at_bestc = piraw.gather(0, best_c.unsqueeze(0)).squeeze(0)
        qs = torch.tensor([0.5, 0.9, 0.99, 0.999, 1.0], device=DEV)
        quant = {}
        for fam in ("KEY", "VAL", "TOKEN", "ROLE"):
            o = CO.OFF[fam]
            k = dict(CO.FAMILIES)[fam]
            blk = pi[o:o + k][:, elig].reshape(-1)
            quant[fam] = [float(torch.quantile(
                blk[torch.randperm(blk.numel(), device=DEV)[:2_000_000]]
                if blk.numel() > 2_000_000 else blk, q)) for q in qs]
        real["pi_ctx_quantiles_elig"] = quant
        real["pi_ctx_quantile_levels"] = [0.5, 0.9, 0.99, 0.999, 1.0]
        # top-TOPK eligible units per frozen concept (causal-leg candidates)
        eidx = torch.nonzero(elig).squeeze(1)
        top_u = np.zeros((20, TOPK), dtype=np.int32)
        top_pi = np.zeros((20, TOPK), dtype=np.float32)
        top_zz = np.zeros((20, TOPK), dtype=np.float32)
        top_praw = np.zeros((20, TOPK), dtype=np.float32)
        topz_u = np.zeros((20, TOPK), dtype=np.int32)
        topraw_u = np.zeros((20, TOPK), dtype=np.int32)
        topraw_pi = np.zeros((20, TOPK), dtype=np.float32)
        for i, c in enumerate(c20):
            v = pi[c][eidx]
            k = min(TOPK, v.numel())
            ordv = torch.topk(v, k).indices
            uu = eidx[ordv]
            top_u[i, :k] = uu.cpu().numpy()
            top_pi[i, :k] = pi[c][uu].cpu().numpy()
            top_zz[i, :k] = z[c][uu].cpu().numpy()
            top_praw[i, :k] = piraw[c][uu].cpu().numpy()
            vz = z[c][eidx]
            topz_u[i, :k] = eidx[torch.topk(vz, k).indices].cpu().numpy()
            # C3 paper-method lane: RAW purity, no null, no eligibility
            tr = torch.topk(piraw[c], TOPK)
            topraw_u[i] = tr.indices.cpu().numpy()
            topraw_pi[i] = tr.values.cpu().numpy()
        # C3 paper-method lane: top by RAW purity, no null, no eligibility
        praw_best, praw_bc = piraw[dmask].max(0)
        # N7 shuffled-feature control: same harvest on shuffled labels
        lab_s = np.full_like(lab, -1)
        lab_s[ctx_idx] = lab[ctx_idx][perms[0]]
        Ms = MS.mass_matrix(A, lab_s, keep)
        pis = MS.balanced_purity(Ms, cnt_t)
        tops_u = np.zeros((20, TOPK), dtype=np.int32)
        for i, c in enumerate(c20):
            v = pis[c][eidx]
            k = min(TOPK, v.numel())
            tops_u[i, :k] = eidx[torch.topk(v, k).indices].cpu().numpy()
        del Ms, pis
        # C3 needs a null for the PAPER's statistic too: one label shuffle
        # over ALL token positions, scored with the same raw purity.
        rng_all = np.random.default_rng(8123 + lv)
        lab_sa = lab[rng_all.permutation(lab.shape[0])]
        Msa = MS.mass_matrix(A, lab_sa, all_keep)
        pisa = MS.balanced_purity(Msa, cnt_all_t)
        real["pi_raw_shuffled_perm0"] = MS.family_maxima(pisa)
        pra_b = pisa[dmask].max(0).values
        real["pi_raw_units_ge_0.9"] = [int((praw_best >= 0.9).sum()),
                                       int((pra_b >= 0.9).sum())]
        del Msa, pisa, pra_b
        # AUC for the candidate pool (§6.4 alpha >= 0.90)
        cand = set()
        for arr, val in ((best_c, best_pi), (best_zc, best_z)):
            k = min(3000, val.numel())
            sel = torch.topk(val * elig.float(), k).indices
            for u, c in zip(sel.cpu().numpy(), arr[sel].cpu().numpy()):
                cand.add((int(u), int(c)))
        for i, c in enumerate(c20):
            for u in top_u[i, :256]:
                cand.add((int(u), int(c)))
        aucs = MS.auc_by_concept(A, lab, keep, sorted(cand))
        cand_l = sorted(cand)
        np.savez_compressed(
            p,
            fire=fire.numpy().astype(np.float32),
            elig=elig.cpu().numpy(),
            best_pi=best_pi.cpu().numpy(), best_c=best_c.cpu().numpy(),
            best_z=best_z.cpu().numpy(), best_zc=best_zc.cpu().numpy(),
            praw_at_bestc=praw_at_bestc.cpu().numpy(),
            praw_best=praw_best.cpu().numpy(),
            praw_bc=praw_bc.cpu().numpy(),
            top_u=top_u, top_pi=top_pi, top_z=top_zz, top_praw=top_praw,
            topz_u=topz_u, tops_u=tops_u,
            topraw_u=topraw_u, topraw_pi=topraw_pi,
            cand_u=np.array([u for u, _ in cand_l], dtype=np.int32),
            cand_c=np.array([c for _, c in cand_l], dtype=np.int32),
            cand_auc=np.array([aucs[(u, c)] for u, c in cand_l],
                              dtype=np.float32),
            c20=np.array(c20, dtype=np.int32),
        )
        # null (the long pole)
        nul = MS.null_max_stats(A, lab, keep, cnt_t, perms, batch=args.batch,
                                elig=elig, moments=mom)
        rep = {"arm": args.arm, "level": lv, "n_elig": int(elig.sum()),
               "U": U, "x_density_ctx": float(fire.mean()),
               "real": real, "null": nul,
               "secs": time.time() - t0}
        save_json(f"{OUT}/disc_{args.arm}_l{lv}.json", rep)
        print(f"[{args.arm} L{lv}] elig {int(elig.sum())}/{U} "
              f"dens {float(fire.mean()):.4f} {time.time()-t0:.0f}s")
        del A, M, Mall, pi, piraw, z, mom
        if DEV == "cuda":
            torch.cuda.empty_cache()
    print("total %.0fs" % (time.time() - t00))


# --------------------------------------------------------------- norms
def stage_norms(args):
    """Mean synapse-row L2 norm per unit at each level, over a discovery
    sub-sample -- the N2 matching statistic (row norm x firing rate)."""
    model, a, sd = load_arm(args.arm)
    eps = discovery_corpus()[:args.n]
    U = model.config.n_head * model.N
    acc = torch.zeros((model.config.n_layer, U), device=DEV)
    for ep in eps:
        ids = torch.tensor([V.enc(ep["toks"][:ep["ctx_len"]])], device=DEV)
        _, _, led = run_with_ledger(model, ids)
        st = CA.base_state(model, led, ids.shape[1])
        for lv in range(model.config.n_layer):
            acc[lv] += st.S[lv][0].norm(dim=-1).reshape(-1)
        del led, st
    acc /= len(eps)
    np.savez_compressed(f"{OUT}/rownorm_{args.arm}.npz",
                        rownorm=acc.cpu().numpy().astype(np.float32),
                        n=len(eps))
    print("rownorm saved", args.arm, acc.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--arm", default="i1")
    ap.add_argument("--levels", default="0,1,2,3,4,5")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--c0", type=int, default=0)
    ap.add_argument("--c1", type=int, default=20)
    ap.add_argument("--nep", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--nsae", type=int, default=400)
    ap.add_argument("--sae-steps", dest="sae_steps", type=int, default=3000)
    ap.add_argument("--nshuf-sae", dest="nshuf_sae", type=int, default=200)
    ap.add_argument("--sae-nep", dest="sae_nep", type=int, default=30)
    ap.add_argument("--sae-causal", dest="sae_causal", action="store_true")
    args = ap.parse_args()
    args.levels = [int(x) for x in args.levels.split(",") if x != ""]
    os.makedirs(OUT, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    fn = {"o3": stage_o3, "disc": stage_disc, "norms": stage_norms}
    if args.stage in fn:
        fn[args.stage](args)
    else:
        from p8e2 import run_causal
        run_causal.dispatch(args)


if __name__ == "__main__":
    main()
