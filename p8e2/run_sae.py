"""8E.2 WriteSAE stage (C2, prereg §7.4) with its N6 controls.

Headline operating point fixed in the prereg: M = 2N = 8192, k = 16, one
SAE per head at l*.  Feature selectivity goes through the SAME purity /
max-statistic-null machinery as the native address basis, so the two
bases are scored against an identically-constructed budget.
"""

from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch

from p7.data import V
from p7.ledger import run_with_ledger
from p7.modeling import rope as rope_fn

import p8e2.causal as CA
import p8e2.monosem as MS
import p8e2.writesae as WS
from p8e2 import corpora as CO

OUT = "results/p8/8e2"
DEV = CA.DEV
M_FEAT, K_TOP = 8192, 16
M_BAR = 32


def stage_sae(args):
    from p8e2.run_8e2 import load_arm, discovery_corpus, FIRE_MIN, N_SHUF
    t0 = time.time()
    model, a, sd = load_arm(args.arm)
    denom = model.config.norm == "denom"
    lstar = json.load(open(f"{OUT}/o4_level.json"))["lstar"]
    N, nh = model.N, model.config.n_head
    eps = discovery_corpus()[:args.nsae]
    lab, keep, ids, epid = MS.corpus_arrays(eps)
    nctx = int(keep.sum())
    A = MS.collect_level(model, ids, lstar)
    saes, rec_err, logs = [], [], []
    for h in range(nh):
        lg = []
        s, err = WS.train_sae(A[:, h * N:(h + 1) * N], M_FEAT, K_TOP,
                              steps=args.sae_steps, seed=100 + h, log=lg)
        saes.append(s)
        rec_err.append(err)
        logs.append(lg)
        print(f"  SAE head {h}: fvu {err:.4f}")
    Af = WS.encode_corpus(saes, A, N)
    del A
    if DEV == "cuda":
        torch.cuda.empty_cache()

    cnt = MS.concept_counts(lab, keep)
    cnt_t = torch.from_numpy(cnt).to(DEV).float()
    fire = torch.zeros(Af.shape[1])
    for s in range(0, Af.shape[0], 8192):
        e = min(Af.shape[0], s + 8192)
        aa = Af[s:e].to(DEV)
        kk = torch.from_numpy(keep[s:e]).to(DEV).unsqueeze(1)
        fire += ((aa > 0) & kk).sum(0).float().cpu()
        del aa
    fire /= nctx
    elig = (fire >= FIRE_MIN).to(DEV)
    mom = MS.family_moments(Af, lab, keep)
    M = MS.mass_matrix(Af, lab, keep)
    pi = MS.balanced_purity(M, cnt_t)
    z = MS.zstat(M, cnt_t, *mom)
    perms = MS.make_perms(nctx, args.nshuf_sae, seed=8122)
    nul = MS.null_max_stats(Af, lab, keep, cnt_t, perms, batch=args.batch,
                            elig=elig, moments=mom)
    c20 = [CO.OFF["KEY"] + CO.KEY_IDX[k] for k in CO.CONCEPTS20]
    eidx = torch.nonzero(elig).squeeze(1)
    top = np.zeros((20, M_BAR), dtype=np.int64)
    for i, c in enumerate(c20):
        v = pi[c][eidx]
        top[i] = eidx[torch.topk(v, M_BAR).indices].cpu().numpy()
    rep = {"arm": args.arm, "level": lstar, "M": M_FEAT, "k": K_TOP,
           "n_ep": len(eps), "T": int(lab.shape[0]), "U_sae": int(Af.shape[1]),
           "n_shuf": args.nshuf_sae, "fvu_per_head": rec_err,
           "train_log": logs,
           "n_elig": int(elig.sum()),
           "feature_density_ctx": float(fire.mean()),
           "real": {"pi_all": MS.family_maxima(pi),
                    "pi_elig": MS.family_maxima(pi, elig),
                    "z_all": MS.family_maxima(z),
                    "z_elig": MS.family_maxima(z, elig)},
           "null": nul, "secs": time.time() - t0}
    with open(f"{OUT}/sae_{args.arm}.json", "w") as f:
        json.dump(rep, f, default=float)
    np.savez_compressed(f"{OUT}/sae_{args.arm}_sets.npz", top=top,
                        fire=fire.numpy())
    torch.save({f"h{h}": saes[h].state_dict() for h in range(nh)},
               f"{OUT}/sae_{args.arm}.ptw")
    print(f"[SAE {args.arm}] elig {int(elig.sum())}/{Af.shape[1]} "
          f"{time.time()-t0:.0f}s")
    del Af
    if DEV == "cuda":
        torch.cuda.empty_cache()
    if args.sae_causal:
        sae_causal(args, model, saes, top, lstar, denom, N)


def sae_causal(args, model, saes, top, lstar, denom, N):
    """I1 on SAE features: subtract each feature's exact write
    contribution at l*, against a mass-matched scrambled control."""
    out = {}
    rng0 = np.random.default_rng(4242)
    for ci in range(20):
        key = CO.CONCEPTS20[ci]
        feats = [int(x) for x in top[ci]]
        rnd = [int(x) for x in rng0.integers(0, saes[0].W_dec.shape[0]
                                             * len(saes), M_BAR)]
        rng = random.Random(82000 + ci)
        rec = {}
        for _ in range(args.sae_nep):
            ep = CO.build_episode(rng, 4, "eval", force_key=key)
            ctx_len = ep["ctx_len"]
            ctx_ids = V.enc(ep["toks"][:ctx_len])
            probe_ids = V.enc(ep["toks"][ctx_len:])
            gold = V.stoi[ep["answer"]]
            ct = torch.tensor([ctx_ids], device=DEV)
            _, _, led = run_with_ledger(model, ct)
            st = CA.base_state(model, led, ctx_len)
            xs = MS.level_sparse(model, ct, lstar)
            r_ph = (torch.arange(0, ctx_len, device=DEV).view(1, 1, -1, 1)
                    .to(model.freqs.dtype) * model.freqs)
            Vs = led["V"][lstar]
            assert not denom, "SAE causal leg is raw-norm only"
            for nm, fs in (("sae_abl", feats), ("sae_rand", rnd)):
                dS = WS.sae_write_delta(saes, xs, fs, r_ph, Vs, N,
                                        rope=model.config.rope)
                stx = CA.with_write_edit(st, lstar, dS_sub=dS, denom=False)
                lg = CA.probe_read(model, stx, probe_ids, ctx_len)
                rec.setdefault(nm, []).append(int(int(lg.argmax()) == gold))
            lg0 = CA.probe_read(model, st, probe_ids, ctx_len)
            rec.setdefault("sae_noop", []).append(int(int(lg0.argmax())
                                                      == gold))
            del led, st, xs
        out[key] = {k: float(np.mean(v)) for k, v in rec.items()}
        print(f"  [SAE causal {key}] {out[key]}")
    with open(f"{OUT}/sae_causal_{args.arm}.json", "w") as f:
        json.dump(out, f, indent=1)
