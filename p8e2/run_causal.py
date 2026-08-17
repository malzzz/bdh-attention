"""8E.2 causal leg driver (§8 I1-I4, §9 N2/N3/N7, §10 ceilings) plus the
O4 level registration and the analysis/verdict pass.

Every condition is exact write algebra on a per-episode ledger and is
identity-gated at <= 1e-2 (R3's gate, §9 V-3).
"""

from __future__ import annotations

import json
import os
import random

import numpy as np
import torch

from p7.data import V
from p7.ledger import run_with_ledger, state_from_ledger
from p7.modeling import BDHState

import p8e2.causal as CA
from p8e2 import corpora as CO

OUT = "results/p8/8e2"
DEV = CA.DEV
M_CURVE = [1, 4, 16, 32, 128, 512]
M_BAR = 32
R_RAND = 20
E_SEED = 82000


# ------------------------------------------------------------------ O4
def stage_o4(args):
    """l* := argmax over l >= 1 of Ceiling_l from O2's K=4 level profile.

    Registered BEFORE any selectivity statistic is read (the profile is a
    different measurement -- p7/surgery.py, unmodified -- so the choice
    leaks nothing about where the CMUs are).
    """
    prof, base = {}, {}
    for arm in ("i1", "i2"):
        p = f"{OUT}/surgery_m128_{arm}_k4.json"
        r = json.load(open(p))["conditions"]
        base[arm] = r["noop"]["em"]
        prof[arm] = {l: r[f"del_fact_L{l}"]["em"] for l in range(6)}
    ceil = {l: float(np.mean([base[a] - prof[a][l] for a in prof]))
            for l in range(6)}
    cand = {l: v for l, v in ceil.items() if l >= 1}
    lstar = max(cand, key=lambda l: cand[l])
    rep = {"lstar": int(lstar),
           "ceiling_pooled": {str(k): v for k, v in ceil.items()},
           "ceiling_per_arm": {a: {str(l): base[a] - prof[a][l]
                                   for l in range(6)} for a in prof},
           "noop_em": base,
           "eligible_le_0.10": [l for l in cand if cand[l] >= 0.10],
           "rule": "argmax_{l>=1} Ceiling_l, pooled over the two subjects",
           "source": "p7/surgery.py --k 4 (unmodified), O2"}
    with open(f"{OUT}/o4_level.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


# -------------------------------------------------------------- causal
def _pick_v2(rng, key, ep):
    pool = [v for v in CO.POOLS["eval"][key] if v not in ep["vals"]]
    return rng.choice(pool) if pool else None


def stage_causal(args):
    from p8e2.run_8e2 import load_arm, OUT as _O
    model, a, sd = load_arm(args.arm)
    denom = model.config.norm == "denom"
    lstar = json.load(open(f"{OUT}/o4_level.json"))["lstar"]
    d = np.load(f"{OUT}/disc_{args.arm}_l{lstar}.npz")
    rn = np.load(f"{OUT}/rownorm_{args.arm}.npz")["rownorm"][lstar]
    fire, elig = d["fire"], d["elig"]
    bin_n, bin_f = CA.decile_bins(rn), CA.decile_bins(fire)
    N = model.N
    nep = args.nep

    for ci in range(args.c0, args.c1):
        key = CO.CONCEPTS20[ci]
        path = f"{OUT}/causal_{args.arm}_c{ci}.json"
        if os.path.exists(path) and not args.force:
            print("skip", path)
            continue
        sets = {m: d["top_u"][ci][:m].astype(np.int64) for m in M_CURVE}
        Ubar = sets[M_BAR]
        prng = random.Random(1000 + ci)
        rand_sets, relaxed = CA.matched_random_sets(
            Ubar, Ubar // N, Ubar % N, elig, bin_n, bin_f, R_RAND, N, prng)
        shuf_set = d["tops_u"][ci][:M_BAR].astype(np.int64)
        paper_set = d["topraw_u"][ci][:M_BAR].astype(np.int64)
        paper_perm = CA.within_head_perm(paper_set // N, ci * 131 + 5)
        perm_by_m = {m: CA.within_head_perm(sets[m] // N, ci * 97 + m)
                     for m in M_CURVE}

        rec: dict[str, list] = {}
        glog: dict[str, list] = {}

        def push(name, em, lg):
            rec.setdefault(name, []).append(int(em))
            glog.setdefault(name, []).append(float(lg))

        rng = random.Random(E_SEED + ci)
        used, dropped = 0, 0
        for _ in range(nep):
            ep = CO.build_episode(rng, 4, "eval", force_key=key)
            v1 = ep["answer"]
            v2 = _pick_v2(rng, key, ep)
            if v2 is None:
                continue
            ctx_len = ep["ctx_len"]
            ctx_t = ep["toks"][:ctx_len]
            probe_ids = V.enc(ep["toks"][ctx_len:])
            gold, gold2 = V.stoi[v1], V.stoi[v2]
            vp = ep["val_pos"][ep["probe_i"]]
            s, e = ep["spans"][ep["probe_i"]]
            fact_span = list(range(s, e))
            ctx_ids = V.enc(ctx_t)
            full = torch.tensor([ctx_ids + probe_ids], device=DEV)
            lg_ref = model(full)[0][0, -1].float()
            ct = torch.tensor([ctx_ids], device=DEV)
            _, _, led = run_with_ledger(model, ct)
            st = CA.base_state(model, led, ctx_len)
            lg0 = CA.probe_read(model, st, probe_ids, ctx_len)
            ref = float(lg_ref[gold])
            # R3's gate, verbatim from p7/surgery.py:113
            if abs(float(lg0[gold]) - ref) > max(1e-3 * abs(ref), 1e-2):
                dropped += 1
                del led, st
                continue
            dtoks = list(ctx_t)
            dtoks[vp] = v2
            _, _, ledd = run_with_ledger(
                model, torch.tensor([V.enc(dtoks)], device=DEV))
            std = CA.base_state(model, ledd, ctx_len)
            used += 1

            def sc(name, state, g=gold, **kw):
                lg = CA.probe_read(model, state, probe_ids, ctx_len, **kw)
                push(name, int(lg.argmax()) == g, float(lg[g]))
                return lg

            sc("noop", st)
            push("noop_v2", int(lg0.argmax()) == gold2, float(lg0[gold2]))
            # Ceiling: delete the probed fact's whole write set
            dS, dz = CA.write_delta(led, lstar, fact_span)
            sc("delfact_l", CA.with_write_edit(st, lstar, dS_sub=dS,
                                               dz_sub=dz, denom=denom))
            keep_ids = [t for t in range(ctx_len) if t not in set(fact_span)]
            stf = BDHState(model.config.n_layer)
            for lv in range(model.config.n_layer):
                S, z = state_from_ledger(led, lv, keep_ids)
                stf.S[lv] = S.unsqueeze(0)
                stf.z[lv] = z.unsqueeze(0) if denom else None
            sc("delfact_all", stf)
            del stf
            # Transplant_{l*}: donor's whole fact write set at l*
            dSd, dzd = CA.write_delta(ledd, lstar, fact_span)
            sc("tp_full", CA.with_write_edit(st, lstar, dS_sub=dS, dz_sub=dz,
                                             dS_add=dSd, dz_add=dzd,
                                             denom=denom), g=gold2)
            # m-curve: N3 control, I1 ablation, I3 targeted transplant
            for m in M_CURVE:
                uu = sets[m]
                hh, nn = uu // N, uu % N
                sc(f"ctrl_m{m}", CA.with_rows(st, lstar, hh, nn, "perm",
                                              perm_idx=perm_by_m[m],
                                              denom=denom))
                sc(f"abl_m{m}", CA.with_rows(st, lstar, hh, nn, "zero",
                                             denom=denom))
                sc(f"tp_m{m}", CA.with_rows(st, lstar, hh, nn, "donor",
                                            donor=std, denom=denom), g=gold2)
            uu = Ubar
            hh, nn = uu // N, uu % N
            # I2 read-path ablation, I4 activation clamp on the steered read
            sc("abl_read", st, q_zero=(torch.as_tensor(hh, device=DEV),
                                       torch.as_tensor(nn, device=DEV)),
               q_level=lstar)
            sc("tp_clamp", CA.with_rows(st, lstar, hh, nn, "donor",
                                        donor=std, denom=denom), g=gold2,
               q_zero=(torch.as_tensor(hh, device=DEV),
                       torch.as_tensor(nn, device=DEV)),
               q_level=lstar, q_scale=4.0)
            # N2 matched-random
            for j, rs in enumerate(rand_sets):
                ru = np.asarray(rs, dtype=np.int64)
                sc(f"rand{j}", CA.with_rows(st, lstar, ru // N, ru % N,
                                            "zero", denom=denom))
            # N7 shuffled-feature harvest
            sc("shuf_abl", CA.with_rows(st, lstar, shuf_set // N,
                                        shuf_set % N, "zero", denom=denom))
            # C3 paper-method lane: the SAME intervention on the units the
            # uncontrolled method would report (raw purity, no null, no
            # eligibility filter)
            sc("paper_ctrl", CA.with_rows(st, lstar, paper_set // N,
                                          paper_set % N, "perm",
                                          perm_idx=paper_perm, denom=denom))
            sc("paper_abl", CA.with_rows(st, lstar, paper_set // N,
                                         paper_set % N, "zero", denom=denom))
            # M4 specificity: ablate the unit set of an ABSENT concept
            other = [i for i in range(20)
                     if CO.CONCEPTS20[i] not in ep["keys"]]
            oi = rng.choice(other)
            ou = d["top_u"][oi][:M_BAR].astype(np.int64)
            op = CA.within_head_perm(ou // N, oi * 31 + 7)
            sc("absent_ctrl", CA.with_rows(st, lstar, ou // N, ou % N,
                                           "perm", perm_idx=op, denom=denom))
            sc("absent_abl", CA.with_rows(st, lstar, ou // N, ou % N,
                                          "zero", denom=denom))
            del led, ledd, st, std
        rep = {"arm": args.arm, "concept": key, "ci": ci, "lstar": lstar,
               "n_used": used, "n_dropped_identity": dropped,
               "m_curve": M_CURVE, "m_bar": M_BAR,
               "matched_random_relaxed": relaxed,
               "unit_sets": {str(m): sets[m].tolist() for m in M_CURVE},
               "shuf_set": shuf_set.tolist(),
               "paper_set": paper_set.tolist(),
               "em": {k: v for k, v in rec.items()},
               "gold_logit": {k: float(np.mean(v)) for k, v in glog.items()}}
        with open(path, "w") as f:
            json.dump(rep, f)
        em = {k: round(float(np.mean(v)), 3) for k, v in rec.items()
              if k in ("noop", "delfact_l", "delfact_all", "ctrl_m32",
                       "abl_m32", "tp_m32", "tp_full", "noop_v2")}
        print(f"[{args.arm} {key}] n={used} drop={dropped} {em}")


def dispatch(args):
    if args.stage == "o4":
        stage_o4(args)
    elif args.stage == "causal":
        stage_causal(args)
    elif args.stage == "sae":
        from p8e2.run_sae import stage_sae
        stage_sae(args)
    else:
        raise SystemExit(f"unknown stage {args.stage}")
