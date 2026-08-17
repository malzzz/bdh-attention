"""8E.2 correction-pass drivers (2026-08-16, after the battery ran).

  python p8e2/run_power.py power  --arm i1 --c0 0 --c1 4 --nep 25
  python p8e2/run_power.py n3reg  --arm i1 --c0 0 --c1 4 --nep 100
  python p8e2/run_power.py randsets                 # CPU, no lock

Three unregistered lanes, each labelled as such in the record:

  power    P1 positive control for `causal.with_rows('zero')` + P2 the
           oracle reachability curve (p8e2/power.py).
  n3reg    the N3 depth-preserving control AS PRE-REGISTERED (rows
           permuted across addresses within the (level, head), not within
           the selected set), re-run on the same episodes so the
           divergence can be priced.
  randsets backfills the N2 matched-random unit sets into the committed
           causal JSONs by regenerating them from the committed code's own
           RNG; refuses to write unless the regenerated `relaxed` count
           reproduces the committed one exactly.

Every episode stream here replays the causal leg's own RNG consumption
(`random.Random(82000 + ci)`, build_episode -> _pick_v2 -> ... ->
choice(other)), so these lanes score the SAME episodes as the committed
causal leg, not a fresh draw.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from p7.data import V
from p7.ledger import run_with_ledger

import p8e2.causal as CA
import p8e2.power as PW
from p8e2 import corpora as CO
from p8e2.run_causal import _pick_v2, M_CURVE, M_BAR, E_SEED, R_RAND

OUT = "results/p8/8e2"
DEV = CA.DEV

# P2 grid: runs to the WHOLE level (8 heads x 4096 = 32768 addresses), so
# the curve is measured up to saturation instead of stopping at the bar's
# set size.
M_POWER = [1, 4, 16, 32, 128, 512, 2048, 8192, 16384, 32768]


def _load_lstar():
    return json.load(open(f"{OUT}/o4_level.json"))["lstar"]


def _save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=float)
    os.replace(tmp, path)


# ------------------------------------------------------------ P1 + P2
def stage_power(args):
    from p8e2.run_8e2 import load_arm
    model, a, sd = load_arm(args.arm)
    denom = model.config.norm == "denom"
    lstar = _load_lstar()
    N, H = model.N, model.config.n_head
    ms = [m for m in M_POWER if m <= N * H]
    assert ms[-1] == N * H, "the grid must reach the whole level"

    for ci in range(args.c0, args.c1):
        key = CO.CONCEPTS20[ci]
        path = f"{OUT}/power_{args.arm}_c{ci}.json"
        if os.path.exists(path) and not args.force:
            print("skip", path)
            continue
        rec: dict[str, list] = {}
        sh: dict[str, list] = {}

        def push(name, v):
            rec.setdefault(name, []).append(int(v))

        def pushf(name, v):
            sh.setdefault(name, []).append(float(v))

        rng = random.Random(E_SEED + ci)
        used, dropped = 0, 0
        for _ in range(args.nep):
            ep = CO.build_episode(rng, 4, "eval", force_key=key)
            v2 = _pick_v2(rng, key, ep)
            if v2 is None:
                continue
            ctx_len = ep["ctx_len"]
            ctx_t = ep["toks"][:ctx_len]
            ctx_ids = V.enc(ctx_t)
            probe_ids = V.enc(ep["toks"][ctx_len:])
            gold, gold2 = V.stoi[ep["answer"]], V.stoi[v2]
            s, e = ep["spans"][ep["probe_i"]]
            fact_span = list(range(s, e))
            vp = ep["val_pos"][ep["probe_i"]]
            lg_ref = model(torch.tensor([ctx_ids + probe_ids],
                                       device=DEV))[0][0, -1].float()
            _, _, led = run_with_ledger(
                model, torch.tensor([ctx_ids], device=DEV))
            st = CA.base_state(model, led, ctx_len)
            lg0, q = CA.probe_read(model, st, probe_ids, ctx_len,
                                   capture_level=lstar)
            ref = float(lg_ref[gold])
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

            def sc(name, state, g=gold):
                lg = CA.probe_read(model, state, probe_ids, ctx_len)
                push(name, int(lg.argmax()) == g)

            push("noop", int(lg0.argmax()) == gold)
            dS, dz = CA.write_delta(led, lstar, fact_span)
            dSd, dzd = CA.write_delta(ledd, lstar, fact_span)
            sc("delfact_l", CA.with_write_edit(st, lstar, dS_sub=dS,
                                               dz_sub=dz, denom=denom))
            sc("tp_full", CA.with_write_edit(st, lstar, dS_sub=dS, dz_sub=dz,
                                             dS_add=dSd, dz_add=dzd,
                                             denom=denom), g=gold2)
            # --- P2a: oracle on the PROBED FACT's own read contribution
            contrib = PW.fact_contrib(q, dS)
            of = torch.argsort(PW.fact_oracle_scores(contrib),
                               descending=True)
            pushf("fact_share_all",
                  float(contrib.sum(dim=1).norm()
                        / torch.einsum("hn,hnd->hd", q, st.S[lstar][0]).norm()))
            for m in ms:
                hh, nn = of[:m] // N, of[:m] % N
                pushf(f"fact_cap_m{m}", PW.captured_share(contrib, hh, nn))
                sc(f"fact_abl_m{m}",
                   CA.with_rows(st, lstar, hh, nn, "zero", denom=denom))
                sc(f"fact_tp_m{m}",
                   CA.with_rows(st, lstar, hh, nn, "donor", donor=std,
                                denom=denom), g=gold2)
            # --- P2b / P1: oracle on the level's TOTAL state read.  The
            # m = N*H end of this curve IS the positive control for
            # with_rows('zero'): the whole level zeroed must move EM.
            orr = torch.argsort(PW.read_oracle_scores(q, st.S[lstar][0]),
                                descending=True)
            for m in ms:
                hh, nn = orr[:m] // N, orr[:m] % N
                pushf(f"read_rem_m{m}",
                      PW.removed_read_share(q, st.S[lstar][0], hh, nn))
                sc(f"read_abl_m{m}",
                   CA.with_rows(st, lstar, hh, nn, "zero", denom=denom))
            other = [i for i in range(20)
                     if CO.CONCEPTS20[i] not in ep["keys"]]
            rng.choice(other)          # keep the causal leg's RNG stream
            del led, ledd, st, std
        rep = {"arm": args.arm, "concept": key, "ci": ci, "lstar": lstar,
               "n_used": used, "n_dropped_identity": dropped,
               "m_grid": ms, "n_addr_level": N * H,
               "lane": "unregistered power/reachability (correction pass)",
               "em": rec, "shares": sh}
        _save(path, rep)
        pc = [m for m in ms
              if np.mean(rec[f"read_abl_m{m}"]) < np.mean(rec["noop"]) - 1e-9]
        print(f"[power {args.arm} {key}] n={used} drop={dropped} "
              f"noop={np.mean(rec['noop']):.3f} "
              f"delfact={np.mean(rec['delfact_l']):.3f} "
              f"first-m-that-moves-EM={pc[0] if pc else None}")


# ------------------------------------------------------------- N3 as
def stage_n3reg(args):
    from p8e2.run_8e2 import load_arm
    model, a, sd = load_arm(args.arm)
    denom = model.config.norm == "denom"
    lstar = _load_lstar()
    d = np.load(f"{OUT}/disc_{args.arm}_l{lstar}.npz")
    N = model.N

    for ci in range(args.c0, args.c1):
        key = CO.CONCEPTS20[ci]
        path = f"{OUT}/n3reg_{args.arm}_c{ci}.json"
        if os.path.exists(path) and not args.force:
            print("skip", path)
            continue
        sets = {m: d["top_u"][ci][:m].astype(np.int64) for m in M_CURVE}
        # the committed within-set permutation, replayed with the battery's
        # own seed, so the two controls are scored on identical episodes
        perm_by_m = {m: CA.within_head_perm(sets[m] // N, ci * 97 + m)
                     for m in M_CURVE}
        swap_by_m = {m: CA.cross_addr_swap(sets[m] // N, sets[m] % N, N,
                                           ci * 97 + m)
                     for m in M_CURVE}
        rec: dict[str, list] = {}

        def push(name, v):
            rec.setdefault(name, []).append(int(v))

        rng = random.Random(E_SEED + ci)
        used, dropped = 0, 0
        for _ in range(args.nep):
            ep = CO.build_episode(rng, 4, "eval", force_key=key)
            v2 = _pick_v2(rng, key, ep)
            if v2 is None:
                continue
            ctx_len = ep["ctx_len"]
            ctx_ids = V.enc(ep["toks"][:ctx_len])
            probe_ids = V.enc(ep["toks"][ctx_len:])
            gold = V.stoi[ep["answer"]]
            lg_ref = model(torch.tensor([ctx_ids + probe_ids],
                                       device=DEV))[0][0, -1].float()
            _, _, led = run_with_ledger(
                model, torch.tensor([ctx_ids], device=DEV))
            st = CA.base_state(model, led, ctx_len)
            lg0 = CA.probe_read(model, st, probe_ids, ctx_len)
            ref = float(lg_ref[gold])
            if abs(float(lg0[gold]) - ref) > max(1e-3 * abs(ref), 1e-2):
                dropped += 1
                del led, st
                continue
            used += 1
            push("noop", int(lg0.argmax()) == gold)

            def sc(name, state):
                lg = CA.probe_read(model, state, probe_ids, ctx_len)
                push(name, int(lg.argmax()) == gold)

            for m in M_CURVE:
                uu = sets[m]
                hh, nn = uu // N, uu % N
                sc(f"ctrl_m{m}", CA.with_rows(st, lstar, hh, nn, "perm",
                                              perm_idx=perm_by_m[m],
                                              denom=denom))
                dn = np.asarray(swap_by_m[m], dtype=np.int64)
                sc(f"ctrlreg_m{m}", CA.with_row_swap(st, lstar, hh, nn,
                                                     hh, dn, denom=denom))
                sc(f"abl_m{m}", CA.with_rows(st, lstar, hh, nn, "zero",
                                             denom=denom))
            other = [i for i in range(20)
                     if CO.CONCEPTS20[i] not in ep["keys"]]
            rng.choice(other)
            del led, st
        rep = {"arm": args.arm, "concept": key, "ci": ci, "lstar": lstar,
               "n_used": used, "n_dropped_identity": dropped,
               "m_curve": M_CURVE,
               "lane": "N3 as pre-registered (correction pass)",
               "swap_sets": {str(m): swap_by_m[m] for m in M_CURVE},
               "em": rec}
        _save(path, rep)
        print(f"[n3reg {args.arm} {key}] n={used} drop={dropped} "
              + " ".join(f"m{m}: ctrl {np.mean(rec[f'ctrl_m{m}']):.3f} "
                         f"ctrlreg {np.mean(rec[f'ctrlreg_m{m}']):.3f} "
                         f"abl {np.mean(rec[f'abl_m{m}']):.3f}"
                         for m in (M_BAR,)))


# ----------------------------------------------------- N2 set backfill
def stage_randsets(args):
    """Regenerate the N2 matched-random sets from the committed code's RNG
    and write them into the committed causal JSONs.  The regeneration is
    checked against the committed `matched_random_relaxed` scalar, which is
    a function of the whole RNG stream; a mismatch aborts."""
    from p8e2.run_8e2 import ARMS
    lstar = _load_lstar()
    for arm in args.arms.split(","):
        d = np.load(f"{OUT}/disc_{arm}_l{lstar}.npz")
        rn = np.load(f"{OUT}/rownorm_{arm}.npz")["rownorm"][lstar]
        fire, elig = d["fire"], d["elig"]
        bin_n, bin_f = CA.decile_bins(rn), CA.decile_bins(fire)
        # N (addresses per head) is a property of the checkpoint's config,
        # read from the checkpoint itself rather than assumed.
        c = torch.load(ARMS[arm] if arm != "untr" else ARMS["i1"],
                       map_location="cpu", weights_only=False)["cfg"]
        N = c["mlp_internal_dim_multiplier"] * c["n_embd"] // c["n_head"]
        for ci in range(20):
            p = f"{OUT}/causal_{arm}_c{ci}.json"
            rep = json.load(open(p))
            Ubar = np.asarray(rep["unit_sets"][str(M_BAR)], dtype=np.int64)
            prng = random.Random(1000 + ci)
            sets, relaxed = CA.matched_random_sets(
                Ubar, Ubar // N, Ubar % N, elig, bin_n, bin_f, R_RAND, N,
                prng)
            if relaxed != rep["matched_random_relaxed"]:
                raise SystemExit(
                    f"{p}: regenerated relaxed={relaxed} != committed "
                    f"{rep['matched_random_relaxed']} -- NOT written")
            rep["rand_sets"] = [list(map(int, s)) for s in sets]
            rep["rand_sets_provenance"] = (
                "regenerated 2026-08-16 by p8e2/run_power.py randsets from "
                "random.Random(1000+ci) + causal.matched_random_sets, the "
                "same call the run made; validated against the committed "
                "matched_random_relaxed scalar")
            _save(p, rep)
        print(f"[randsets {arm}] 20 concepts backfilled, relaxed matched")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["power", "n3reg", "randsets"])
    ap.add_argument("--arm", default="i1")
    ap.add_argument("--arms", default="i1,i2,s0")
    ap.add_argument("--c0", type=int, default=0)
    ap.add_argument("--c1", type=int, default=20)
    ap.add_argument("--nep", type=int, default=25)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.stage == "power":
        stage_power(args)
    elif args.stage == "n3reg":
        stage_n3reg(args)
    else:
        stage_randsets(args)


if __name__ == "__main__":
    main()
