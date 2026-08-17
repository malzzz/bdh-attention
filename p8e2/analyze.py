"""8E.2 analysis: N4 thresholds, M1-M8, the gates, and the reading-order
verdict (prereg §11, §12).  Pure post-processing of results/p8/8e2/*.

  python p8e2/analyze.py            -> results/p8/8e2/verdict.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p8e2 import corpora as CO
from p8e2.causal import wilson, boot_concept

OUT = "results/p8/8e2"
LEVELS = list(range(6))
LANES = ["pi_all", "pi_elig", "z_all", "z_elig"]
FAMS = [f[0] for f in CO.FAMILIES]
N_FAM = len(FAMS)
AUC_MIN = 0.90
M_BAR = 32
M_CURVE = [1, 4, 16, 32, 128, 512]


def _disc_json(arm, lv):
    return json.load(open(f"{OUT}/disc_{arm}_l{lv}.json"))


def thresholds(arm):
    """N4: 95th percentile of the max statistic over the WHOLE budget
    (max over levels, per shuffle).  Per-family thresholds and their
    Bonferroni-over-families version are reported alongside."""
    lvs = [lv for lv in LEVELS
           if os.path.exists(f"{OUT}/disc_{arm}_l{lv}.json")]
    js = {lv: _disc_json(arm, lv) for lv in lvs}
    out = {"levels_present": lvs}
    for lane in LANES:
        recs = [js[lv]["null"][lane] for lv in lvs]
        if not recs[0]:
            continue
        n = len(recs[0])
        gmax = np.array([max(r[s]["_global"] for r in recs) for s in range(n)])
        fam = {f: np.array([max(r[s][f] for r in recs) for s in range(n)])
               for f in FAMS}
        out[lane] = {
            "n_shuf": n,
            "global_p95": float(np.quantile(gmax, 0.95)),
            "global_max": float(gmax.max()),
            "global_median": float(np.median(gmax)),
            "perm0_global": float(gmax[0]),
            "family_p95": {f: float(np.quantile(v, 0.95))
                           for f, v in fam.items()},
            "family_bonf": {f: float(np.quantile(v, 1 - 0.05 / N_FAM))
                            for f, v in fam.items()},
            "family_perm0": {f: float(v[0]) for f, v in fam.items()},
        }
    real = {lv: js[lv]["real"] for lv in lvs}
    return out, real, js


def m1_m2(arm, thr):
    """M1 (units clearing the N4 threshold, l>=1) and M2 (not token
    identity).  A unit counts as a CMU only under the full §6.4
    definition: pi_ctx over threshold AND AUC >= 0.90 AND fire >= 1%."""
    res = {}
    for lane, stat, use_elig in (("pi_all", "pi", False),
                                 ("pi_elig", "pi", True),
                                 ("z_all", "z", False),
                                 ("z_elig", "z", True)):
        if lane not in thr:
            continue
        t = thr[lane]["global_p95"]
        tf = thr[lane]["family_bonf"]
        per_level, tot, concepts, cmus_all = {}, 0, set(), []
        for lv in LEVELS:
            if not os.path.exists(f"{OUT}/disc_{arm}_l{lv}.npz"):
                continue
            d = np.load(f"{OUT}/disc_{arm}_l{lv}.npz")
            bp = d["best_pi"] if stat == "pi" else d["best_z"]
            bc = d["best_c"] if stat == "pi" else d["best_zc"]
            el = d["elig"].astype(bool)
            auc = {(int(u), int(c)): float(a) for u, c, a
                   in zip(d["cand_u"], d["cand_c"], d["cand_auc"])}
            praw = d["praw_at_bestc"]
            m = bp > t
            if use_elig:
                m &= el
            # family-Bonferroni lane
            fam_of = np.zeros_like(bc)
            thr_vec = np.zeros(bp.shape, dtype=np.float64)
            for fi, (fname, o, k, _dd) in enumerate(_famspec()):
                inb = (bc >= o) & (bc < o + k)
                fam_of[inb] = fi
                thr_vec[inb] = tf[fname]
            mfam = bp > thr_vec
            if use_elig:
                mfam &= el
            us = np.nonzero(m)[0]
            covered = sum(1 for u in us if (int(u), int(bc[u])) in auc)
            cm = [int(u) for u in us
                  if auc.get((int(u), int(bc[u])), -1.0) >= AUC_MIN]
            cs = {int(bc[u]) for u in cm}
            per_level[lv] = {
                "n_over_threshold": int(m.sum()),
                "n_over_threshold_familyBonf": int(mfam.sum()),
                "auc_coverage": [covered, int(m.sum())],
                "n_cmu": len(cm), "n_concepts": len(cs),
                "families": _fam_hist(bc[cm]) if cm else {},
                "m2_pi_ctx_ge_half_pi_raw": (
                    float(np.mean([bp[u] >= 0.5 * praw[u] for u in cm]))
                    if cm else float("nan")),
            }
            if lv >= 1:
                tot += len(cm)
                concepts |= cs
                cmus_all += cm
            del d
        res[lane] = {"threshold": t, "per_level": per_level,
                     "M1_units_l_ge_1": tot,
                     "M1_concepts_l_ge_1": len(concepts),
                     "M1_pass": bool(tot >= 20 and len(concepts) >= 5)}
    return res


def _famspec():
    o = 0
    out = []
    for n, k in CO.FAMILIES:
        out.append((n, o, k, None))
        o += k
    return out


def _fam_hist(cs):
    h = {}
    for c in cs:
        for name, o, k, _ in _famspec():
            if o <= c < o + k:
                h[name] = h.get(name, 0) + 1
    return h


# --------------------------------------------------------------- causal
def load_causal(arm):
    per = {}
    for ci in range(20):
        p = f"{OUT}/causal_{arm}_c{ci}.json"
        if os.path.exists(p):
            per[CO.CONCEPTS20[ci]] = json.load(open(p))
    return per


def _m(rec, k):
    return float(np.mean(rec["em"][k])) if k in rec["em"] else float("nan")


def causal_stats(arm):
    per = load_causal(arm)
    if not per:
        return None
    ks = list(per.keys())
    n_used = {k: per[k]["n_used"] for k in ks}
    drop = sum(per[k]["n_dropped_identity"] for k in ks)
    cond = {}
    for k in ks:
        for c in per[k]["em"]:
            cond.setdefault(c, {})[k] = float(np.mean(per[k]["em"][c]))
    out = {"arm": arm, "n_concepts": len(ks), "n_used_total": sum(
        n_used.values()), "n_dropped_identity": drop,
        "per_condition_mean": {c: float(np.mean(list(v.values())))
                               for c, v in cond.items()},
        "per_concept": cond}

    def diff(a, b):
        return {k: cond[a][k] - cond[b][k] for k in ks}

    def pooled(dic):
        return float(np.mean([dic[k] for k in ks]))

    def ci(dic):
        return boot_concept({k: [dic[k]] for k in ks},
                            lambda vs: float(np.mean([v[0] for v in vs])))

    delta = diff(f"ctrl_m{M_BAR}", f"abl_m{M_BAR}")
    ceil = diff(f"ctrl_m{M_BAR}", "delfact_l")
    ceil_all = diff(f"ctrl_m{M_BAR}", "delfact_all")
    rand_d = {j: diff(f"ctrl_m{M_BAR}", f"rand{j}") for j in range(20)
              if f"rand{j}" in cond}
    rand_mean = {k: float(np.mean([rand_d[j][k] for j in rand_d]))
                 for k in ks}
    shuf_d = diff(f"ctrl_m{M_BAR}", "shuf_abl")
    paper_d = diff("paper_ctrl", "paper_abl")
    absent_d = {k: cond["absent_ctrl"][k] - cond["absent_abl"][k] for k in ks}
    read_d = diff(f"ctrl_m{M_BAR}", "abl_read")

    r_pt, r_lo, r_hi = boot_concept(
        {k: [delta[k], ceil[k]] for k in ks},
        lambda vs: (float(np.mean([v[0] for v in vs]))
                    / max(float(np.mean([v[1] for v in vs])), 1e-9)))
    out["M3"] = {"delta_targeted": pooled(delta), "delta_ci": ci(delta),
                 "ceiling_lstar": pooled(ceil), "ceiling_ci": ci(ceil),
                 "ceiling_all_levels": pooled(ceil_all),
                 "ratio": r_pt, "ratio_ci": [r_lo, r_hi],
                 "pass": bool(r_pt >= 0.50 and r_lo > 0.25),
                 "ceiling_ge_0.10": bool(pooled(ceil) >= 0.10)}
    a_pt, a_lo, a_hi = ci(absent_d)
    out["M4"] = {"delta_absent": a_pt, "ci": [a_lo, a_hi],
                 "pass": bool(abs(a_pt) <= 0.05 and max(abs(a_lo), abs(a_hi))
                              < 0.10)}
    d_rand_pool = [float(np.mean([rand_d[j][k] for k in ks])) for j in rand_d]
    gap = {k: delta[k] - rand_mean[k] for k in ks}
    g_pt, g_lo, g_hi = ci(gap)
    out["M5"] = {"delta_random_mean": pooled(rand_mean),
                 "gap": g_pt, "gap_ci": [g_lo, g_hi],
                 "random_draw_pooled": d_rand_pool,
                 "random_p95": float(np.quantile(d_rand_pool, 0.95))
                 if d_rand_pool else float("nan"),
                 "pass": bool(g_pt >= 0.10 and pooled(delta)
                              > float(np.quantile(d_rand_pool, 0.95)))
                 if d_rand_pool else False}
    s_pt, s_lo, s_hi = ci(shuf_d)
    out["M6"] = {"delta_shuffled_feature": s_pt, "ci": [s_lo, s_hi],
                 "pass_delta": bool(s_pt <= 0.05)}
    flip = cond[f"tp_m{M_BAR}"]
    tpf = cond["tp_full"]
    don = cond["noop_v2"]
    f_pt, f_lo, f_hi = ci(flip)
    out["M7"] = {"flip_rate": pooled(flip), "flip_ci": [f_lo, f_hi],
                 "transplant_lstar": pooled(tpf),
                 "donor_only": pooled(don),
                 "clamp_flip": pooled(cond["tp_clamp"]),
                 "pass": bool(pooled(flip) >= 0.20
                              and pooled(flip) >= 0.25 * pooled(tpf)
                              and f_lo > 0.05 and pooled(don) <= 0.02)}
    out["I2_read_ablation"] = pooled(read_d)
    out["C3_paper_lane_delta"] = pooled(paper_d)
    out["m_curve"] = {str(m): {"ctrl": pooled(cond[f"ctrl_m{m}"]),
                               "abl": pooled(cond[f"abl_m{m}"]),
                               "delta": pooled(diff(f"ctrl_m{m}",
                                                    f"abl_m{m}")),
                               "flip": pooled(cond[f"tp_m{m}"])}
                      for m in M_CURVE if f"abl_m{m}" in cond}
    out["STRONG"] = {
        "ratio_ge_0.80": bool(out["M3"]["ratio"] >= 0.80),
        "flip_m8_ge_half_transplant": None}
    return out


def paper_lane(arm):
    """C3: what the paper's own uncontrolled method reports -- top raw
    purity, no null, no eligibility filter, no intervention."""
    out = {}
    for lv in LEVELS:
        p = f"{OUT}/disc_{arm}_l{lv}.npz"
        if not os.path.exists(p):
            continue
        d = np.load(p)
        pb, bc = d["praw_best"], d["praw_bc"]
        fam = {}
        for thr in (0.9, 0.99, 1.0):
            m = pb >= thr
            fam[str(thr)] = {"n_units": int(m.sum()),
                             "n_concepts": int(len(np.unique(bc[m]))),
                             "families": _fam_hist(bc[m][:200000])}
        # the 20 frozen KEY concepts specifically
        tp = d["topraw_pi"]
        out[str(lv)] = {
            "by_threshold": fam,
            "frozen20_top1_pi_raw": [float(x) for x in tp[:, 0]],
            "frozen20_top32_min_pi_raw": [float(x) for x in tp[:, 31]],
        }
        del d
    return out


def gates(rep):
    """V-1 capability linkage, V-2 pipeline correctness, V-3 exactness."""
    g = {}
    o3 = rep.get("O3", {})
    g["V3_ledger"] = {a: {"max_rel_err": o3[a]["max_rel_err"],
                          "pass": o3[a]["pass"]} for a in o3}
    drops = {}
    for a in rep.get("arms", {}):
        c = rep["arms"][a].get("causal")
        if c:
            drops[a] = [c["n_dropped_identity"], c["n_used_total"]]
    g["V3_surgical_identity_drops"] = drops
    g["V3_pass"] = all(v["pass"] for v in g["V3_ledger"].values()) \
        if g["V3_ledger"] else None
    # V-2: at level 0 x_sparse is a function of token id alone, so pi_ctx
    # for KEY must sit inside the N4 null band (a theorem, §7.3).
    v2 = {}
    for a in rep.get("arms", {}):
        A = rep["arms"][a]
        r0 = A["real_by_level"].get("0")
        th = A["thresholds"].get("pi_elig", {})
        if r0 and th:
            real = r0["pi_elig"]["KEY"]
            null = th["family_p95"]["KEY"]
            v2[a] = {"level0_KEY_pi_ctx_max_elig": real,
                     "null_KEY_p95": null,
                     "level0_TOKEN_pi_ctx_max_elig": r0["pi_elig"]["TOKEN"],
                     "at_chance": bool(real <= null)}
    g["V2_level0_KEY_at_chance"] = v2
    g["V2_pass"] = all(v["at_chance"] for v in v2.values()) if v2 else None
    s0 = rep.get("arms", {}).get("s0", {}).get("causal")
    if s0:
        g["V1_query_blind_arm"] = {
            "M3_pass": s0["M3"]["pass"], "M3_ratio": s0["M3"]["ratio"],
            "M7_pass": s0["M7"]["pass"], "M7_flip": s0["M7"]["flip_rate"],
            "must_fail": True,
            "pass": bool(not s0["M3"]["pass"] and not s0["M7"]["pass"])}
        g["V1_pass"] = g["V1_query_blind_arm"]["pass"]
    return g


def reading_order(rep, lane="pi_elig"):
    """§12, mechanically: the first matching row is the verdict."""
    g = rep["gates"]
    arms = rep.get("arms", {})
    subj = [a for a in ("i1", "i2") if a in arms and "causal" in arms[a]]
    out = {"lane": lane}
    if g.get("V1_pass") is False or g.get("V2_pass") is False \
            or g.get("V3_pass") is False:
        out["row"] = 0
        out["verdict"] = "INSTRUMENT VOID"
        return out
    if not subj:
        out["row"] = None
        out["verdict"] = "incomplete"
        return out
    per = {}
    for a in subj:
        A = arms[a]
        c = A["causal"]
        m1 = A["M1M2"][lane]
        cmu_l = [v for k, v in m1["per_level"].items() if int(k) >= 1]
        m2ok = bool(np.nanmedian([v["m2_pi_ctx_ge_half_pi_raw"]
                                  for v in cmu_l if v["n_cmu"]] or [np.nan])
                    >= 0.5)
        n5 = arms.get("untr", {}).get("M1M2", {}).get(lane, {})
        per[a] = {
            "M1": m1["M1_pass"], "M2": m2ok,
            "M3": c["M3"]["pass"], "M4": c["M4"]["pass"],
            "M5": c["M5"]["pass"], "M6": c["M6"]["pass_delta"],
            "M7": c["M7"]["pass"],
            "ceiling_lstar": c["M3"]["ceiling_lstar"],
            "N5_untrained_M1": n5.get("M1_pass"),
        }
    out["per_arm"] = per
    a0 = per[subj[0]]
    allm = lambda k: all(per[a][k] for a in subj)   # noqa: E731
    anym = lambda k: any(per[a][k] for a in subj)   # noqa: E731
    if all(per[a]["ceiling_lstar"] < 0.10 for a in subj):
        out["row"] = 2
        out["verdict"] = "NO TESTABLE LEVEL"
    elif not anym("M1"):
        out["row"] = 3
        out["verdict"] = ("NULL -- no monosemantic structure above the "
                          "search budget")
    elif anym("M1") and not anym("M2"):
        out["row"] = 4
        out["verdict"] = "TOKEN DETECTORS, NOT CONCEPTS"
    elif anym("M1") and anym("M2") and (
            (not allm("M6")) or a0["N5_untrained_M1"]):
        out["row"] = 5
        out["verdict"] = "INSTRUMENT INFLATION"
    elif anym("M1") and anym("M2") and not anym("M3") and not anym("M7"):
        out["row"] = 6
        out["verdict"] = "CORRELATIONAL ONLY"
    elif anym("M3") and not anym("M4"):
        out["row"] = 7
        out["verdict"] = "DISTRIBUTED-AND-IMPORTANT, NOT MONOSEMANTIC"
    elif anym("M3") and not anym("M5"):
        out["row"] = 8
        out["verdict"] = "NORM/RATE EFFECT"
    elif anym("M7") and not anym("M3"):
        out["row"] = 9
        out["verdict"] = "READ-ADDRESSABLE BUT NOT DELETION-SENSITIVE"
    elif anym("M3") and not anym("M7"):
        out["row"] = 10
        out["verdict"] = "NECESSARY BUT NOT SUFFICIENT"
    elif len(subj) == 2 and not all(
            all(per[a][k] for k in ("M1", "M2", "M3", "M4", "M5", "M6", "M7"))
            for a in subj):
        out["row"] = 11
        out["verdict"] = "INDETERMINATE (passes on one checkpoint only)"
    else:
        out["row"] = 12
        out["verdict"] = "POSITIVE, protocol-level, scoped"
    return out


def main():
    rep = {"prereg": "results/p8/prereg/battery_8e2.md",
           "note": "co-residency: an unrelated repo's process shared this "
                   "GPU; no timing/throughput/cost claim is made or possible"}
    for arm in ("i1", "i2", "untr", "s0"):
        if not os.path.exists(f"{OUT}/disc_{arm}_l0.json"):
            continue
        thr, real, js = thresholds(arm)
        rep.setdefault("arms", {})[arm] = {
            "thresholds": thr,
            "real_by_level": {str(lv): real[lv] for lv in real},
            "x_density_by_level": {str(lv): js[lv]["x_density_ctx"]
                                   for lv in js},
            "n_elig_by_level": {str(lv): js[lv]["n_elig"] for lv in js},
            "M1M2": m1_m2(arm, thr),
            "C3_paper_lane": paper_lane(arm),
        }
        cs = causal_stats(arm)
        if cs:
            rep["arms"][arm]["causal"] = cs
    for f in ("o4_level.json",):
        if os.path.exists(f"{OUT}/{f}"):
            rep[f] = json.load(open(f"{OUT}/{f}"))
    for arm in ("i1", "i2", "s0"):
        p = f"{OUT}/o3_exactness_{arm}.json"
        if os.path.exists(p):
            rep.setdefault("O3", {})[arm] = json.load(open(p))
    rep["gates"] = gates(rep)
    rep["reading_order"] = {ln: reading_order(rep, ln)
                            for ln in ("pi_all", "pi_elig", "z_elig")}
    with open(f"{OUT}/verdict.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k != "arms"}, indent=1)
          [:2000])
    print("saved", f"{OUT}/verdict.json")


if __name__ == "__main__":
    main()
