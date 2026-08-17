"""Condensed digest of results/p8/8e2/verdict.json for the result record."""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT = "results/p8/8e2"


def r(x, n=3):
    try:
        return round(float(x), n)
    except Exception:
        return x


def main():
    v = json.load(open(f"{OUT}/verdict.json"))
    print("== O3 exactness (V-3)")
    for a, o in v.get("O3", {}).items():
        print(f"  {a}: max_rel {o['max_rel_err']:.2e} n={o['n']} "
              f"pass={o['pass']} norm={o['norm']}")
    if "o4_level.json" in v:
        o4 = v["o4_level.json"]
        print("== O4 level registration: l* =", o4["lstar"])
        print("   ceiling pooled:", {k: r(x) for k, x in
                                     o4["ceiling_pooled"].items()})
        print("   noop EM:", {k: r(x) for k, x in o4["noop_em"].items()})
    for a, A in v.get("arms", {}).items():
        print(f"\n===== ARM {a}  (levels {A['thresholds'].get('levels_present')})")
        print("  x-density(ctx) by level:",
              {k: r(x, 4) for k, x in A["x_density_by_level"].items()})
        print("  eligible units by level:", A["n_elig_by_level"])
        for lane in ("pi_all", "pi_elig", "z_all", "z_elig"):
            t = A["thresholds"].get(lane)
            if not t:
                continue
            print(f"  [{lane}] N4 p95={r(t['global_p95'],4)} "
                  f"max={r(t['global_max'],4)} med={r(t['global_median'],4)} "
                  f"perm0={r(t['perm0_global'],4)}")
            print(f"        family p95: "
                  f"{ {k: r(x,3) for k, x in t['family_p95'].items()} }")
        print("  REAL maxima by level:")
        for lv, rl in A["real_by_level"].items():
            print(f"    L{lv} pi_elig={ {k: r(x,3) for k,x in rl['pi_elig'].items()} }")
            print(f"       z_elig={ {k: r(x,1) for k,x in rl['z_elig'].items()} }")
        for lane, mm in A.get("M1M2", {}).items():
            print(f"  M1[{lane}] thr={r(mm['threshold'],4)} "
                  f"units(l>=1)={mm['M1_units_l_ge_1']} "
                  f"concepts={mm['M1_concepts_l_ge_1']} pass={mm['M1_pass']}")
            for lv, p in mm["per_level"].items():
                if p["n_over_threshold"] or p["n_cmu"]:
                    print(f"      L{lv}: over_thr={p['n_over_threshold']} "
                          f"famBonf={p['n_over_threshold_familyBonf']} "
                          f"cmu={p['n_cmu']} concepts={p['n_concepts']} "
                          f"fams={p['families']} "
                          f"M2frac={r(p['m2_pi_ctx_ge_half_pi_raw'])}")
        pl = A.get("C3_paper_lane", {})
        for lv, p in pl.items():
            b = p["by_threshold"]["0.9"]
            rl = A["real_by_level"].get(lv, {})
            sh = rl.get("pi_raw_units_ge_0.9")
            print(f"  C3 L{lv}: pi_raw>=0.9 -> {b['n_units']} units, "
                  f"{b['n_concepts']} concepts, fams={b['families']}"
                  + (f" | real/shuffled units>=0.9 = {sh}" if sh else ""))
            if rl.get("pi_raw_shuffled_perm0"):
                print("        shuffled-label pi_raw maxima:",
                      {k: r(x, 3) for k, x in
                       rl["pi_raw_shuffled_perm0"].items()})
            print("        frozen20 top-1 pi_raw:",
                  [r(x, 3) for x in p["frozen20_top1_pi_raw"]][:8], "...")
        c = A.get("causal")
        if not c:
            continue
        print(f"  CAUSAL n_used={c['n_used_total']} "
              f"identity_drops={c['n_dropped_identity']}")
        pm = c["per_condition_mean"]
        keys = ["noop", "noop_v2", "ctrl_m32", "abl_m32", "delfact_l",
                "delfact_all", "tp_full", "tp_m32", "tp_clamp", "abl_read",
                "shuf_abl", "paper_ctrl", "paper_abl", "absent_ctrl",
                "absent_abl"]
        print("   EM:", {k: r(pm[k]) for k in keys if k in pm})
        print("   rand mean EM:", r(sum(pm[f'rand{j}'] for j in range(20)
                                        if f'rand{j}' in pm) / 20))
        for M in ("M3", "M4", "M5", "M6", "M7"):
            print(f"   {M}:", {k: (r(x) if isinstance(x, (int, float))
                                   else [r(y) for y in x]
                                   if isinstance(x, list) else x)
                               for k, x in c[M].items()})
        print("   m-curve:", {m: {k: r(x) for k, x in d.items()}
                              for m, d in c["m_curve"].items()})
        print("   I2 read-ablation delta:", r(c["I2_read_ablation"]))
        print("   C3 paper-set ablation delta:", r(c["C3_paper_lane_delta"]))
    print("\n== GATES")
    print(json.dumps(v.get("gates", {}), indent=1, default=str)[:2500])
    print("\n== READING ORDER")
    for ln, ro in v.get("reading_order", {}).items():
        print(f"  [{ln}] row {ro.get('row')}: {ro.get('verdict')}")
        if "per_arm" in ro:
            for a, p in ro["per_arm"].items():
                print("     ", a, {k: x for k, x in p.items()})
    for f in ("sae_i1.json", "sae_i2.json", "sae_untr.json"):
        p = f"{OUT}/{f}"
        if os.path.exists(p):
            s = json.load(open(p))
            print(f"\n== SAE {s['arm']} M={s['M']} k={s['k']} "
                  f"fvu={[r(x) for x in s['fvu_per_head']]} "
                  f"elig={s['n_elig']}/{s['U_sae']} "
                  f"dens={r(s['feature_density_ctx'],4)}")
            print("   real pi_elig:", {k: r(x, 3)
                                       for k, x in s["real"]["pi_elig"].items()})
            import numpy as np
            for lane in ("pi_elig", "z_elig"):
                if s["null"][lane]:
                    g = [x["_global"] for x in s["null"][lane]]
                    print(f"   null {lane} p95={r(np.quantile(g,0.95),3)} "
                          f"max={r(max(g),3)}")
    p = f"{OUT}/sae_causal_i1.json"
    for arm in ("i1", "i2"):
        p = f"{OUT}/sae_causal_{arm}.json"
        if os.path.exists(p):
            s = json.load(open(p))
            import numpy as np
            ks = list(s)
            print(f"== SAE causal {arm}:",
                  {c: r(np.mean([s[k][c] for k in ks]))
                   for c in ("sae_noop", "sae_abl", "sae_rand")})


if __name__ == "__main__":
    main()
