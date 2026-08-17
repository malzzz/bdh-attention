"""Aggregate the 8E.2 correction-pass lanes (p8e2/run_power.py).

  python p8e2/analyze_power.py
    -> results/p8/8e2/power_curve.json     (P1 positive control, P2 curve)
    -> results/p8/8e2/n3reg.json           (N3 as pre-registered)

Pure post-processing; no GPU, no lock.  Everything here is UNREGISTERED
and labelled as such: it scores no pre-registered clause, it prices what
the pre-registered clauses were able to detect.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p8e2.causal import boot_concept, wilson
from p8e2.power import crossing
from p8e2.run_causal import M_CURVE

OUT = "results/p8/8e2"
FRACS = [0.25, 0.50, 0.80]


def _load(kind, arm):
    out = []
    for ci in range(20):
        p = f"{OUT}/{kind}_{arm}_c{ci}.json"
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def _mean(recs, k):
    v = np.concatenate([np.asarray(r["em"][k], dtype=float) for r in recs])
    return float(v.mean()), len(v)


def _share(recs, k):
    v = np.concatenate([np.asarray(r["shares"][k], dtype=float)
                        for r in recs])
    return float(v.mean())


def _ratio_ci(recs, abl_key, ref="noop", ceil="delfact_l"):
    """Delta/Ceiling with a 10 000-resample bootstrap CLUSTERED BY CONCEPT
    (prereg §11: the concept is the unit of generalization, n = 20)."""
    by_c = {r["ci"]: np.stack([np.asarray(r["em"][ref], dtype=float),
                               np.asarray(r["em"][abl_key], dtype=float),
                               np.asarray(r["em"][ceil], dtype=float)])
            for r in recs}

    def stat(groups):
        a = np.concatenate(groups, axis=1)
        c = a[0].mean() - a[2].mean()
        return float((a[0].mean() - a[1].mean()) / c) if c > 0 else np.nan

    return boot_concept(by_c, stat)


def power_report():
    rep = {"lane": "UNREGISTERED power/reachability lane, added by the "
                   "2026-08-16 correction pass; scores no pre-registered "
                   "clause", "arms": {}}
    for arm in ("i1", "i2", "s0"):
        recs = _load("power", arm)
        if not recs:
            continue
        ms = recs[0]["m_grid"]
        noop, n = _mean(recs, "noop")
        delf, _ = _mean(recs, "delfact_l")
        tpf, _ = _mean(recs, "tp_full")
        ceil = noop - delf
        a = {"n_episodes": n, "n_concepts": len(recs),
             "lstar": recs[0]["lstar"], "m_grid": ms,
             "n_addr_level": recs[0]["n_addr_level"],
             "noop": noop, "delfact_l": delf, "ceiling": ceil,
             "tp_full": tpf,
             "fact_share_of_level_read": _share(recs, "fact_share_all")}
        for tag, abl, cap in (("fact_oracle", "fact_abl_m%d", "fact_cap_m%d"),
                              ("read_oracle", "read_abl_m%d", "read_rem_m%d")):
            em = [_mean(recs, abl % m)[0] for m in ms]
            ratio = [(noop - e) / ceil if ceil > 0 else float("nan")
                     for e in em]
            ci = [_ratio_ci(recs, abl % m) for m in ms]
            a[tag] = {"m": ms,
                      "share": [_share(recs, cap % m) for m in ms],
                      "em_abl": em,
                      "delta": [noop - e for e in em],
                      "ratio": ratio,
                      "ratio_ci": [[c[1], c[2]] for c in ci],
                      "reaches": {str(f): crossing(ms, ratio, f)
                                  for f in FRACS}}
        flip = [_mean(recs, f"fact_tp_m{m}")[0] for m in ms]
        a["fact_oracle"]["flip"] = flip
        a["fact_oracle"]["flip_over_transplant"] = [
            f / tpf if tpf > 0 else float("nan") for f in flip]
        a["m7_reach"] = {
            "bar_absolute_0.20": crossing(ms, flip, 0.20),
            "bar_0.25x_transplant": crossing(ms, flip, 0.25 * tpf)}
        # ---- P1 positive control on with_rows('zero') itself
        pc = {"path": "p8e2/causal.py::with_rows(mode='zero')"}
        for tag in ("fact_oracle", "read_oracle"):
            em = a[tag]["em_abl"]
            moved = [m for m, e in zip(ms, em) if e < noop - 1e-9]
            sig = [m for m, c in zip(ms, a[tag]["ratio_ci"]) if c[0] > 0]
            pc[tag] = {"first_m_that_moves_EM": moved[0] if moved else None,
                       "first_m_delta_CI_excludes_0": sig[0] if sig else None,
                       "em_by_m": dict(zip(map(str, ms), em))}
        live = (pc["fact_oracle"]["first_m_that_moves_EM"] is not None
                or pc["read_oracle"]["first_m_that_moves_EM"] is not None)
        pc["verdict"] = ("LIVE: the code path that produced every headline "
                         "zero moves EM once the set is large enough, so "
                         "those zeros are measurements of a real "
                         "intervention, not a silently inert one") if live \
            else "INERT AT EVERY m -- void the causal leg"
        a["positive_control"] = pc
        # the M3 ratio's numerator (row zeroing) and denominator (write
        # subtraction) are different operators; the supremum of the ratio
        # over ALL row sets is therefore not 1
        a["max_ratio_on_grid"] = {
            "fact_oracle": float(np.nanmax(a["fact_oracle"]["ratio"])),
            "read_oracle": float(np.nanmax(a["read_oracle"]["ratio"])),
            "at_whole_level": a["fact_oracle"]["ratio"][-1]}
        # small-m non-inertness, read off the COMMITTED causal files
        gl = {}
        keys = ("noop", "ctrl_m1", "abl_m1", "abl_m32", "abl_m512",
                "delfact_l")
        for ci_ in range(20):
            p = f"{OUT}/causal_{arm}_c{ci_}.json"
            if not os.path.exists(p):
                continue
            g = json.load(open(p))["gold_logit"]
            for k in keys:
                gl.setdefault(k, []).append(g[k])
        if gl:
            a["positive_control"]["committed_gold_logit_mean"] = {
                k: float(np.mean(v)) for k, v in gl.items()}
            a["positive_control"]["committed_gold_logit_shift"] = {
                k: float(np.mean(gl[k]) - np.mean(gl["noop"]))
                for k in keys if k != "noop"}
        rep["arms"][arm] = a
    return rep


def n3_report():
    rep = {"lane": "UNREGISTERED: the N3 depth-preserving control AS "
                   "PRE-REGISTERED (§9 N3), re-run on the causal leg's own "
                   "episodes", "arms": {}}
    for arm in ("i1", "i2", "s0"):
        recs = _load("n3reg", arm)
        if not recs:
            continue
        a = {"n_episodes": sum(r["n_used"] for r in recs),
             "n_concepts": len(recs), "m_curve": M_CURVE, "by_m": {}}
        com = _load("causal", arm)
        for m in M_CURVE:
            ctrl, n = _mean(recs, f"ctrl_m{m}")
            creg, _ = _mean(recs, f"ctrlreg_m{m}")
            abl, _ = _mean(recs, f"abl_m{m}")
            row = {"n": n,
                   "ctrl_within_set (as run)": ctrl,
                   "ctrl_cross_address (as registered)": creg,
                   "abl": abl,
                   "delta_vs_within_set": ctrl - abl,
                   "delta_vs_cross_address": creg - abl}
            if com:
                cc, _ = _mean(com, f"ctrl_m{m}")
                ca, _ = _mean(com, f"abl_m{m}")
                row["committed_ctrl"] = cc
                row["committed_abl"] = ca
                row["reproduces_committed"] = (abs(cc - ctrl) < 1e-9
                                               and abs(ca - abl) < 1e-9)
            a["by_m"][str(m)] = row
        # per-episode agreement of the two controls at the bar's set size,
        # and per-episode reproduction of the COMMITTED causal leg
        ag = tot = rep_noop = rep_abl = 0
        by_ci = {r["ci"]: r for r in com}
        for r in recs:
            x = np.asarray(r["em"]["ctrl_m32"])
            y = np.asarray(r["em"]["ctrlreg_m32"])
            ag += int((x == y).sum())
            tot += len(x)
            c = by_ci.get(r["ci"])
            if c is not None and len(c["em"]["noop"]) == len(x):
                rep_noop += int((np.asarray(c["em"]["noop"])
                                 == np.asarray(r["em"]["noop"])).sum())
                rep_abl += int((np.asarray(c["em"]["abl_m32"])
                                == np.asarray(r["em"]["abl_m32"])).sum())
        a["m32_per_episode_agreement"] = [ag, tot]
        a["per_episode_reproduction_of_committed"] = {
            "noop": [rep_noop, tot], "abl_m32": [rep_abl, tot]}
        rep["arms"][arm] = a
    return rep


def main():
    p = power_report()
    with open(f"{OUT}/power_curve.json", "w") as f:
        json.dump(p, f, indent=1, default=float)
    for arm, a in p["arms"].items():
        print(f"\n=== {arm}: noop {a['noop']:.3f}  delfact_l "
              f"{a['delfact_l']:.3f}  Ceiling {a['ceiling']:.3f}  "
              f"Transplant {a['tp_full']:.3f}  n={a['n_episodes']}")
        print(f"  the probed fact is {a['fact_share_of_level_read']*100:.1f}%"
              f" of the l* state read")
        print("   m     factcap  factabl  D/Ceil  [CI]           flip   "
              "readrem  readabl  D/Ceil")
        fo, ro = a["fact_oracle"], a["read_oracle"]
        for i, m in enumerate(a["m_grid"]):
            ci = fo["ratio_ci"][i]
            print(f"  {m:6d}  {fo['share'][i]:.3f}   {fo['em_abl'][i]:.3f}"
                  f"   {fo['ratio'][i]:+.3f}  [{ci[0]:+.2f},{ci[1]:+.2f}]"
                  f"  {fo['flip'][i]:.3f}  {ro['share'][i]:.3f}   "
                  f"{ro['em_abl'][i]:.3f}   {ro['ratio'][i]:+.3f}")
        print(f"  fact-oracle reaches: {fo['reaches']}")
        print(f"  read-oracle reaches: {ro['reaches']}")
        print(f"  M7 reach: {a['m7_reach']}")
        print(f"  max ratio on grid: {a['max_ratio_on_grid']}")
        pc = a["positive_control"]
        print(f"  positive control: fact-oracle first m that moves EM = "
              f"{pc['fact_oracle']['first_m_that_moves_EM']} "
              f"(CI excl 0 at m={pc['fact_oracle']['first_m_delta_CI_excludes_0']})"
              f"; read-oracle m="
              f"{pc['read_oracle']['first_m_that_moves_EM']}; "
              f"committed gold-logit shift "
              f"{ {k: round(v, 5) for k, v in pc.get('committed_gold_logit_shift', {}).items()} }")
    n = n3_report()
    if n["arms"]:
        with open(f"{OUT}/n3reg.json", "w") as f:
            json.dump(n, f, indent=1, default=float)
        for arm, a in n["arms"].items():
            print(f"\n=== N3 {arm} (n={a['n_episodes']}) m32 two-control "
                  f"agreement {a['m32_per_episode_agreement']}")
            for m, r in a["by_m"].items():
                cw = r["ctrl_within_set (as run)"]
                cr = r["ctrl_cross_address (as registered)"]
                print(f"  m={m:>4}  abl {r['abl']:.4f}  ctrl_run {cw:.4f}  "
                      f"ctrl_reg {cr:.4f}   D_run "
                      f"{r['delta_vs_within_set']:+.4f}  D_reg "
                      f"{r['delta_vs_cross_address']:+.4f}  "
                      f"reproduces_committed={r.get('reproduces_committed')}")


if __name__ == "__main__":
    main()
