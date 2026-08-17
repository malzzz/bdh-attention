"""Aggregate the P3 size control (p8e2/run_power.py randbig).

  python p8e2/analyze_rand.py     -> results/p8/8e2/randbig.json

Deliberately SEPARATE from analyze_power.py: that script rewrites
`power_curve.json`, and the P3 lane must not touch a file whose committed
values the record and an independent referee have already checked.  Pure
post-processing; no GPU, no lock.  UNREGISTERED, like every correction-pass
lane, and labelled as such where it is reported.

What it reports, per arm and per m:
  rand_abl   uniformly random m addresses of the level, ablated
  fact_abl   the fact-oracle's own top m, ablated, in the SAME episodes
  captured   each set's share of the PROBED FACT's own read contribution
  removed    each set's share of the level's TOTAL state read
  bands      oracle rank bands ablated alone
plus a per-episode identity check of this lane's `noop` against the
committed causal leg's, so the comparison is demonstrably within-episode.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p8e2.causal import boot_concept

OUT = "results/p8/8e2"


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
    """Delta/Ceiling, 10 000-resample bootstrap CLUSTERED BY CONCEPT
    (prereg §11), identical machinery to analyze_power.py."""
    by_c = {r["ci"]: np.stack([np.asarray(r["em"][ref], dtype=float),
                               np.asarray(r["em"][abl_key], dtype=float),
                               np.asarray(r["em"][ceil], dtype=float)])
            for r in recs}

    def stat(groups):
        a = np.concatenate(groups, axis=1)
        c = a[0].mean() - a[2].mean()
        return float((a[0].mean() - a[1].mean()) / c) if c > 0 else np.nan

    return boot_concept(by_c, stat)


def rand_report():
    rep = {"lane": "UNREGISTERED P3 size control, added 2026-08-16 by the "
                   "second correction pass; scores no pre-registered clause",
           "question": "at matched set size, does ablating m addresses move "
                       "the answer because of HOW MANY addresses are removed "
                       "or because of WHICH ones",
           "arms": {}}
    for arm in ("i1", "i2", "s0"):
        recs = _load("randbig", arm)
        if not recs:
            continue
        ms = recs[0]["m_grid"]
        bands = [tuple(b) for b in recs[0]["bands"]]
        noop, n = _mean(recs, "noop")
        delf, _ = _mean(recs, "delfact_l")
        ceil = noop - delf
        a = {"n_episodes": n, "n_concepts": len(recs),
             "lstar": recs[0]["lstar"], "m_grid": ms,
             "n_addr_level": recs[0]["n_addr_level"],
             "noop": noop, "delfact_l": delf, "ceiling": ceil, "by_m": {}}
        for m in ms:
            row = {}
            for tag in ("rand", "fact"):
                em, _ = _mean(recs, f"{tag}_abl_m{m}")
                ci = _ratio_ci(recs, f"{tag}_abl_m{m}")
                row[tag] = {
                    "em_abl": em,
                    "delta": noop - em,
                    "ratio": (noop - em) / ceil if ceil > 0 else float("nan"),
                    "ratio_ci": [ci[1], ci[2]],
                    "captured_share_of_fact_contribution":
                        _share(recs, f"{tag}_cap_m{m}"),
                    "removed_share_of_level_read":
                        _share(recs, f"{tag}_rem_m{m}")}
            a["by_m"][str(m)] = row
        a["bands"] = {}
        for b0, b1 in bands:
            em, _ = _mean(recs, f"band_abl_{b0}_{b1}")
            ci = _ratio_ci(recs, f"band_abl_{b0}_{b1}")
            a["bands"][f"{b0}_{b1}"] = {
                "size": b1 - b0,
                "em_abl": em,
                "delta": noop - em,
                "ratio": (noop - em) / ceil if ceil > 0 else float("nan"),
                "ratio_ci": [ci[1], ci[2]],
                "captured_share_of_fact_contribution":
                    _share(recs, f"band_cap_{b0}_{b1}"),
                "removed_share_of_level_read":
                    _share(recs, f"band_rem_{b0}_{b1}")}
        # within-episode identity against the COMMITTED causal leg
        com = {r["ci"]: r for r in _load("causal", arm)}
        agree = tot = 0
        for r in recs:
            c = com.get(r["ci"])
            x = np.asarray(r["em"]["noop"])
            if c is not None and len(c["em"]["noop"]) == len(x):
                agree += int((np.asarray(c["em"]["noop"]) == x).sum())
                tot += len(x)
        a["per_episode_noop_identity_vs_committed_causal"] = [agree, tot]
        # the reading this lane exists to license
        big = str(ms[-1])
        a["reading"] = {
            "m": ms[-1],
            "random_ratio": a["by_m"][big]["rand"]["ratio"],
            "random_captured": a["by_m"][big]["rand"][
                "captured_share_of_fact_contribution"],
            "oracle_ratio": a["by_m"][big]["fact"]["ratio"],
            "size_confound_excluded": bool(
                abs(a["by_m"][big]["rand"]["ratio"]) < 0.01
                and a["by_m"][big]["fact"]["ratio"] > 0.10)}
        rep["arms"][arm] = a
    return rep


def pad_report():
    """P4: is the fact-oracle's top-m the best m-set?  Compares, in the
    same episodes and at the SAME size, the oracle's top 8 192 against a
    set built from its own ranking (top 2 048 + 6 144 addresses out of its
    inert tail)."""
    rep = {"lane": "UNREGISTERED P4, added 2026-08-16 by the second "
                   "correction pass; scores no pre-registered clause",
           "question": "the oracle is a privileged-information ESTIMATE, "
                       "not a supremum over m-subsets -- is there a "
                       "same-size set, constructible from the oracle's own "
                       "ranking, that beats it",
           "arms": {}}
    for arm in ("i1", "i2", "s0"):
        recs = _load("padset", arm)
        if not recs:
            continue
        M, HEAD = recs[0]["pad_m"], recs[0]["pad_head"]
        noop, n = _mean(recs, "noop")
        delf, _ = _mean(recs, "delfact_l")
        ceil = noop - delf
        a = {"n_episodes": n, "n_concepts": len(recs), "pad_m": M,
             "pad_head": HEAD, "pad_from": recs[0]["pad_from"],
             "noop": noop, "delfact_l": delf, "ceiling": ceil, "sets": {}}
        for k in (f"orc_m{HEAD}", f"orc_m{M}", f"pad_m{M}"):
            em, _ = _mean(recs, k)
            ci = _ratio_ci(recs, k)
            a["sets"][k] = {
                "size": HEAD if k == f"orc_m{HEAD}" else M,
                "em_abl": em, "delta": noop - em,
                "ratio": (noop - em) / ceil if ceil > 0 else float("nan"),
                "ratio_ci": [ci[1], ci[2]],
                "captured_share_of_fact_contribution": _share(recs,
                                                              k + "_cap")}
        o, p = a["sets"][f"orc_m{M}"], a["sets"][f"pad_m{M}"]
        a["same_size_set_beats_the_oracle"] = bool(p["ratio"] > o["ratio"])
        a["margin_pad_minus_oracle"] = p["ratio"] - o["ratio"]
        rep["arms"][arm] = a
    return rep


def main():
    rep = rand_report()
    if not rep["arms"]:
        raise SystemExit("no randbig_* files found")
    pad = pad_report()
    if pad["arms"]:
        rep["P4_oracle_is_not_a_supremum"] = pad
    with open(f"{OUT}/randbig.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)
    for arm, a in rep["arms"].items():
        print(f"\n=== {arm}: noop {a['noop']:.4f}  delfact_l "
              f"{a['delfact_l']:.4f}  Ceiling {a['ceiling']:.4f}  "
              f"n={a['n_episodes']}  noop identity vs committed causal "
              f"{a['per_episode_noop_identity_vs_committed_causal']}")
        print("    m      RANDOM: em  D/Ceil  [CI]            cap   read | "
              "ORACLE: em  D/Ceil  [CI]            cap   read")
        for m in a["m_grid"]:
            r, f_ = a["by_m"][str(m)]["rand"], a["by_m"][str(m)]["fact"]
            print(f"  {m:6d}   {r['em_abl']:.4f}  {r['ratio']:+.4f}  "
                  f"[{r['ratio_ci'][0]:+.4f},{r['ratio_ci'][1]:+.4f}]  "
                  f"{r['captured_share_of_fact_contribution']:.3f} "
                  f"{r['removed_share_of_level_read']:.3f} |  "
                  f"{f_['em_abl']:.4f}  {f_['ratio']:+.4f}  "
                  f"[{f_['ratio_ci'][0]:+.4f},{f_['ratio_ci'][1]:+.4f}]  "
                  f"{f_['captured_share_of_fact_contribution']:.3f} "
                  f"{f_['removed_share_of_level_read']:.3f}")
        for k, b in a["bands"].items():
            print(f"  band ranks {k}: size {b['size']}  em {b['em_abl']:.4f}"
                  f"  D/Ceil {b['ratio']:+.4f} "
                  f"[{b['ratio_ci'][0]:+.4f},{b['ratio_ci'][1]:+.4f}]  "
                  f"captured {b['captured_share_of_fact_contribution']:.3f}"
                  f"  read {b['removed_share_of_level_read']:.3f}")
        print(f"  reading: {a['reading']}")
    for arm, a in rep.get("P4_oracle_is_not_a_supremum",
                          {"arms": {}})["arms"].items():
        print(f"\n=== P4 {arm} (n={a['n_episodes']}, Ceiling "
              f"{a['ceiling']:.4f}): same-size set beats the oracle = "
              f"{a['same_size_set_beats_the_oracle']} "
              f"(margin {a['margin_pad_minus_oracle']:+.4f})")
        for k, s in a["sets"].items():
            print(f"   {k:>12} size {s['size']:6d}  em {s['em_abl']:.4f}  "
                  f"D/Ceil {s['ratio']:+.4f} "
                  f"[{s['ratio_ci'][0]:+.4f},{s['ratio_ci'][1]:+.4f}]  "
                  f"captured {s['captured_share_of_fact_contribution']:.3f}")


if __name__ == "__main__":
    main()
