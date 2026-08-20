"""A verdict is a scalar PLUS its envelope. Architecture change 6.

A bare `3.18x IMPORTANT` hides everything that would let a reader judge it.
Five obligations from the ledger all reduce to the same omission, so they
are discharged by one structure rather than five patches:

  C3  effect homogeneity across the strata the unit definition POOLS over.
      The shipped n pools 4 start positions and 48 heads and never checked
      whether the effect is the same in each.
  C4  a quantile estimable in only SOME contributing strata must be
      flagged. L28 isotropic p90 = 446 against a 447 minimum window; it is
      inestimable for one start and the pooled number hides that.
  C6  every instrument constant exposed as a flag must be swept for EVERY
      arm whose verdict is quoted, not just the primary. The shipped sweep
      covered `isotropic` only, and found 3 of 4 verdicts flip.
  C7  every interval belongs to a declared analysis family; a contrast
      absent from the pre-registration is labelled exploratory BEFORE a
      conclusion is drawn from it.
  C1  (in part) the validation regime must match the analysis regime.

WHAT AN ENVELOPE CONTAINS
-------------------------
  units       n units, n clusters, units per cluster, events, censoring --
              so "6,720" can never again be read as 6,720 independent
              observations
  strata      the effect recomputed within each start, plus a homogeneity
              verdict. `heterogeneous` does not invalidate the pooled
              number, but it does mean the pooled number is a MIXTURE and
              must be read as one
  sweep       the verdict at every threshold, for THIS arm, and whether it
              is stable
  family      `preregistered` or `exploratory`, taken from the arm registry
              rather than from prose
  estimability which quantiles are estimable in all strata vs only some

FAILING CLOSED. `q0x_lint` rule L7 rejects any artifact that reports a
verdict without a complete envelope, so the envelope cannot be quietly
dropped the way the KM curves were.
"""
import numpy as np

from p9.q0x_protocol import DESIGN as P, ARM_REGISTRY


def _ratio(t_a, e_a, t_b, e_b, tau, km, rmst):
    va = rmst(*km(t_a, e_a)[:2], tau=tau).value
    vb = rmst(*km(t_b, e_b)[:2], tau=tau).value
    return (vb / va) if va > 0 else None


def unit_table(times, events, clusters, starts):
    c = np.asarray(clusters)
    per = np.bincount(c)
    per = per[per > 0]
    return {
        "n_units": int(len(times)),
        "n_clusters": int(len(np.unique(c))),
        "units_per_cluster_min_med_max": [int(per.min()), int(np.median(per)),
                                          int(per.max())],
        "n_events": int(np.asarray(events).sum()),
        "censoring_rate": float(1 - np.asarray(events).mean()),
        "strata": {"starts": list(starts), "n_strata": len(starts)},
        "note": ("units are documents x heads x starts; they are NOT "
                 "independent observations. The model has 16 linear key "
                 "heads serving 48 value heads, so the head axis carries a "
                 "3x replication the contrast does not manipulate."),
    }


def stratify(base, arm, strat_id, tau, km, rmst, boot=600, seed=0,
             clusters=None):
    """Recompute the contrast within each stratum. C3.

    Returns per-stratum point ratios and a homogeneity verdict. The test is
    deliberately crude and stated as such: whether the per-stratum point
    estimates all fall inside the pooled interval. A sharper test would
    need a model; the purpose here is to stop a MIXTURE being reported as
    a single effect without anyone noticing.
    """
    from p9.q0x_boot import resample, Statistic
    st = Statistic("rmst", lambda a, b: rmst(a, b, tau=tau).value)
    sid = np.asarray(strat_id)
    out, pts = {}, []
    for s in sorted(set(sid.tolist())):
        m = sid == s
        r = _ratio(base[0][m], base[1][m], arm[0][m], arm[1][m], tau, km, rmst)
        ci = resample(((base[0][m], base[1][m]), (arm[0][m], arm[1][m])), st,
                      clusters=None if clusters is None else np.asarray(clusters)[m],
                      B=boot, seed=seed)
        out[f"start_{s}"] = {
            "point": r, "n": int(m.sum()),
            "ci": [ci.get("lo"), ci.get("hi")] if ci.get("estimable") else None,
            "verdict": P.verdict(ci.get("lo"), ci.get("hi")) if ci.get("estimable") else "unresolved",
        }
        if r is not None:
            pts.append(r)
    pooled = _ratio(base[0], base[1], arm[0], arm[1], tau, km, rmst)
    ci_p = resample(((base[0], base[1]), (arm[0], arm[1])), st,
                    clusters=clusters, B=boot, seed=seed)
    inside = None
    if ci_p.get("estimable") and pts:
        inside = all(ci_p["lo"] <= p <= ci_p["hi"] for p in pts)
    verdicts = {v["verdict"] for v in out.values()}
    return {
        "per_stratum": out,
        "pooled_point": pooled,
        "spread_max_over_min": (max(pts) / min(pts)) if pts and min(pts) > 0 else None,
        "all_strata_inside_pooled_ci": inside,
        "verdicts_agree_across_strata": len(verdicts) == 1,
        "homogeneity": ("homogeneous" if (inside and len(verdicts) == 1)
                        else "HETEROGENEOUS -- the pooled ratio is a mixture "
                             "and must be read as one"),
    }


def sweep_verdicts(times_by_thresh, base_by_thresh, thresholds, tau, km, rmst,
                   clusters, boot=600, seed=0):
    """The verdict at every threshold, for THIS arm. C6."""
    from p9.q0x_boot import resample, Statistic
    st = Statistic("rmst", lambda a, b: rmst(a, b, tau=tau).value)
    rows = {}
    for j, th in enumerate(thresholds):
        ta, ea = base_by_thresh[j]
        tb, eb = times_by_thresh[j]
        ci = resample(((ta, ea), (tb, eb)), st, clusters=clusters, B=boot,
                      seed=seed)
        rows[f"thresh_{th}"] = {
            "point": _ratio(ta, ea, tb, eb, tau, km, rmst),
            "ci": [ci.get("lo"), ci.get("hi")] if ci.get("estimable") else None,
            "verdict": P.verdict(ci.get("lo"), ci.get("hi")) if ci.get("estimable") else "unresolved",
        }
    vs = {r["verdict"] for r in rows.values()}
    return {"by_threshold": rows, "verdict_stable": len(vs) == 1,
            "verdicts_seen": sorted(vs),
            "note": ("the PRE-REGISTERED verdict is the one at "
                     f"thresh={P.THRESH}; the others measure how far it "
                     "generalises, and do not revise it")}


def estimability(strat_id, times, events, tau, km, rmst, km_quantile):
    """Which quantiles survive stratification. C4."""
    sid = np.asarray(strat_id)
    out = {}
    for q in P.QUANTILES:
        key = f"p{int(q*100):02d}"
        pooled = km_quantile(*km(times, events)[:2], q)
        per = []
        for s in sorted(set(sid.tolist())):
            m = sid == s
            per.append(km_quantile(*km(times[m], events[m])[:2], q))
        n_bad = sum(1 for v in per if v is None)
        out[key] = {
            "pooled": pooled,
            "inestimable_in_strata": n_bad,
            "n_strata": len(per),
            "flag": (None if n_bad == 0 else
                     f"POOLED VALUE HIDES INESTIMABILITY: undefined in "
                     f"{n_bad}/{len(per)} strata"),
        }
    return out


def build(arm_name, base, arm, strat_id, clusters, thresholds,
          base_by_thresh, arm_by_thresh, tau, km, rmst, km_quantile,
          boot=600, seed=0):
    """The full envelope for one (layer, arm) contrast."""
    reg = ARM_REGISTRY.get(arm_name)
    return {
        "family": ("preregistered" if reg and reg.preregistered
                   else "EXPLORATORY -- not in the pre-registration; no "
                        "confirmatory conclusion may rest on it"),
        "arm_breaks": sorted(reg.breaks) if reg else [],
        "draw_scope": reg.draw_scope if reg else "unknown",
        "units": unit_table(arm[0], arm[1], clusters, sorted(set(np.asarray(strat_id).tolist()))),
        "stratified": stratify(base, arm, strat_id, tau, km, rmst,
                               boot=boot, seed=seed, clusters=clusters),
        "threshold_sweep": sweep_verdicts(arm_by_thresh, base_by_thresh,
                                          thresholds, tau, km, rmst, clusters,
                                          boot=boot, seed=seed),
        "quantile_estimability": estimability(strat_id, arm[0], arm[1], tau,
                                              km, rmst, km_quantile),
    }
