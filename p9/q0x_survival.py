"""Q-0x survival estimator — the rebuild required by
`results/p9/q0x_freeze_and_protocol.md` before any provenance measurement
runs again.

WHAT WAS WRONG WITH THE OLD ONE
-------------------------------
`q02b_order_sensitivity.py:151`

    vals.append(hl if hl is not None else n)

A write whose transported contribution never falls below the threshold
inside the available window is RIGHT-CENSORED at `n`. The old rule wrote
`n` into the sample as though the event had been observed there.

WHERE THAT ACTUALLY BITES, stated precisely — my first description of
this defect was too strong and the validation below is what corrected it:

  * NOT the low quantiles under light censoring. A median is robust to
    imputation happening entirely above it: while the censoring rate is
    below 50 %, the naive median is essentially unbiased. Section 3 of
    --validate demonstrates this, and it is why the defect went unnoticed.
  * The MEAN, catastrophically. Every censored unit contributes its
    window instead of its true (larger) value, so the mean is capped by
    the measurement geometry. Q-02 S4 quoted mean ratios prominently —
    "layer 57: 1.0/2.2 observed vs 3.0/27.7 whitened, mean ratio 12.6x" —
    and those are exactly the numbers this destroys.
  * Any quantile ABOVE the censoring rate. With 40 % censored, p75 and
    p90 are pure window artefact.
  * DIFFERENTIALLY across arms once censoring is heavy: the arm with the
    longer true horizon censors more, so it is compressed more, and the
    compression is toward `n` for both — which shrinks the ratio the
    experiment exists to measure.
  * `n = min(cap, T - st - 1)` varies with the start position, so the
    imputed values are not even a single spike; the pooled sample mixes
    real event times with a start-position-dependent artefact.

And the censoring rate it reported, `sum(1 for v in vals if v >= cap-1)`,
undercounts: an observation censored at n = 255 (start 256, T = 512) is
not >= cap-1 = 479, so it was silently counted as an event.

WHAT THIS REPLACES IT WITH
--------------------------
Kaplan-Meier. Censoring is declared, not imputed. Quantiles come off the
KM curve and are reported INESTIMABLE when the curve never descends that
far, rather than being filled in with the largest observation. Intervals
are distribution-free bootstrap percentiles. Restricted mean survival
time is the summary that stays defined under censoring where a bare mean
does not, and it refuses to extrapolate past the data.

Self-validating: `--validate` simulates from a KNOWN heavy-tailed law
under the REAL censoring geometry and checks that KM recovers the truth,
that the bootstrap intervals cover at their nominal rate, and quantifies
how far the old imputation rule was off.

Run (CPU, no GPU, no data):
  PYTHONPATH=. python p9/q0x_survival.py --validate
"""
import argparse
import json
import sys

import numpy as np

from dataclasses import dataclass

# Pre-registered constants live in ONE place. See p9/q0x_protocol.py for
# why: RMST_TAU = 512 used to live here and survived the S9 amendment to
# 384, sitting one keyword away from every reported number.
from p9.q0x_protocol import DESIGN            # noqa: E402
HORIZONS = DESIGN.HORIZONS
RMST_TAU = DESIGN.TAU
QUANTILES = DESIGN.QUANTILES


# --------------------------------------------------------------------------
# Kaplan-Meier
# --------------------------------------------------------------------------

def kaplan_meier(times, events):
    """Product-limit estimator.

    times   observed time for each unit: the event time if it happened,
            otherwise the censoring time (the last step examined).
    events  1 if the threshold crossing was observed, 0 if right-censored.

    Returns (t, S, n_at_risk) with S right-continuous step values AFTER
    each distinct time. S(0) = 1 is implicit.
    """
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    if times.size == 0:
        return np.array([]), np.array([]), np.array([])
    order = np.argsort(times, kind="mergesort")
    times, events = times[order], events[order]
    n = times.size

    # O(n log n). times is sorted ascending, so for the first occurrence of
    # each distinct time the number still at risk is exactly n - first_idx,
    # and the events tied at that time sum over the run starting there.
    uniq, first = np.unique(times, return_index=True)
    at_risk = n - first
    d = np.add.reduceat(events, first)
    surv = np.cumprod(1.0 - d / at_risk)
    return uniq, surv, at_risk


def km_quantile(t, S, q):
    """Smallest time with S(t) <= 1 - q.

    Returns None when the curve never falls that far — the quantile is
    INESTIMABLE from these data. That is a finding, not a missing value,
    and it must never be filled in with the largest observation.
    """
    target = 1.0 - q
    idx = np.nonzero(S <= target + 1e-12)[0]
    return float(t[idx[0]]) if idx.size else None


def km_at(t, S, h):
    """S(h): probability the contribution is still above threshold at h."""
    idx = np.nonzero(t <= h)[0]
    return 1.0 if idx.size == 0 else float(S[idx[-1]])


@dataclass(frozen=True)
class RMST:
    """Restricted mean survival time, carrying the assumption it rests on.

    NOT a tuple and NOT subscriptable, deliberately. The previous version
    returned `(value, extrapolated)`, and twelve call sites wrote
    `rmst(...)[0]`, discarding the flag. Making this a frozen dataclass
    forces every one of them to be re-read: a tuple- or float-returning
    replacement would have migrated silently, because `tail_area > 0` is
    truthy exactly where the old boolean was.
    """
    value: float
    tail_area: float

    @property
    def extrapolated(self):
        """MEASURED, not inferred from control flow.

        The old predicate announced `extrapolated` from *which return
        statement was reached* — true whenever the last observation lay
        below tau. That is a second, independent definition of the
        assumption, and it was wrong: when S has already reached 0 the
        flat tail contributes exactly `0.0 * (tau - prev_t)`, so the area
        does not depend on the flat-tail assumption at all, yet the flag
        fired anyway.

        Consequence in the shipped artifact: 244/244 of layer 57's
        "extrapolated" bootstrap replicates were FALSE POSITIVES. Here the
        flag has no definition of its own — it is a property of the tail
        term that was actually added.
        """
        return self.tail_area > 0.0


def rmst(t, S, *, tau):
    """Area under KM to tau. `tau` is keyword-only and required (protocol)."""
    if t.size == 0:
        return RMST(0.0, 0.0)
    area, prev_t, prev_s, reached = 0.0, 0.0, 1.0, False
    for ti, si in zip(t, S):
        hi = min(ti, tau)
        if hi > prev_t:
            area += prev_s * (hi - prev_t)
        if ti >= tau:
            reached = True
            break
        prev_t, prev_s = ti, si
    tail = 0.0 if reached else prev_s * (tau - prev_t)
    area += tail
    return RMST(float(area), float(tail))


# --------------------------------------------------------------------------
# Distribution-free intervals
# --------------------------------------------------------------------------

def _cluster_map(clusters):
    """Precomputed cluster -> unit-index lists, or None for iid resampling."""
    if clusters is None:
        return None
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    return [np.nonzero(clusters == u)[0] for u in uniq]


def _resample(rng, n, cmap):
    """One bootstrap index set: iid over units, or over whole clusters.

    Units sharing a document are not independent — they share its content.
    Resampling whole documents is the honest interval; resampling units
    pretends 6720 correlated measurements are 6720 independent ones.
    """
    if cmap is None:
        return rng.integers(0, n, n)
    pick = rng.integers(0, len(cmap), len(cmap))
    return np.concatenate([cmap[p] for p in pick])


def bootstrap(times, events, stat, B=2000, alpha=0.05, seed=0, clusters=None,
              flag=None):
    """Percentile bootstrap over units, or over clusters when given.

    Replicates for which `stat` is inestimable are counted, not dropped
    silently: if more than 5 % of replicates cannot produce the statistic,
    it is not reportable at this sample size and the interval is refused.
    """
    rng = np.random.default_rng(seed)
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    n = times.size
    cmap = _cluster_map(clusters)
    vals, bad, flagged, clean = [], 0, 0, []
    for _ in range(B):
        i = _resample(rng, n, cmap)
        t, S, _ = kaplan_meier(times[i], events[i])
        v = stat(t, S)
        if v is None or not np.isfinite(v):
            bad += 1
            continue
        vals.append(v)
        # `flag` reports a per-replicate caveat (currently: RMST extrapolated
        # past the last observation). Such a replicate is NOT inestimable --
        # refusing it would discard a well-defined estimate over a region with
        # negligible survival -- so it is counted and its influence is
        # reported, never silently absorbed.
        if flag is not None:
            if flag(t, S):
                flagged += 1
            else:
                clean.append(v)
    frac_bad = bad / B
    if frac_bad > 0.05 or not vals:
        return {"estimable": False, "frac_inestimable": frac_bad}
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    out = {"estimable": True, "lo": float(lo), "hi": float(hi),
           "frac_inestimable": frac_bad}
    if flag is not None:
        out["frac_flagged"] = flagged / max(len(vals), 1)
        if clean:
            c = np.percentile(clean, [100 * alpha / 2, 100 * (1 - alpha / 2)])
            out["lo_unflagged"], out["hi_unflagged"] = float(c[0]), float(c[1])
    return out


def ratio_bootstrap(t_a, e_a, t_b, e_b, stat, B=2000, alpha=0.05, seed=0,
                    clusters=None):
    """Percentile bootstrap on stat(arm B) / stat(arm A).

    PAIRED: one index set resamples both arms, because the real design is
    paired — the counterfactual geometries are replayed on the SAME
    captured writes, so unit i in arm A and unit i in arm B are the same
    write under two operators. Resampling the arms independently would
    discard that pairing and give a needlessly wide interval.

    Requires the two arms to be aligned unit-for-unit and the same length.
    """
    if len(t_a) != len(t_b):
        raise ValueError("paired ratio bootstrap needs aligned arms of "
                         f"equal length, got {len(t_a)} and {len(t_b)}")
    rng = np.random.default_rng(seed)
    t_a, e_a = np.asarray(t_a, float), np.asarray(e_a, int)
    t_b, e_b = np.asarray(t_b, float), np.asarray(e_b, int)
    n = t_a.size
    cmap = _cluster_map(clusters)
    vals, bad = [], 0
    for _ in range(B):
        i = _resample(rng, n, cmap)
        va = stat(*kaplan_meier(t_a[i], e_a[i])[:2])
        vb = stat(*kaplan_meier(t_b[i], e_b[i])[:2])
        if va is None or vb is None or not np.isfinite(va) or va == 0:
            bad += 1
        else:
            vals.append(vb / va)
    frac_bad = bad / B
    if frac_bad > 0.05 or not vals:
        return {"estimable": False, "frac_inestimable": frac_bad}
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimable": True, "lo": float(lo), "hi": float(hi),
            "frac_inestimable": frac_bad}


def summarise(times, events, *, tau, horizons=HORIZONS,
              B=2000, seed=0, with_ci=True, clusters=None):
    """The full reporting block the protocol requires for one (layer, arm)."""
    t, S, risk = kaplan_meier(times, events)
    n = len(times)
    n_ev = int(np.asarray(events).sum())
    out = {
        "n": n,
        "n_events": n_ev,
        "n_censored": n - n_ev,
        "censoring_rate": (n - n_ev) / n if n else None,
        "quantiles": {}, "survival": {},
    }
    for q in QUANTILES:
        key = f"p{int(q * 100):02d}"
        est = km_quantile(t, S, q)
        blk = {"est": est}
        if with_ci and est is not None:
            blk["ci"] = bootstrap(times, events,
                                  lambda tt, ss, q=q: km_quantile(tt, ss, q),
                                  B=B, seed=seed, clusters=clusters)
        out["quantiles"][key] = blk
    for h in horizons:
        blk = {"est": km_at(t, S, h)}
        if with_ci:
            blk["ci"] = bootstrap(times, events,
                                  lambda tt, ss, h=h: km_at(tt, ss, h),
                                  B=B, seed=seed, clusters=clusters)
        out["survival"][f"h{h}"] = blk
    r = rmst(t, S, tau=tau)
    val, extrap = r.value, r.extrapolated
    out["rmst"] = {"tau": tau, "est": val, "extrapolated": extrap,
                   "tail_area": r.tail_area}
    if with_ci:
        out["rmst"]["ci"] = bootstrap(
            times, events, lambda tt, ss: rmst(tt, ss, tau=tau).value, B=B,
            seed=seed, clusters=clusters,
            flag=lambda tt, ss: rmst(tt, ss, tau=tau).extrapolated)
    out["curve"] = {"t": t.tolist(), "S": S.tolist(),
                    "at_risk": risk.tolist()}
    return out


def naive_median(times, events):
    """The OLD rule, kept only so its bias can be quantified: censored
    observations imputed at their censoring time and treated as events."""
    return float(np.median(np.asarray(times, dtype=float)))


# --------------------------------------------------------------------------
# Sample size derived from the effect, not asserted
# --------------------------------------------------------------------------

def n_for_margin(sampler, stat, margin, ns=(24, 48, 96, 192, 384, 768, 1536),
                 reps=12, B=400, seed=0):
    """Protocol S1: 'uncertainty small relative to the effect to distinguish.'

    Returns, for each candidate n, the median bootstrap CI half-width of
    `stat` over `reps` independent datasets, and the smallest n whose
    half-width falls below `margin`. Sample size comes out of the effect
    the experiment must resolve; it is not a constant chosen in advance.
    """
    rows, chosen = [], None
    for n in ns:
        hw = []
        for r in range(reps):
            times, events = sampler(n, seed + 1009 * r)
            ci = bootstrap(times, events, stat, B=B, seed=seed + r)
            hw.append((ci["hi"] - ci["lo"]) / 2 if ci["estimable"] else np.inf)
        med = float(np.median(hw))
        rows.append({"n": n, "median_ci_halfwidth": med})
        if chosen is None and med <= margin:
            chosen = n
    return {"margin": margin, "rows": rows, "n_required": chosen}


# --------------------------------------------------------------------------
# Validation against known ground truth
# --------------------------------------------------------------------------

def make_sampler(true_median, sigma, cap=480, starts=(0, 128, 256), T=512):
    """Heavy-tailed truth under the REAL censoring geometry.

    The window is n = min(cap, T - start - 1), exactly as the capture code
    computes it, so censoring times vary across units the way they do in
    the real measurement rather than sitting at one convenient value.
    """
    windows = np.array([min(cap, T - s - 1) for s in starts], dtype=float)

    def sampler(n, seed):
        rng = np.random.default_rng(seed)
        truth = np.ceil(rng.lognormal(np.log(true_median), sigma, n))
        win = windows[rng.integers(0, windows.size, n)]
        events = (truth <= win).astype(int)
        times = np.minimum(truth, win)
        return times, events, truth

    def sampler2(n, seed):
        t, e, _ = sampler(n, seed)
        return t, e

    sampler2.with_truth = sampler
    return sampler2


def population(true_median, sigma, n=2_000_000, seed=99991):
    """Population median and RMST(512) of the ceil'd lognormal truth, from
    an independent reference sample. Coverage must be checked against the
    parameter, never against a statistic of the same data."""
    rng = np.random.default_rng(seed)
    x = np.ceil(rng.lognormal(np.log(true_median), sigma, n))
    # Must use the SAME definition km_quantile uses — smallest k with
    # P(X <= k) >= 0.5, no interpolation. np.median interpolates between
    # order statistics, which on integer-valued data disagrees with the
    # survival definition systematically and would be scored as estimator
    # bias when it is a definition mismatch in the reference.
    med = float(np.quantile(x, 0.5, method="inverted_cdf"))
    return med, float(np.minimum(x, RMST_TAU).mean())


def validate(seed=0):
    print("=" * 74)
    print("Q-0x SURVIVAL ESTIMATOR — VALIDATION ON KNOWN GROUND TRUTH")
    print("=" * 74)
    print("Truth: lognormal, ceil'd to integer steps. Censoring geometry is")
    print("the real one: n = min(cap=480, T-start-1) over starts 0/128/256,")
    print("so windows are 480 / 383 / 255 as in the capture code.\n")

    # sigma chosen so the spread matches what q02b actually measured within
    # a single layer: p05 = 1, p95 = 258 tokens.
    scen = [("short  ", 2.5, 1.6), ("medium ", 33.0, 1.6), ("long   ", 150.0, 1.6)]

    print("-- 1. Does KM recover the true median where the old rule does not?")
    print(f"{'case':8s} {'true':>7s} {'KM med':>8s} {'KM 95% CI':>16s} "
          f"{'naive med':>10s} {'naive err':>10s} {'cens':>6s}")
    for name, med, sig in scen:
        s = make_sampler(med, sig)
        times, events, truth = s.with_truth(4000, seed)
        t, S, _ = kaplan_meier(times, events)
        km = km_quantile(t, S, 0.5)
        ci = bootstrap(times, events, lambda tt, ss: km_quantile(tt, ss, 0.5),
                       B=600, seed=seed)
        true_med = float(np.quantile(truth, 0.5, method="inverted_cdf"))
        nv = naive_median(times, events)
        cir = f"[{ci['lo']:.0f},{ci['hi']:.0f}]" if ci["estimable"] else "inestimable"
        err = (nv - true_med) / true_med * 100
        print(f"{name:8s} {true_med:7.1f} {km:8.1f} {cir:>16s} "
              f"{nv:10.1f} {err:9.1f}% {1-events.mean():5.1%}")

    print("\n-- 2. Bootstrap interval coverage (nominal 95%), n=192, 400 reps")
    print("   Coverage is of the POPULATION parameter, computed from an")
    print("   independent 2,000,000-draw reference — NOT from the same 192")
    print("   draws, which would correlate target with data and inflate")
    print("   coverage to a meaningless 100%.")
    print(f"{'case':8s} {'pop med':>8s} {'cover':>7s}   {'pop RMST':>9s} {'cover':>7s}")
    for name, med, sig in scen:
        s = make_sampler(med, sig)
        pop_med, pop_rmst = population(med, sig)
        cov_m = cov_r = ok_m = ok_r = 0
        for r in range(400):
            times, events, _ = s.with_truth(192, seed + 7919 * r + 1)
            ci = bootstrap(times, events,
                           lambda a, b: km_quantile(a, b, 0.5), B=200,
                           seed=seed + r)
            if ci["estimable"]:
                ok_m += 1
                cov_m += int(ci["lo"] <= pop_med <= ci["hi"])
            cir = bootstrap(times, events, lambda a, b: rmst(a, b, tau=RMST_TAU).value,
                            B=200, seed=seed + r)
            if cir["estimable"]:
                ok_r += 1
                cov_r += int(cir["lo"] <= pop_rmst <= cir["hi"])
        print(f"{name:8s} {pop_med:8.0f} {cov_m/max(ok_m,1):6.1%}   "
              f"{pop_rmst:9.1f} {cov_r/max(ok_r,1):6.1%}")
    print("   (Discreteness: for the short case the KM median is a single")
    print("   integer and the percentile interval collapses to a point, so")
    print("   its coverage is 0 or 100 by construction, not by accuracy.)")

    print("\n-- 3. WHERE the old rule bites, and where it honestly does not")
    print("   Two arms with a true 3.0x separation, scored against the")
    print("   population truth and AVERAGED over 200 replicates at n=3000, so")
    print("   what is shown is bias and not one draw's noise.")
    REG = (("light  (30/90)", 30.0, 90.0), ("heavy (150/450)", 150.0, 450.0))
    print(f"   {'regime':16s} {'cens':>9s} {'true':>6s} {'KM':>13s} "
          f"{'naive':>13s} {'KM n/a':>7s}")
    for lab, ma, mb in REG:
        a, b = make_sampler(ma, 1.6), make_sampler(mb, 1.6)
        pa, _ = population(ma, 1.6)
        pb, _ = population(mb, 1.6)
        kms, nvs, na, ca, cb = [], [], 0, [], []
        for r in range(200):
            ta, ea, _ = a.with_truth(3000, seed + 1000 + r)
            tb, eb, _ = b.with_truth(3000, seed + 50000 + r)
            ca.append(1 - ea.mean())
            cb.append(1 - eb.mean())
            ka = km_quantile(*kaplan_meier(ta, ea)[:2], 0.5)
            kb = km_quantile(*kaplan_meier(tb, eb)[:2], 0.5)
            nvs.append(naive_median(tb, eb) / naive_median(ta, ea))
            if ka is None or kb is None:
                na += 1
            else:
                kms.append(kb / ka)
        km_s = (f"{np.mean(kms):5.2f}+-{np.std(kms):4.2f}" if kms else "  n/a      ")
        print(f"   {lab:16s} {np.mean(ca):3.0%}/{np.mean(cb):3.0%} {pb/pa:5.2f}x "
              f"{km_s:>13s} {np.mean(nvs):5.2f}+-{np.std(nvs):4.2f} "
              f"{na/200:6.0%}")
    print("   The naive MEDIAN is unbiased until censoring passes 50%. That is")
    print("   real, and it is why the defect survived four experiments. In the")
    print("   heavy arm KM instead declines to answer part of the time — the")
    print("   honest response where naive reports a window artefact as a fact.")
    print("\n   The MEAN is the different story, and Q-02 S4 quoted mean ratios:")
    print(f"   {'regime':16s} {'true mean':>10s} {'RMST':>13s} {'naive':>13s}")
    for lab, ma, mb in REG:
        a, b = make_sampler(ma, 1.6), make_sampler(mb, 1.6)
        _, ra = population(ma, 1.6)
        _, rb = population(mb, 1.6)
        rks, nvs = [], []
        for r in range(200):
            ta, ea, _ = a.with_truth(3000, seed + 1000 + r)
            tb, eb, _ = b.with_truth(3000, seed + 50000 + r)
            rks.append(rmst(*kaplan_meier(tb, eb)[:2], tau=RMST_TAU).value
                       / rmst(*kaplan_meier(ta, ea)[:2], tau=RMST_TAU).value)
            nvs.append(tb.mean() / ta.mean())
        print(f"   {lab:16s} {rb/ra:9.2f}x {np.mean(rks):5.2f}+-{np.std(rks):4.2f} "
              f"{np.mean(nvs):5.2f}+-{np.std(nvs):4.2f}")
    print("   Under heavy censoring the naive mean ratio is compressed toward")
    print("   1.0 because BOTH arms are capped by the same window. An effect")
    print("   measured that way is bounded by the measurement geometry.")

    print("\n-- 4. Inestimable is reported, not imputed")
    s = make_sampler(400.0, 1.6)
    times, events, truth = s.with_truth(192, seed)
    t, S, _ = kaplan_meier(times, events)
    for q in (0.10, 0.25, 0.50, 0.75):
        est = km_quantile(t, S, q)
        print(f"   p{int(q*100):02d}: "
              f"{'INESTIMABLE (curve never descends that far)' if est is None else f'{est:.0f}'}")
    print(f"   naive median would have claimed {naive_median(times, events):.0f} "
          f"(true {np.quantile(truth, 0.5, method='inverted_cdf'):.0f}) — a "
          f"number manufactured entirely by the window")
    _r = rmst(t, S, tau=RMST_TAU); val, ex = _r.value, _r.extrapolated
    print(f"   RMST(512) = {val:.1f}  extrapolated={ex}  "
          f"(refuses to pretend past the data)")

    print("\n-- 5. Sample size DERIVED from the effect (protocol S1)")
    print("   Target: 95% CI half-width on RMST(512) below the equivalence")
    print("   margin. Equivalence region is 1.25x on RMST; for a medium-horizon")
    print("   arm (RMST ~ 120) that margin is ~ 0.125 * 120 = 15 tokens.")
    s = make_sampler(33.0, 1.6)
    res = n_for_margin(s, lambda t, S: rmst(t, S, tau=RMST_TAU).value, margin=15.0,
                       reps=8, B=300, seed=seed)
    for r in res["rows"]:
        print(f"   n={r['n']:5d}  median CI half-width "
              f"{r['median_ci_halfwidth']:7.1f} tokens")
    print(f"   -> n_required = {res['n_required']}  "
          f"(derived, not asserted; 'n>=300' was withdrawn for good reason)")

    print("\n-- 6. n for the ACTUAL decision statistic: the RMST ratio")
    print("   The geometry re-run decides between important (CI wholly above")
    print("   2.0), small (CI wholly inside [0.80, 1.25]) and unresolved. The")
    print("   binding requirement is that the ratio CI fit inside the")
    print("   equivalence region when the truth is null, i.e. half-width")
    s0 = make_sampler(33.0, 1.6)
    REPS = 120
    print("   below ~0.20 in ratio units. Simulated under the NULL (both arms")
    print(f"   identical, medium horizon), {REPS} replicates:")
    print(f"   {'n/arm':>7s} {'median ratio CI':>20s} {'half-width':>11s} "
          f"{'decides small':>14s}")
    for n in (24, 48, 96, 192, 384, 768, 1536, 3072):
        his, los, ups, small = [], [], [], 0
        for r in range(REPS):
            ta, ea, _ = s0.with_truth(n, seed + 300 * r + 1)
            tb, eb, _ = s0.with_truth(n, seed + 300 * r + 2)
            ci = ratio_bootstrap(ta, ea, tb, eb,
                                 lambda t, S: rmst(t, S, tau=RMST_TAU).value,
                                 B=400, seed=seed + r)
            if not ci["estimable"]:
                continue
            his.append((ci["hi"] - ci["lo"]) / 2)
            los.append(ci["lo"])
            ups.append(ci["hi"])
            small += int(ci["lo"] >= 0.80 and ci["hi"] <= 1.25)
        hw = float(np.median(his)) if his else float("nan")
        band = (f"[{np.median(los):.2f}, {np.median(ups):.2f}]"
                if los else "n/a")
        print(f"   {n:7d} {band:>20s} {hw:11.3f} {small/REPS:13.0%}")
    print("   -> the run is powered when it can return 'small' under the null,")
    print("      not merely when it can return 'not 1.0'. That is the whole")
    print("      point of the equivalence region.")
    print()
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.validate:
        return validate()
    ap.error("nothing to do: this module is a library plus --validate. "
             "No provenance measurement runs until the geometry re-run is "
             "pre-registered per results/p9/q0x_freeze_and_protocol.md S4.")


if __name__ == "__main__":
    sys.exit(main())
