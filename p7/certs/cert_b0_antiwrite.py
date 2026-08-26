"""B0 anti-write expressibility certificate (rev_theory T8; P8_DESIGN §0).

Claim certified: the UNMUTATED architecture (B0 — additive writes, raw
norm, RoPE on, shared weights, 2 levels) expresses retrieve-then-speak
erasure: at an update token, level 1's read at addr(A) retrieves the old
value; a value-agnostic retract-rule family asserts −g·(retrieved value)
into the residual; level 2's ordinary additive write deposits that
anti-payload at an address overlapping the original binding's level-2
write; the probe — whose say rules are m2-conjunctive and therefore read
only level-2 state — sees the old payload cancelled and answers the NEW
binding. This is the theory's licensed anti-write (ANALYSIS §4: "payloads
are exactly cancelable... the eraser must look like what it erases"),
built in C6's two-phase structure and used for erasure.

Construction (hand-set weights via the bdh-investigation WeightBuilder,
run on the gated MirrorBDH; pristine-mirror cross-check asserted 0.0):
  - keys {A, D}, values {B, C, E}; composite assertion tokens (C4 style):
    bind = key+val, update = key+val+upd, probe = key+Q; BETA=0.55 common;
  - addr(K) on slow RoPE pairs responds to K (gain gA) and to upd (gain
    gU — the write-mass boost that lets one anti-write cancel ~two binds);
  - mark rule stamps m2 into every level-1 output: level-2 state values
    carry m2, level-1 values do not — the say rules' conjunction on m2 is
    what makes "which level's state answers" a designed choice;
  - retract_X (X over ALL values, symmetric): open on upd, test
    X − θ·common in the read, conclude −g·X. The episode's content decides
    which retraction fires (the read must contain X positively — ReLU);
  - say_X: open on Q, test X + λ·m2 − μ·common, conclude ans_X. Decision
    rule: answer = argmax ans_X; margins are differences (C6 convention).

Frozen constants (grid-searched over (g, gU) on the primary cell before
freezing; the search is legitimate for an expressibility certificate —
any weights are admissible — and the frozen values are committed here):
  gA=1.0 gU=0.6 g=2.0 theta=0.4 lam=2.5 mu=1.1 om=0.05 orr=0.2 oq=0.2
  gm=gf=1.0, d=64, n=8192, BETA=0.55.

Cells and bars (margin bar 0.2 = C6's; g0 = same weights, retract gain 0):
  1 flip      bind D→E; bind A→B ×2; upd A→C; probe A  @g*: ansC−ansB>0.2
  2 mass-war  same episode @g0: ansB−ansC > 0.2 (without the anti-write
              the old binding wins — the flip is the anti-write's doing;
              the C write path is IDENTICAL in both, only −B changes)
  3 symmetry  bind A→C ×2; upd A→B  @g*: ansB−ansC > 0.2 (value-agnostic)
  4 no-update bind A→B ×2, no upd  @g*: ansB−ansC > 0.2 (retract quiet)
  5 isolation probe D after cell-1 episode @g*: ansE−max(ansB,ansC) > 0.2
  6 state     cell-1 L2-read B-projection: |@g*| ≤ 0.10·(@g0) — ≥90%
              cancellation of the stored old payload
Reported without bars (the certificate's measured BOUNDARY — the honest
part of the finding): old-mass slope m1=1..4, rebind chain R=1..3, gap
robustness 1..12. A fixed-gain anti-write cancels a bounded payload: the
LN'd read saturates, so retraction magnitude cannot scale with stored
mass — the construction fails at old-mass ≥ 3 and chain depth ≥ 3.

Usage: PYTHONPATH=/data/alchemical-rabbit/bdh-attention python p7/certs/cert_b0_antiwrite.py
Output: results/p8/certs/cert_b0_antiwrite.json
"""

import json
import sys

import torch

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
sys.path.insert(0, "/data/alchemical-rabbit/bdh-investigation/constructions")  # READ-ONLY

from common import Vocab, WeightBuilder, proj      # noqa: E402
from p7.certs.mirror_ext import MirrorBDH          # noqa: E402

OUT = "/data/alchemical-rabbit/bdh-attention/results/p8/certs/cert_b0_antiwrite.json"

d, n = 64, 8192
KEYS, VALS = ["A", "D"], ["B", "C", "E"]
V = Vocab(KEYS + VALS + ["upd", "Q", "m2", "common", "floor", "pad"]
          + ["ans" + x for x in VALS], d)
BETA = 0.55

# Frozen constants (see docstring; searched then frozen 2026-08-16).
P = dict(gA=1.0, gU=0.6, gm=1.0, gf=1.0, om=0.05, orr=0.2,
         g=2.0, theta=0.4, lam=2.5, mu=1.1, oq=0.2)
MARGIN_BAR = 0.2
CANCEL_BAR = 0.10           # |readB@g*| <= 0.10 * readB@g0


def tok(*parts):
    v = torch.zeros(d, dtype=torch.float64)
    for p in parts:
        v = v + V.e[p]
    v = v / max(1, len(parts)) ** 0.5
    return (1 - BETA ** 2) ** 0.5 * v + BETA * V.e["common"]


def build(g_retract):
    W = WeightBuilder(d, n)
    for i, K in enumerate(KEYS):
        adim, _ = W.pair_dims(W.slow_pair(i))
        W.set_addr(adim, V.e[K], gain=P["gA"])
        W.set_addr(adim, V.e["upd"], gain=P["gU"])
    mdim, _ = W.pair_dims(W.slow_pair(4))
    W.set_rule(mdim, open_on=V.e["common"], test=V.e["common"],
               conclude=P["gm"] * V.e["m2"], open_gain=P["om"])
    fdim, _ = W.pair_dims(W.slow_pair(5))
    W.set_rule(fdim, open_on=V.e["common"], test=V.e["common"],
               conclude=P["gf"] * V.e["floor"], open_gain=P["om"])
    for k, X in enumerate(VALS):
        rdim, _ = W.pair_dims(W.slow_pair(6 + k))
        W.set_rule(rdim, open_on=V.e["upd"],
                   test=V.e[X] - P["theta"] * V.e["common"],
                   conclude=-g_retract * V.e[X], open_gain=P["orr"])
        sdim, _ = W.pair_dims(W.slow_pair(10 + k))
        W.set_rule(sdim, open_on=V.e["Q"],
                   test=V.e[X] + P["lam"] * V.e["m2"]
                        - P["mu"] * V.e["common"],
                   conclude=V.e["ans" + X], open_gain=P["oq"])
    return W


def run(stream, g_retract):
    W = build(g_retract)
    m = MirrorBDH(W.E.unsqueeze(0), W.Ev.unsqueeze(0), W.D, n_layer=2,
                  norm="raw", rope=True)
    h = torch.stack([tok(*s) if isinstance(s, tuple) else tok(s)
                     for s in stream])
    out, tr = m.forward(h, trace=True)
    q = out[-1]
    r2 = tr[1]["read"][0, -1]                       # L2 read at probe
    return {**{"ans" + X: proj(q, V.e["ans" + X]).item() for X in VALS},
            **{"read" + X: proj(r2, V.e[X]).item() for X in VALS}}


PAD = "pad"


def ep_flip(m1=2, gap=1):
    G = [PAD] * gap
    s = [PAD, ("D", "E")] + G
    for _ in range(m1):
        s += [("A", "B")] + G
    return s + [("A", "C", "upd")] + G + [("A", "Q")]


def ep_sym():
    return [PAD, ("D", "E"), PAD, ("A", "C"), PAD, ("A", "C"), PAD,
            ("A", "B", "upd"), PAD, ("A", "Q")]


def ep_noupd():
    return [PAD, ("D", "E"), PAD, ("A", "B"), PAD, ("A", "B"), PAD,
            PAD, PAD, ("A", "Q")]


def ep_chain(R):
    vals = ["C", "E", "C"]                          # B -> C -> E -> C
    s = [PAD, ("A", "B"), PAD]
    for r in range(R):
        s += [("A", vals[r], "upd"), PAD]
    return s + [("A", "Q")]


def main():
    res = {"constants": dict(P), "margin_bar": MARGIN_BAR,
           "cancel_bar": CANCEL_BAR, "d": d, "n": n, "beta": BETA}
    g = P["g"]

    f1 = run(ep_flip(), g)
    f0 = run(ep_flip(), 0.0)
    sy = run(ep_sym(), g)
    nu = run(ep_noupd(), g)
    iso = run(ep_flip()[:-1] + [("D", "Q")], g)

    cells = {
        "1_flip_gstar": {"margin": f1["ansC"] - f1["ansB"], **f1},
        "2_masswar_g0": {"margin": f0["ansB"] - f0["ansC"], **f0},
        "3_symmetry": {"margin": sy["ansB"] - sy["ansC"], **sy},
        "4_noupdate": {"margin": nu["ansB"] - nu["ansC"], **nu},
        "5_isolation": {"margin": iso["ansE"] - max(iso["ansB"],
                                                    iso["ansC"]), **iso},
    }
    cancel = abs(f1["readB"]) / f0["readB"]
    cells["6_state_cancellation"] = {
        "readB_gstar": f1["readB"], "readB_g0": f0["readB"],
        "readC_gstar": f1["readC"], "readC_g0": f0["readC"],
        "residual_fraction": cancel}
    ok = all(c["margin"] > MARGIN_BAR for k, c in cells.items()
             if "margin" in c) and cancel <= CANCEL_BAR
    res["cells"] = cells

    res["boundary"] = {
        "oldmass_slope": [
            {"m1": m1, "margin_gstar":
             (lambda r: r["ansC"] - r["ansB"])(run(ep_flip(m1), g)),
             "margin_g0":
             (lambda r: r["ansC"] - r["ansB"])(run(ep_flip(m1), 0.0))}
            for m1 in (1, 2, 3, 4)],
        "rebind_chain": [
            {"R": R, "last_val": ["C", "E", "C"][R - 1],
             "margin_gstar": (lambda r, lv: r["ans" + lv] - max(
                 r["ans" + X] for X in VALS if X != lv))(
                 run(ep_chain(R), g), ["C", "E", "C"][R - 1])}
            for R in (1, 2, 3)],
        "gap_robustness": [
            {"gap": gp, "margin_gstar":
             (lambda r: r["ansC"] - r["ansB"])(run(ep_flip(2, gp), g))}
            for gp in (1, 3, 6, 12)],
    }

    # pristine-mirror cross-check (ties the cert to bdh-investigation's
    # own gated artifact, not only to MirrorBDH)
    from bdh_level import BDHLevel
    W = build(g)
    h = torch.stack([tok(*s) if isinstance(s, tuple) else tok(s)
                     for s in ep_flip()])
    qp = BDHLevel(W.E, W.Ev, W.D, n_layer=2, rope=True).forward(h)[-1]
    m = MirrorBDH(W.E.unsqueeze(0), W.Ev.unsqueeze(0), W.D, n_layer=2,
                  norm="raw", rope=True)
    xdiff = (qp - m.forward(h)[-1]).abs().max().item()
    res["pristine_crosscheck_maxdiff"] = xdiff
    ok = ok and xdiff < 1e-9

    res["verdict"] = "PASS" if ok else "FAIL"
    for k, c in cells.items():
        mg = c.get("margin")
        print(f"  {k:22s} " + (f"margin {mg:+.3f}" if mg is not None else
              f"residual_fraction {c['residual_fraction']:.3f} "
              f"(readB {c['readB_g0']:+.3f} -> {c['readB_gstar']:+.3f})"))
    print(f"  boundary oldmass m1=1..4 margins: "
          + " ".join(f"{r['margin_gstar']:+.3f}"
                     for r in res["boundary"]["oldmass_slope"]))
    print(f"  boundary chain R=1..3 margins:   "
          + " ".join(f"{r['margin_gstar']:+.3f}"
                     for r in res["boundary"]["rebind_chain"]))
    print(f"  gap 1/3/6/12 margins:            "
          + " ".join(f"{r['margin_gstar']:+.3f}"
                     for r in res["boundary"]["gap_robustness"]))
    print(f"  pristine cross-check: {xdiff:.1e}")
    print(f"B0 ANTI-WRITE CERTIFICATE: {res['verdict']}")
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[saved {OUT}]")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
