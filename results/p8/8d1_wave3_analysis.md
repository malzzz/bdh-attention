# 8D.1 wave 3 — protocol-rate estimation: the 48k cosine is the phase default

2026-08-16. 30 runs, 3 protocol arms × 10 fresh init seeds (10–19), data
seed 0, raw norm, B0 mult-32, fleet of 6 (manifest LPT, makespan 200 min).

## Rates (criterion = gate_k4 ≥ 0.9 twice, cold, within the arm's cap)

| arm | protocol | acquired | Wilson 95% |
|---|---|---|---|
| A | 24k cosine (wave-1/P7-style fast decay) | **0/10** | [0.00, 0.28] |
| B | 48k cosine (slow decay, 2× budget) | **4/10** | [0.17, 0.69] |
| C | 24k budget, 48k-shaped cosine (--lr-horizon 48000) | **1/10** | [0.02, 0.40] |

A-vs-B: Fisher one-sided p ≈ 0.043. C sits with A (1/10 vs 0/10, ns), not
with B. Pooled across waves (same protocols): A-style 1/19 ≈ 5%; B-style
6/14 ≈ 43% — an ~8× rate difference.

## Reading, per the pre-registered menu

**"P(C) ≈ P(A) ≪ P(B) ⇒ budget (time at moderate LR), not shape."** That is
the reading the data selects — with a sharpening the detail supports: 3 of
B's 4 acquisitions landed at 41k–44.5k, *beyond the 24k budget entirely*,
and C's censored tail is thick with climbers (0.70, 0.77, 0.80 at cap; A's
own tail has 0.85–0.90 near-misses). Escape looks like a waiting-time
process at moderate LR: the shape helps only by extending time at useful
LR, and truncating at 24k cuts the waiting-time distribution's mass
regardless of shape. Even 48k truncates the right tail (B's acquisitions
cluster late); longer horizons plausibly buy more, at linear cost — an open
knob, not tonight's question.

## Decisions (P8_DESIGN §A3 amendment)

1. **Default acquisition protocol for all Phase-8 training arms: 48k single
   cosine** (speed-claim arms already used 48k per §2.3; this makes it the
   capability-arm default too and replaces the 24k+warm-extension pattern
   for cold acquisition).
2. **Seed budgets from the measured rate** (p̂ ≈ 0.4 at 48k): P(≥1
   acquisition) ≈ 0.78 at 3 seeds, ≈ 0.92 at 5 — capability cells that
   need an acquired checkpoint get 5 init seeds; rate-comparison cells get
   10 (CI width per above).
3. Init seeds are the sampling axis (data-seed effects were secondary in
   every wave); wave-1's per-init "dominance" does not generalize and is
   demoted to a protocol-conditional observation.
4. The near-miss tails (0.7–0.9 at cap) suggest a cheap salvage: the §6d
   warm-extension eligibility (gate > 0.3 and rising) would fire on 3/10 A
   and 4/10 C runs — retained as the rescue path for capability
   checkpoints, never for rate statistics (M4 discipline unchanged).

## Ops

18+6+30 = 54 fleet runs today, 0 failed runs, 3 stuck-boot pods replaced;
fleet wall ~6 h; spend ≈ $27 of the authorized budget. Fleet terminated
after checkpoint retrieval; artifacts on /data + / mirror + lacie RAID5.
