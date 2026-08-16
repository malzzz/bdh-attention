# 8E.1 — the n≫d behavioral clause closes positive (mult-128, 3 seeds)

2026-08-16. B0 mult-128 (N=4096/head — the paper's bet), raw norm, F3,
48k single cosine (§A3 protocol), seeds i0/i1/i2 × data seed 0. Fleet-2.

| run | outcome | max gate_k4 | criterion |
|---|---|---|---|
| m128_i0 | censored | **0.906** (touched bar once; no consecutive pair) | — |
| m128_i1 | **acquired** | 0.957 | 45.5k |
| m128_i2 | **acquired** | 0.965 | 44k |

**Verdict**: cold acquisition at mult-128 is 2/3 by the criterion letter and
3/3 by behavioral emergence (i0 sits at the bar at cap; §6d-eligible by any
reading). R7's dissociation ("storage scales with n; selection acquisition
doesn't follow") is amended: **selection follows too, given time at moderate
LR** — P7's single-seed mult-128 failure was the 24k protocol, not the
width. At these n, width is neutral-to-favorable for acquisition (compare
wave-3 mult-32 raw: 4/10 at the same protocol; small n both sides).

Unlocked: 8E.2 (monosemanticity/WriteSAE battery) now has two behaviorally
live wide checkpoints (ckpt_m128_i1/i2.pt, disk + mirrors). Criterion-met
steps 44k/45.5k also confirm the §A3 waiting-time picture at width: both
crossings land in the protocol's extended runway.
