# 8D.1 wave 2 (48k-cosine discrimination) — results and prediction scorecard

2026-08-16. Follow-up to `8d1_wave1_analysis.md`; 6 runs on the same fleet,
48k single-cosine protocol (§2.3), configs chosen by the pre-stated rule.

## Results vs the wave-2 pre-registrations

| config | wave 1 (24k cosine) | wave 2 (48k cosine) | prediction → verdict |
|---|---|---|---|
| r_i1d1 | 0.887, climbing at cap | **flat, max 0.305** | "acquires by 30–40k" → **REFUTED** |
| r_i1d2 | 0.820, climbing at cap | **flat, max 0.316** | "acquires by 30–40k" → **REFUTED** |
| r_i0d0 | flat 0.26 | **acquired @27.5k** (0.992) | "stays flat" → **REFUTED** |
| r_i2d0 | flat 0.32 | **acquired @17k** (0.938) | "stays flat" → **REFUTED** |
| d_i0d0 | flat 0.29 | censored, **0.652 and rising** | "stays flat" → refuted in direction |
| d_i1d1 | flat 0.26 | flat 0.301 | "stays flat" → consistent |

Both wave-2 readings offered in wave 1 ("slowdown" vs "init-dominance")
are **dead as stated**. Per-(init,data) outcomes do not transfer across
schedules in either direction: the schedule that rescues i0/i2 strands i1.
Note the wave-2 protocol changes the whole LR *path*, not just the budget —
with fixed init and data seeds the parameter trajectory differs from step
~200 on, so wave 2 could never have tested "would wave-1 trajectories have
continued"; it tests the 48k protocol as a protocol. (This limitation was
inherent to the §2.3 single-cosine design; recorded rather than excused.)

## What waves 1+2 jointly support

1. **Cold acquisition is a stochastic draw with schedule-dependent rate.**
   Raw: 1/9 under the 24k cosine vs 2/4 under the 48k cosine (n tiny; wave
   3 exists to put CIs on exactly this). Denom: 0/9 vs 0/2, but d_i0d0's
   0.652-and-rising is the first denom escape-signature under the fixed
   mask.
2. **Within-protocol init structure was real but is protocol-conditional.**
   i1's 3/3-vs-0/6 sweep under 24k (Fisher p≈0.012) does not carry to 48k.
   "Good init" is not a stable property of the init.
3. **Per-cell n=1 inference is the trap the review named** (rev_methods
   M2/M3/M6): four of my six wave-2 cell predictions were wrong. The unit
   of inference for acquisition claims is the protocol-level rate, with
   seed counts sized for it. This is now demonstrated inside the phase's
   own record, on the designer's own predictions.

## Wave 3 (launched 13:33Z, fleet of 6): protocol-rate estimation

3 arms × 10 **fresh** init seeds (10–19), data seed fixed at 0, raw norm:
- **A**: 24k cosine (the wave-1 protocol) — rate baseline.
- **B**: 48k cosine — budget+shape.
- **C**: 24k budget with `--lr-horizon 48000` (48k-shaped cosine truncated
  at cap; trainer flag added, CRITICAL_ARGS member, harness-verified) —
  **dissociates decay shape from budget at matched steps**.

Pre-registered readings: P(A) ≪ P(C) ⇒ decay shape is the lever at fixed
budget; P(C) ≈ P(A) ≪ P(B) ⇒ budget (time at moderate LR), not shape;
P(B) ≈ P(A) ⇒ wave-2's 2/4 was luck and the schedule story collapses.
Endpoint: cold-acquisition rate per arm with Wilson CIs; steps-to-criterion
survival curves secondary. The winning protocol becomes the phase default
(P8_DESIGN §2.3 amendment) before any 8B arm launches.
