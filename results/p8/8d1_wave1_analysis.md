# 8D.1 lottery decomposition — wave 1 (18 runs, cloud fleet), preliminary

2026-08-16. First training block of Phase 8 (P8_DESIGN §6, 8D.1). 3×3
{--seed-init}×{--seed-data} on B0 mult-32, F3 recipe, per norm (raw + denom),
24k cap, criterion gate n=256 bf16 (prereg gate_dtype.md), **first runs ever
trained under the corrected loss mask** (prereg loss_mask.md — a known
distribution change vs P7). Fleet: 6× RunPod secure 4090, pinned cu126 image;
per-instance jsonls under `fleet/`, merged under `fleet/merged/`; manifest
sha f7e4e70abe9c6e35.

## Outcome table (criterion = gate_k4 ≥ 0.9 twice, cold within 24k)

| tag | final_it | max gate_k4 | criterion |
|---|---|---|---|
| lot_r_i0d0 | 24k | 0.262 | — |
| lot_r_i0d1 | 24k | 0.277 | — |
| lot_r_i0d2 | 24k | 0.301 | — |
| lot_r_i1d0 | 12.5k | 0.938 | **10k** |
| lot_r_i1d1 | 24k | 0.887 | — (climbing at cap) |
| lot_r_i1d2 | 24k | 0.820 | — (climbing at cap) |
| lot_r_i2d0 | 24k | 0.320 | — |
| lot_r_i2d1 | 24k | 0.285 | — |
| lot_r_i2d2 | 24k | 0.305 | — |
| lot_d_i0d0..i2d2 (9) | 24k | 0.22–0.29 | — (all flat) |

raw: 1/9 cold; denom: 0/9 cold. The 16 non-i1-raw runs sit flat at the
query-blind plateau (≈0.25 = 1/K chance at K4).

## The decomposition (the question 8D.1 exists to answer)

**Acquisition variance is carried almost entirely by the init seed.**
Raw norm, by init: i0 = {0.26, 0.28, 0.30}; **i1 = {acquired@10k, 0.887,
0.820}**; i2 = {0.32, 0.29, 0.30}. Every data stream under init 1 leaves the
basin; no data stream under init 0/2 does. Within-init spread is small;
between-init spread is the whole effect. Denom shows no escape under any of
the 9 combinations at this cap.

## Confound, stated up front

This is the first grid under the fixed loss mask (41.5% of previously-trained
severed answer tokens now masked). P7's cold rates (raw 2/2, denom 1/4) are
NOT comparable — different training distribution. Whether the fixed
distribution *slows* acquisition (right-shifted steps-to-criterion; the two
i1 near-misses were still climbing at cap) or *hardens* the basin is exactly
what wave 2 discriminates.

## Wave 2 (pre-specified, launched 12:41–12:47Z on the same fleet)

48k single-cosine cap (§2.3 speed-run protocol), 6 configs by fixed rule:
both raw near-misses (max>0.5: r_i1d1, r_i1d2), lexicographically-first flat
config per {raw i0, raw i2, denom i0, denom i1} → r_i0d0, r_i2d0, d_i0d0,
d_i1d1. Tags lot48_*. Predictions, recorded before results: near-misses
acquire by ~30–40k (slowdown reading); flat configs stay flat (init-dominance
reading). Near-misses flat at 48k would refute the slowdown reading; flat
configs acquiring would weaken init-dominance toward budget-dominance.

## Immediate design implications if wave 2 confirms

1. "n seeds" budgeting means n **init** seeds (M17's question answered).
2. 8D.2 restart-on-stall should resample **init only** — and the flat-vs-
   climbing signature is visible by ~6–10k (gate ≈0.3 vs ≈0.5+), making a
   cheap early-stopping policy plausible.
3. Caps re-priced: under the fixed mask, 24k is too short for the
   steps-to-criterion distribution; 48k confirmed-or-not by wave 2.
4. Denom's lottery is worse than P7 suggested under the new distribution;
   the raw default (§2.2) is validated hard.

Ops note: 18/18 runs completed across 6 lanes in ~2.6 h wall; 3 stuck-boot
hosts terminated and replaced (~$1 total waste); grid cost ≈ $8.
