VERDICT: WEAKENED — corrected central statement: "The Hebbian state is a learnable content-addressable memory (causally verified by write-set surgery and fresh-seed batteries), and the blocker was the loss landscape — but replication is 3-of-4 runs not 2-of-2 seeds, the capacity-null comparison reverses sign under a fair null, and two of R1f's four readings do not survive."

**1. Ledger**

| Claim | Verdict |
|---|---|
| R1c headline "BDH learns content addressing" (P7_RESULTS.md:133-137) | SURVIVES (fresh-seed re-runs within CI; surgery causal) — add H7 note: tracking 0.78-0.88, leak 0.29-0.77 fail the pre-registered bars (P7_DESIGN.md:99-104) |
| Eval leakage-free | WEAKENED (wording): "answer never in context" false as written; substantive leakage attacks all failed |
| R1f Reading 1 "replicates across both seeds" (P7_RESULTS.md:227-229) | REFUTED as written: undisclosed failed same-config seed-1 run (bdh32d_f3_s1.log, censored=True @24k, gate ≤0.36) overwrote ckpt_bdh32d_f3_s1.pt; published s1 battery (step 17000) unreproducible — 3 independent referees confirmed |
| R1f Reading 2 "2–5×" (P7_RESULTS.md:230) | WEAKENED → ~1.5–4.6× under single step convention (BDH rows 15k/16.5k/14.5k/34.5k vs 7.5k/9.5k) |
| R1f Reading 3 "raw fastest cold; K8 tracks consolidation" (P7_RESULTS.md:232-236) | REFUTED: own table has denom s1 17k < raw 18.5k; raw s1 (least-trained) K8 0.805 kills the consolidation story |
| R1d "rotation is an acquisition scaffold" (P7_RESULTS.md:154-164) | WEAKENED → strong accelerant, plausibly scaffold; F3-scoped; "zero positional information" → "no positional encoding (causal-order/denominator cues remain)"; "never left basin" SURVIVES both seeds |
| R2 "far below independent-code null" (P7_RESULTS.md:192-194) | REFUTED: null grants one-write/value-bound storage the architecture cannot express; burden-matched null ~0.11 < trained 0.25 — training *beats* the fair bound |
| R2 "M* ≈ 8" (P7_RESULTS.md:184) | WEAKENED: stated rule gives M*=4 (M=8 EM 0.484); n=64, single seed, unflagged |
| R0b "coherent-crosstalk law, observed" (P7_RESULTS.md:46-50) | WEAKENED: curves valid; attribution refuted (independent-code template-burden null reproduces them at both N) |
| R3 deletion/transplant (P7_RESULTS.md:201-206) | SURVIVES (replicated on s0x, fresh seed, plus new donor_only control = 0.000) |
| R3 channel split 0.36/0.06 (P7_RESULTS.md:207-209) | WEAKENED: s0-specific (s0x static-only = 1.00) |
| R4 depth boundaries (P7_RESULTS.md:243-246) | WEAKENED: dome at trained L survives all arms; "L4→0, L8 0.35-0.73" contradicted by committed battery_bdh32d_f3_s1.json (L4 0.51, L8 0.97) |
| Arithmetic (EMs, CIs, blind/leak, stored-mass) | SURVIVES (all reproduce) |
| Docs properly scoped | REFUTED |

**2. Must-land corrections (exact replacements)**

1. P7_RESULTS.md:227-229 → "Content addressing replicated in 3 of 4 completed rope-BDH training runs (both norms; K4 ≥ 0.90, blindness 0.00). Disclosure: a second identically-configured seed-1 denom run ran 24k steps without acquiring (gate_k4 ≤ 0.36, censored; bdh32d_f3_s1.log) and its checkpoint overwrote ckpt_bdh32d_f3_s1.pt; the successful 17k run survives only as jsonl+battery and is not reproducible from artifacts."
2. P7_RESULTS.md:216-222 steps column, single convention: 7.5k / 9.5k / 34.5k (24k+10.5k warm) / 15k / 16.5k / add raw s1 14.5k; Reading 2 and P7_RESEARCH.md:325: "BDH needs ~1.5–4.6× the control's steps."
3. P7_RESULTS.md:232-236 and P7_RESEARCH.md:319-321 → "Raw reached criterion cold in both seeds (14.5k/16.5k) where denom did once (15k) and was censored once; K8 varies 0.255–0.825 uncorrelated with post-criterion training (raw s1, least-trained: 0.805) — no norm-level speed or capacity ordering is supported at n=2 seeds."
4. P7_RESULTS.md:192-194 and P7_RESEARCH.md:306-307 → "the one-write, value-bound-to-read-key null (1.00 @M=32) is structurally easier than the architecture can express; against a null carrying the real 7-writes-per-fact burden and measured key→value route, trained retrieval (0.25) sits above the independent-code baseline (~0.11)."
5. P7_RESULTS.md:49-50 → "n-scaling inert at matched density; a template-burden null with independent codes reproduces both curves, so inertness attributes to write structure, not code coherence alone."
6. P7_RESULTS.md:184 → "M* by the stated EM≥0.5 rule is 4 (M=8: 0.484, 31/64; n=64 probes, single seed, pilot)."
7. P7_RESULTS.md:154-164 → NOROPE's corrected statement verbatim; P7_RESEARCH.md:312 drop "(seed-split)" — both seeds fail identically (s1x K4 0.28, blind 1.00); flag the s1x extension's §6d eligibility violation (gate 0.281 at cap).
8. P7_RESULTS.md:207-209 append "(s0-specific: on s0x, static-only carries 1.00)".
9. P7_RESULTS.md:243-246 → DEPTH's corrected statement (L≤3 and L≥12 → ~0 everywhere; L4 spans 0.00–0.51, L8 0.35–0.97 across arms).
10. train.py:8 / P7_DESIGN.md:60-61 → "the answer appears exactly once, inside the probed fact; never in the probe, never teacher-forced after it."
11. P7_RESEARCH.md:290 → 0.945/0.00/0.01, cite battery_bdh32d_f3_s0x.json.
12. Commit results/p7/battery_bdh32r_f3_s1.json (currently untracked but load-bearing).

**3. Missing entirely (ranked by impact)**

1. **Seed-1 denom re-run + fast-path training-parity check.** The lost checkpoint and 1-of-2 acquisition record leave the headline replication resting on one cold seed + one warm extension; the failed twin ran the R5 fast path, so R5's training-equivalence gate (P7_RESULTS.md:255-260) demonstrably did not prevent a divergent outcome — this is the single most conclusion-changing gap.
2. **Burden-matched null in the committed capacity instrument** (capacity.py:159-182) — flips H6's sign.
3. **H7 adjudication**: wrong-key leak ≤0.10 fails 3/4 BDH arms and both controls; amend the pre-registration or mark arms non-compliant.
4. **No-RoPE necessity**: censored ≠ cannot (P7_DESIGN.md:66); a longer-budget run or explicit accelerant-only claim.
5. **n/pilot flags** for R2 (n=64, 1 seed), R3 (n=100, 1 seed), R4 (seed-0-heavy); commit donor_only (0.000) and run the never-run re-rotation transplant (surgery.py:8-9); note fixed gate seed 777 non-independence (train.py:40-48).

**4. Central answer**

The central answer survives, and in one place strengthens. Its load-bearing legs held under genuinely hostile re-measurement: fresh-seed batteries reproduce key-conditioned addressing on s0/s0x within CI; write-set surgery replicates on a different checkpoint with a new donor-only control landing exactly where the claim requires; the query-blind basin and curriculum escape reproduce in both architectures; and the capacity re-analysis, while killing the "far below the null" sentence, replaces it with a *stronger* pro-thesis fact — trained codes beat a fairly-matched baseline. What the review removes is breadth, not the spine: replication is thinner than documented (one clean cold seed, one warm extension, one compromised seed with an undisclosed failed twin), rotation is an accelerant not a proven scaffold, and the norm/K8 and crosstalk-law sub-stories are gone. "The Hebbian state is a learnable content-addressable memory and the blocker was the loss landscape" stands — provided it is stated as demonstrated-and-partially-replicated rather than replicated-across-seeds, and the twelve corrections above land before the phase closes.