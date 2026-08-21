# Q-02 — counterfactual replay on real streams: the geometry effect is real, small, and E0a's headline was wrong

> **⚠ POINT ESTIMATES WITHDRAWN — see `q02b_order_and_instability.md`.**
> Every median below is n = 24 and the per-write half-life distribution
> within a layer spans p05 = 1 to p95 = 258. At n = 384, layer 0's
> observed median is **33.0, 95 % CI [19, 42]** — the 98.5 reported here
> lies far outside it. The **geometry ratios (1.94× / 1.00× / 1.36× /
> 3.00×) are withdrawn as point estimates**; whether removing geometry
> lengthens the horizon is not established at adequate n. What survives:
> ~~the *direction* of E0a's error, and the layer **ordering** (0 > 28 >
> {1, 57})~~ — **BOTH WITHDRAWN 2026-08-20.** At n=24 the null CI on the
> ratio is [0.51, 2.29] at the live tau=384 ([0.47, 2.55] was computed at
> the WITHDRAWN tau=512), so this experiment could not establish a
> direction; and the ordering is falsified — it is **0 > {1 ≈ 28} > 57**. Re-running at **n ≥ 768 per
> arm** is the outstanding item — the "n ≥ 300" written here was itself
> withdrawn (`q0x_freeze_and_protocol.md` §1) and then shown to be too
> small: at n = 300 the run returns "small" under the null about 5 % of
> the time (`q0x_estimator_rebuild.md` §3). **At the n = 24 this
> experiment actually ran, the null CI on the ratio is [0.51, 2.29] at the
> live tau=384 ([0.47, 2.55] at the withdrawn tau=512)** —
> wider than the whole decision space, so none of the ratios below could
> have been informative in either direction. The `shuffled ≠ observed` claim in §4 **does not
> replicate** at n = 48.

**Verdict: (c) partial contributor. Removing the learned key geometry
lengthens the provenance horizon by 1.0×–3.0× on the median, not the
5.4×–10.1× E0c's synthetic predicted (those magnitudes are themselves
WITHDRAWN as predictions of anything real, PHASE9_CLOSE.md §2; quoted here
only as the refuted expectation). On one layer it does nothing at
all. And the absolute half-lives falsify E0a's headline: the real spread
is ~98× across four layers, not "remarkably uniform".**

Both of my previous estimates were wrong, in opposite directions, and the
truth sits between them.

Runner `p9/q02_counterfactual_replay.py` (committed at `5b5635e`, before
the capture existed); streams `results/p9/q02_streams.pt`; artifact
`results/p9/q02_counterfactual_replay.json`. Capture ≈ 30 s GPU; replay
CPU.

---

## 1. Design

Capture the true `(k, v, β, g)` streams from a hooked forward — 4
WikiText documents × 512 tokens, layers 0/1/28/57 — then replay the
recurrence offline under five key geometries with **everything else held
fixed**: the real β, the real `g`, the real values.

| arm | what it removes |
|---|---|
| `observed` | nothing (baseline) |
| `centred` | a shared mean direction |
| `whitened` | the subspace structure too (ZCA, pooled) |
| `shuffled` | **only the temporal order** — every static property preserved |
| `isotropic` | all geometry (fresh random unit keys) |

24 measurements per arm per layer (6 heads × 4 start positions).

---

## 2. The result

Median half-life, in tokens:

| layer | observed | centred | whitened | shuffled | isotropic | max ratio |
|---|---:|---:|---:|---:|---:|---:|
| 0 | **98.5** | 121.5 | 191.0 | 71.5 | 178.0 | **1.94×** |
| 1 | **2.5** | 2.5 | 2.5 | 2.5 | 2.5 | **1.00×** |
| 28 | **11.0** | 11.0 | 14.0 | 11.0 | 15.0 | **1.36×** |
| 57 | **1.0** | 3.0 | 3.0 | 2.0 | 3.0 | **3.00×** |

**E0c's synthetic predicted 5.4× / 10.1× / 5.8× on layers 0 / 28 / 57.
Measured: 1.94× / 1.36× / 3.00×.** *(E0c's magnitudes are WITHDRAWN as
predictions of anything real — PHASE9_CLOSE.md §2 — and are quoted here
solely as the expectation this measurement refutes.)* The cone model overstated the effect
by roughly 3–7×. On **layer 1 the geometry does literally nothing** —
all five arms give 2.5 tokens, so the decay gate (`g` = 0.629) accounts
for the entire horizon there.

The mechanism is real. It is much weaker than the synthetic said.

---

## 3. The bigger correction: E0a's headline is falsified

E0a's standing statement was *"the effective provenance horizon is short
and remarkably uniform — 1.3 to 12.7 tokens, median 6.5, with no
macroblock structure."* On real streams:

| layer | E0 (decay-gate only) | E0a (closed form) | E0c (synthetic) | **Q-02 (real)** |
|---|---:|---:|---:|---:|
| 0 | 431.0 | 10.7 | 26 | **98.5** |
| 1 | 1.5 | 1.3 | — | **2.5** |
| 28 | 220.8 | — | 14 | **11.0** |
| 57 | 24.6 | — | 4 | **1.0** |

Three things follow, and the third is the one that matters.

1. **E0 (decay gate alone) overestimates** the retentive layers by 4–25×.
2. **E0a's closed-form correction over-corrected** — it put layer 0 at
   10.7 tokens against a real 98.5, a factor of ~9 in the other
   direction. Using a mean β and a mean `cos²` and compounding them
   independently every step is not a good approximation to the real
   chain.
3. **E0a's "remarkably uniform" claim is wrong.** The real spread across
   just four layers is 1.0 → 98.5, about **98×**. E0a killed E0's
   "288× spread" and replaced it with "9.6×, uniform". The truth is
   nearer E0's original reading than E0a's correction. **E0a was right
   that E0's numbers were wrong and wrong about which direction to move
   them.**

---

## 4. Two structures the medians hide

**The geometry effect lives in the tail, not the typical write.** Means
diverge sharply from medians because the distribution is heavily skewed:

| layer | observed median / mean | whitened median / mean | mean ratio |
|---|---|---|---|
| 28 | 11.0 / 25.6 | 14.0 / 58.6 | **2.3×** |
| 57 | 1.0 / 2.2 | 3.0 / 27.7 | **12.6×** |

So removing geometry barely moves the *typical* write and dramatically
extends the ones that were already going to persist. A median-only
reading understates the mechanism; a mean-only reading overstates it.
Both are reported.

**Temporal ordering matters, and not in one direction.** The `shuffled`
arm preserves every static property — norms, covariance, mean direction,
the whole pairwise angle distribution — and destroys only the order:

- layer 0: 98.5 → **71.5** (shuffling *hurts* retention)
- layer 57: 1.0 → **2.0** (shuffling *helps*)

Static geometry is therefore not a sufficient description, which is a
direct hit on both E0a's lag-flat `cos²` summary and E0c's cone model.
The direction is layer-specific and unexplained.

---

## 5. Scope and one contamination

- **6 of 48 layer-0 measurements cross a 512-token document boundary** in
  the concatenated stream (max end position 739), where transport uses
  operators the real model never applied to that write — each document
  had a fresh state. The **medians are unaffected** (98.5 ≪ 512) and the
  verdict rests on medians; the layer-0 **means are contaminated** and
  should not be quoted. Other layers' half-lives are far too short to
  reach a boundary.
- Four layers, not 48. They span the measured retention range but are not
  a sample.
- One corpus, one length, one precision policy, one checkpoint.
- Half-life is a norm threshold on the transported write — lineage
  persistence under the operator, **not** an information horizon and not
  a behavioural claim.
- `whitened` is estimated from pooled keys (2048 samples in 128 dims);
  the synthetic check showed a per-sequence estimate over-whitens below
  the isotropic baseline, which is why it is pooled.

---

## 6. What this does to the program

**The frame survives; the mechanism narrows again.** Provenance is still
a cost with units. But "the learned key geometry closes the ledger" is
now **a contributor worth 1.0–3.0× on the median**, not the dominant
term, and the decay gate does most of the work — which is closer to E0's
original position than to E0a's.

**Q-03 becomes more important, not less.** Mean `cos²` is confirmed
insufficient: geometry effects vary 1.0×–3.0× across layers with similar
alignment, the tail behaves differently from the median, and temporal
order matters with a layer-dependent sign. Spectrum, participation ratio,
clustering and eigenvector stability are the next measurements, and they
should be read as *characterising a weak effect*, not as explaining a
strong one.

**The PC-1 brief should be updated with these numbers before it goes
out** — the frozen evidence package currently states E0a's 6.5-token
median as the measured horizon, and that is exactly the number this
experiment falsified.
