# E0b-pre — "delete this memory" has two different answers under a delta rule

**Result: the reconstruction algebra is exact (FP64 relative error ~1e-16,
FP32 ~4e-7), so Amendment 1's correction is confirmed numerically. And
the finding that matters: removing *what an event contributed* and
removing *the event* differ by 36–63 % of the effect size, roughly
independently of transport distance.**

Under pure Hebbian accumulation those two operations are **the same
operation** — which is why P7's write-set surgery (delete → 0.000,
transplant → 0.98) is unambiguous. Under a delta rule they come apart,
and the size of the gap is the quantitative content of "provenance is a
cost". The cost is not only recoverability. It is that the question
*"what happens if this memory is removed?"* stops having one answer.

CPU only, seconds, no GPU contention. Runner
`p9/e0b_pre_reconstruction.py`; artifact
`results/p9/e0b_pre_reconstruction.json`.

---

## 1. Why a synthetic layer, and why it transfers

E0b proper needs the 27B and a GPU, which the PAR shrink wave is holding.
This is its numerical core on a synthetic Gated DeltaNet layer whose
parameters are **drawn to match what E0 and E0a measured** rather than
chosen: per-layer median `g`, per-layer median `β` with the measured
BF16-saturation incidence spliced in at the right rate, and keys drawn in
a cone bisected to hit each layer's **measured** mean `cos²`. Isotropic
keys would have made the projector negligible and flattered the delta
rule; the measured concentration is the whole point.

Three questions, in order of what they would have cost to get wrong.

---

## 2. Q1/Q2 — the algebra is exact, and usable at FP32

| layer | FP64 reconstruction error | FP32 |
|---|---:|---:|
| 0 | 9.79e-16 | 4.16e-07 |
| 1 | 1.54e-16 | 7.94e-08 |
| 28 | 1.03e-15 | 4.20e-07 |
| 57 | 5.65e-16 | 2.38e-07 |

`S_T = Σ_i (Π_{j>i} A_j) B_i` reproduces the shipped recurrence to
machine precision. **Mallory's correction to §4.2 is confirmed
numerically, not just algebraically** — the event decomposition exists
and is computable. At FP32, the precision the kernel actually accumulates
in, the reconstruction is still good to ~4e-7, so E0b's single-layer arm
is numerically viable and should not be expected to fail for precision
reasons.

---

## 3. Q3 — the two deletions, and the gap between them

For an event at distance *lag* from the end of a 192-step sequence:

- **(a) subtract the transported write:** `S_T − (Π_{j>i} A_j) B_i`
- **(b) counterfactual replay:** rerun with `β_i := 0`, so `A_i = g_i·I`
  and `B_i = 0` — this token made no write

`gap % of effect` is `‖(a) − (b)‖ / ‖(b) − S_T‖`: the disagreement
between the two deletions, as a fraction of how much the deletion moves
the state at all.

| lag | layer 0 | layer 1 | layer 28 | layer 57 |
|---:|---:|---:|---:|---:|
| 1 | 60.4 % | 15.7 % | 36.3 % | 60.8 % |
| 2 | 54.8 % | 10.2 % | 43.6 % | 59.4 % |
| 4 | 55.1 % | 3.5 % | 40.7 % | 60.8 % |
| 8 | 58.3 % | 10.0 % | 42.6 % | 60.9 % |
| 16 | 56.2 % | 4.1 % | 38.0 % | 56.8 % |
| 32 | 58.0 % | (effect ~1e-7) | 39.8 % | 62.8 % |
| 64 | 55.7 % | decayed out | 37.3 % | 57.8 % |
| 128 | 48.3 % | decayed out | 44.9 % | decayed out |

Three things fall out.

**The gap is flat in lag.** It does not accumulate with transport
distance. That is not a surprise once stated: the discrepancy is created
*entirely at step i* — (b) un-applies that step's projector to everything
already in the state, (a) does not — and both versions are then carried
by the *same* subsequent operators. Gap and effect are transported
together, so their ratio is preserved. **The gap is a local property of
the deletion, not a decay artifact.**

**The gap scales with retention.** Layer 1 — half-life 1.5 tokens,
`g` = 0.63 — shows only 3.5–16 %, because the prior state it would
un-project has already decayed to nothing. The high-retention layers (0
and 28) and the aggressive-overwrite layer 57 sit at 36–63 %. The layers
that keep the most history are exactly the layers where the two deletion
semantics disagree the most.

**Layers where the effect vanishes report nothing.** At lag ≥ 64 on
layer 1 and lag 128 on layer 57 the event has decayed below 1e-12 and the
ratio is 0/0; those cells are marked rather than filled with a
meaningless number. This is also an independent confirmation of E0a's
short effective horizons: an event 64 steps back in layer 1 is
*numerically gone*, exactly as a 1.5-token half-life predicts.

---

## 4. What this does to the program

**It sharpens what BDH's write-set result actually buys.** P7's 0.98
transplant is often read as "BDH's memory is editable." The sharper
statement is that BDH's memory is editable **unambiguously** — its two
deletion semantics coincide, so there is exactly one answer to "remove
this binding". Qwen's GDN layers are also editable, in the sense that
both operations are computable; they just give answers that differ by
about half the effect. That is a cleaner and more defensible axis than
"auditable vs not", and it is measurable on any architecture.

**It tells E0b what to measure.** The real-model arm should report *both*
deletions and their gap, not one deletion against a behavioural endpoint.
Reporting only (a) would silently answer a different question from
reporting only (b), and the two would disagree by ~50 % without either
being wrong.

**It leaves E5's prediction intact but re-specified.** The
Hebbian-vs-delta exchange rate should now be scored on *deletion
ambiguity* as well as on reconstruction fidelity — Hebbian's gap is
identically zero by construction, and that is a real, quantifiable
property to trade against whatever the delta rule buys in memory quality.

---

## 5. Scope — this is a mechanism result, not a Qwen number

- **Synthetic layer.** `V` is Gaussian, keys are a synthetic cone, `β` is
  Gaussian around each layer's median with saturation spliced in, `g` is
  fixed at each layer's median. It establishes the mechanism and its
  order of magnitude under measured statistics. **It does not establish
  the number for Qwen** — that is E0b proper, on the real model, and the
  gap there could differ substantially if real `V`/`k` structure is
  correlated in ways this does not reproduce.
- **One counterfactual choice.** "The token wrote nothing" is
  operationalised as `β_i := 0`. The alternative — removing the token
  entirely — also changes positions and every downstream key, and is a
  different (and less clean) intervention. The choice is stated, not
  assumed away.
- **Single sequence, single seed** per layer, T = 192, d = 128.
- Four layers (0, 1, 28, 57), chosen to span the measured retention range,
  not sampled at random.

---

## 6. Provenance

`p9/e0b_pre_reconstruction.py`, artifact
`results/p9/e0b_pre_reconstruction.json`, seed 20260820, run on CPU under
the bdh-poc venv while the local GPU was held by the PAR shrink wave.
