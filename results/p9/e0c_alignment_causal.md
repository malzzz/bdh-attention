# E0c — key alignment *causes* the short provenance horizon (synthetic arm)

**Result: sweeping key geometry while holding β, g and values fixed moves
the measured provenance half-life monotonically over a 30× range of
`cos²`. At isotropic keys the half-life is 141/142/23 tokens on layers
0/28/57; at the observed geometry it is 26/14/4 — a 5.4×, 10.1× and 5.8×
reduction. The dose-response is smooth and monotone, which is the
signature of a causal variable rather than a coincidence.**

This is the cheap arm of the coordinator's counterfactual-replay proposal,
built to answer one question before any GPU time is spent: **is the
expensive real-model version worth running?** It is.

Runner `p9/e0c_alignment_causal.py`; artifact
`results/p9/e0c_alignment_causal.json`. CPU, minutes, run while the PAR
shrink wave held the GPU.

---

## 1. What was controlled

E0a established a *correlation* and inferred a mechanism from a
closed-form average-case per-step factor. That is an inference. Here the
inference becomes an experiment: **`cos²` is swept and everything else is
held fixed** — each layer's measured median `g`, its measured β
distribution including the BF16 saturation incidence, the same value
vectors, the same seeds.

Two things are also fixed that E0a itself flagged as weaknesses:

- the half-life is **measured** by transporting a real write through the
  actual operator chain `Π_j A_j`, not computed from an average-case
  factor;
- β **varies per step** and chains therefore contain the exact rank-1
  annihilations the real model performs.

Hypotheses, stated before the sweep:

- **H1** — half-life rises sharply as `cos²` falls toward the isotropic
  baseline `1/d = 0.0078`.
- **H0** — half-life is flat in `cos²`; the decay gate does all the work
  and E0a's *mechanism* story is wrong even though its measurement stands.

---

## 2. The sweep

Median measured half-life over 8 repetitions per cell, T = 400.

| target `cos²` | layer 0 | layer 28 | layer 57 |
|---:|---:|---:|---:|
| **0.0078 (isotropic)** | **141** | **142** | **23** |
| 0.02 | 140 | 128 | 21 |
| 0.05 | 126 | 98 | 18 |
| 0.10 | 100 | 54 | 13 |
| 0.15 | 26 | 26 | 9 |
| 0.23 | 7 | 14 | 5 |
| 0.33 (generator ceiling ≈ 0.25) | 5 | 14 | 4 |
| | | | |
| **at each layer's observed geometry** | **26** | **14** | **4** |
| **isotropic ÷ observed** | **5.4×** | **10.1×** | **5.8×** |

**Verdict: `alignment_causal`.** H0 predicted ~1.0 and is rejected on all
three layers.

---

## 3. The decomposition this exposes

Three numbers now sit in a row for layer 0, and they separate cleanly:

| | half-life | what it adds |
|---|---:|---|
| decay gate alone (`Π g`) | 431 tokens | E0's original estimate |
| + the projector, at *isotropic* keys | 141 tokens | the delta rule costs ~3× even with random geometry |
| + the projector, at *observed* keys | 26 tokens | the learned concentration costs a further ~5.4× |

So the short horizon is **not** one effect. It is the delta rule being
destructive at all (~3×) *and* the learned key geometry making it far
more destructive (~5–10×). Neither is visible in `g`, which is why E0
missed both.

---

## 4. What it licenses, and what it does not

**Licenses:** the real-model counterfactual replay is worth the GPU time.
Capture the true `(k, v, β, g)` streams once, replay the recurrence
offline under observed / mean-centred / whitened / time-shuffled /
isotropic-matched-norm key geometries, and recompute the attenuation
curve. If the real replay reproduces this dose-response, "the learned key
geometry closes the ledger" becomes a demonstrated causal claim about
Qwen rather than about a cone model. Queued as **Q-02**.

**Does not license:** any statement that this *is* Qwen's number. The
keys here are a synthetic cone matched on one scalar (`cos²` at lag 8).
Real keys have a mean direction, cluster structure, correlation with
their own values, and position-dependence that a cone does not reproduce
— and the coordinator's forensic list (covariance spectrum, participation
ratio, mean-centred and whitened variants, cross-document and
shuffled-token controls, eigenvector stability) exists precisely because
several different geometries can produce the same `cos²`.

---

## 5. Scope, and one limitation that understates the effect

- **Generator ceiling.** The rank-4 cone construction saturates at a
  realized `cos²` of about 0.25, so the 0.23 and 0.33 rows are nearly the
  same geometry. More importantly, **layer 57's measured `cos²` is 0.635**
  — far beyond what the generator can produce — so its "observed" row is
  evaluated at 0.24 and its 5.8× ratio is a **lower bound**. The real
  effect on that layer is larger than reported.
- **Synthetic values.** `V` is Gaussian and independent of `K`. If real
  values correlate with their keys, transport behaves differently.
- **Fixed `g`.** Each layer uses its median decay rather than the measured
  per-step distribution.
- **Half-life is a norm threshold** on the transported write, not a
  behavioural or attributability criterion.
- 8 repetitions per cell, one T, three layers chosen to span the measured
  retention range.

---

## 6. Provenance

`p9/e0c_alignment_causal.py`, artifact
`results/p9/e0c_alignment_causal.json`, seeds `9000 + 137·layer + 17·rep`,
CPU under the bdh-poc venv. Key generator shared with
`p9/e0b_pre_reconstruction.py` (`cone_keys`, bisected to hit a target
`cos²`).
