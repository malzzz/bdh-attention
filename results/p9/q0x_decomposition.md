# The exact transported-write decomposition, all 48 GDN layers

**Pre-registered** at `results/p9/prereg_event_decomposition.md` (+ Amendment 1
and the S₀ erratum), committed alone before the run. Canonical capture
`q0x_streams48v.pt`, `tracked_dirty=false`, payload hash identical across three
independent captures, replay certified against the model's own emitted
recurrent state.

**This pass characterises. No crossing labels, hazard classes, or partitions
appear anywhere in it.**

## 1. Identities (prereg §1, §3)

| | |
|---|---|
| `‖S_T − Σ Cᵢ‖ / ‖S_T‖`, max over 80,640 units | **4.39e-15** |
| `\|Σ pᵢ − 1\|`, max | **8.88e-15** |
| inestimable units (`S_T = 0`) | **0** |

The reconstruction is compared against a **separately implemented forward
recurrence**, and that against the **model's own emitted state** (~1e-6, twelve
cells across 2 docs × 2 layers × 3 prefix lengths). `C₀ = 0` is therefore
established by consequence, not by source reading.

## 2. §6's degeneracy gate does NOT trip

> *"If `Σ|pᵢ|` is enormous relative to 1 for most units, the decomposition is
> dominated by cancellation between huge opposed terms and is numerically
> meaningless however exact it is algebraically."*

    Sum |p_i| :  median over layers 1.0,  range 1.0 - 1.7

Against `Σ pᵢ = 1` exactly. **The registered condition is not met, and scalar
attribution is not withdrawn.**

## 3. What the decomposition looks like

| quantity | median over 48 layers | range |
|---|---:|---|
| κ = `Σ‖Cⱼ‖ / ‖S_T‖` | **5.1** | 1.8 – 19.6 |
| `N_eff` (norm participation, §4) | **33.2** | 3.7 – 268.7 |
| `M₋` negative attribution mass (§4) | **0.011** | layer medians to 0.347 |
| negative `pᵢ` share | **36.4 %** | 27.5 – 44.7 % |
| `cancel_ratio` = `(‖S_T‖²−Σ‖Cᵢ‖²)/Σ‖Cᵢ‖²` | **+0.216** | −0.366 – +0.559 |
| layers with **net cancellation** (`ratio < 0`) | **1 of 48** | — |

**Lag alignment,** `cos(Cᵢ,Cⱼ)` at lag *d*, exact over all units and all *i*:

| lag | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| cos | +0.0099 | −0.0050 | −0.0032 | −0.0016 | −0.0002 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| frac neg | 42.7 % | 53.2 % | 52.5 % | 51.6 % | 50.5 % | 48.9 % | 48.5 % | 48.2 % | 48.7 % |

**Pairwise lag-conditioned alignments are centred near zero, while aggregate
cross terms are generally modestly constructive; only 1 of 48 layers has
negative net cross energy.** Those are two different facts and they are not in
tension — median `cos` ≤ 0.01 in magnitude at every lag with the negative
fraction at ~50 %, yet the *energy-weighted* aggregate is `+0.216`, because
small systematic biases accumulate across a very large number of pairs. Calling
the writes "orthogonal" would assert the first and silently deny the second.

## 4. Norm participation, and the exact negative mass

**`N_eff = (Σᵢ aᵢ)² / Σᵢ aᵢ²`** with `aᵢ = ‖Cᵢ‖_F`, computed **per unit** and
then summarised:

| | median of layer medians | range |
|---|---:|---|
| `N_eff` | **33.2** | 3.7 – 268.7 |

Note `N_eff = (1 + c)·κ²` **exactly**, so `κ²` equals it only when the net cross
term vanishes — and `c` is `+0.216` here, not negligible. (An earlier draft of
this document reported `κ² ≈ 25` by squaring a median and dropping `c`; that
is a compound of two per-unit quantities via their summaries, which the repo's
own composition rule forbids.)

**`N_eff` measures the concentration of transported-write norm. It is not a
count of causal contributors** — nothing in this measurement counts
contributors.

**Negative attribution mass.** Since `Σ pᵢ = 1` and `Σ|pᵢ| = 1 + 2M₋`, the
negative mass is determined exactly, with no threshold and no interpretive
choice:

    M₋ = (Σ|pᵢ| − 1) / 2

| | value |
|---|---|
| median unit | **0.0114** |
| range of layer medians | 0.0001 – **0.3473** |
| p95 within layer, median / worst layer | 0.227 / **1.478** |
| worst single unit in the frame | **2.295** |
| units with `M₋ > 0.10` | median **17.1 %** of units, worst layer **58.9 %** |

**So "numerous but tiny" holds at the median and fails in the tail.** The
typical unit puts ~1 % of its attribution magnitude on the negative side, but
**17 % of units exceed 10 %**, one layer's *median* is 0.347, and the worst
unit reaches 2.295 — i.e. `Σ|pᵢ| = 5.6` against a sum of 1. Sign frequency
(36 %) and magnitude share are different facts, and the magnitude share is
small **typically**, not **generally**.

## 5. A correction to my own reading, recorded

After smoke-testing on **L0 and L57** I wrote that "the realised state is a
small residual of large opposing writes." **The frame says otherwise, and L0 is
the reason.**

| | L0 | frame |
|---|---:|---|
| κ | 19.6 — **98th percentile, highest of 48** | median 5.1 |
| `cancel_ratio` | −0.366 — **0th percentile, lowest of 48** | median +0.216 |
| net cancellation | yes | **1 of 48 layers, and it is L0** |

L0 is the single most extreme layer in the frame on both metrics, and it is
the layer I sampled. The same enrichment failure that produced *"important in
the deep layers"* and the withdrawn depth gradient, committed again, on the
same day, by me — which is the strongest available argument that the ordering
discipline (identities first, frame before narration) is doing real work
rather than ceremony.

## 6. Scope

One checkpoint (Qwen3.8-27B), one corpus (wikitext-2-raw-v1), one sequence
length (512), 35 documents, 48 GDN layers, 80,640 units. Descriptive only:
this is observational attribution along the realised trajectory and **not** a
causal claim about what `S_T` would have been had a write not occurred
(prereg §4). No relationship to crossing behaviour is examined here.
