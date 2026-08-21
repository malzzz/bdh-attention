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
| negative `pᵢ` share | **36.4 %** | 27.5 – 44.7 % |
| `cancel_ratio` = `(‖S_T‖²−Σ‖Cᵢ‖²)/Σ‖Cᵢ‖²` | **+0.216** | −0.366 – +0.559 |
| layers with **net cancellation** (`ratio < 0`) | **1 of 48** | — |

**Lag alignment,** `cos(Cᵢ,Cⱼ)` at lag *d*, exact over all units and all *i*:

| lag | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| cos | +0.0099 | −0.0050 | −0.0032 | −0.0016 | −0.0002 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| frac neg | 42.7 % | 53.2 % | 52.5 % | 51.6 % | 50.5 % | 48.9 % | 48.5 % | 48.2 % | 48.7 % |

**Three descriptive statements, and nothing beyond them.**

**The transported writes are very nearly orthogonal at every lag.** Median
cosine is ≤ 0.01 in magnitude everywhere and indistinguishable from 0 beyond
lag 16, with the negative fraction sitting at ~50 % — the signature of
directions unrelated to one another, not of systematic opposition or
reinforcement. The one departure is a slight positive alignment at lag 1
(+0.0099, 42.7 % negative).

**The net cross term is positive on 47 of 48 layers.** Cross terms *add*
energy relative to the diagonal on almost every layer. Whatever the state is
doing, it is not being assembled by cancellation.

**Negative `pᵢ` are numerous but small.** 36 % of writes project against
`S_T`, yet `Σ|pᵢ| ≈ 1`, so their total magnitude is negligible. Sign
frequency and magnitude share are different facts and only the first is large.

## 4. κ, read against its own baseline

For `T` writes of comparable norm in generic orientations, `Σ‖Cⱼ‖/‖S_T‖ ≈ √T`,
and **√512 = 22.6**. The observed median is **5.1** — far *below* the
incoherent-sum baseline, not above it. That is what a heavily decayed write
population looks like: by horizon `T` most `‖Cᵢ‖` are negligible and the
effective number of contributors is of order `κ² ≈ 25`, not 512.

**This reference is interpretive and is not a gate.** It follows from the
algebra rather than from the data, and §6's determination rests on `Σ|pᵢ|`
alone, exactly as registered.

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
