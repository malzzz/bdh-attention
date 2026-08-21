# h* — the handover is far earlier than the layer summary says, and a quarter of units never make it

**Pre-registered at `results/p9/prereg_crossover.md`, committed alone at
`f4132e9` before this ran.** CPU replay of `q0x_streams48.pt`. No GPU, no new
capture, no counterfactual arm, no threshold.

## 1. Primary result (prereg §4)

`h* = min{h : mean γ(h) ≥ 0.5}` on a dense grid, 33 article clusters,
B = 2000.

| | |
|---|---|
| resolved layers | **44 of 48** |
| unresolved (prereg §3) | **4 — layers 1, 2, 4, 5** |
| `h*` median | **12 tokens** |
| IQR | 8 – 20 |
| deciles (0/10/25/50/75/90/100) | 3 / 6 / 8 / 11 / 20 / 30 / 160 |
| outliers | L0 = 160, L28 = 40 |

**The censoring rule identified exactly the layers that are censored by
construction.** The four unresolved layers are precisely the four
`gate-dominant throughout` layers, whose verdict *requires* γ(2) > 0.5 and so
forces `h* ≤ 2`. That was written into §3 before the run and needed no
intervention.

## 2. The finding: `h*` is withdrawn as a layer-level summary (prereg §7, §8)

| | |
|---|---|
| **unit** median crossing horizon | **2 tokens** (range 1–7 across layers) |
| **layer** `h*` median | **12 tokens** (range 3–160) |
| layers where unit median ≤ 2 but layer `h*` ≥ 8 | **19 of 44** |
| units **not observed to cross** within h ≤ 256 | **median 26 %**, worst layer 47 % |

**The typical unit hands over at token 2. The layer mean says token 12. On
L0 the layer says 160 and its units say 1.**

*Wording, deliberately: units are **not observed to cross within the measured
horizon** (h ≤ 256). Nothing here shows they never cross — the horizon is a
property of the capture, not of the mechanism.*

Both numbers are correct and they describe different objects. `h*` is the
horizon at which the *mean* γ crosses 0.5, and the mean is held down by the
~26 % of units whose geometry term dominates all the way to h = 256. It is
not the horizon at which a unit hands over.

**Prereg §8 fires: the per-unit spread is wide enough that the layer mean is
uninformative, so `h*` is withdrawn as a layer-level summary and the unit
distribution is the result.** This clause existed precisely to stop a scalar
being promoted to a mechanism, and it caught one.

## 3. What this does and does not do to the γ result

**It does not overturn the depth-swap.** The unit population is identical at
every horizon, so mean γ rising with h is a genuine within-unit effect, not
composition. `reconciled (depth-swap)` on 41 of 48 layers stands exactly as
pre-registered and reported.

**It does correct the timescale reading.** "Geometry does the early work and
the gate does the late work" invited a picture of handover unfolding over
tens of tokens. It does not: half the units have already handed over by
**token 2**, and a quarter are not observed to do so within h ≤ 256. The handover is faster, sharper, and far
more heterogeneous than any layer-level number showed.

**No claim here is made about the not-observed-to-cross 26 %** beyond their
existence within the measured horizon. Whether they are a distinct population or the tail of one
distribution is not established by this measurement.

## 4. Depth (prereg §5) and power (prereg §6)

**Spearman(`h*`, depth) = −0.194, permutation p = 0.2033** over 10,000 label
shuffles, against the pre-registered bar of p < 0.01. **Not significant.**
Reported with its coefficient; no quartile or subset contrast is quoted,
which §5 forbade in advance.

**And it is underpowered, which §6 required checking before belief.** At
n = 44 the detectable floor is **|ρ| > 0.385**; the observed 0.194 is below
it. **No trend is claimed in either direction.** The design is not blind —
planted-trend calibration detects ρ ≈ 0.4 at 78 % and ρ ≥ 0.6 at 100 % — it
simply found nothing at the size it can see.

**A useful internal check:** the same test on the *unit* median crossing
gives **+0.318, p = 0.0352** — the **opposite sign**, and also failing the
0.01 bar. Two closely related estimands producing opposite-signed
non-significant trends is what no trend looks like. Quoting either one alone
would have manufactured a depth story.

## 5. Scope

One checkpoint (Qwen3.8-27B), one corpus (wikitext-2-raw-v1), one sequence
length (512), 33 article clusters. γ's interval coverage is measured at
**90.7–94.7 %**, every cell below nominal; these intervals inherit that and
no analytical correction is applied.
