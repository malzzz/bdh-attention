# Q-0x geometry re-run — the learned key geometry is IMPORTANT in the deep layers, and Q-02 got the layer profile backwards

**Pre-registered verdict, threshold 0.5, primary arm `isotropic`, primary
interval a cluster bootstrap over whole documents:**

| layer | observed RMST(384) | isotropic | **ratio** | 95 % cluster CI | **verdict** |
|---|---:|---:|---:|---|---|
| 0 | 60.9 | 121.2 | **1.99×** | [1.86, 2.15] | unresolved |
| 1 | 39.4 | 78.9 | **2.00×** | [1.90, 2.12] | unresolved |
| 28 | 39.1 | 124.4 | **3.18×** | [3.04, 3.32] | **important** |
| 57 | 6.6 | 59.3 | **9.04×** | [8.06, 10.26] | **important** |

**Removing the learned key geometry is *important* in the deep layers and
*unresolved* in the shallow ones. It is "small" nowhere — the equivalence
region [0.80, 1.25] is not entered by any layer.** Layers 0 and 1 land
almost exactly on the 2.0 bar, which is the honest outcome the
three-verdict rule exists to permit.

Capture `p9/q0x_capture.py` (35 documents, per-document, 83 s GPU);
measurement `p9/q0x_geometry.py`; estimator `p9/q0x_survival.py`;
pre-registration `q0x_freeze_and_protocol.md` §8–§9, fixed before the
capture ran. n = 6720 units per (layer, arm) from 35 document clusters.

---

## 1. What this corrects in Q-02

**(a) Layer 1 is not null — and Q-02's error there was the *statistic*,
not the sample size.** Q-02 reported 1.00× and concluded "on layer 1 the
geometry does literally nothing". The median genuinely does not move: it
is **2 tokens in every one of the five arms**. But RMST(384) goes
39.4 → 78.9 and p90 goes **127 → 342**. Both readings are true. Geometry
does nothing to the typical write on layer 1 and doubles the tail, and a
median-only reading cannot see it.

**(b) The cone model *understated* layer 57, it did not overstate it.**
Q-02 concluded "E0c's synthetic overstated the effect by roughly 3–7×".
For layer 57 the synthetic predicted 5.8× and the properly powered
measurement gives **9.04× [8.06, 10.26]**. That conclusion is reversed for
the layer where geometry matters most.

**(c) The "layer-dependent sign" of temporal order is falsified.** Q-02
found shuffling *hurt* layer 0 (98.5 → 71.5) and *helped* layer 57, and
built an argument on the sign being layer-specific. Measured properly the
sign is **never negative**:

| layer | 0 | 1 | 28 | 57 |
|---|---:|---:|---:|---:|
| `shuffled` ratio | 1.02× | 1.19× | 1.75× | 2.14× |
| CI | [0.98, 1.06] | [1.15, 1.22] | [1.68, 1.82] | [1.98, 2.31] |

Temporal order is irrelevant on layer 0 (**small**) and matters more with
depth. Monotone, not sign-flipping.

## 2. The layer ordering — the third "surviving" claim needed correction

`q02b` established the ordering **0 > 28 > {1, 57}** at P ≥ 0.968, and the
freeze document listed it as one of three claims that survived. Paired
cluster bootstrap on the observed arm:

| comparison | ratio | CI | |
|---|---:|---|---|
| L0 vs L1 | 1.54× | [1.47, 1.62] | L0 > L1 |
| L0 vs L28 | 1.55× | [1.42, 1.69] | L0 > L28 |
| L0 vs L57 | 9.27× | [7.90, 10.90] | L0 > L57 |
| **L1 vs L28** | **1.01×** | **[0.94, 1.08]** | **TIED** |
| L1 vs L57 | 6.00× | [5.18, 6.99] | L1 > L57 |
| L28 vs L57 | 5.96× | [5.24, 6.82] | L28 > L57 |

**The true ordering is 0 > {1 ≈ 28} > 57.** What survives: L0 highest and
L57 lowest, both decisively. What does not: `28 > 1` is false — they are
statistically tied — and grouping **1 with 57 was wrong**, since layer 1
sits 6× above layer 57. Of the three claims the freeze said survived, this
is the second to need amendment once measured properly.

## 3. ⚠ The verdict is NOT stable to the 0.5 threshold

The pre-registered threshold — "the write is gone when its transported
norm falls below **half**" — is an instrument assumption of exactly the
kind this project has been repeatedly burned by (`0.5117`, `0.08`, `0.9`).
Swept:

| layer | thr = 0.25 | **thr = 0.50 (pre-reg)** | thr = 0.75 |
|---|---|---|---|
| 0 | 1.21× small | **1.99× unresolved** | 3.35× important |
| 1 | 1.10× small | **2.00× unresolved** | 4.30× important |
| 28 | 1.40× unresolved | **3.18× important** | 5.80× important |
| 57 | 2.24× important | **9.04× important** | 11.74× important |

**Three of four layers change verdict with the threshold.** The
pre-registered verdict in the headline stands as the pre-registered
verdict — that is what pre-registration is for, and it is not revised
after seeing this table — but **its generality is limited to the 0.5
criterion, and that must be quoted with it.**

What survives the sweep: **layer 57 is important at every threshold**, and
the effect-size ordering `57 > 28 > {0, 1}` is stable throughout.

A post-hoc reading, offered as a hypothesis and not a finding: effect size
is monotone in the threshold, so removing geometry does not shift the
distribution uniformly — it **fattens the tail**. A strict threshold
measures deep decay, which the gate `g` dominates; a lenient one measures
the first rapid loss, which the keys dominate. If that is right, E0's
"the gate does the work" and E0a's "the geometry does the work" were
measuring different parts of one curve. **Untested. It is the obvious next
experiment and it is not run.**

## 4. Secondary endpoint, and where it disagrees with the primary

Pre-registered: survival at h = 32 and h = 128, important if ±15 pp is
excluded at either.

| layer | Δ at h=32 | Δ at h=128 | secondary verdict |
|---|---:|---:|---|
| 0 | +10.4 pp | **+32.8 pp** | important |
| 1 | +4.4 pp | +14.5 pp | not important, not small |
| 28 | **+30.6 pp** | **+28.4 pp** | important |
| 57 | **+30.0 pp** | **+19.7 pp** | important |

**The secondary endpoint calls layer 0 important where the primary called
it unresolved.** Both are reported; the primary is primary. The divergence
is the same tail story as §1(a) — layer 0's RMST ratio is diluted by a
large unaffected body while its survival at 128 nearly triples.

## 5. Scope and non-licences

- **The corpus is the binding constraint, not compute.** wikitext-2-raw
  contains exactly **35 documents** ≥ 512 tokens; that is the whole corpus
  at this length. 6720 units, but only **35 independent clusters**. The
  cluster bootstrap is 1.5×–3.3× wider than the naive per-unit interval,
  so an iid reading would have been overconfident by up to 3.3×.
- **One corpus, one length, one checkpoint, four layers of 64.** The four
  layers were chosen in Q-02 to span the retention range; they are not a
  random sample, so "deep layers" means these two deep layers.
- **Verdicts hold at threshold 0.5 only** (§3).
- Censoring is 0.0 %–8.8 % and **every RMST is flagged
  `extrapolated: False`** — the horizon amendment (512 → 384, filed before
  the capture) means the primary statistic is fully supported by evidence
  for every unit, with no extrapolation anywhere.
- **Half-life is a norm threshold on the transported write.** It is
  lineage persistence under the operator — **not** an information horizon,
  not a claim about what the model can retrieve, and not behavioural.
- `isotropic` replaces the key geometry with random unit vectors. That
  answers "does the learned geometry matter", **not** "which property of
  it matters" — `centred` (1.10/1.20/1.34/2.42×) and `whitened`
  (1.69/1.82/2.66/7.55×) decompose it, and Q-03 is the entry that would
  characterise it.
- Nothing here unfreezes Q-03, Q-04 or Q-05; each needs its own
  effect-derived n.
