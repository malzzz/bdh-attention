# E0a — realized key alignment, and the two E0 findings it kills

**Result: Gated DeltaNet keys are not near-orthogonal. Mean cos²(k_i, k_j)
is 0.22–0.33 — 28–42× the random baseline of 1/128, and nearly independent
of lag out to 256 tokens. The delta projector therefore attacks the same
narrow cone repeatedly, and E0's decay-gate-only half-lives overstate
provenance retention by a median factor of 7.**

Two of E0's own headline claims do not survive this. They are corrected
in §4 below and struck in the E0 record.

Pre-registered as the repair of the one number E0 flagged as an unmeasured
upper bound (`e0_provenance.md` §3: *"the conditioning figure is a
worst-case bound … realized growth depends on how often k_j aligns with
k_i, which this measurement does not resolve"*). Runner
`p9/e0a_key_alignment.py`; artifact `results/p9/e0a_key_alignment.json`.

---

## 1. Why alignment is the whole question

Event *i*'s write is `B_i = β_i k_i v_iᵀ`, and the recurrence applies
`A_j = g_j(I − β_j k_j k_jᵀ)` **on the left** of everything already
stored, so the surviving contribution of event *i* at time *T* is
`(Π_{j>i} A_j) B_i`. Acting on the `k_i` direction:

```
A_j k_i = g_j ( k_i − β_j k_j (k_j · k_i) )
```

The extra shrink beyond the scalar decay `g_j` is governed entirely by
`cos²(k_j, k_i)`. Two regimes, and E0 could not tell them apart:

- **near-orthogonal keys** — `cos² ≈ 1/d = 0.0078` for random unit
  vectors in d = 128. The projector barely touches `k_i`, attenuation via
  `Π g` is the binding constraint, and E0's half-lives are right.
- **concentrated keys** — `cos²` well above `1/d`. The projector removes
  a real fraction of the aligned component every step, and E0's
  half-lives are optimistic.

The random baseline is exact (`E[cos²] = 1/d` for random unit vectors), so
any excess is real structure and is reported as a ratio to it.

Measurement: same checkpoint, 4 WikiText documents × 512 tokens, all 48
GDN layers, `cos²` accumulated between `k_t` and `k_{t+lag}` over every
head and batch position at lags {1, 2, 4, 8, 16, 32, 64, 128, 256}.
Keys L2-normalised exactly as the kernel does.

---

## 2. Keys occupy a ~4-dimensional cone, not a 128-dimensional sphere

| lag | median `cos²` | × random baseline | extra shrink/step (`β·cos²`) |
|---:|---:|---:|---:|
| 1 | 0.327 | **41.9×** | 0.138 |
| 2 | 0.254 | 32.5× | 0.110 |
| 4 | 0.245 | 31.4× | 0.104 |
| 8 | 0.236 | 30.3× | 0.099 |
| 16 | 0.236 | 30.3× | 0.099 |
| 32 | 0.232 | 29.7× | 0.097 |
| 64 | 0.228 | 29.1× | 0.095 |
| 128 | 0.233 | 29.8× | 0.097 |
| 256 | 0.218 | 28.0× | 0.091 |

Maximum excess over random on any layer/lag: **94.5×**.

A mean `cos²` of ≈ 0.23 corresponds to an effective dimensionality of
roughly `1/0.23 ≈ 4.3` — the keys of a 128-dimensional head live in a
cone of about four effective directions. And alignment is essentially
**flat in lag**: a key 256 tokens away is nearly as aligned as its
immediate neighbour. There is no decorrelation horizon inside the window
measured.

---

## 3. The corrected retention: median ~6.5 tokens, not 45

Per-step magnitude factor along the write's own direction, using each
layer's own median `g`, mean `β` and mean `cos²`:

```
‖A k_i‖ / ‖k_i‖ = g · sqrt( 1 − 2 β cos² + β² cos² )
```

| quantity | decay gate only (E0) | with the projector (E0a) |
|---|---:|---:|
| median half-life | 45.1 tokens | **6.5 tokens** |
| range across 48 layers | 1.5 – 431.0 | **1.3 – 12.7** |
| spread | **288×** | **9.6×** |

**A Gated DeltaNet layer retains an individual write's magnitude along
its own key for a median of ~6.5 tokens.** That is an order of magnitude
shorter than the decay gate alone implies, and it is the number that
governs whether an event is separable later.

**A provenance half-life is not an information horizon.** This is the
caveat that must travel with the number (coordinator, 2026-08-20): a
recursive state can preserve *transformed and compressed consequences* of
far older information long after the original event's identifiable
contribution has decayed. What is measured here is **lineage persistence
under the operator** — how long an event remains separately attributable
— not effective receptive field. Those are different quantities and only
the first is measured. That distinction is arguably the more interesting
one, because PC-1 is a claim about exactly it.

This does not contradict the model's long-context behaviour. It says the
GDN state is a strongly recency-weighted summary rather than an
addressable log — which is exactly what an O(1) state buys with the
provenance it discards (PC-1). Long-range behaviour has other places to
live: the 16 full-attention layers, re-writing of persistent content, and
the residual stream.

---

## 4. Two E0 findings are killed

**KILLED — "retention spans 288× across layers; it is a learned per-layer
allocation."** ~~The spread is **9.6×** once the projector is included.~~
**[SUPERSEDED 2026-08-20 by `q0x_geometry.md`: actual-chain observed
medians are 27 / 2 / 17 / 1 tokens, a 27× spread across only four layers,
and geometry shows a strong DEPTH GRADIENT rather than being uniformly
dominant.]** The
apparent heterogeneity was an artifact of measuring only `g`. Layers with
very slow decay have keys aligned enough to erase the advantage: layer 0
falls from 431 tokens to **10.7** (a 40× overstatement), layer 62 from
130 to **3.1** (42×). The correlation between `g` and `cos²` is only
**+0.090**, so this is not a tidy compensation mechanism — alignment is
simply high enough everywhere to dominate.

**KILLED — "the first GDN layer after each attention layer retains ~3×
longer than its two successors."**

| position in macroblock | E0 (decay gate only) | E0a (with projector) |
|---|---:|---:|
| 0 — after an attention layer | 101.3 tokens | **6.65** |
| 1 | 34.0 | **6.97** |
| 2 | 35.8 | **6.21** |

The regularity vanishes. It was real in `g` and absent in effective
retention, and E0 §4 presented it as "a reproducible architectural
regularity … exactly the kind of allocation the provenance framing
predicts." It was not; it was my choice of statistic.

**SURVIVES — the exact-annihilation finding.** β reaching exactly 1.0 is
independent of alignment and stands. ~~33 of 48 layers on 0.895 % of
head-steps~~ — **that sentence welded two thresholds and is SUPERSEDED**:
at full frame it is **39 of 48 layers at 0.0869 %** for β = 1.0, and
**48 of 48 at 0.886 %** for β > 0.99 (`q0x_annihilation.md`).

**SURVIVES, INVERTED — the conditioning bound.** E0 reported 10³²–10¹⁰⁸
over 128 tokens as a worst case assuming `cos² = 1`. Realized `cos² ≈
0.23` makes that specific exponent unreachable — but the same alignment
that lowers the conditioning bound *raises* the attenuation rate. The
constraint did not go away; it moved. Attenuation, not invertibility, is
what closes the ledger.

**The corrected headline: effective provenance horizon in Qwen3.8's GDN
layers is short and remarkably uniform — 1.3 to 12.7 tokens, median 6.5 **[WITHDRAWN 2026-08-20 — falsified by Q-0x: observed medians are 27/2/17/1, a ~27x spread]**,
with no macroblock structure.**

---

## 5. Scope

- **Average-case, not per-event.** This uses each layer's mean `β` and
  mean `cos²` rather than tracking actual operator chains. The exact
  decay of a specific write requires the real chain — that is E0b's job,
  and E0b should now be read as *measuring* this estimate, not assuming
  it.
- `cos²` at lag 8 is used as the representative value in the per-layer
  table; alignment varies only 0.218–0.327 across all lags, so the choice
  moves nothing material, but it is a choice.
- Same corpus and precision caveats as E0: 4 WikiText documents × 512
  tokens, BF16 weights, pure-PyTorch fallback kernels, one checkpoint.
  Key geometry is input-dependent and a code or multilingual corpus could
  move it.
- The 48 head slots carry 16 distinct key heads repeated 3× (`k` is
  `repeat_interleave`d before the kernel). This does not bias a
  same-slot-across-time comparison, but the effective sample of
  *distinct* key directions is 16 per layer, not 48.
- No behavioural claim. Nothing here says what a 6.5-token horizon is
  *for*.

---

## 6. Provenance

Runner `p9/e0a_key_alignment.py`, artifact
`results/p9/e0a_key_alignment.json`. Executed on the local RTX 4090 under
the repo GPU lock, model CPU-offloaded, qua-moe venv (Transformers
5.15.0, Torch 2.13.0+cu130). Ran while the PAR shrink wave occupied no
GPU time it needed.
