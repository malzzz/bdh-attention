# 8E.2 — monosemanticity / WriteSAE battery: pre-registration

**Date**: 2026-08-16 · **Track**: P8_DESIGN §7 8E.2 (restored by
rev_residue R4) · **Status**: PRE-REGISTRATION. **No results exist.**
Nothing in this file is a measurement; every number below is a bar, a
budget, or a verified property of the subject checkpoints' metadata.
Amendments are append-only (§16).

**Genealogy**: P7_RESEARCH §5 candidate 2 → deferred in P7 with a
reason ("needs the mult-128 checkpoint this phase produces") → dropped
silently from P8_DESIGN v1 → restored by rev_residue R4 → unblocked by
8E.1 (`results/p8/8e1_m128_behavioral.md`, 2 acquired mult-128
checkpoints) → this document.

---

## 1. What this battery exists to answer

P7_RESEARCH §3.4 (`P7_RESEARCH.md:189-197`) assessed the BDH paper's own
evidence for its signature claims and found it thin. The clause that
this battery is built against, quoted verbatim:

> **The paper's own evidence for its signature claims is thinner than
> the repo assumed.** Working-memory-in-σ evidence = one activity-drop
> figure plus **two post-hoc, correlational "concept synapses" (no
> intervention, no baseline given the same search budget)**; ~5%
> sparsity is stated inconsistently (x vs y) and measured at n=65536;
> […] **Zero replications or independent probes of any of it exist in
> public literature** (6 citing papers, none empirical about these
> claims). Phase 7 would be first.

Three named defects, and this battery is organized around repairing all
three:

| paper defect | this battery's repair | where |
|---|---|---|
| *post-hoc* | discovery corpus and evaluation corpus are disjoint by a pre-registered pairing predicate; concepts, level, and set size fixed before any unit is looked at | §6.2, §7.1 |
| *correlational* (no intervention) | the causal leg: exact synapse-row ablation, read-path ablation, and directed cross-episode steering, all through the S-linearity write ledger | §8 |
| *no baseline given the same search budget* | the max-statistic label-shuffled null over the full 2.07e8-test search, plus an untrained-model arm run through the identical pipeline | §9 N4, N5 |

rev_residue R4 (`results/p8/design_review/rev_residue.md:152-181`) also
named what v1 dropped and why the subject matters: *"If the reason is
that `bdh128d_f3_s0` is behaviorally query-blind and a monosemanticity
battery on a query-blind checkpoint measures the wrong thing, say so —
that is a good reason, and it chains to R17 (the two extra mult-128
seeds would supply a checkpoint worth probing)."* Those seeds are now
run; this document is that battery on those checkpoints, and it keeps
`bdh128d_f3_s0` as the instrument-validity control (§9 V-1) rather than
as the subject.

---

## 2. The subject — verified, not assumed

Both checkpoints were loaded on CPU (`weights_only=False`,
`BDHConfig(**sd["cfg"])`, `load_state_dict(strict=True)`, forward smoke
test) before this document was written. No CUDA was touched; no GPU lock
was required for the verification.

| | `ckpt_m128_i1.pt` | `ckpt_m128_i2.pt` |
|---|---|---|
| path | `results/p8/fleet/ckpt_m128_i1.pt` | `results/p8/fleet/ckpt_m128_i2.pt` |
| sha256 | `f9d3e55e405de0b2c1df96bb38d3fcff63e2e9e4028ca2d36ea86db887722a69` | `a647562627874efff01f904860e3ce7753147f2a1a2107509f0e1fd455aa9302` |
| bytes | 101 840 817 | 101 840 817 |
| step | 48 000 (cap) | 46 000 |
| n_params | 25 459 200 | 25 459 200 |
| train git | `6ffb98f` | `a2178c9` |
| host / uuid | `2d53c5379ecc` / `21510c77` | `653836af3673` / `516830bb` |
| `seed_init` | 1 | 2 |
| `seed_data` | **0** | **0** |
| recipe | `f3` | `f3` |

Config, identical on both: `n_layer=6`, `n_embd=256`, `n_head=8`,
`mlp_internal_dim_multiplier=128`, `norm="raw"`, `rope=True`,
`chunk=128`, `eps=1e-3`, `vocab_size=573`. `erase` and `gated` are
absent from the saved cfg dict and therefore take the BDHConfig defaults
`"none"` / `False` — verified on the reconstructed model. Derived:
**N = 128·256/8 = 4096 addresses per head**, 8 heads, 6 levels ⇒
**196 608 unit-sites** and 50 331 648 entries of S per episode-state.

State dict is exactly `{encoder [8,256,4096], encoder_v [8,256,4096],
decoder [32768,256], embed.weight [573,256], lm_head.weight [573,256]}`
— **there are no per-level parameters**: the encoder is weight-shared
across all 6 levels (32 768 distinct encoder columns, each instantiated
at 6 levels). This is load-bearing for §7.3 and §9 N3.

**Gate trajectories** (from the committed run jsonl, `gate_n=256`,
held-out pool, seed 777):

| run | file | max `gate_k4` | first `gate_k4` ≥ 0.9 | last logged gate | outcome |
|---|---|---|---|---|---|
| m128_i0 | `m128_i0.f6cc2708b431.e10e739c.jsonl` | 0.90625 | it 47 999 (single touch) | 0.90625 @ 47 999 | **censored** — not a subject |
| m128_i1 | `m128_i1.2d53c5379ecc.21510c77.jsonl` | **0.95703** | it 37 500 | 0.95703 @ 47 999 | acquired (criterion 45.5k) |
| m128_i2 | `m128_i2.653836af3673.516830bb.jsonl` | **0.96484** | it 37 500 | 0.96484 @ 46 000 | acquired (criterion 44k) |

**Correction to the tasking, recorded here because a mis-attributed
number in a prereg is a live hazard**: the value **0.906 belongs to
`m128_i0`**, the *censored* run, not to `m128_i1`. `m128_i1`'s
checkpoint-time `gate_k4` is 0.957 and `m128_i2`'s is 0.965, exactly as
`results/p8/8e1_m128_behavioral.md` states. `m128_i0` is not a subject
of this battery (§13 records the role it may play instead).

Note also that these are `gate_k4` values (train-loop gate, n=256), not
battery EM. No `p7/battery.py` or `p7/surgery.py` report exists for
either checkpoint. Producing them is a hard precondition (§5 O1–O3).

---

## 3. Why THESE checkpoints, and no others

The program law is *an instrument that measures the wrong thing is worse
than no instrument*, and R4 named the exact instance: a monosemanticity
battery on a query-blind checkpoint measures the wrong thing. The
contrast is in the committed record and is not subtle
(`results/p7/battery_bdh128d_f3_s0.json`, the same width, the same task
family, denom norm, step 24 000):

| | `bdh128d_f3_s0` (P7, query-blind) | m128_i1 / i2 (subjects) |
|---|---|---|
| K1 EM | 1.000 | (O1) |
| K4 EM | **0.245** | `gate_k4` 0.957 / 0.965 |
| `query_blind_rate` | **0.98** | (O1) |
| `wrongkey_stored_leak` | **1.00** | (O1) |
| `all4_track_rate` | **0.00** | (O1) |

`bdh128d_f3_s0` emits the same answer for every key in 98% of contexts
and leaks a stored value for an absent key 100% of the time. Whatever
"concept structure" a selectivity search finds inside it cannot be the
structure that supports query-conditioned selection, because that
checkpoint does not do query-conditioned selection. m128_i1/i2 are the
first mult-128 checkpoints in this lineage that behaviorally do (8E.1),
which is why the battery waited for them, and why R4 called the wait a
good reason.

**Task family, verified**: `recipe="f3"`, and `train.py`'s
`GATE_FAMILIES["f3"] = ("rec",)` — these checkpoints were trained on the
**REC family only**. They have **never seen U** (supersession), FF, PAR,
or LM text. The tasking's phrase "the U/REC-style probes" is therefore
narrowed here by verification: **the causal leg scores REC probes only**
(`p7/data.py` episodes, held-out pool). A U lane would measure zero-shot
transfer to an unseen family — a different and much weaker claim — and is
excluded with this reason. U-family monosemanticity belongs on a `umix`
checkpoint and is listed as follow-on work (§14).

---

## 4. The claim, stated so it can fail

**C1 (primary, protocol-level).** *In an acquired mult-128 raw-norm F3
BDH, there exist small sets (≤ 32 unit-sites) of synapse addresses whose
selectivity for a REC binding concept is (a) above what the identical
search finds under a matched null, (b) not reducible to surface token
identity, and (c) causally load-bearing for that specific binding and
not for others — ablating them costs the probed binding at least half of
what deleting the entire fact's writes at that level costs, while
costing unrelated bindings ≤ 0.05 EM, and transplanting them redirects
the model's answer to a donor value.*

C1 fails if **any** of: no unit clears the search-budget-matched
threshold (§9 N4); the clearing units are token detectors (§9 N1);
ablation does not exceed a norm-and-rate-matched random set of the same
size (§9 N2) against a depth-preserving control (§9 N3); ablation is
non-specific; or directed steering does not beat its ~0.0025 chance
rate by the pre-registered margin.

**C2 (secondary).** The native address basis is or is not the right
basis: a WriteSAE over the same writes finds monosemantic causal
structure that the native units do not (§7.4). C2 is scored only at the
pre-registered operating point unless C1's native leg fails (§7.4).

**C3 (secondary, and the direct reply to the paper).** The *paper's own
method* — post-hoc correlational selectivity with no null and no
intervention — is run as its own lane on the same checkpoints, and its
verdict is reported next to C1's. If the paper-method lane says "yes,
concept synapses" while the controlled lane says "no", that dissociation
is the headline result and is worth more than either lane alone.

---

## 5. Preconditions (obligations that run BEFORE any 8E.2 measurement)

All four use existing, unmodified P7 code. None of them is an 8E.2
result; they are the reference frame the bars are read against, and each
ships its own measurement file.

- **O1 — behavioral reference.** `p7/battery.py --ckpt … --n 200` on
  both subjects → `results/p8/8e2/battery_m128_i1.json`, `…_i2.json`.
  Supplies clean EM by K, key-sensitivity, `query_blind_rate`,
  `wrongkey_stored_leak`, state isolation, counterfactual-position
  sweep, the **activation census at raw-128** (needed for the sparsity
  control, §7.2 — the only census in the record at mult-128 is
  `bdh128d_f3_s0`'s, x-density 0.10–0.20 per level, and it is a *denom*
  checkpoint), and the depth sweep.
- **O2 — surgery reference and the per-level ceiling.** `p7/surgery.py
  --ckpt … --k 2` and `--k 4`, `--n 100` on both subjects →
  `results/p8/8e2/surgery_m128_i1_k{2,4}.json`, `…_i2_k{2,4}.json`.
  Supplies `del_fact`, matched-filler `del_filler`, `transplant`,
  channel split, and the **per-level profile `del_fact_L0…L5`**, from
  which the ceilings of §11 are computed. K=2 is run for direct
  comparability with R3's committed profile
  (`P7_RESULTS.md:213-234`: del_fact 0.95→0.000, del_filler 0.94,
  transplant 0.98, donor-only 0.000, level profile L0 0.54 / L1–L3 0.83
  / L4 0.62 / L5 0.57 against a 0.95 baseline); K=4 is the operative
  regime for this battery.
- **O3 — exactness gate.** `p7.ledger.ledger_identity_check` on ≥ 20
  episodes per subject must return ≤ 1e-3 relative error, and every
  surgical condition in §8 is additionally identity-gated per episode at
  ≤ 1e-2 (R3's gate). **If O3 fails on raw-128, the causal leg does not
  run** and 8E.2 returns "not measurable on these checkpoints" — a
  result, not a verdict.
- **O4 — level registration.** ℓ\* (the level the causal leg runs at) is
  fixed as **`argmax` over ℓ ≥ 1 of Ceiling_ℓ** from O2's K=4 level
  profile, computed and written into the record **before any selectivity
  statistic is computed**. This is a data-driven choice made on a
  *different* measurement than the one being tested, so it leaks
  nothing; the alternative (choosing ℓ after seeing where the CMUs are)
  is the forbidden move.

---

## 6. Definitions and the corpora

### 6.1 What a unit and a synapse are, in this code

Per level ℓ, head h, token t, with `x_seq` the level's residual input:

```
x_latent = x_seq · encoder[h]            x_sparse = relu(x_latent) ∈ R^4096_{≥0}
k_t = RoPE(x_sparse)                     v_t = x_seq(t) ∈ R^256   (broadcast over heads)
S_{ℓ,h} = Σ_t k_t v_tᵀ                   (norm="raw": no denominator, no decay, no erase)
```

- **Unit / address**: u = (ℓ, h, n), n ∈ [4096]. 196 608 unit-sites;
  32 768 distinct encoder columns, each shared across the 6 levels.
- **Synapse row**: S_{ℓ,h}[n, :] ∈ R^256 — the total value mass written
  at address n. This is the object the paper's "concept synapse" maps to
  in this stand-in, and it is what the primary ablation removes.
- **Native activation**: a_u(t) := `x_sparse`^{(ℓ,h)}[n](t) ≥ 0 — the
  pre-RoPE nonnegative code. RoPE is a fixed unitary reparametrization
  of the write *direction*; address selectivity is a property of
  `x_sparse`, and `x_sparse` is what `p7/battery.py::census` already
  measures, so the sparsity numbers are commensurable. The post-RoPE
  per-channel-pair magnitude is a pre-registered secondary lane, run only
  if the native lane is ambiguous.
- **Q = K**: the same `x_sparse` is the write key and the read query, so
  a unit ablation has a storage side and a read side. §8 dissociates
  them deliberately.

### 6.2 Corpora, and the disjointness that makes "post-hoc" impossible

The P7 held-out predicate is `crc32(f"{key}|{val}") % 10 == 0`, giving
2 489 held-out pairings over 62 keys × 400 nonces (verified; per-key 31–53).
8E.2 adds a second, pre-registered predicate that splits the held-out
grid in two:

```
disc(key, val) := crc32(f"{key}|{val}|8e2") % 2 == 0
```

- **Discovery corpus D**: 2 000 episodes, K=4, `gap_hi=8`,
  `long_tail=True`, seed 81 000, every pairing satisfying `held_out` AND
  `disc`. (Verified constructible: 1 229 pairs, every one of the 62 keys
  has ≥ 12 discovery values; min 12 / median 20 / max 29.)
- **Evaluation corpus E**: episodes with every pairing satisfying
  `held_out` AND NOT `disc`, seed 82 000. (1 260 pairs; per-key min 12 /
  median 20 / max 28.)
- D and E share **no pairing**. Units are found on D; every causal number
  is measured on E. Both are disjoint in seed from the training stream
  (`seed_data=0`), from the train-loop gate (seed 777) and from
  `p7/battery.py` (seeds 1000–6000).

### 6.3 The concept inventory (the search budget, declared)

Every token position carries a label tuple: surface id, role, bound key,
bound value, fact index / recency rank, and `is_probed_fact`. Concepts
searched, per unit:

| family | count | notes |
|---|---|---|
| TOKEN (surface id) | 573 | **included on purpose**, so token identity competes head-to-head |
| KEY (bound key noun) | 62 | |
| VAL (bound nonce) | 400 | |
| ROLE | 7 | fact-template, key-tok, val-tok, filler, probe-template, probe-key, probe-last |
| POSITION / RECENCY | 8 | fact index 0–7 and recency rank |
| IS_PROBED_FACT | 1 | |
| **total C** | **1 051** | |

**Declared search budget: 196 608 units × 1 051 concepts = 2.066 × 10⁸
tests.** Every threshold in §11 is calibrated against a null evaluated at
exactly this budget (§9 N4). This is the quantity the paper did not
report and rev_residue R4 called its highest-novelty gap.

### 6.4 The selectivity statistics

On a **concept-balanced** corpus (equal token count per concept; without
balancing, purity is a frequency statistic — template words occur ~4×
per fact, nonces once):

- **Raw purity** π(u) = max_c [ Σ_{t∈c} a_u(t) / Σ_t a_u(t) ] — the
  *paper-method* statistic (C3 lane).
- **Contextual purity** π_ctx(u): identical, but computed **only over
  positions whose surface token is uninformative about the concept** —
  the shared fact-template and filler vocabulary. A unit with high
  π_ctx for KEY:cat fires on the word "the" specifically inside cat
  facts; that cannot be a token detector. π_ctx is the statistic the
  causal leg selects on. Chance level over the 62 KEY concepts = 1/62 =
  **0.0161**.
- **Selectivity AUC** α(u) = max_c AUC(a_u ; 1[c]), computed in pass 2
  on candidates only.
- **Token margin** ΔTok(u) = π_ctx,best-binding(u) − π_ctx,best-token(u),
  reported for completeness (at ℓ=0 it is degenerate by §9 N1).

**Candidate monosemantic unit (CMU)** for concept c: π_ctx(u; c) exceeds
the §9 N4 threshold AND α(u; c) ≥ 0.90 AND the unit fires on ≥ 1% of
balanced-corpus positions (a unit that fires 5 times is not a feature).

### 6.5 Two-pass computation (why this is affordable)

Storing `x_sparse` densely is 32 768 floats per token per level. Instead:

- **Pass 1** streams D and accumulates two [C × U] matrices (mass and
  count): 1 051 × 196 608 × 4 B = **827 MB each**, plus one shuffled-label
  copy for N4. Purity for all 2.07e8 tests falls out of these.
- **Pass 2** re-runs D storing dense activations for only the ≤ 5 000
  top candidates (5 000 × ~8e5 tokens × 2 B ≈ 8 GB, chunked to disk) and
  computes AUC, π_ctx, the balanced statistics and N1 exactly.

Both passes are eval-only forwards of a 25.5M model over ~2 000 × ~400
tokens. 8E.2 makes **no timing claim of any kind**; see §15.

---

## 7. The measurement

### 7.1 What is fixed before any unit is looked at

Frozen now, in this document: the level ℓ\* rule (§5 O4); the concept
inventory (§6.3); the **20 concepts** the causal leg is scored on — the
20 key nouns with the largest evaluation-pool pairing counts, ties broken
alphabetically, a rule that uses only pool sizes and no model output,
evaluating **deterministically** to

> grass, bread, crown, market, moon, wheel, cat, gate, river, shield,
> apple, glass, eagle, gold, mountain, rope, bird, dog, iron, onion

(eval-pool counts 28, 27, 27, 27, 27, 27, 26, 26, 26, 26, 25, 25, 24,
24, 24, 24, 23, 23, 23, 23); the set size m ≤ 32 for the bar; the
episode counts; the CI forms; and every threshold in §11.

### 7.2 Sparsity control

- The native code's per-token L0 at raw-128 is **measured in O1**, not
  assumed. The only mult-128 census in the record is denom
  (`bdh128d_f3_s0`: x 0.10–0.20, gate 0.011–0.030 per level ⇒ ~400–800
  active addresses per head per token). Every sparsity comparison is made
  against the **measured raw-128** value.
- Selectivity is reported as a function of an activation threshold θ_u
  swept over the unit's own {0, p50, p75, p90} of nonzero activations, so
  no result rests on the ReLU's exact zero boundary.
- For the WriteSAE (§7.4) sparsity is controlled by top-k, swept
  k ∈ {1, 2, 4, 8, 16, 32, 64}, with the headline operating point fixed
  in advance at k = 16.
- Set size m is swept {1, 4, 16, 32, 128, 512} and reported as a curve;
  **the bar attaches only at m ≤ 32** (§9 T10).

### 7.3 The level structure, and why ℓ = 0 is scored separately

`x_seq` at level 0 is `LN(embed(idx))` — a function of the token id
**alone**: no position, no context. Therefore at ℓ = 0, `x_sparse` is an
exact deterministic function of the surface token, every level-0 unit is
a token-set detector *by construction*, and π_ctx at ℓ = 0 is at chance
*as a theorem, not as an empirical finding*. This is not a nuisance — it
is the sharpest available statement of what is wrong with the paper's
evidence class, because R3's committed level profile says deletion hurts
**most** at L0 (0.54 vs a 0.95 baseline). A level that is simultaneously
the most causally important and the most trivially "monosemantic" is
exactly the trap an uncontrolled concept-synapse search falls into.

Consequences, pre-registered: the C1 causal claim is restricted to
ℓ ≥ 1; ℓ = 0 is reported in its own lane, labelled *token-identity
ceiling*; and §9 V-2 makes "π_ctx at ℓ=0 is at chance" a **pipeline
correctness gate** — if the code reports otherwise, the code is broken
and no 8E.2 number is reported at all.

Because the encoder is level-shared (§2), the same address (h, n) exists
at all 6 levels with different activations, which makes the level-matched
control of §9 N3 exact rather than approximate.

### 7.4 The WriteSAE leg (C2)

A sparse autoencoder trained on the write-side codes `x_sparse`^{(ℓ,h)}
of corpus D: encoder R^4096 → R^M, top-k, tied-or-untied decoder
D ∈ R^{M×4096}. An SAE feature is a sparse nonnegative combination of
addresses, hence a linear direction over rows of S — so it remains
exactly ablatable by the same write algebra (§8), and "synapse-level"
survives the change of basis.

- Headline operating point, fixed now: **M = 2N = 8192, k = 16, at ℓ\***.
- Run in full (all M, all k, all ℓ ≥ 1) **only if** the native leg fails
  M1 or M3 (§11) — this is a conditional escalation, declared now, not a
  forking path opened after seeing results.
- **The SAE's own trivial-readout controls are mandatory** (§9 N6): an
  identically-configured SAE trained on token-shuffled writes, and one
  trained on an untrained-model's writes, must both fail M1 at the same
  budget. An SAE with M > N will always find sparse directions; the
  question is whether they are *concept* directions.
- The SAE is never credited for reconstruction. The native basis is the
  identity decomposition and wins reconstruction trivially. The SAE is
  credited only if its features pass §11's clauses at an L0 no larger
  than the measured native L0, or pass at a smaller m than native units
  do.

---

## 8. The causal leg

S is exactly linear in its writes and `p7/ledger.py` reconstructs it
exactly (O3 gate), so every intervention below is exact arithmetic, not
an approximation. All are run on corpus **E**, with the unit sets found
on **D**. Every condition is identity-gated per episode at ≤ 1e-2 (R3's
gate) and any episode failing the gate is dropped with the count
reported.

- **I1 — synapse-row ablation (co-primary).** For concept c with CMU set
  U_c, zero rows {n : (ℓ\*, h, n) ∈ U_c} of S_{ℓ\*,h} — equivalently,
  zero those components of every write key k_t at ℓ\*. Storage is
  removed; the probe's read path is left intact.
- **I2 — read-path ablation (dissociation).** Zero the same components of
  the **probe token's query only**, state untouched. Separates "where the
  binding is stored" from "how it is addressed". A CMU set that is really
  just "the address the probe hits" shows up here and not in I1, and is
  non-specific under M4.
- **I3 — directed steering / cross-episode patch (co-primary).** Build a
  host episode where key c binds value v₁ and a donor episode where the
  same key c binds value v₂ (both from E, disjoint pairings). Replace the
  host's S rows for U_c with the donor's, at ℓ\* only, and score whether
  the probe's answer becomes v₂. This is R3's transplant instrument
  (whole-fact transplant 0.98 on `bdh32d_f3_s0`) narrowed to ≤ 32
  addresses, and it is the clause a local n-gram detector cannot pass:
  the chance rate of a *specific* nonce out of 400 is **0.0025**.
- **I4 — steering by activation clamp (secondary).** Clamp a_u at the CMU
  addresses at the probe position and read the induced logit shift on v₂.

Sample sizes: 20 concepts × 100 episodes = 2 000 episodes per checkpoint;
~26 conditions per episode (I1, I2, I3, I4, the level-matched control,
the matched-filler control, 20 matched-random draws), all sharing one
ledger build per episode. Ledger-based conditions are linear algebra on
an already-computed ledger, matching `p7/surgery.py`'s existing pattern
at the same n = 100 per cell.

---

## 9. Nulls, controls, and the shortcut audit

Every row is a way the battery could report "monosemantic structure"
without the capability existing. Each is answered by a control that runs.

| # | trivial readout / confound | control | disposition |
|---|---|---|---|
| **N1** | **Token detector.** At ℓ=0, `x_sparse` is a function of token id alone (proved, §7.3); at low ℓ a unit can be a surface detector. | TOKEN concepts compete head-to-head in the inventory; selection is on π_ctx (template/filler positions only); ℓ=0 reported in its own lane; C1 restricted to ℓ≥1. | mandatory |
| **N2** | **Norm / firing-rate confound.** High-mass, high-rate units matter regardless of concept. | **Matched-random unit sets**: R = 20 draws of m units, stratified to match the CMU set's joint 10×10 decile histogram over (row L2 norm ‖S[n,:]‖, firing rate), with the same per-head allocation at the same level. | mandatory, in every bar |
| **N3** | **Mass-removal / LN shock.** Zeroing rows changes the level's scale, and LayerNorm makes that non-neutral downstream. | **Depth-preserving control ablation** (P8_DESIGN §7, T7): instead of zeroing, replace the removed contribution with a **norm-matched shuffled read** — the same rows permuted across addresses within the same (ℓ, h), preserving the level's written mass and norm spectrum. **All deltas are reported against this same-level control, never against the unablated model.** | mandatory |
| **N4** | **Search budget.** 2.066e8 (unit, concept) tests; at any per-test quantile, tens of thousands of false CMUs. This is the paper's named defect. | **Max-statistic label-shuffled null**: shuffle concept labels across token positions preserving per-concept marginal frequencies, recompute π_ctx over the *entire* budget, record the maximum; repeat 200 times. The CMU threshold is the **95th percentile of that max distribution**, i.e. FWER ≤ 0.05 over the declared budget. | mandatory; sets the §11 threshold |
| **N5** | **Architecture, not learning.** A random-init mult-128 raw model may yield as many "CMUs" as a trained one. | **Untrained arm**: fresh `BDH(BDHConfig(**cfg))` at the subjects' config, identical pipeline, identical budget. | mandatory |
| **N6** | **SAE overfitting.** An M=2N dictionary finds sparse directions in noise. | SAE trained on **token-shuffled writes** and SAE trained on **untrained-model writes**; both must fail M1 at the same budget. | mandatory for C2 |
| **N7** | **Shuffled-feature control.** The whole discovery pipeline, end to end, on shuffled concept labels; harvest its "CMUs"; ablate them. | Δ must sit at the null (M6). | mandatory |
| **N8** | **Position / recency detector.** A "last fact" unit looks concept-selective. | POSITION and RECENCY are competing concepts (§6.3); episodes randomize `probe_i` uniformly over K and randomize gaps (`p7/data.py`), so position is decorrelated by construction; the winning concept family of each CMU is reported. | mandatory |
| **N9** | **Frequency confound.** Template words appear ~4× per fact. | Concept-balanced corpus for every purity statistic. | mandatory |
| **N10** | **Discovery/eval leakage.** A "CMU" that memorized a pairing. | Disjoint pairing halves by the `disc` predicate (§6.2), verified constructible. | by construction |
| **N11** | **Set-size escape.** Ablate enough units and anything breaks. | m ≤ 32 for the bar; full m curve reported. | by construction |
| **N12** | **Level cherry-picking.** | ℓ\* fixed by O4 from a different measurement, before any selectivity statistic; all levels reported. | by construction |
| **N13** | **Concept cherry-picking.** | The 20 concepts are frozen in §7.1 by a model-free rule; the aggregate over 20 is the endpoint; per-concept values reported. | by construction |
| **N14** | **Local n-gram, not binding.** A unit firing on "the" after "cat" is a bigram detector, not a binding representation. | I3 directed steering is the discriminator — a bigram detector cannot redirect the probe's answer to a specific donor nonce. Reflected in the §12 reading of M1+M2 without M7. | mandatory |

### Instrument-validity gates (the battery voids itself if these trip)

- **V-1 — capability linkage.** Run the K=4 selection-linked causal
  clauses (M3, M7) on `bdh128d_f3_s0` — the query-blind mult-128
  checkpoint R4 named. It **must fail** them. If a query-blind checkpoint
  passes the causal clauses of a battery that claims to measure
  selection-supporting structure, the battery is not measuring selection
  and **no 8E.2 result is reported**. (Its K=1 behaviour is 1.000, so its
  K=1 lane may legitimately pass; only the K=4 selection clauses gate.)
  `results/p7/` is frozen and read-only; this reads the checkpoint, writes
  nothing there.
- **V-2 — pipeline correctness.** π_ctx at ℓ = 0 must be at chance
  (0.0161 for KEY, within the N4 null band). It is at chance *by
  construction* (§7.3). If the pipeline says otherwise, the pipeline is
  wrong and nothing is reported.
- **V-3 — exactness.** O3's ledger identity ≤ 1e-3, and every surgical
  condition identity-gated at ≤ 1e-2 per episode.

---

## 10. Ceilings — the bars are set against measured maxima, not intuition

rev_residue R9 is the standing warning: a bar contradicted by a
measurement already in the record. R3's committed level profile
(`P7_RESULTS.md:228-230`) says that on `bdh32d_f3_s0`, deleting the
probed fact's **entire** write set at one level costs 0.41 EM at L0 and
only ≈ 0.12 at L1–L3 against a 0.95 baseline. **No subset of a level's
writes can beat that level's whole-fact deletion.** An absolute bar of
"≥ 0.30 EM drop at ℓ ≥ 1" would therefore be unreachable by construction
on the closest existing measurement — the exact R9 error. This battery
does not make it.

Define, from O2's K=4 level profile on the subject checkpoints:

```
Ceiling_ℓ  := EM(level-matched control, N3) − EM(delete ALL writes of the probed fact at level ℓ)
Transplant_ℓ := whole-fact-write transplant success rate at level ℓ (R3's instrument)
```

Every causal bar is stated as a **fraction of Ceiling_ℓ or
Transplant_ℓ**, plus an absolute floor. Pre-registered eligibility: a
level with **Ceiling_ℓ < 0.10** carries too little signal to test and is
declared out of scope for the bar, with the value reported.

---

## 11. The bar — numeric, before results

"Causally-relevant monosemantic structure exists at synapse level at
mult-128" is judged by the conjunction **M1 ∧ M2 ∧ M3 ∧ M4 ∧ M5 ∧ M6 ∧
M7 ∧ M8**. All clauses use m ≤ 32 unit-sites, ℓ = ℓ\* ≥ 1, corpus E, and
the N3 depth-preserving control as the reference condition.

| clause | statement | threshold |
|---|---|---|
| **M1** | units clearing the N4 max-statistic threshold | ≥ **20** units, spanning ≥ **5** distinct concepts, at some ℓ ≥ 1 |
| **M2** | not token identity | those units are selected on **π_ctx**, and π_ctx ≥ **0.50 × π_raw** for the same concept; ℓ=0 excluded |
| **M3** | causal, storage (I1) | Δ_targeted / Ceiling_{ℓ\*} ≥ **0.50**, bootstrap 95% CI **lower bound > 0.25** |
| **M4** | specific | |ΔEM| on episodes where c is absent ≤ **0.05**, 95% CI **upper bound < 0.10** |
| **M5** | beats matched-random (N2) | Δ_targeted − Δ_random ≥ **0.10 EM absolute**, and above the **95th percentile** of the R=20 matched-random draws |
| **M6** | shuffled-feature null dead (N7) | its harvested sets give Δ ≤ **0.05**, and it produces **0** units above the N4 threshold |
| **M7** | directed steering (I3) | flip rate ≥ **0.20 absolute** AND ≥ **0.25 × Transplant_{ℓ\*}**, 95% CI excluding **0.05**; donor-only control ≤ **0.02** (chance = 0.0025) |
| **M8** | replication | every clause holds on **both** i1 and i2 under the identical protocol and identical thresholds; **no per-checkpoint tuning**. Concept↔unit assignment need not match across checkpoints (different init); the statistics must. |

Additional tier, declared now so it cannot be invented later:
**STRONG** = M1–M8 with Δ_targeted / Ceiling_{ℓ\*} ≥ 0.80 **and** flip
rate ≥ 0.50 × Transplant_{ℓ\*}, at m ≤ 8.

**Inferential forms.** EM proportions: Wilson 95%
(`p7/battery.py::wilson`). Differences and ratios: 10 000-resample
bootstrap **clustered by concept** — the concept is the unit of
generalization (n = 20 clusters), not the episode. A bar is met only if
the CI excludes it (P8_DESIGN §2 commitment 4). Per-checkpoint numbers
are reported but no cross-checkpoint inference is attempted (§13).

---

## 12. Reading order — every outcome, including the null

Read in this order; the first row that matches is the verdict.

| # | pattern | verdict, written this way |
|---|---|---|
| 0 | **V-1, V-2 or V-3 trips** | **Instrument void.** No 8E.2 claim of any kind. If V-1 trips specifically, the battery does not measure selection-supporting structure and the design defect is reported as the result. |
| 1 | O3 fails on raw-128 | **Not measurable on these checkpoints.** Report the failure and the ledger error; no verdict on C1. |
| 2 | Ceiling_ℓ < 0.10 for every ℓ ≥ 1 | **No testable level.** The binding does not concentrate at any single non-input level enough to test subsets; report the profile and the R3/R9 comparison. C1 undetermined; ℓ=0 lane still reported. |
| 3 | **M1 fails** | **NULL — no monosemantic structure above the search budget.** The strongest negative available, and a direct empirical answer to *"no baseline given the same search budget"*: at 2.07e8 tests with FWER ≤ 0.05, nothing survives. Report the max-statistic null distribution, the untrained arm (N5) and the paper-method lane (C3) side by side. If the C3 lane simultaneously reports "concept synapses", **that dissociation is the headline**. |
| 4 | M1 passes, **M2 fails** | **Token detectors, not concepts.** The structure found is surface identity, exactly what §7.3 predicts at low ℓ. Report π_raw vs π_ctx by level; this is the paper-method lane refuted by its own control. |
| 5 | M1∧M2 pass, **M6 or N5 also passes** | **Instrument inflation.** Shuffled features or an untrained model clear the same bar; the threshold is not doing its job. No positive claim; report and re-derive the null. |
| 6 | M1∧M2 pass, **M3 and M7 both fail** | **CORRELATIONAL ONLY.** Monosemantic-looking structure is findable and is not token identity, but ≤ 32 addresses do not carry the binding causally. *This is precisely the paper's evidential level, now with the intervention the paper lacks* — a real, reportable outcome, not a failure of the battery. |
| 7 | M3 passes, **M4 fails** | **Distributed-and-important, not monosemantic.** The units matter, but they matter for everything. Report the specificity profile. |
| 8 | M3 passes, **M5 fails** | **Norm/rate effect.** The drop is explained by removing high-mass units; matched-random does as well. No monosemanticity claim. |
| 9 | **M7 passes, M3 fails** | **Read-addressable but not deletion-sensitive.** Consistent with a redundant code: the value is written to many addresses so subtraction of 32 cannot remove it, while addition of 32 donor rows still redirects the read. Partial positive; report as redundancy-dominated, and report the m-curve for where I1 does bite. |
| 10 | **M3 passes, M7 fails** | **Necessary but not sufficient.** The addresses are load-bearing for the existing binding but do not carry the value's identity. Partial positive; the C1 sentence is weakened to "necessary". |
| 11 | M1–M7 pass on **one** checkpoint only | **INDETERMINATE.** With n=2 this is *not* "1 of 2" and is *not* a rate — the program has been burned twice by treating a per-cell n=1 outcome as a claim. Report both, claim neither, and name the follow-on (§14). |
| 12 | **M1–M8 all pass** | **POSITIVE, protocol-level, scoped**: *"On both acquired mult-128 raw-norm F3 checkpoints in this lineage, sets of ≤ 32 synapse addresses selected on a held-out discovery split carry specific REC bindings causally: ablation removes ≥ 50% of the level ceiling, specificity holds to ≤ 0.05, and directed transplant redirects the answer above the pre-registered rate."* Scope tags mandatory: mult-128, raw norm, REC family, 2 initializations at **one data seed**, ℓ = ℓ\*. |
| 13 | M1–M8 pass **and** the STRONG tier | as row 12 plus the STRONG tag; and this is the first controlled replication of the BDH paper's concept-synapse claim in the literature (P7_RESEARCH §3.4: zero exist). Say exactly that, and no more. |

The C3 paper-method lane is reported in **every** row, because the
comparison between what the uncontrolled method says and what the
controlled method says is the durable contribution regardless of C1's
sign.

---

## 13. Seed and checkpoint budget — what n=2 licenses

**The budget is 2 checkpoints: `m128_i1` (seed_init 1) and `m128_i2`
(seed_init 2). Both have `seed_data = 0`.** They differ only in
initialization; they saw the *same data stream*.

Licensed:
- Protocol-level statements over these two initializations at one data
  seed: *"the protocol returns X on both acquired mult-128 raw-norm F3
  checkpoints in this lineage."*
- Within-checkpoint inference over the **20 frozen concepts** — that is
  the real inferential n for the causal claim, with concept-clustered
  bootstrap CIs (§11).
- The negative in row 3 and the dissociation in rows 4/6 are the
  strongest results this budget can carry, because they do not require
  generalizing over checkpoints.

**Not** licensed, stated so it cannot be quietly assumed later:
- Any **rate** ("k of n checkpoints have monosemantic structure"). n=2 is
  not a denominator.
- Any per-checkpoint n=1 outcome as a claim. Disagreement between i1 and
  i2 reads as **indeterminate** (row 11), never "1 of 2".
- Any claim about mult-128 in general, about BDH in general, about other
  norms (denom), other task families (U/FF/PAR/LM), other widths, or
  natural text.
- Any claim controlling for the **data seed**: both checkpoints share
  `seed_data=0`, so data-stream-specific structure is *replicated*, not
  controlled. Naming this is mandatory in the record.
- Any speed, throughput or cost claim (§15).

Available but **not** subjects, with their pre-registered roles:
`m128_i0` (censored at cap, `gate_k4` 0.906, no criterion) is available
as an *acquisition-linkage* arm — if the full battery result is
indistinguishable on a checkpoint that never met criterion, the link
between the structure and acquired selection is weak. Running it is
optional, is scored descriptively only, and **cannot** convert an
indeterminate result into a positive one. `bdh128d_f3_s0` is the V-1
instrument-validity control and is never a subject.

---

## 14. Files, code ownership, and follow-on

**New files only. No file this battery owns is shared with another
wave.** `p7/train.py`, `p7/data_tasks.py`, `p7/gates.py` and
`p7/modeling.py` are being edited concurrently by another wave and are
imported **read-only** here; `results/p7/` and `P8_DESIGN.md` are frozen.

| path | role |
|---|---|
| `p8e2/monosem.py` | new module: x_sparse-recording ledger (mirrors `p7/ledger.py`'s contract without editing it), purity/AUC accumulators, N4 max-statistic null, CMU harvest, intervention builders |
| `p8e2/writesae.py` | new module: the top-k SAE and its N6 controls |
| `p8e2/run_8e2.py` | driver; chunked, checkpoints progress to disk between locked invocations |
| `results/p8/8e2/*.json` | every measurement file (O1–O4, discovery, causal, nulls) |
| `results/p8/8e2_monosemanticity.md` | the result record (written only after the run) |
| `results/p8/prereg/battery_8e2.md` | **this file** (append-only) |

Follow-on, explicitly out of scope here: U-family monosemanticity on a
`umix` checkpoint (these subjects never saw U — §3); a fresh-data-seed
checkpoint to break the `seed_data=0` confound; denom-norm and mult-32
comparison arms; the post-RoPE channel-pair activation lane.

---

## 15. Ops, and the co-residency record

- **Co-residency, recorded per instruction**: at the time of writing, a
  process from an unrelated repository (`qwen38-qua-moe`) is using this
  GPU **outside** the repo lock. Consequently **8E.2 makes no timing,
  throughput, or cost claim of any kind**, and none may be added by
  amendment. Every 8E.2 endpoint is an EM, a rate, a purity or a CI —
  all co-residency-invariant. This note is repeated in the result record.
- All CUDA work goes through `flock -w 7200 /data/repos/bdh-attention/.gpu.lock -c '<cmd>'`,
  **one lock per command**, each invocation kept under ~15 minutes;
  `run_8e2.py` checkpoints its progress to `results/p8/8e2/` so a long
  battery is chunked across many short locked invocations.
- Verification for §2 ran CPU-only (`CUDA_VISIBLE_DEVICES=""`), no lock
  needed and none taken.
- Python: `PYTHONPATH=/data/repos/bdh-attention /data/repos/bdh-poc/.venv/bin/python`.
  This battery adds no import to anything the trainer loads, so
  `p7/test_harness.py` is unaffected; it will nonetheless be run before
  the result record is committed.
- Git: `flock -w 600 /data/repos/bdh-attention/.git.lock`, explicit paths
  only, `git status` checked before staging, no push.
- Checkpoints (`*.pt`) are never committed.

---

## 16. Open issues (reported, not acted on)

1. **P8_DESIGN §9 has no budget line for 8E.2.** §7 restores the battery
   and §9's table carries `8E.1 mult-128 ×3 (+ext) | 3 | ~8` but no
   8E.2 row. 8E.2 is eval-only (no training). An append-only §A
   amendment is the coordinator's call; this prereg does not assume one.
2. **The tasking mis-attributed `gate_k4` 0.906 to `m128_i1`.** It
   belongs to `m128_i0`, the censored run (§2). Corrected here; flagged
   so the error does not propagate into the result record or a summary.
3. **"U/REC-style probes" narrowed to REC.** Verified from the
   checkpoints' own `args` (`recipe="f3"`) and
   `train.py::GATE_FAMILIES["f3"] = ("rec",)`: these checkpoints never
   saw U. §3 records the narrowing and its reason.
4. **No behavioral battery exists yet for either subject.** All P8
   knowledge of them is the train-loop gate (n=256). O1/O2 close this
   before any 8E.2 statistic is computed.
5. **`p7/surgery.py` and `p7/battery.py` are used unmodified** and are
   believed raw-norm-safe (`build_state` sets `z=None` for raw;
   `attend()` branches on `cfg.norm`), but neither has been *run* at
   mult-128 raw. If either turns out to need a change, that change is
   reported as an open issue to the coordinator — this track does not
   edit shared P7 files.

---

## 17. Amendment log

*(append-only; empty at registration)*

- 2026-08-16 — v1 registered. No results exist. Subject checkpoints
  verified by CPU load; `gate_k4` attribution corrected; task family
  verified as REC-only; discovery/eval pairing split and the 20-concept
  list verified constructible and frozen.

---

## 18. Amendment A1 — the M3 and M7 set-size bars were UNREACHABLE at the pre-registered set sizes

*(appended 2026-08-16, after the battery ran and after adversarial
verification of the committed record. Append-only: nothing above this
line is altered, and **the bars in §11 stand exactly as filed**. The
battery was scored against them as filed; this amendment records that
they were not attainable, so no future session re-uses them believing
they were.)*

### A1.1 What is recorded

**§11's M3 (Δ_targeted / Ceiling_{ℓ\*} ≥ 0.50, bootstrap 95 % CI lower
bound above 0.25) and M7 (flip ≥ 0.20 absolute AND ≥ 0.25 ×
Transplant_{ℓ\*}) could
not have been met at m ≤ 32, nor at any m on the §7.2 sweep
{1, 4, 16, 32, 128, 512}, by ANY selection procedure** on either subject
checkpoint, at ℓ\* = 5.

§10 of this document calibrated every causal bar against the measured
per-**level** ceiling — correctly, and for the right reason (rev_residue
R9). It never calibrated them against the measured per-**address** write
footprint. The O1 raw-128 census that would have shown the problem
(x-density 0.119–0.184 over ctx-eligible positions, 0.205–0.440 at the
probe) was in hand before the causal leg ran and was not used this way.
That is the R9 error class one level down, and this amendment exists so
the next battery does not repeat it.

### A1.2 The evidence — measured, unregistered lane, committed

`results/p8/8e2/power_curve.json`,
`results/p8/8e2/power_{i1,i2,s0}_c{0..19}.json`; code `p8e2/power.py`,
`p8e2/run_power.py power`, `p8e2/analyze_power.py`; self-tests
`p8e2/test_8e2.py::test_row_ops_positive_control`,
`::test_probe_read_capture`, `::test_power_shares`. The lane replays the
causal leg's own RNG stream and its per-episode `noop` array is
element-wise identical to the committed one (1 972/1 972 on i1,
1 963/1 963 on i2), so the comparison is within-episode.

Addresses at ℓ\* ranked by an **oracle** handed the probed fact's own
writes — `score(h,n) = ‖ q_last[h,n] · dS_fact[h,n,:] ‖`, the share of
the fact's own contribution to the level's state read that the address
carries. Δ and Ceiling both referenced to `noop` (at m ≤ 512 the N3
control and `noop` differ by ≤ 0.001). CIs are the §11 bootstrap,
clustered by concept, n = 20.

| m | i1: captured / **Δ÷Ceiling** / flip | i2: captured / **Δ÷Ceiling** / flip |
|---|---|---|
| **32** (the bar's size) | 0.151 / **+0.048** [+0.032, +0.070] / 0.005 | 0.117 / **+0.004** [−0.006, +0.013] / 0.000 |
| 128 | 0.267 / +0.087 / 0.027 | 0.212 / +0.016 / 0.001 |
| **512** (the sweep's end) | 0.453 / **+0.148** [+0.130, +0.167] / 0.130 | 0.399 / **+0.056** [+0.041, +0.073] / 0.023 |
| 2 048 | 0.744 / +0.181 / 0.356 | 0.756 / +0.137 / 0.170 |
| 8 192 | 0.982 / +0.317 / 0.523 | 0.991 / **+0.530** / 0.388 |
| 16 384 | 1.000 / **+0.765** / 0.547 | 1.000 / +0.680 / 0.408 |
| 32 768 (whole level) | 1.000 / +0.817 / 0.549 | 1.000 / +0.692 / 0.409 |

Ceiling_{ℓ\*} 0.369 (i1) / 0.460 (i2); Transplant_{ℓ\*} 0.549 / 0.408;
n = 1 972 / 1 963 episodes over the 20 frozen concepts.

**The m an oracle needs to reach a fraction of the ceiling:**

| fraction | m128_i1 | m128_i2 |
|---|---|---|
| 0.25 | 8 192 | 8 192 |
| **0.50 — the M3 bar** | **16 384** | **8 192** |
| 0.80 — the STRONG tier | 32 768 (the whole level) | **never** (max 0.692) |

M7: the oracle donor-row transplant first reaches 0.20 absolute at
m = 2 048 (i1) / 8 192 (i2) and 0.25 × Transplant at m = 2 048 on both.

The probed fact's **entire** write contribution is only **5.7 %** (i1) /
**9.8 %** (i2) of the ℓ\* state read (L2 norm of the summed read vector),
which is the structural reason: the binding is not stored at a few
addresses to be found.

**Second defect in the M3 ratio, recorded here as well.** Its numerator
(row zeroing, I1) and its denominator (whole-fact write subtraction) are
**different operators**. Zeroing *every* row of ℓ\* reaches only 0.817
(i1) / 0.692 (i2) of the ceiling — zeroing rows also deletes every other
fact's writes at those addresses, and LayerNorm partly compensates a
uniform loss of read mass. **The ratio therefore has no route to 1.0 at
any m**, and the STRONG tier's 0.80 clause is unattainable on i2 at any
set size.

### A1.3 Two further corrections to this document's controls

- **§9 N3 wording vs implementation.** §9 N3 reads *"the same rows
  permuted across addresses within the same (ℓ, h)"*. The battery
  implemented a permutation among the **m selected addresses** inside a
  head, which at m = 1 is the identity (the committed `ctrl_m1` gold
  logit is bit-identical to `noop` on all three arms). The as-registered
  version (each selected row transposed with a row at a different address
  of the same head, preserving the level's written mass and row-norm
  multiset exactly) was implemented as
  `p8e2/causal.py::with_row_swap` / `cross_addr_swap` and **re-run on the
  same episodes** (`results/p8/8e2/n3reg.json`). **It changes no number**:
  all Δ within ±0.0015 of the as-run control at every m, per-episode
  agreement at m = 32 of 1 972/1 972 (i1), 1 963/1 963 (i2),
  1 996/2 000 (s0). Future drafts should say which permutation they mean.
- **§9 V-1 is non-discriminating as scored.** V-1 requires the query-blind
  `bdh128d_f3_s0` to FAIL M3 and M7. It does — but so does every arm,
  including both acquired subjects and (per A1.2) an oracle set at
  m ≤ 512. A gate that everything fails cannot distinguish "the battery
  measures selection-supporting structure" from "the battery measures
  nothing", so *"V-1 passes, therefore the result stands"* is not a valid
  inference. The discriminating contrast is behavioural and whole-fact:
  K4 EM 0.985 / 0.945 vs 0.245, `query_blind_rate` 0.000 / 0.000 vs
  0.980, whole-fact transplant at ℓ\* 0.549 / 0.408 vs 0.002. A future
  V-1 must be scored on a condition the subjects **pass** and the control
  **fails**.

### A1.4 Binding instruction for any future battery reusing this design

1. **Do not reuse §11's M3, M5 or M7 set-size bars as if they were
   attainable.** They were not, at m ≤ 512, on these checkpoints at
   ℓ\* = 5.
2. **Measure the reachability curve before registering a set-size bar.**
   The oracle m-curve of A1.2 is an eval-only lane over the same episodes
   the causal leg already scores, needs no training and no extra corpus,
   and was therefore available before the battery ran. Register the bar as
   a fraction of the *measured oracle maximum at the chosen m*, or take m
   from the curve. (No cost or duration figure is given here: §15 forbids
   any timing, throughput or cost claim and that prohibition binds this
   amendment too.)
3. **State the operator of the ceiling.** If the numerator is row zeroing,
   the ceiling must be the maximum over row sets, not whole-fact write
   subtraction.
4. **Check that the causal argmax and the selectivity argmax can
   coincide** before registering the level rule. Here they did not: at
   ℓ\* = 5 every CMU is ROLE or TOKEN and none is KEY or VAL, so a
   positive C1 had no route at that level even before the set-size
   problem.
5. **Sparsity-match the N5 untrained arm** before reading INSTRUMENT
   INFLATION from it (this run: x-density 0.500 vs the subjects'
   0.119–0.184).

### A1.5 What this amendment does NOT do

It does not change any bar, threshold, reading-order row, control or
scope clause of §1–§17; it rescores nothing; it converts no outcome. The
registered verdict remains the one the reading order produced (row 3,
NULL, in the pre-registered lane). The corrected result record is
`results/p8/8e2_monosemanticity.md` §0, §1 and §6A.

- 2026-08-16 — Amendment A1 appended (this section). The `b8e09a1`
  commit headline, which is pushed history and cannot be rewritten, is
  withdrawn in the result record's §0.

---

## 19. Amendment A2 — corrections to Amendment A1

*(appended 2026-08-17, after an independent referee checked Amendment A1
and the corrected result record and returned `fix_required`. Append-only:
nothing above this line is altered — including A1 itself — and **the bars
in §11 stand exactly as filed**. Where a clause of A1 is defective, the
clause below **supersedes** it and says so explicitly; A1's text stays on
the page so the correction history is legible. Like A1, this amendment
changes no bar, rescores nothing, and converts no outcome. And like A1 it
is bound by §15: **no timing, throughput or cost claim appears here or may
be added by a later amendment**.)*

### A2.1 A1.1's universal form is SUPERSEDED — it needs the upper-bound-estimate caveat

A1.1 reads:

> **§11's M3 … and M7 … could not have been met at m ≤ 32, nor at any m
> on the §7.2 sweep {1, 4, 16, 32, 128, 512}, by ANY selection
> procedure** on either subject checkpoint, at ℓ\* = 5.

**That sentence is superseded by this one**, which is what the evidence
in A1.2 supports:

> **§11's M3 (Δ_targeted / Ceiling_{ℓ\*} ≥ 0.50, CI lower bound above
> 0.25) and M7 (flip ≥ 0.20 absolute AND ≥ 0.25 × Transplant_{ℓ\*}) could
> not have been met at m ≤ 32, nor at any m on the §7.2 sweep
> {1, 4, 16, 32, 128, 512}, by any procedure that selects addresses by
> RANKING THEM INDEPENDENTLY on a per-address statistic** — including a
> fact-privileged oracle handed the probed fact's own writes, which is
> the strongest member of that class — **on either subject checkpoint, at
> ℓ\* = 5.**

The reason the qualifier is not optional: the fact-oracle of A1.2 is a
**privileged-information upper-bound ESTIMATE, not a combinatorial
supremum over m-subsets**. It uses per-episode quantities no discovery
procedure can see (the probed fact's own write set; the actual probe
query at ℓ\*), and it ranks addresses independently rather than searching
subsets, so a cleverer *set* of the same size is not formally excluded.
That caveat was carried in the result record (§6A.2), in
`p8e2/power.py`'s module docstring, and in the correction pass's own
report of its disagreements — but **not** in A1's text, and A1.4 is
written as a binding instruction for future batteries, so the uncaveated
form was the operative one. This append fixes that.

It is not a theoretical reservation. A same-size counter-example has now
been **measured** (result record §6A.5, `results/p8/8e2/randbig.json`
`P4_oracle_is_not_a_supremum`, `padset_{arm}_c{0..19}.json`): on the V-1
arm `bdh128d_f3_s0`, a set of 8 192 addresses built from the oracle's own
ranking (its top 2 048 padded with 6 144 addresses from its inert tail)
reaches **0.910** of the level ceiling where the oracle's own top 8 192
reaches **0.228**. On the two subjects the same construction does *not*
beat the oracle (0.176 vs 0.317 on i1; 0.135 vs 0.530 on i2), and at
m ≤ 512 — where the blocker statement lives — their curves are monotone
and no counter-example is known. The blocker therefore stands in the
superseded-and-restated form above, and in no stronger one.

### A2.2 A1.2's "structural reason" sentence is WITHDRAWN

A1.2 ends:

> The probed fact's **entire** write contribution is only **5.7 %** (i1) /
> **9.8 %** (i2) of the ℓ\* state read (L2 norm of the summed read
> vector), which is the structural reason: the binding is not stored at a
> few addresses to be found.

**The measurement stands; the clause after the comma is withdrawn.** The
same lane refutes that share as the explanation of the curve: at
m = 8 192 the oracle has captured 0.982 of the fact's own contribution
and reaches only +0.317 of ceiling, while m = 16 384 — whose extra 8 192
addresses carry under 2 % more of that contribution — reaches +0.765; and
a uniformly random set of 16 384 addresses captures **0.504** of the
fact's contribution and moves the ratio by **+0.006**, where the oracle's
512-address set captures 0.453 and moves +0.148. Captured mass, removed
level-read mass and set size each fail to predict the endpoint (result
record §6A.2.1, §6A.4). **No mechanism is established**; the finding is
the measured curve. Nothing in A1's *recorded outcome* depends on the
withdrawn clause — the unreachability is read off the curve, not off the
share.

### A2.3 A1.3's tolerance claim is corrected on the s0 arm

A1.3 wrote, of the N3 control re-run as registered:

> **It changes no number**: all Δ within ±0.0015 of the as-run control at
> every m, per-episode agreement at m = 32 of 1 972/1 972 (i1),
> 1 963/1 963 (i2), 1 996/2 000 (s0).

**True on i1 and i2; false on s0, by the amendment's own committed file.**
`results/p8/8e2/n3reg.json:arms.s0` gives `delta_vs_cross_address` =
**−0.0025** at m = 16 and at m = 512, and at m = 512
`ctrl_cross_address` 0.2650 vs `ctrl_within_set` 0.2680 — a 0.0030 gap,
twice the stated tolerance. The corrected statement: **all Δ within
±0.0015 on both subject checkpoints at every m; on the V-1 arm the
largest divergence is 0.0030 EM (m = 512).** The per-episode agreement
figures quoted above are unaffected and stand. No pre-registered clause
is scored on the s0 arm's Δ, and C1 and the reachability finding live on
i1 and i2, so nothing follows for any outcome — but the tolerance
sentence named s0 and was wrong about it, and the prereg is append-only,
so this is the correction.

### A2.4 A new control, registered here as run (unregistered lane)

Neither §9 nor A1 required a **size control** for the reachability curve.
Without one, the large-m end of A1.2's table is readable as *"a large
enough lesion eventually breaks the level"*. It has now been run on all
three arms, over the causal leg's own episodes (`p8e2/run_power.py
randbig`, `p8e2/analyze_rand.py`, `results/p8/8e2/randbig.json`,
`randbig_{arm}_c{0..19}.json`; per-episode `noop` identical to the
committed causal leg's on 1 972/1 972, 1 963/1 963 and 2 000/2 000):
three sets of **16 384 addresses each** on i1 — the oracle's top half, a
uniformly random half, and the oracle's *bottom* half — move Δ/Ceiling by
**+0.765**, **+0.006** and **−0.001**. The curve is about which addresses
are removed, at matched size.

### A2.5 Two further binding instructions (extending A1.4)

6. **Run the size control with the reachability curve, not after it.** A
   matched-size random set at every m on the curve's grid is the control
   that separates "this set matters" from "a set this large matters", and
   it needs no new corpus, no training and no new episodes.
7. **Never state a ranking-based reachability result as a supremum.** Say
   *"by any procedure that ranks addresses independently, oracle
   included"*, and — where the curve is non-monotone — expect a
   constructible same-size set to beat the oracle, because one has been
   measured (A2.1).

### A2.6 What this amendment does NOT do

It does not change any bar, threshold, reading-order row, control or
scope clause of §1–§17, and it does not change A1's *recorded outcome*:
M3, M5 and M7 were not attainable at the pre-registered set sizes on
either subject, by any independent ranking including a privileged one.
The registered verdict remains the one the reading order produced
(row 3, NULL, in the pre-registered lane), and the C3 dissociation that
row 3 designates as the headline is the headline of the corrected result
record's §1.1. The corrected result record is
`results/p8/8e2_monosemanticity.md` §0.1, §1, §6A.2.1, §6A.4 and §6A.5.

- 2026-08-17 — Amendment A2 appended (this section). It supersedes A1.1's
  universal clause, withdraws A1.2's mechanism clause, corrects A1.3's
  tolerance claim on the s0 arm, and records the size control and the
  measured counter-example. A1's text is left standing above, unedited.

### A2.7 Erratum to A2 itself (same day, before any other reader)

Two numbers in A2.2 and A2.4 above are mis-rounded, and because this
document is append-only they are corrected here rather than edited there.
The random-set effect at m = 16 384 on i1 is **+0.0055** of the level
ceiling, not "+0.006"; the three matched-size sets in A2.4 move
**+0.7651**, **+0.0055** and **−0.0014**, not "+0.765, +0.006 and
−0.001". Source: `results/p8/8e2/randbig.json` `arms.i1.by_m."16384"` and
`arms.i1.bands`. The error is mine, made while writing this amendment: the
value 0.005494… rounds to 0.005 at three decimals, and the near-zero
random column is now quoted at four decimals in the result record (§6A.4)
so the same slip cannot recur. Nothing in A2's argument depends on it —
the reading is that a random half of the level moves the ratio by under a
hundredth where the oracle's half moves it by three quarters.

- 2026-08-17 — A2.7 appended (this erratum).
