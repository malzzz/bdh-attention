# Pre-registration — exact per-event decomposition of the GDN state

**Committed ALONE and BEFORE the run.** The scalar attribution is fixed here,
before its distribution is seen. No alternative definition will be computed
and then chosen between.

## 1. The identity

For the GDN recurrence `S_t = A_t S_{t−1} + B_t` with
`A_t = g_t(I − β_t k_t k_tᵀ)` and `B_t = β_t k_t v_tᵀ`:

    C_i  =  (A_T ⋯ A_{i+1}) B_i          transported contribution of write i
    C_0  =  (A_T ⋯ A_1) S_0              carried-in initial state
    S_T  =  Σ_i C_i                       EXACT

**Verified before this registration**, on a synthetic instance of the real
recurrence: `‖S_T − Σ C_i‖_F = 8.0e-16`.

## 2. Primary object: the vectors, not a scalar

**The primary object of this experiment is the set of transported
contribution matrices `{C_i}` themselves.** Their norms, pairwise Frobenius
inner products `⟨C_i, C_j⟩_F`, and the resulting Gram structure are the
result. Any scalar is a derived summary and is reported as such.

This is stated first and deliberately. `S_T = Σ C_i` is an identity; a
*share* is not. In general

    ‖S_T‖  ≠  Σ_i ‖C_i‖,      ‖S_T‖²_F = Σ_i ‖C_i‖²_F + 2 Σ_{i<j} ⟨C_i, C_j⟩_F

so transported writes reinforce and cancel, and the moment those vectors are
collapsed into positive scalars a specification choice re-enters. **Measured
on the synthetic instance: the naive share `Σ‖C_i‖ / ‖S_T‖` sums to 2.525,
not 1.** A positive percentage-contribution measure would have over-counted
by 2.5× and erased every cancelling term.

## 3. The pre-registered scalar, fixed now

    p_i  =  ⟨C_i, S_T⟩_F / ‖S_T‖²_F          (signed final-state projection)

**Σ_i p_i = 1 exactly**, whenever `S_T ≠ 0` — verified to **1.1e-16** before
this registration. No threshold, no counterfactual arm, no assumed
multiplier, exact closure.

**Registered as expected behaviour, not as anomalies:**
- `p_i < 0` is a **cancelling** write and is a feature. (13 of 40 events were
  negative on the synthetic instance.)
- `p_i > 1` is a write whose contribution is partly cancelled by others, and
  is a feature.
- Any report that clips, absolutises, or renormalises `p_i` to make it a
  non-negative percentage is a protocol violation.

`S_T = 0` (all units annihilated) makes `p` undefined; those units are
reported as **inestimable**, never as zero.

## 4. What this licenses — and what it does not

It answers: **how much of the realised final state is algebraically
attributable to each transported write, along the trajectory that actually
occurred.**

It does **not** answer: *what would `S_T` have been had write `i` not
occurred.* `A_j` and `B_j` for `j > i` are produced by the network's forward
pass and therefore depend on the state that earlier writes created. Removing
`B_i` would move the subsequent trajectory. **This is observational
attribution on a fixed trajectory, not a causal intervention**, and it will
not be described as "the cost of" anything.

The causal question is a separate, later experiment: use this decomposition
to *predict* which writes matter and which cancel, then intervene and check
whether the causal effect agrees. That pairing — exact decomposition →
prediction → targeted intervention → agreement or not — is the point, and it
is registered here as future work, not claimed by this measurement.

## 5. This requires a NEW capture

`q0x_streams48.pt` stores only `(k, β, g)`. `v` was deliberately excluded
(`q0x_capture.py:20`: *"`v` is NOT stored, because the half-life cannot
depend on it"*), which was correct for the half-life via the v-independence
lemma — `M_t = u_t v_sᵀ`, so `‖M_t‖/‖M_0‖` is v-free for a **single** write.

**That lemma does not survive summation.** `⟨C_i, C_j⟩_F = ⟨u_i, u_j⟩·⟨v_i,
v_j⟩`, so every cross term — the entire cancellation structure — depends on
`v`. A property proved for one object was assumed for a composition of them;
this pre-registration exists partly to record that catch.

Cost: re-capture with `v` stored, ~94 s of GPU under the lock, roughly
doubling the artifact to ~40 GB. Everything after that is CPU replay.

## 6. What would make this uninformative

- **Concentration.** If a handful of recent writes carry ~all the mass and
  the rest are numerically zero, the decomposition restates the known rapid
  decay and adds nothing. Registered in advance as a possible outcome.
- **Numerical.** `p_i` at 1e-14 is float64 noise, not a contribution. Any
  `|p_i|` below a floor established from the reconstruction residual
  `‖S_T − ΣC_i‖` is reported as indistinguishable from zero.
- **Degeneracy.** If `Σ|p_i|` is enormous relative to 1 for most units, the
  decomposition is dominated by cancellation between huge opposed terms and
  is numerically meaningless however exact it is algebraically. `Σ|p_i|` is
  therefore reported for every unit alongside `p`.

## 7. Scope

One checkpoint (Qwen3.8-27B), one corpus (wikitext-2-raw-v1), one sequence
length (512), the same 33 article clusters. Per-unit quantities; any
cross-unit summary carries the cluster bootstrap and inherits the measured
90.7–94.7 % coverage.

---

## Amendment 1 — C₀ is asserted, not assumed; plus conditioning diagnostics (append-only)

*Added 2026-08-21, before any run. §1–§7 above are unchanged.*

### A1.1 The initial state, verified from execution semantics

§1 defines `C_0 = (A_T ⋯ A_1) S_0` but §3 then wrote `Σ_i p_i = 1` over write
events alone. That is only true if `C_0 = 0`, and "of course the initial state
is zero" is the same species of assumption as "of course `v` cancels."
Verified rather than assumed:

- `transformers/models/qwen3_next/modeling_qwen3_next.py:427-430` —
  `last_recurrent_state = torch.zeros(...) if initial_state is None else ...`
- `p9/q0x_capture.py:153` — `model(input_ids=..., use_cache=False)`, one fresh
  forward per document, no cache passed, so `initial_state is None`.

**Therefore `S_0 = 0` exactly, at token 0 of each document.**

### A1.2 …and that holds ONLY at token 0

Every prior experiment in this line (`q0x_geometry`, `q0x_crossover`) runs
over windows beginning at `STARTS = (8, 16, 32, 64)`. **At a window start
`s > 0`, `S_s ≠ 0` and `C_0` is first-class.** A write-only decomposition over
such a window would not close to 1, and the residual would be
misread as numerical error or unexplained state.

**Registered decision: the decomposition is computed over the FULL sequence
from token 0**, so `C_0 = 0` by construction.

**And it is checked, not trusted.** `‖C_0‖_F` is computed and reported for
every unit. **If any unit returns `‖C_0‖_F > 0`, the run is invalid and no
`p_i` is reported for it** — a fail-closed assertion, not a footnote. Should a
windowed variant ever be run, `p_0` is reported as a first-class term
alongside the writes.

### A1.3 Conditioning diagnostics — reported always, thresholds never

`p_i` can become large when `‖S_T‖` is small through near-total cancellation.
**That is not automatically pathology; it may be the phenomenon.** A unit
reading `+17.2, −13.6, −4.1, +1.5 = 1` is telling us the realised state is a
small residual of large opposing contributions, and clipping it would destroy
exactly that.

**No `p_i` is ever clipped, excluded, or renormalised.** Instead, every
decomposition carries, with no threshold required to compute any of them:

    ‖S_T‖_F          the realised state magnitude
    Σ_j ‖C_j‖_F      the total transported magnitude
    κ = Σ_j‖C_j‖_F / ‖S_T‖_F     cancellation / conditioning diagnostic

`κ ≈ 1` means broadly aligned contributions; `κ ≫ 1` means the `p_i` describe
a cancellation-sensitive resultant and must be read that way. **κ is a
conditioning diagnostic and is not to be promoted to a headline mechanistic
scalar** — that instinct is precisely what this phase spent itself correcting.

§6's numerical floor is amended accordingly: `|p_i|` below the floor set by
the reconstruction residual is reported as *indistinguishable from zero*, and
is still **reported**, never dropped.

---

## Amendment 1 erratum — the S₀ citation named a file the experiment does not load

*Added 2026-08-21, before any result was produced.*

§A1.1 cites `transformers/models/qwen3_next/modeling_qwen3_next.py:427-430`.
**`q0x_capture.py` imports `transformers.models.qwen3_5`, not `qwen3_next`.**
Both modules exist in the environment and `diff` reports them as different
files, so the verification was performed against a file the experiment does not
load.

**Corrected citation, checked in the module that actually runs:**

- `models/qwen3_5/modeling_qwen3_5.py:301-304` —
  `last_recurrent_state = torch.zeros(...) if initial_state is None else ...`
- same file, `use_qk_l2norm_in_kernel` normalises **query and key only**;
  `value` passes through untouched, so the hook's `value` is exactly the `v`
  of `B_t = β_t k_t v_tᵀ`.
- same file, line **291**: `g = g.cumsum(dim=-1)` happens **inside** the
  kernel, after the capture hook reads the arguments — so the captured
  `exp(g)` is the **per-step** decay factor, not a cumulative one.

**The conclusion of §A1.1 is unchanged: `S_0 = 0` exactly.** What was wrong was
the evidence cited for it, which is a provenance defect regardless of the
answer being right. Recorded rather than silently corrected.

**And it is no longer load-bearing.** The decomposition verifies `C_0 = 0` by
consequence: the write-only reconstruction `Σᵢ Cᵢ` is compared against a
separately implemented forward recurrence started from zeros, and a nonzero
initial state would leave a residual of order ‖transported S₀‖ rather than the
observed float64 noise.
