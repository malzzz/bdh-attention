# N2 design — calibrated attack on the native working-memory claim

Pre-registration. Date: 2026-08-15. Successor to N1 after ADVERSARIAL3:
N1 failed the prerequisite (gpt-full = 0), so no memory conclusion was
valid. N2 fixes the recipe first, using the lever BDH-CQ's public
recipe demonstrates (the binding target IS the loss) at a scale our
hardware allows (≥10M, the original BDH language floor).

## Amendments carried into N2

- A3-1 (vocab): small token vocabulary (~1k: template words, noun pool,
  nonce-token pool with train/eval split) instead of bytes. 5b's
  paste-ICL=1.00 proves in-window binding is learnable at 3.4M with
  word-level tokens.
- A3-2 (loss): recall episodes train **answer tokens only** (loss mask);
  LM episodes keep full next-token loss. λ = ∞ on answers, not a sweep —
  the calibration question is binary (can the control learn the
  operation at all?), weighting sweeps only if the mask fails.
- A3-3 (ladder): stages gated by held-out binding EM of the GPT control,
  not val loss: L1 K=1 no filler → L2 K=2 deranged → L3 filler 32–128 →
  L4 K=8 filler 256–512, mixed probe forms. Advance only at EM ≥ 0.9.
- A3-4 (scale): GPT and BDH at ~10–15M (D=256, L=12 GPT ≈ 15M; BDH
  matched params). 150M deferred until axis-1 signal.

## Stage 0 — calibrate the control (GPT only)

Train GPT on the ladder with A3-2 loss. Instrument: held-out nonce
bindings (eval pool), same Veldran probes as N1 (same-format +
reformulated), filler per stage. **Gate: gpt-full EM ≥ 0.9 at L4.**
If the gate fails at L4 after the ladder, one escalation is permitted
(scale ×2 or tokens ×4, logged); beyond that, declare the substrate
incapable and stop (a result about tiny-model ICL, not about BDH).

## Stage 1 — the sharp table (frozen recipe from stage 0)

BDH native (jploski port, same scale) trained with the identical recipe
and seed schedule. Conditions (N1 battery, unchanged instruments):
gpt-full, gpt-win (W=128), bdh-reset, bdh-nofact, bdh-full; probes
same/reform; plus BDH-CQ-style capacity probe (k ∈ {1,2,4,8}
simultaneous bindings, held-out). Update arm: revision episodes,
additive vs delta.

Bars (pre-registered, gpt-5.6's table):
- Positive: gpt-full ≥ 0.9 ∧ gpt-win ≤ 0.1 ∧ bdh-reset ≤ 0.1 ∧
  bdh-full ≥ 0.5 (same-format) and ≥ bdh-reset + 0.3.
- Devastating negative: same control bars with bdh-full ≤ 0.1.
- Anything between → capacity/curve characterization before verdict.

## Stage 2 — latent computation axis (conditional on stage-1 positive)

Add trained iterative reads H_{r+1}=F_θ(H_r,S) (R ∈ {1,2,4}, effort
curriculum) and test transformation tasks (composition of two bindings,
ordering), expecting BDH-CQ's brittle profile. Only then compare to the
CQ claim space.

## What is explicitly NOT done

- No 27B/150M runs before a stage-1 signal (cargo-cult scaling bar).
- No re-run of N1/bdh-attention batteries.
- No conversational/ARC-style task mix at stage 0/1 (keep the isolated
  binding instrument; ARC mixture is stage-2 territory at earliest).
