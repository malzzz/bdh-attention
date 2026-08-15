# Adversarial pass 3 — BDH-CQ, gpt-5.6 commentary, and self-critique

Date: 2026-08-15. Inputs: arXiv:2608.09888 (BDH-CQ, fetched full-text),
pathwaycom/arc-task-gen, and two gpt-5.6 commentaries on bdh-attention and
N1. This pass adjudicates each claim against the recorded evidence and
corrects our own overstatements.

## 1. What BDH-CQ actually shows (verified from the paper)

- 150M params; recurrent state S updated per demonstration; queries solved
  by a **trained iterative latent loop** H_{r+1}=F_θ(H_r,S_K) (Eqs. 1–4);
  effort curriculum LOW/MED/HIGH; update rule proprietary (linear
  attention cited as "simplest standalone realization").
- Training data: curated ARC-style mixture (ARC-AGI-1 train, RE-ARC,
  ConceptARC, ARC-Heavy, ARC-GEN100K, private, augmented). The objective
  is demonstrations → exact target grids. **There is no filler-diluted
  LM objective; the binding/reasoning target IS the loss.**
- Working-memory probe: up to 8 simultaneous dense color-permutation
  bindings, 96/96 on held-out outputs. Novel-binding ICL through S,
  demonstrated — under task-specific supervised training at 150M.
- Consumption is real but brittle: ordering len 8 → 1/24; nesting 5 →
  19/24; Color-Swap+Relocation 0/72; conditional rule selection −43.3pp;
  unseen parameter values 0%; pair-vs-task accuracy gap 77.9→59.4%.
- Scaling claim 1B–600B "early experiments"; evaluated config 150M.

Read against our program: Pathway's positive is obtained at the
intersection of (native architecture) ∧ (objective that makes the memory
operation the dominant loss) ∧ (trained iterative read loop) ∧ (≥150M).
Every one of our three regimes lacked at least two of these four.

## 2. Adjudicating gpt-5.6

| claim | verdict |
|---|---|
| bdh-attention = interface failure, not memory failure; "vote after cognition has finished" | **Agree**, with caveat: addressing genuinely works (rank 1 incl. reformulated), but the store side is also quantitatively weak (margins 0.007–0.028; dict outperforms on every output-yielding axis). "Remarkably well" applies to addressing, not to the memory as a useful object. |
| MemoryLLM one-layer≈useless / throughout=works as positive control | **Agree**; consistent with 5a (single read-in site untrainable) and 5b. |
| 5b = memory quality ≠ interface quality; model learns its way out of listening | **Agree with nuance**: 5b's log shows reads shifted logits but never toward target (interface never fully formed) AND transient beyond-window success that degraded under continued LM training (interface lost). Both phenomena present; the two-objective drift story explains the loss, not the formation. |
| Stopping the scale ladder was correct; 27B = expensive rediscovery of the interface problem | **Agree strongly**; BDH-CQ now explains why: consumption required co-developed computation, not scale. |
| N-H1 not yet rejected; N1 = prerequisite failure; C untestable | **Agree**; this corrects our final-summary overstatement (see §3). gpt-full=0 at zero filler is the cleanest localizer in the whole program. |
| Curriculum/loss-weighting fix (answer-only loss on recall episodes; ladder gated by held-out EM) | **Agree, and now externally validated**: BDH-CQ's public recipe is precisely "the target is the loss," plus an effort curriculum. Our N1 curriculum (50% LM + 50% diluted recall) guaranteed the opposite. |
| 6.4M below Pathway's 10M floor | **Agree**; BDH-CQ raises the demonstrated floor to 150M for the reasoning regime (language regime floor 10M per original paper). |
| Preserve the Veldran battery; expect the 4-way sharp table | **Agree**; adopted as N2 stage-1 instrument. |

Nothing in his commentary survives adversarial scrutiny as wrong; two
statements needed the caveats above (store-side weakness; 5b formation
vs loss distinction).

## 3. Self-critique (where we overstated)

1. **"Program closed across three regimes" is wrong for the native
   regime.** N1 did not test native working memory; it failed to produce
   a subject capable of the prerequisite operation. Correct statement:
   the native regime is **uncalibrated**, not negative. N1_RESULTS.md
   and RESULTS.md and the memory file are amended herewith.
2. **Amendment 2 localized but did not intervene.** We ran the filler
   sweep (diagnosis) and stopped; the curriculum lever (intervention)
   was never pulled. The pre-registration's N-H0 gate worked exactly as
   designed, and then our interpretation reached for "scale limitation"
   without testing the cheaper curriculum hypothesis. That is the same
   sin as cargo-cult scaling, one level down.
3. **Byte-level purism cost a cycle.** The prerequisite is dramatically
   cheaper with a small token vocabulary (5b's paste-ICL=1.00 proves the
   substrate can learn in-window binding with word-level tokens). N2
   switches vocab (amendment 3).
4. bdh-attention and bdh-poc conclusions stand unchanged; the
   interface-failure and kNN-cache findings are reinforced, not
   weakened, by BDH-CQ (which shows consumption requires co-development).

## 4. Revised framing

The program's question was never "does the store work?" (it does,
weakly-but-really) nor "can a foreign consumer use it?" (no). BDH-CQ
sharpens the remaining question into two axes, in order:

- **Axis 1 (memory capability)**: with a calibrated recipe (objective
  makes binding the loss; small vocab; ≥10M; ladder gated by held-out
  EM), does native BDH's recurrent state carry arbitrary bindings
  beyond the local context? Sharp table: gpt-full ≫ gpt-win ≈ bdh-reset
  vs bdh-full.
- **Axis 2 (latent computation)**: only if axis 1 is positive, add
  trained iterative reads (BDH-CQ style) and test transformations
  (composition/ordering), expecting their brittle profile.

A negative on axis 1 *under a calibrated recipe* is the devastating
negative gpt-5.6 describes (task learnable at matched scale, full
attention supplies it, window removal destroys it, native S restores
nothing). That experiment, not the previous three, is the first valid
attack on the working-memory claim.

## 5. What changes now

- N2 (see N2_DESIGN.md): stage 0 calibrates the GPT control with
  answer-only loss + ladder until held-out gpt-full EM ≥ 0.9; stage 1
  freezes the recipe and runs the sharp BDH-vs-GPT table; stage 2
  (conditional) adds latent iterations.
- Scale: 10–20M (4090-feasible), honoring the 10M floor; 150M deferred
  until axis 1 shows a signal worth the compute.
- Keep every existing battery instrument; add BDH-CQ-style k-simultaneous-
  binding capacity probe at stage 1.
