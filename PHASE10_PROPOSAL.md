# Phase 10 proposal — the competence recipe

**Status: PROPOSAL, not a pre-registration.** Written 2026-08-22 after
E1/E1b (`results/p9/e1_e1b_bdh_lessons.md`). Adopting it, amending it, or
killing it is the coordinator's call; if adopted, the pre-registration
gets committed alone before any run, per convention.

---

## The question

Phase 7 showed a BDH model can bind (K=4 EM 0.905–0.970 under the
distance curriculum) — in 3 of 4 seeds, with selection curriculum-bound
and acquisition a lottery. Phase 8 showed BDH reaches simultaneous
mixed-parity competence that matched transformers do not. E1b now shows
the pretrained GDN-hybrid teacher cannot do parity at all and cannot
overwrite reliably (u-latest FC 0.419).

So the program's standing question — *can we grow a competent BDH model* —
reduces to a concrete one: **what recipe makes acquisition reliable?**
A competent bdh model, operationally: one fixed recipe under which ≥3/4
seeds pass the full dual-gate battery — binding, recall, overwrite, and
parity — with bars pre-registered before the wave.

## What changed since this was last askable

1. There is a measured teacher profile to aim at and to contrast against
   (E1b §1): recall/retain ≈ ceiling, flip-flop partial, overwrite weak,
   parity null.
2. There is a production-controlled gate validated on the exact episode
   pools, portable to byte-level bdh models without modification of the
   scoring formula (E1/E1b §4 of the lessons doc).
3. The parity instrument's defect is named and its floor measured
   (all-even pool; teacher odd-bias floor 0.254) — the redesign mandated
   by `PHASE9_CLOSE.md` §4 item 4 has its specification inputs.

## Design: three steps, each falsifiable

### 10.0 — Instrument repair (prerequisite, cheap)

- Redesign the parity pool: mixed-parity k (even AND odd), same episode
  grammar; shortcut family certified pre-launch per the Phase-9 close
  obligation; constant-predictor and no-op controls included in the gate.
- Port the dual-gate harness to bdh checkpoints: byte-level FC scoring
  (same formula, byte vocabulary) + existing Track-A generation readers.
- Smoke both gates on the existing `par_basin` bdh8/bdh16 checkpoints —
  they are on disk, costing nothing but analysis time, and they give the
  first FC numbers for any bdh model.

### 10.1 — The lever matrix at P7 scale (the decisive core)

Organism: the P7 rope-BDH recipe (the one that bound at K=4), 30M-class,
≥4 seeds per cell, fleet pricing as measured (a 54-run wave ≈ $8,
P9_REFRAME §6).

Two cells, chosen because E1b says exactly what each lever can and
cannot buy:

| cell | recipe | what E1b says it can transfer |
|---|---|---|
| **A** | distance curriculum only (P7) | baseline; lottery rate known ≈ 1/3 |
| **B** | curriculum + teacher distillation | recall/retain/production (teacher ≈ ceiling there); **parity and overwrite stay on the curriculum** — the teacher has no parity and weak overwrite, so distillation provably cannot teach them |

Cell B's teacher signal is therefore *targeted*: distill on filler/prose
and on the families where teacher FC is high (rec, retain); keep ff-latest
and par on task loss under the curriculum. This makes B a clean test of
one hypothesis — **the acquisition lottery is a signal-quality problem,
not an architecture problem** — without confounding it with capability
the teacher doesn't have.

Pre-registered endpoints, per cell:
- **lottery rate**: fraction of seeds passing all family bars on both
  gates;
- per-family FC and generation-EM, reported against the teacher profile;
- the retain/latest split (the overwrite diagnostic);
- parity on the redesigned mixed pool against the certified shortcut
  ceiling and the constant-predictor control.

Decision rule (registered before the wave):
- B's lottery rate clears A's by a pre-registered margin → teacher
  signal is the lever; step 10.2 scales the B recipe.
- A ≈ B → the lottery is recipe/architecture-intrinsic; the direction
  turns to the update-rule axis (P9_REFRAME E5: Hebbian vs gated-decay
  vs delta at matched params) before any scale spend — because E1b says
  overwrite is the selection problem, and the update rule is the
  selection mechanism.

### 10.2 — The scale rung (conditional on 10.1)

Winner recipe → ~150M, the only scale with a published BDH positive
(BDH-CQ; P9_REFRAME E8), under the same battery, 3 seeds. This is the
first candidate for an actual *competent bdh model* — and the organism
that Phase-9's mechanistic questions (provenance transport, geometry
versus gate) have always lacked: every Phase-9 measurement is on one
pretrained checkpoint; a born-BDH that passes the battery gives the
program a second, native substrate.

Budget: fleet-only for 10.1; 10.2 at the E8 estimate ("a few hundred
dollars at measured wave pricing"). The teacher is local (27B runs
CPU-offloaded, 94 s captures — PHASE9_CLOSE §4); no cloud rental is
required by this phase.

## What would kill it

- 10.1: B fails to move the lottery rate AND the rule axis (E5) shows no
  overwrite separation between update rules → competence at this scale
  is not recipe-reachable; the honest move is to restate the program's
  claim as storage-without-selection and stop scaling.
- 10.0: the redesigned parity battery's shortcut audit finds the new
  pool is also shortcut-saturated → parity is redesigned again or
  dropped, before any training spend.
- 10.2: winner recipe at 150M still lotteries → scale was not the
  missing variable either; file as evidence-terminal with the cheapest
  named escape priced, per convention.

## What this does not license

No capability claim from 10.0's checkpoint smoke test (existing
par-basin checkpoints were trained for a different question). No
par-competence claim from any pool whose shortcut family is not
certified in the same artifact. No cross-instrument comparison between
bdh FC numbers and teacher FC numbers beyond the registered contrast —
the bdh models are byte-level, the teacher is token-level, and the
comparison is episode-level behavior only.
