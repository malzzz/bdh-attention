# C-ii confirmatory 5v5 — natural-distractor recall on the 8Z byte arms

**Reading: O5 — "no separation at the pre-registered bar". NO TIER
applies.** §8 conditions the "resolved-but-sub-bar" tier on (c) holding
while (a) fails; at 5v5 **(c) fails**, so the tier is *retired*, not
weakened. (The pilot record's tier stands for the pilot's own n.) Same branch as the pilot, on 10 checkpoints
instead of 5. C-ii axis-1 is **NOT met**.

Pre-registration: `results/p8/prereg/cii_probe.md`, frozen before any
checkpoint was scored. This wave discharges §7.5's **unconditional**
confirmatory obligation ("the confirmatory runs are launched regardless of
the n=3v2 direction ... outcome-selected escalation is the M4 error that
biased P7's medians"). The pilot read O5, which fired the trigger; the
five runs were launched, not chosen.

Nothing in the instrument changed: same frozen pools (both sha256 pins
reproduce), same metric, same bar, same six conditions, same reading
order. The only edit to `p8probes/cii_recall.py` was registering the five
new checkpoints in `SUBJECTS`.

## 1. Result

| arm | seeds (in order) | BAcc per seed | mean | sd |
|---|---|---|---|---|
| BDH | s0 / s1 / s2 / s3 / s4 | 0.8817 / 0.8796 / 0.8893 / 0.8858 / 0.8865 | **0.8846** | 0.00347 |
| gptrope | s0 / s1 / s2b / s3 / s4 | 0.8651 / 0.8679 / 0.8710 / 0.8746 / 0.8679 | **0.8693** | 0.00321 |

**Δ = +0.0153** (pilot: +0.0170). Trivial-readout floor 0.5555; both arms
sit ~0.31 above it, so the instrument discriminates.

**Complete separation: min(BDH) = 0.8796 > max(gptrope) = 0.8746.**
Every BDH seed beats every control seed. The exact one-sided rank
probability under complete separation is **1/C(10,5) = 0.00397** — which
is precisely what §7.5 said this design would buy ("complete separation
then gives 1/C(10,5) = 0.004"), against the pilot's structural p-floor of
0.10 at 3v2.

## 2. The six §7.4 conditions

| condition | verdict | value |
|---|---|---|
| (a) margin Δ ≥ 0.05 | **FAIL** | 0.0153 |
| (b) separation | PASS | complete, 5v5 |
| (c) every cross-pairing CI excludes 0 | **FAIL** | 22/25 (fails on `bdh_s0-gpt_s3`, `bdh_s1-gpt_s2b`, `bdh_s1-gpt_s3`) |
| (d) Δ > 3·s_seed^95% | **FAIL** | s_seed 0.00374 |
| (e) confound-proof sign | PASS | positive under all four estimators and inside both FIRST and both PRIOR strata |
| (f) not one bin | PASS | positive in all four load bins |

§7.4 requires all six. Three fail, so **C-ii axis-1 is not met** and no
capability claim follows. Under §8 this is O5, and because (c) now fails
where it held at 3v2, **no tier is defined for this outcome** — §8 grants
"resolved-but-sub-bar" only when (c) holds. Stated plainly rather than
leading with the separation result.

## 3. What the extra seeds actually changed

They did not rescue the margin, and they were never going to: Δ moved
0.0170 → 0.0153, i.e. the pilot's estimate was accurate and the effect is
simply small. What they changed is **certainty about direction**. At 3v2
the seed-level test floors at p = 0.10 no matter how clean the result; at
5v5 with complete separation it is p = 0.004. So:

- **The direction is now established.** BDH is ahead on this probe, and
  that is no longer attributable to seed luck.
- **The magnitude is not in dispute either.** ~1.5 percentage points on a
  metric where both arms score ~0.88. It is a real, reproducible, small
  effect.
- **(c)'s failure is the expected consequence of more seeds**, not new
  evidence against the effect: with 25 cross-pairings, the weakest BDH
  seed against the strongest control seeds produces overlapping bootstrap
  intervals. The pilot's 6/6 was 6 pairings.

## 4. What is licensed

- C-ii axis-1 (**in-context recall under natural distractors**) is **not
  met**. C-ii is a disjunction over three axes, so nothing architectural
  is falsified; the other two axes (in-context fact update, state
  editability) are untested by this probe and remain open.
- The number goes in the phase's **cost column**, per §8 O4/O5's explicit
  instruction that a negative "is not licence to drop the axis quietly".
- The honest one-line summary: *at matched parameters and tokens on
  TinyStories bytes, the BDH arm beats the transformer control on
  natural-distractor recall in every one of five seed pairs (p = 0.004),
  by 1.5 points — a reproducible effect far below the 5-point bar C-ii
  requires.*

## 5. Caveats that survive this wave

- **One probe, one corpus, one scale.** 30.4M parameters, TinyStories
  bytes, 48k steps, one un-tuned shared schedule.
- **The arms are not matched on general LM quality** — the BDH arm is
  ~0.043 bpb better on the same held-out split. That confound was
  disclosed in the pilot verification and is not closed here: a recall
  advantage could ride on a general modelling advantage. Closing it needs
  a bpb-matched pair, which this wave does not buy.
- **The metric's own headroom.** Both arms ~0.88 against a 0.5555 floor;
  the residual 12% is not characterised.
