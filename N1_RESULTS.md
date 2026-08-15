# N1 results — native BDH under the adversarial battery

Date: 2026-08-15 (seed-0 read; seeds 1–2 pending). Design and bars:
[`N1_DESIGN.md`](N1_DESIGN.md). Harness: [`n1/`](n1/) (native BDH adapted
from jploski/bdh-transformers + pathwaycom/bdh, Apache-2.0; chunked
linear-attention training path proven exactly equal to the recurrent eval
path; three stabilization arms raw/denom/elu all finite; raw chosen by the
pre-registered smoke rule).

## Setup as run

- BDH ~6.4M params (D=256, nh=8, L=6, mult=32), GPT ~6.7M (D=256, L=8),
  GPT-win same with hard window W=128. 64M tokens each, 3 seeds (seed0
  reported here).
- Byte-level episodes: K=8 facts over eval-pool nouns, nonce values,
  filler ~6 sentences (~800 tokens), deranged queries, same/reform forms.
- Compute amendment: main scale reduced from the designed 25–85M to
  ~6.5M so the 9-run program fits ~4 GPU-hours (logged in run_main.sh).

## Seed-0 battery (filler ≈ 800 tokens)

| condition | EM (all) | same | reform |
|---|---|---|---|
| bdh-full | 0.000 | 0.000 | 0.000 |
| bdh-reset | 0.000 | 0.000 | 0.000 |
| bdh-nofact | 0.000 | — | — |
| gpt-full | 0.000 | 0.000 | 0.000 |
| gpt-win (W=128) | 0.000 | 0.000 | 0.000 |
| dict | 0.438 | 0.933 | 0.000 |
| update, additive | 0.000 | | |

**N-H0 fails as specified**: gpt-full = 0.000, bar ≥ 0.9. Amendment-2
filler sweep (`n1/probe_filler_sweep.py`) localizes the cause:

| filler sentences | bdh-full | bdh-reset | gpt-full | gpt-win | dict |
|---|---|---|---|---|---|
| 0 (facts adjacent) | 0.000 | 0.000 | **0.000** | 0.000 | 0.406 |
| 6 (~800 tokens) | 0.000 | 0.000 | 0.000 | 0.000 | 0.438 |

gpt-full fails **even with the facts adjacent to the probe**: at ~6.7M
params / 64M tokens the GPT never acquires the in-context novel-binding
(ICL) task at all, while the model-free dict scores through the same
plumbing. There is therefore **no informative filler range** in which to
judge N-H1 at this scale — the consumption prerequisite fails everywhere.
[rows 1,3 pending at write time; pattern already conclusive]

## Directional read (seed 0)

- **N-H1 (native working memory): rejected at this scale.** bdh-full =
  bdh-reset = 0.000: the Hebbian state contributes nothing to recall,
  exactly the retrieval–consumption gap found in bdh-attention's frozen
  graft, now reproduced inside the native architecture. The memory write
  path is active during training (it is the architecture), yet the trained
  model neither stores retrievably nor consumes.
- **N-H2/N-H3**: moot at 0/0; the dict remains the only working route
  (surface forms only, as always).
- **N-H4 (updates)**: additive 0.000; delta ablation undefined on the raw
  arm (needs the denominator state) — reported null by design.
- The BDH model's val loss is at/below the matched GPT's (training is
  healthy; the deficit is specific to using the state as memory).

## What this means for the program

Combined with bdh-poc (graft onto toy + co-trained pathway) and
bdh-attention (graft onto competent frozen model), N1 closes the third
regime: **native, trained-from-scratch BDH at small scale also shows no
usable Hebbian working memory on the novel-binding task**. The
consumption gap is not an artifact of grafting; it persists when the
plasticity is the architecture itself.

Caveats (honest scope): 6.4M params, 64M tokens, one seed so far. The
paper's claims are for 10M–1B with more data; a scale-up could in
principle change the picture (seeds 1–2 and, if cheap, a 25M run would
test robustness). But the mechanism-level signature — state active,
recall zero, dict beats model — matches both prior repos, which is what
a scale-only rescue would have to overturn.

### Why 5b (bdh-poc) saw transient memory and N1 does not

The only positive in the program (bdh-poc iteration 5b: beyond-window
composition up to 0.62 in 2/3 seeds, lost mid-training) differed from N1
in recipe, not just scale:

1. **Forced reliance**: 5b's control transformer had a hard W=32 window,
   so the Hebbian *pathway* was the only long-range route; the task
   gradient could only teach consumption through the pathway. In N1 the
   Hebbian state is BDH's own long-range route, but nothing makes the
   LM head prefer reading it over the (weak but present) local stream —
   the gradient has many routes and 64M tokens was not enough to shape
   any of them into ICL.
2. **Template-simple corpus and tiny vocab** (~400 tokens) in 5b made the
   binding task learnable at 3.4M params; N1's byte-level natural filler
   pushes the same task beyond 6.7M capability (gpt-full=0 even
   in-window).
3. **Learned read gains** (per-layer η_r) in 5b vs fixed unit read in N1.

So N1's negative is conditioned on the native-recipe-as-released; the
5b-style forced-reliance recipe remains the one configuration in which
Hebbian memory was ever consumed, and it too failed retention
(adversarial2). The conjunction of the two results is the program's
sharpest statement: *consumption requires a forced-reliance recipe, and
even then retention fails.*

## Seeds 1–2

Seed 2 battery: same signature — all BDH arms 0.000; gpt-full 0.016
(1/64 probes, noise); gpt-win 0.000; dict 0.438 (same-format 0.933).
The zero is seed-robust across all three seeds.

Completed amendment-2 sweep (seed 0):

| filler sentences | bdh-full | bdh-reset | gpt-full | gpt-win | dict |
|---|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.406 |
| 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.406 |
| 3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.438 |
| 6 | 0.000 | 0.000 | 0.000 | 0.000 | 0.438 |

No filler length yields any model-mediated recall; only the surface
dict works, at every length.

## Final verdicts (3 seeds) — corrected framing (ADVERSARIAL3)

- **N-H0**: fails as specified (gpt-full ≥ 0.9 never holds; max 0.016).
  The subject never learned the prerequisite operation (novel in-context
  binding), so **N-H1..H5 are invalid, not rejected**: bdh-full = 0
  cannot discriminate memory failure when gpt-full = 0 even with facts
  adjacent. The native regime is **uncalibrated**, not negative.
- The seed-robust zeros still establish: at 6.4M/64M-byte-tokens with a
  diluted LM objective, neither architecture acquires binding ICL, while
  the surface dict works — a curriculum/loss-weighting failure, exactly
  the lever BDH-CQ's public recipe pulls the other way (target IS loss).
- gpt-full = 0 at zero filler is the program's cleanest positive control:
  it stopped an invalid "native memory also fails" conclusion.

The valid attack on the working-memory claim is N2 (N2_DESIGN.md):
calibrate the prerequisite (answer-only loss, small vocab, ≥10M, ladder
gated by held-out EM), then run the sharp four-way table.
