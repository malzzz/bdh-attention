# PAR k-curriculum acquisition rate — Amendment 6 §A6.6, existence → rate

**Scope, stated before any number** (`task_designs.md` Amendment 6
§A6.3/§A6.4, binding). This record converts the §A6.5 existence result
into a **rate over initialization seeds**. It establishes task feasibility
and criterion reachability, now at protocol level. It does **not** license
the pre-registered comparative capability claim, any 8B column, or any
sentence of the form "the control cannot do this". The k-curriculum was
**selected on evidence from the architecture it now favours** (Amendment 2
item 3), and no comparably-tailored control-favourable recipe was ever
designed or searched for — that limit is unchanged by adding seeds.

Spec: `p8ops/specs/par_seed_rate.json` (3 rows, seeds 1/2/3), identical
recipe to the pilot: `--model bdh --mult 32 --norm raw --data par
--par-curriculum --par-k-hi 16 --cap 48000 --lr-horizon 0 --gate-every 500
--gate-n 256`. Run 2026-08-17 on the vg3 fleet's already-provisioned
instances. Criterion unchanged: `gate_par >= 0.9` on two consecutive gate
reads (pair-min over k ∈ {7,8,15,16}), then +2000 consolidation.

## 1. Result

| run | seed | stop it | final `gate_par` | max | k7 | k8 | k15 | k16 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| `par_curr_bdh_pilot` | 0 | 40500 | 0.9531 | 0.9688 | 1.000 | 1.000 | 1.000 | 0.953 | **PASS** at it=38000 |
| `par_curr_bdh_s1` | 1 | 31000 | **0.9961** | **1.0000** | 1.000 | 0.996 | 1.000 | 1.000 | **PASS** at it=28500 |
| `par_curr_bdh_s2` | 2 | 47999 | 0.0000 | 0.7578 | 0.977 | 0.992 | 0.000 | 1.000 | censored |
| `par_curr_bdh_s3` | 3 | 44500 | 0.9844 | 0.9961 | 1.000 | 1.000 | 0.984 | 1.000 | **PASS** at it=42000 |

**Three of four seeds exhibited a first passage through the criterion
before the 48k censoring time: 3/4 = 0.750, Wilson 95% CI
[0.301, 0.954].** The estimand is `P(first passage <= 48k)`, not
"P(acquires)" — the latter is undefined without a horizon, and seed 2 is
**right-censored** (we know T > 48k, not T = infinity), so a binomial
interval understates what is known about it. Nothing downstream moves:
C-iii's bar is read at a fixed budget, and the permutation test is
unaffected because every row shares the 48k horizon.
Every passing run stopped early on the criterion rather than at cap.

Matched control, from the vg3 wave under the same recipe:
`par_curr_s0` and `par_curr_s1`, **0/2**, both final `gate_par` 0.0000
with the constant-even signature (k8 = k16 = 1.000, k7 = k15 = 0.000).
Wilson 95% upper bound on the control rate 0.658 — i.e. two seeds do not
exclude a moderate control rate, and no claim is made that they do.

## 2. A waiting-time process — and this instrument sees only one of its three quantities

Passing seeds crossed at it = 28500 / 38000 / 42000 — spread across the
back half of the run, with the censored seed still climbing at cap
(max 0.7578). This is the same shape 8D.1 established for REC acquisition
(§A3): outcome depends on time-at-useful-LR, and a per-seed outcome is
not a property of the seed. It is the reason this document reports a rate
and the §A6.5 record reported an existence statement, and why neither
reports a per-cell claim.

**A limitation of the criterion itself, recorded because it bounds what
any PAR rate can mean.** At least three quantities live under the word
"acquisition": first-passage time `T_fp`, time to *stable* acquisition
`T_stable`, and `P(competent at a specified terminal step)`. They are not
equal — the pilot's independently re-scored dip to 0.4492 **after** its
criterion fire proves the process is not absorbing and can leave the
competent region. The criterion stops a run 2000 steps after first
passage, so the three passers stopped at 40500 / 31000 / 44500 and **no
trajectory exists past those points**. This instrument can therefore
estimate `T_fp` and nothing else. A future PAR wave wanting `T_stable`,
terminal competence, or any hazard/survival treatment of these crossings
must run criterion-**armed but not stopping** — the `--crit-arm-it`
mechanism shipped for the U ladder does exactly that.

## 3. The censored seed failed in a specific, familiar way

`par_curr_bdh_s2` is not a null run. It acquired the small-k pair
(k7 0.977, k8 0.992) and held the constant-even readout at the top of the
range (k15 0.000, k16 1.000) — the exact signature vg1 recorded for the
BDH pilot before the curriculum existed, and the signature §A5 was written
to expose. Read against §A5C.5's bands, its failure is "did not complete
the ramp to k=16", not "learned nothing". Its max (0.7578) sits well above
the committed bounded-readout family (0.5005 on the frozen cells, §A6.5
re-score) and well below the bar.

## 4. Statistical honesty about the cross-arm comparison

With 4 experimental and 2 control runs and 3 successes all in the
experimental arm, the exact permutation probability that a random
assignment of 3 successes among 6 runs places all of them in the
4-run arm is **0.20**. That is the whole of the evidence available from
run counts alone, and it is not significant at any conventional level.

**The comparative claim therefore remains unlicensed, and the reason is
now quantitative rather than procedural.** The cross-arm evidence is
weak *by seed count*; what is strong is the within-arm result (a 3/4 rate
against a bar no committed bounded readout reaches by 0.45), and the
observation that the control's failure is reproducible at this document's
own §8 standard. Adding control seeds is the cheap way to strengthen the
comparison; it is NOT run here, and until it is, §A6.3(a) stands.

## 5. Bearing on C-iii (P8_DESIGN §2, frozen)

C-iii requires acquisition "reliably across seeds (≥80%) **without a
per-capability hand-designed curriculum**". This result fails that clause
twice over, and both failures should be stated rather than the more
flattering one:

1. **Rate**: 0.750 < 0.80. The CI [0.301, 0.954] contains 0.80, so the
   rate is not *excluded* from the bar — but 4 seeds cannot establish it
   either, and the point estimate is below.
2. **Curriculum**: the k-curriculum is precisely a per-capability
   hand-designed curriculum. Even at a 1.00 rate this configuration could
   not satisfy C-iii as written.

What it does bear on is the C-iii *diagnosis*: the family is learnable by
this architecture at this scale, so any future C-iii work on PAR is about
removing the curriculum, not about whether the target is reachable.

## 6. What is licensed, exactly

- Task feasibility and criterion reachability at protocol level:
  **3 of 4 BDH initializations acquired PAR counting to k=16 under the
  k-curriculum, criterion-verified, with the §A6.5 re-score confirming the
  pilot at n=16384/cell.**
- The state remains **CONTROL-INVERTED CALIBRATION** (§A6.3). The 8B PAR
  column stays BLOCKED.
- The narrowed claim from §A6.5 §8.3 propagates unchanged: within the
  trained range k ≤ 16, whole-body integration across the 384-token body,
  exactly, except at k=16 with a marker at the first body position.
  Extrapolation beyond the trained range collapses to constant-even.
