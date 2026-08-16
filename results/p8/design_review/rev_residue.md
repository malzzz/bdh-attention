# Referee report — residue fidelity (P8_DESIGN v1)

Referee lens: fidelity to the prior experimental record. Scope: every P7 number
quoted, every P7 protocol carried or dropped, task-design realizability against
`p7/data.py`, Phase-8 candidate coverage, and a repeated-mistake check against
the F1/F2 shortcut history.

Verified-clean items are listed in §V at the end so the ledger shows what was
checked and passed, not only what failed.

Severity key: **BLOCKER** = the phase produces uninterpretable results if run as
written; **MAJOR** = a claim, bar, or budget will not survive its own review;
**MINOR** = misquote, dropped scope tag, or arithmetic slip.

---

## R1 — BLOCKER — 8B has no positive control for any of its three new task families

**Evidence.** P8_DESIGN §4 (`P8_DESIGN.md:188-216`) defines four batteries (REC,
U, FF, PAR) and six arms, all BDH. There is no softmax-attention ceiling arm
anywhere in 8B, and no equivalent of P7's phase gate. P7_DESIGN H1
(`P7_DESIGN.md:75-79`) made the entire phase conditional on `rope-gpt` reaching
criterion: "*If it does not, the phase halts and the recipe is redesigned — no
BDH conclusion of any kind is drawn (C5 discipline)*." That gate earned its
keep twice: R1a (`P7_RESULTS.md:57-72`) caught the F1 recipe because the
*control* failed query-blind, and R1b (`P7_RESULTS.md:87-96`) caught F2 the same
way. Both times the recipe, not the architecture, was the defect — and only the
control could tell the difference.

U, FF and PAR are brand-new task families with unknown learnability at 10M. If
B0–B4 all fail PAR@64, P8 as written cannot distinguish "no arm has the
counting prime" from "PAR is miscalibrated the way F1 and F2 were." Gate G3
(`P8_DESIGN.md:348-350`) notices the ambiguity — "*the three-routes frame is
wrong or the tasks are miscalibrated*" — and then supplies no instrument to
resolve it. A gate that names two hypotheses and can separate neither is not a
stop rule.

**Fix.** Add `ropegpt` control arms for U, FF and PAR, pre-registered as a
per-family gate in the H1 form: a family whose control does not reach its pass
bar within 24k is declared uncalibrated and **no BDH arm on that family is
interpreted**. Cost from the design's own velocity table is ~45 min/run
(`P8_DESIGN.md:321`); three families × 2 seeds ≈ 4.5 GPU-h against a 15–25
GPU-h block. Also restate the C5 rule explicitly in §2 alongside the other
standing commitments — it is the one P7 discipline that is absent from §2
entirely.

---

## R2 — BLOCKER — the unlock matrix's pass bars are EM-only, which is exactly the failure signature P7 was built to exclude

**Evidence.** `P8_DESIGN.md:221`: "*pass bars: U-sharp = EM_latest ≥ 0.9 with
distractor retention ≥ 0.9; FF pass = EM ≥ 0.9; PAR pass = EM ≥ 0.9 at k=64*."
No blindness, no key-sensitivity, no leakage, no positional profile appears in
any bar. This contradicts P8's own §2.3 (`P8_DESIGN.md:108-111`), which adopts
"*co-primary endpoints as in P7 … query-blindness, wrong-key leakage*" and then
says "*a claim with no pre-stated bar is not a claim*."

The record is unambiguous that EM alone cannot carry these claims. P7's standing
failure template (`P7_DESIGN.md:102-107`, H7) is "*EM high, key-sensitivity ≈ 0
⇒ automatic reclassification*", and it fired twice with EM at ceiling
(`P7_RESULTS.md:64-66`: EM 0.995 at K=1 with `query_blind_rate 1.000`).

**The shortcut I would exploit as SGD, per task:**

- **U.** "Emit the most recent value nonce in the context." Every U episode as
  specified (`P8_DESIGN.md:207-210`) binds A→B, rebinds A→C, then probes A, so
  the latest value *is* the answer by construction. EM_latest = 1.0, key
  sensitivity 0. This is the F2 lesson in a new costume: supervision that a
  non-binding solution family satisfies perfectly.
- **FF.** With one global flip-flop, "was the last command token SET or RESET,
  and what value followed it" is a bounded lookback over the last few tokens —
  no state, no prime. Worse than merely uninformative: a shortcut here makes
  **B0 pass FF**, which the matrix would read as a falsification of the class
  placement (`P8_DESIGN.md:219-220`: "*deviation from any row falsifies the
  corresponding piece of the class placement*"). A shortcut that manufactures a
  false falsification is more dangerous than one that manufactures a false pass.
- **PAR.** See R15.

**Fix.** (a) Every unlock-matrix bar becomes a conjunction: EM **and**
query-blind rate ≤ 0.05 **and** wrong-key leakage reported against the
family's control (R20). (b) U gets a mandatory **recency-decorrelation
condition**: in ≥ 1/3 of eval episodes another fact or rebind is written *after*
the probed key's final binding, so "latest value token" is wrong; report EM on
that cell separately and require it to meet the same bar. (c) FF becomes
**multi-flip-flop**: ≥ 3 independently SET/RESET keys interleaved, probe uniform
over keys, randomized distance from the probed key's last command to the probe,
so no bounded lookback suffices.

---

## R3 — BLOCKER — the U task's distractor-retention clause re-opens F2's elimination shortcut

**Evidence.** `P8_DESIGN.md:208-210`: "*Distractor-retention clause: an untouched
D→E binding in the same episode must survive the updates.*" Verifying that
clause requires probing D. If D and A are probed in the same episode, the
episode is multi-probe — the precise construct P7 killed as an owned design
error. `P7_DESIGN.md:159-174` (§6c): "*multi-probe episodes admit an
elimination shortcut — probes 2..K are answerable by set-difference over
consumed values, query-blind*", and F3.1 is "*single probe per training episode
(elimination shortcut dead)*". P7's eval stayed single-probe throughout
(`p7/data.py:171`: "*TRAINING ONLY — eval stays single-probe*").

The design never states the probe count per U episode, so the most natural
implementation (probe A, then probe D) silently restores the F2 basin. With
values {B, C, E} in context, the second probe is answerable by elimination.

**Fix.** State explicitly: one probe per U episode, uniform over {rebound key,
distractor key}; distractor retention measured either in separate episodes drawn
from the same generator or by re-running the probe from a state snapshot
(P7's battery already snapshots state for the isolation conditions). Add the
sentence to §2.1's standing commitments so it covers FF and any later variant,
not just U.

---

## R5 — BLOCKER — U at mult-32 is run at or past the measured capacity ceiling, so the B0 row and any B1a "unlock" are confounded with capacity

**Evidence.** `P8_DESIGN.md:189`: all 8B arms are "*mult 32*". R2
(`P7_RESULTS.md:186-190`) established behavioral capacity at exactly this
geometry by the pre-stated rule: "**M\* = 4**" (M=8: 0.484). A U episode carries
the base facts *plus* the rebinds: F3 trains K ∈ {2,3,4} (`p7/data.py:153`) and
the design adds "*1–4 rebinds*" (`P8_DESIGN.md:207`), so the store holds 3–8
write-sets of ~7 writes each. The upper half of that range is at or beyond the
measured M\*, and R7 (`P7_RESULTS.md:310-315`) shows this is a width property,
not a task property: write-key read at M=8 is 0.50 at N=1024 vs **0.94** at
N=4096.

Two consequences, both fatal to the matrix as written:

1. B0's predicted U failure (`P8_DESIGN.md:225`: "*EM_latest ≤ ~0.6 at equal
   mass, degrades with rebind count*") is over-determined. "Degrades with rebind
   count" is also the signature of running out of store, which R2 already
   measured on this exact checkpoint family.
2. B1a's predicted pass is confounded in the *helpful* direction: a delta-rule
   erase removes the superseded binding's mass, so it lowers the store's
   occupancy precisely as occupancy becomes the binding constraint. B1a could
   pass U at mult-32 for capacity reasons and the design would score it as the
   flip-flop prime.

**Fix.** (a) Make the primary U cell capacity-matched: K=2, 1 rebind (3
write-sets, inside M\*=4), with rebind count and K swept as a secondary axis,
pre-registering that the prime claim rests on the low-load cell. (b) Run
`capacity.py` at the U write burden before training and commit the load curve —
the instrument exists and is eval-only. (c) Add one mult-128 B0 U arm as the
capacity control; per §9's own table that is ~103 min/run
(`P8_DESIGN.md:322`). Also note the arm table's "mult 32" choice is never
justified against R7, which is the only place in the record where width
demonstrably changes what the store can hold.

---

## R4 — MAJOR — the WriteSAE / monosemanticity battery is dropped without a word

**Evidence.** P7_RESEARCH §5 (`P7_RESEARCH.md:349-352`) lists four Phase-8
candidates: variable-R iteration; **"whether monosemantic synapse-level
structure exists causally at mult 128 (the WriteSAE-style battery, now feasible
on this phase's checkpoints)"**; n≫d capacity after training; curriculum
transfer to LM-scale mixes. It was also deferred *with a reason* from P7
(`P7_RESEARCH.md:271-273`) — "*needs the mult-128 checkpoint this phase
produces*" — and that checkpoint now exists.

P8_DESIGN covers variable-R (§5) and LM-scale (§6.2), defers the n≫d behavioral
clause (see R17), and does not mention monosemanticity anywhere: not in §3–§7,
and not in §8 "*What we deliberately do not do*" (`P8_DESIGN.md:303-310`), which
is the section whose entire purpose is to record reasoned non-goals. §6 of the
design's own commitments (`P8_DESIGN.md:121-123`) makes genealogy a standing
discipline; a candidate that was named, deferred with a reason, unblocked by the
phase that deferred it, and then dropped in silence is a genealogy break.

This one also carries the record's highest novelty value: P7_RESEARCH §3.4
(`P7_RESEARCH.md:190-197`) found the paper's monosemanticity evidence is "*two
post-hoc, correlational 'concept synapses' (no intervention, no baseline given
the same search budget)*" with "*zero replications or independent probes of any
of it in public literature*".

**Fix.** Either add it as sub-phase 8E (eval-only on the mult-128 checkpoint;
same cost class as 8A) or write a §8 entry with the reason. If the reason is
that `bdh128d_f3_s0` is behaviorally query-blind (`P7_RESULTS.md:302-306`) and a
monosemanticity battery on a query-blind checkpoint measures the wrong thing,
say so — that is a good reason, and it chains to R17 (the two extra mult-128
seeds would supply a checkpoint worth probing).

---

## R6 — MAJOR — the crc32 held-out discipline is not extended to rebinds or chains, and the rebind case leaks in the easy direction

**Evidence.** The discipline is per-pair: `held_out(key, val)` is
`crc32(f"{key}|{val}") % 10 == 0` (`p7/data.py:53-55`), and the heldout pool
requires *all* pairs in the episode to satisfy it (`p7/data.py:92-102`). P8
carries the discipline forward as a standing commitment
(`P8_DESIGN.md:108-110`) but never says how it applies when one key carries two
or more values (U, `P8_DESIGN.md:207`) or when a value is itself a key (8C.2
2-hop, `P8_DESIGN.md:257-259`).

The leak is directional and specific. In a U eval episode with A→B superseded by
A→C: if the *final* pairing A→C is a train pair, a model with a memorized key→val
prior scores the correct answer without any in-context update, and EM_latest is
inflated. (The reverse assignment — held-out final, train-pair superseded —
biases the other way and makes the test harder, so the error is not symmetric
and will not average out.) For 2-hop chains A→B→C, both links must be held out
or the chain is answerable from memorized associations rather than composition.

Constructibility is fine: with 400 nonces and a 10% held-out grid there are
~40 held-out values per key, so two distinct held-out values for the same key
exist (verified against the pool sizes in `p7/data.py:34,41`).

**Fix.** Pre-register: every pairing that appears in an eval episode —
superseded, current, distractor, and every link of a chain — must satisfy
`held_out`; training excludes an episode if *any* of its pairings does. For
VocabV4 the predicate must be redefined over the enlarged key pool and the new
grid committed (see R24).

---

## R7 — MAJOR — 8A.1's "positional control" is not a control

**Evidence.** `P8_DESIGN.md:137-139`: "*bind A→B with w template writes, then
A→C with w′ writes, ratio r = w′/w ∈ {¼, ½, 1, 2, 4}; positional control (C
block later than B block, matched gaps); probe A.*" C later than B is the
definition of an update, not a control condition — it is held constant across
every cell. The prediction then concedes the confound it fails to measure:
"*crosses 0.5 at r ≈ 1 (modulo a recency tilt from fast-band code mass, measured
not assumed)*" (`P8_DESIGN.md:140-141`). Nothing in the design measures it.

This matters because the record says the read is position-modulated. R1c
(`P7_RESULTS.md:149-153`) found the counterfactual-position profile is "*a broad
dome (0.12@0 → 0.76@200 → 0.30@440)*", so order and distance are live variables
in exactly this measurement, and the theory itself attaches recency to spectral
placement (T-A5, `P8_DESIGN.md:79-80`).

**Fix.** Cross order with mass: run both (B first, C second) and (C first, B
second) at every r, matched gaps. Mass parity is then the r at which the two
order conditions cross, and the recency tilt is their separation at r=1 — a
measured quantity, as the prediction requires.

---

## R8 — MAJOR — 8A.1 has no in-distribution validity gate, though P8's own §1 argues one is needed

**Evidence.** T-C3 (`P8_DESIGN.md:89-93`) correctly rules the anti-write probe
out on Phase-7 checkpoints: "*models never trained on updates can't have learned
anti-writes*". The identical objection applies to 8A.1, which probes the same
never-trained-on-updates checkpoints with off-grammar episodes: `make_episode`
draws distinct keys and distinct values (`p7/data.py:85-86`, two `rng.sample`
calls), so no trained model has ever seen a key bound twice.

The record says what the failure mode looks like when a model is pushed
off-distribution: "*the out-of-band fallback is an unconditional learned prior —
the model emits a nonce not present in context*" (`P7_RESEARCH.md:65-67`). If
that fires on rebind episodes, P(answer=C) is a ratio of two small numbers and
the monotonicity/crossover bars are noise. The bar as written ("*A sharp
latest-wins switch at r=1 falsifies T-A2 for trained models*",
`P8_DESIGN.md:143`) would then let an OOD artifact falsify a theory claim.

**Fix.** Pre-register a validity precondition using instruments already in
`battery.py`: on rebind episodes the output mass on {B, C} must exceed a stated
threshold (R1b's `stored_mass` was 0.797 in the analogous measurement,
`P7_RESULTS.md:90-92`) and prior-fallback rate must be below a stated bar;
episodes failing it are excluded and the exclusion rate is reported. If the
majority of episodes fail the gate, 8A.1 reports "not measurable on
update-naive checkpoints" and moves to 8B, exactly as T-C3 does for E2.

---

## R9 — MAJOR — 8A.3's bar is contradicted by a measurement already in the record

**Evidence.** `P8_DESIGN.md:161-163`: "*Confirmed bar: some level ℓ\* ≤ 3 whose
state ablation drops K4 EM by ≥ 0.5 …*". R3's committed level profile
(`P7_RESULTS.md:228-230`) already measured level-resolved write deletion on
`bdh32d_f3_s0`: "*deletion hurts most at L0 (0.54) and L4–L5 (0.62/0.57);
L1–L3 mild (0.83)*" against a 0.95 baseline — i.e. the largest single-level drop
anywhere is ≈ 0.41, at L0, and levels 1–3 drop ≈ 0.12. The closest existing
measurement fails the new bar, and the design neither cites it nor explains why
the new instrument (zeroing σ contributions written at level ℓ, at K4) should
give a larger effect than the old one (deleting the fact's writes at level ℓ, at
K2).

**Fix.** Cite R3's profile in 8A.3, state the instrument difference, and set the
bar relative to it (e.g. "*ℓ\* ≤ 3 with a drop exceeding R3's L0 value of 0.41
under a matched identity gate*"), or keep ≥ 0.5 and pre-commit that failing it
scores the prediction as refuted rather than re-tuning after the fact. Match
R3's n and identity gate (`P7_RESULTS.md:213-214`, n=100, ≤1e-2) so the two
numbers are comparable.

---

## R10 — MAJOR — the velocity table's mult-32 row matches no run in the record, and its speedup contradicts R5

**Evidence.** `P8_DESIGN.md:318-323` gives "*BDH mult-32 F3 | 16.5–19.5 it/s |
~20–25 min*" and "*(pre-velocity baseline) | ~2.0 | (~200 min)*". Recomputing
from the committed jsonl (`dt` is cumulative; rate = Δit/Δdt) over every P7 run:

| run | median it/s | wall for its steps |
|---|---|---|
| bdh32d_f3_s0 | 9.56 | 41.9 min / 24k |
| bdh32d_f3_s0x | 9.54 | 22.1 min / 12.5k |
| bdh32d_f3_s1 | 11.03 | 31.1 min / 17k |
| bdh32d_f3_s2 | 21.28 | 20.5 min / 24k |
| bdh32d_f3_s2x | 21.28 | 14.8 min / 18.5k |
| bdh32dnorope_f3_s0 / s1 / s1x | 11.88 / 11.90 / 9.82 | 45.6 / 34.3 / 40.6 min |
| bdh32r_f3_s0 / s1 | 21.28 / 9.88 | 18.7 min / 18.5k, 27.8 min / 16.5k |
| ropegpt_s0 / f2_s0 / f3_s0 | 8.74 / 8.76 / 8.76 | — |
| bdh128d_f3_s0 | 3.62 | 102.9 min / 24k |
| bdh32d_s0 (pre-velocity) | 2.02 | 200.0 min / 24k |

The transformer row (~8.8), the mult-128 row (~103 min) and the pre-velocity row
(2.0 it/s, 200 min) reproduce exactly. The mult-32 row does not: observed rates
cluster at ~9.5–12 and ~21.3 it/s, and 16.5–19.5 appears nowhere. It is
recoverable only as an *effective incl.-gates* rate for the single fastest run
(24000/20.5 min = 19.5), so the table silently mixes two different quantities
and plans on the best run rather than the median (~40 min per 24k across the
phase's mult-32 F3 runs).

Second inconsistency: 2.0 → 21.3 it/s is a 10.5× speedup, while R5
(`P7_RESULTS.md:359-364`) claims "*3.7× bench / ~5× in production*". The
pre-velocity `bdh32d_s0` also ran under the concurrency-2–3 policy
(`P7_DESIGN.md:200`), so the baseline is a contended rate and the ratio is not
apples-to-apples — the same unmatched-comparison error the R6 pass corrected
elsewhere.

**Fix.** Replace the row with median and range over the actual runs, label the
column "effective it/s incl. gates", state the concurrency assumed, and either
reconcile the implied speedup with R5's ~5× or drop the baseline row.

---

## R11 — MAJOR — the 8B budget prices 24k-cap runs, but P7's denom arms needed 34.5k–40.5k

**Evidence.** `P8_DESIGN.md:189`: "*24k cap (as P7)*", and §9 prices ~30–36 runs
at ~20–25 min each for "*~15–25 GPU-hours*" (`P8_DESIGN.md:328-330`). The record
shows what denom arms actually cost to reach criterion (`P7_RESULTS.md:246-251`):
`bdh32d_f3_s0(+x)` **34.5k** (24k censored + 10.5k warm), `bdh32d_f3_s2(+x)`
**40.5k** (24k + 16.5k warm), and only `bdh32d_f3_s1` cold at 15k. Cold
acquisition within 24k was **1 of 4** for denom; warm extensions rescued 2 of 2
eligible arms.

So the modal denom arm costs ~1.5× the budgeted steps, and the whole ladder's
interpretability depends on the extension: at P7's rates, P(≥2 of 3 seeds
acquire) is ≈ 0.16 cold and ≈ 0.84 with extensions. Combined with R10's median
(~40 min not ~22 min per 24k) and B1's own disclaimer ("*assume 2–4× until
benchmarked*", `P8_DESIGN.md:329`), the realistic 8B figure is roughly 2–3× the
stated 15–25 GPU-h.

Related: the arms are **denom** by default (`P8_DESIGN.md:189`) — the norm with
the 1/4 cold rate — while raw acquired cold 2/2 (`P7_RESULTS.md:249-250`). R1f(3)
correctly forbids claiming a norm-level ordering at n=2 seeds
(`P7_RESULTS.md:274-278`), which cuts both ways: it also removes any recorded
justification for making the lottery-prone norm the default for a 30-run block
whose every readout depends on acquisition.

**Fix.** Budget extensions explicitly (steps → wall-clock at the R10 median,
plus one extension per eligible arm), and pre-register the arm-level rule that
distinguishes lottery from unlock: an arm is scored on the unlock matrix only if
≥ 2 of 3 seeds reached REC criterion (cold or warm); otherwise it is reported
censored, per §2.1's own censoring commitment. State a reason for denom or run
the ladder in raw.

---

## R12 — MAJOR — B4's de-lottery bar is unachievable as written and is not burden-matched

**Evidence.** `P8_DESIGN.md:230`: "*cold-acquisition success rate ↑ (de-lottery;
≥3/4 cold vs P7's 1/4)*", in a block that runs "*3 seeds*"
(`P8_DESIGN.md:189`). Three problems:

1. **Arithmetic.** 3/4 is not expressible with 3 seeds.
2. **Denominator provenance.** P7's 1/4 (`P7_RESULTS.md:271-273`) counts four
   denom runs, one of which is the accidental 4090 twin disclosed in R1f
   (`P7_RESULTS.md:256-264`) — a run spawned by an in-place edit of a live queue
   script, which also overwrote `ckpt_bdh32d_f3_s1.pt`. The record counts it
   honestly as an attempt; using it as the control denominator for a *new*
   claim imports an ops artifact into a scientific comparison.
3. **Not burden-matched.** B0 gets "*≥1 fresh seed*" (`P8_DESIGN.md:195`) while
   B4 is compared to a historical rate measured under a different code
   generation. §2.2 already forbids exactly this pattern for capacity claims
   ("*No naked 'vs random' baselines*", `P8_DESIGN.md:106-107`); the same logic
   applies to acquisition rates.
4. **Power.** 3/3 vs 1/4 is Fisher p ≈ 0.14 — not a claim at this n.

**Fix.** Run B0 and B4 with matched seed counts in the same code generation
(≥ 4 each), state the endpoint as the paired cold-acquisition rate with its
exact-test p-value, and drop the historical 1/4 to a context line.

---

## R13 — MAJOR — U episodes do not fit the committed episode grammar, and the resample loop biases exactly the cell the prediction rests on

**Evidence.** `MAX_EP_TOKENS = 460` (`p7/data.py:75`); a fact is 7 tokens
("the word for K is V .", verified); gaps are 0–8 *filler sentences* at 9.46
tokens mean (13 sentences, 7–11 tokens, measured from `n2.data.FILLER`), with
the long tail drawing up to 30 sentences (`p7/data.py:104-106`). Simulating the
design's "*1–4 rebinds*" on top of F3's K ∈ {2,3,4}:

| cell | mean episode tokens | P(> 460 cap) |
|---|---|---|
| P7 F3, K=4, R=0 | 263 | 0.033 |
| U: K=2, R=1 | 219 | 0.008 |
| U: K=4, R=1 | 309 | 0.078 |
| U: K=4, R=2 | 353 | 0.136 |
| U: K=4, R=4 | 443 | **0.387** |

`make_episode` resamples up to 20 times and then raises
(`p7/data.py:84,119-120,129`). It will not crash, but it will *silently
condition on short gaps* in the high-rebind cells — so rebind count is
anti-correlated with fact→probe distance by construction, and the long-tail
clause is largely suppressed there. B0's predicted signature, "*degrades with
rebind count*" (`P8_DESIGN.md:225`), is therefore confounded with distance, on
top of R5's capacity confound.

Second effect, from the packed streamer: windows are cut every T=512 with no
episode alignment (`p7/data.py:224-242`). Simulating the real generator through
that packing, the fraction of loss-bearing answer tokens whose probed fact fell
in the *previous* window rises from **23.4% (P7 F3 as trained) to 42.9%** for
U-length episodes. Those are unanswerable supervised tokens whose gradient
rewards the prior-fallback / query-blind solution — the exact basin
`P7_RESEARCH.md:296-303` identifies as the thing the curriculum exists to
escape.

**Fix.** (a) Hold total episode length roughly constant across rebind counts by
reducing gap draws as R rises, and report the realized distance distribution per
cell so the confound is visible rather than latent. (b) Report the resample
rejection rate per cell in the run log. (c) Either align episodes to window
boundaries in the streamer for U training or measure and report the severed-token
fraction; this is cheap and it is a training-signal change, not a cosmetic one.

---

## R14 — MAJOR — the expressibility certificates are built on a different architecture than the arms they certify

**Evidence.** `P8_DESIGN.md:46-49` makes the construction harness the phase's
methodological centrepiece: "*hand-set weights on a mirror validated to 6e-8
against the official forward pass*" (verified: `bdh-investigation/README.md:7`),
and §4 (`P8_DESIGN.md:237-240`) builds U and FF certificates there. But every 8B
arm is `p7/modeling.py` with **denom** normalization (`P8_DESIGN.md:189`), and
the record is explicit that denom is not a no-op: "*a silent N1→N2 switch; not a
no-op — Δlogit 22.1, EM 1.000→0.720 on eval swap*" (`P7_RESEARCH.md:160-168`).
The theory's own T4 derivation assumes the released update ("*Writes are += with
no decay*", `bdh-investigation/theory/formalization.md:99-105`) and an LN read.

No equivalence gate between the two implementations is pre-registered. P7 gated
every instrument this way — surgery behind a no-op identity test, A8 identity
≤ 1e-4, fast ≡ stateful ≤ 1e-6 (`P7_DESIGN.md:117-120`, `P7_RESULTS.md:364-368`)
— and P8 §2 carries none of that discipline over to the certificate bracket.

**Fix.** Add a pre-registered equivalence gate: the mirror must reproduce
`p7/modeling.py`'s forward (both norms, RoPE on) to a stated tolerance before
any certificate counts, or the certificates are built in the denom architecture
directly. Commit the gate output to `results/p8/` like any other measurement.

---

## R15 — MAJOR — PAR has no specified geometry (positional shortcut) and only 2 seeds despite being a claim-bearing arm

**Evidence.** `P8_DESIGN.md:213-215`: "*parity of occurrences of a marker token,
trained at counts ≤ 16, evaluated swept to k = 64. Separate runs (different task
family), 2 seeds per arm.*" That is the entire specification — no episode
grammar, no length distribution, no control.

**The shortcut I would exploit.** If markers are sprinkled at a roughly fixed
rate, then k ≈ length/rate and *parity of episode length* (or parity of the
last marker's index) predicts the answer without any counting mechanism.
This is the same class of defect as the fixed fact→probe distance that made
Phase 6's positional read sufficient (`P7_RESEARCH.md:39-43`). It also breaks
the extrapolation test in the most misleading way: a length-parity solution
extrapolates smoothly to k=64 and would score as a **pass** for the counting
prime.

Second issue: PAR at 2 seeds contradicts §2.1's own standing commitment, "*≥3
seeds per claim-bearing arm*" (`P8_DESIGN.md:101`), and the PAR column is the
sole test of B1b's negative-eigenvalue prime (`P8_DESIGN.md:227`).

**Fix.** Pre-register PAR geometry with k decorrelated from episode length and
from last-marker position (e.g. fixed length, random k; or random length with k
drawn independently and filler adjusted), plus a length-parity control arm
reporting how much of the EM a length-only readout achieves. Raise PAR to 3
seeds or move its row out of the claim-bearing matrix.

---

## R16 — MAJOR — B2's acquisition bar cannot be evaluated against P7's B0 step distribution

**Evidence.** `P8_DESIGN.md:228`: "*≥1.5× B0 median steps-to-criterion*". P7's
denom steps-to-criterion under the single convention are 15k, 34.5k, 40.5k, and
one censored (`P7_RESULTS.md:244-251`). With one of four observations censored
the median is itself censored, and the spread (2.7× between the fastest and
slowest acquired run) swamps a 1.5× effect at 3 seeds. R1f already had to
weaken a similar comparison: "*Acquisition cost: ~1.5–4.6× the control's steps
(seed-paired range under the single convention)*" (`P7_RESULTS.md:273-274`) —
a range, not a point, precisely because of this variance.

**Fix.** Make the B2 endpoint the acquisition *rate* within a fixed budget
(fraction of seeds reaching criterion cold, and with extension), reported with
an exact test against a concurrently-run B0 at matched seeds; keep steps-to-
criterion as a descriptive seed-paired range, as R1f does.

---

## R17 — MAJOR — the one explicitly open P7 clause (mult-128 behavioral seeds) is deferred behind the most heavily gated block, for ~3.5 GPU-h of work

**Evidence.** R7 left H3's behavioral clause **indeterminate**, not negative:
"*At one seed this is indistinguishable from the denom-32 acquisition lottery
(1-of-3 cold), so H3's behavioral clause is indeterminate … (Single seed;
behavioral clause needs seeds)*" (`P7_RESULTS.md:302-327`). P8 folds it into
8D.2 (`P8_DESIGN.md:284-287`), which sits behind Gate G4: "*requires an 8B
winner AND power-mapping done or cloud budget approved*"
(`P8_DESIGN.md:351-353`). If 8B produces no winner (a live outcome — G3 exists
for it), the clause is never resolved.

The cost of resolving it directly is two more mult-128 seeds at ~103 min each
(`P8_DESIGN.md:322`) ≈ 3.5 GPU-h, against an 8B block budgeted at 15–25 GPU-h.
The stated reason — "*width choices at scale should be made jointly with what 8B
says about selection acquisition*" — is a reason to make *scale-run* width
choices later, not a reason to leave a 2-seed replication unrun. It also
interacts with R4: a mult-128 checkpoint that actually acquires is the
precondition for a meaningful monosemanticity battery, and with R5, where
mult-128 is the natural capacity control for U.

**Fix.** Move the two mult-128 F3 seeds into 8A/8B as a standalone cheap arm
with its own line in §9, and keep 8D.2 for the LM-scale question only.

---

## R18 — MAJOR — the capstone's premise is the property 8B exists to destroy, and "exact" overstates R3

**Evidence.** §7 (`P8_DESIGN.md:293-299`): "*Because S is linear in writes,
Phase 7's surgery achieved exact deletion, transplant, and channel-split of
individual bindings.*" Two problems.

1. **Internal conflict.** B1a's delta rule (`P8_DESIGN.md:196`) and B3's gated
   decay (`P8_DESIGN.md:199`) both make S non-linear in writes — that is
   precisely their purpose. §4 half-registers this ("*surgery where the arch
   permits*", `P8_DESIGN.md:205`) but §7 pitches the editability demo without
   noting that a Route-1 winner forfeits it. The phase would then be
   simultaneously recommending the mutation and demoing the property the
   mutation removes.
2. **"Exact" is not what R3 measured.** R3 (`P7_RESULTS.md:213-234`): del_fact
   0.95 → **0.000** with matched-filler control 0.94; transplant **0.98**;
   every condition identity-gated **≤ 1e-2**; channel split "*content channels
   alone 0.36, rotating alone 0.06*" with an [R6 scope] note that static-only
   reaching 1.00 is **s0x-specific**. Algebraic exactness of write subtraction
   is real; "exact deletion, transplant, and channel-split" as a description of
   the *results* is inflation, and channel-split in particular is the weakest
   of the three. The adjacent sentence "*No softmax-attention model has cleanly
   editable working memory*" is an unqualified universal with no support in the
   record at all.

**Fix.** Restate with R3's numbers and their scope tags; name the checkpoint the
demo runs on; add one sentence on what happens to editability under B1a/B3 (and
make measuring that degradation part of the anti-write probe, where it is
mechanistically interesting rather than an embarrassment).

---

## R19 — MINOR — the lineage sentence overstates reliability and drops its scope tag

**Evidence.** `P8_DESIGN.md:9-11`: "*F3 distance curriculum + warm-extension is
a reliable acquisition recipe, 5/6 rope-BDH replications*". The record's own
summary sentence is the opposite emphasis: "*The capability replicates; cold
acquisition at fixed budget is a lottery for denom*" (`P7_RESULTS.md:272-273`),
and the warm-extension evidence is 2-for-2 — n=2, and only for arms clearing the
> 0.3 eligibility gate. `bdh128d_f3_s0` did not clear it ("*final gate ≤ 0.3 ⇒
no §6d extension*", `P7_RESULTS.md:305-306`), so the rescue is conditional, not
general.

The "5/6" is quoted accurately from R1f(1) but loses R1f's scope: the six runs
are all **mult-32**, and the denominator excludes `bdh128d_f3_s0`, a completed
rope-BDH F3 run that did not acquire. P7's standing rule is "*Every claim
carries {norm}×{mult} scope tags*" (`P7_DESIGN.md:129`).

**Fix.** "*5/6 completed rope-BDH runs at mult-32, both norms, 3 seeds; cold
acquisition 1/4 for denom, warm extension 2/2 among eligible arms; the mult-128
F3 run did not acquire.*"

---

## R20 — MINOR — wrong-key leakage is re-adopted as co-primary with no bar, after R6 ruled its bar miscalibrated

**Evidence.** §2.3 lists "*wrong-key leakage*" among co-primary endpoints
(`P8_DESIGN.md:109-110`) and no bar for it appears anywhere in §3–§6. R6
adjudicated the P7 bar explicitly: "*the pre-registered wrong-key-leak bar
(≤0.10) is failed by 3 of 4 BDH arms and both GPT controls (0.27–0.77); the bar
was mis-calibrated for this task family, so arms are marked non-compliant on
that clause rather than the clause silently dropped*" (`P7_RESULTS.md:346-352`).
Carrying the endpoint without either the recalibrated bar or an explicit
"descriptive only" label reproduces the same defect, and violates P8's own "*a
claim with no pre-stated bar is not a claim*" (`P8_DESIGN.md:110-111`).

**Fix.** State leakage relative to the family's control arm (which R1 restores),
or mark it descriptive and remove it from the co-primary list.

---

## R21 — MINOR — the counterfactual-position sweep is dropped from the standing endpoints, though two arms are predicted to change it

**Evidence.** §2.3's endpoint list (`P8_DESIGN.md:108-110`) omits the
counterfactual-position profile, which was a P7 co-primary under H7 ("*counter-
factual-position profile flat (BDH arms)*", `P7_DESIGN.md:105-106`) and produced
one of the phase's most-cited structural results — the dome
(`P7_RESULTS.md:149-153`) and its F1/F3 contrast (`P7_RESULTS.md:176-184`). B2
removes the prev-token mechanism and B3 changes the retention envelope; both
predict a changed positional profile, and neither is scheduled to have it
measured outside 8A.

**Fix.** Add the counterfactual-position sweep to §2.3's standing battery for
every trained arm.

---

## R22 — MINOR — 8A.2's control is not matched on grammaticality

**Evidence.** `P8_DESIGN.md:148-150`: "*insert m extra bare mentions of key A
(outside binding templates) … vs m matched non-key filler mentions*". Measured
against the real pools: no KEY_NOUN appears in any FILLER sentence (verified,
0 of 62), so key nouns occur *only* inside `the word for K is V .` and inside
probes (`p7/data.py:58-65`). A bare key noun dropped into filler is therefore
off-grammar, while the filler-word control is in-grammar — so the contrast
confounds address dilution with distribution shift.

**Fix.** Use non-probed **key nouns** (a different key from the same pool) in
identical syntactic slots as the control. That matches OOD-ness exactly and
isolates address identity, which is what P2 predicts about. Optionally add a
ledger check that a bare mention actually writes the key's code before
interpreting the behavioral result.

---

## R23 — MINOR — 8A.4's bar invites multiple comparisons over the frequency bank

**Evidence.** `P8_DESIGN.md:169-170`: "*≥1 ghost peak at a predicted period with
prominence exceeding the null's 95th percentile*". The quantized RoPE bank spans
"*~16 decades*" (`P7_RESEARCH.md:104-106`), so "a predicted period" is a large
family; a per-period 95th-percentile threshold makes at least one exceedance
near-certain under the null. This also feeds the composite 3/5 scoring gate G1
(`P8_DESIGN.md:179-182,342-344`): combined with R9 (a bar the record says will
fail), the scorecard risks being driven by instrument calibration rather than by
the theory.

**Fix.** Enumerate the predicted periods in the pre-registration, use a
max-statistic null over that fixed set (or an FDR correction), and state the
number of tested periods.

---

## R24 — MINOR — VocabV4 forks the vocabulary and nothing says what that costs

**Evidence.** `P8_DESIGN.md:257-258`: "*Requires VocabV4 (nonces usable as keys
…)*". `p7/data.py:1-11` warns "*New checkpoints only; never mix with n2 vocab
checkpoints*", and the same applies here: VocabV4 checkpoints are not comparable
with 8A/8B checkpoints, `capacity.py`/`battery.py` cells are not directly
comparable across vocabs, and `held_out` must be redefined over the enlarged key
pool (R6).

**Fix.** Add a line to 8C.2 stating that its arms are a separate checkpoint
family, that no cross-vocab number is quoted without a re-measured baseline in
VocabV4, and that the new held-out grid is committed to `results/p8/`.

---

## R25 — MINOR — §6d's "no second extension" clause is dropped in restatement

**Evidence.** `P8_DESIGN.md:103-104` restates §6d as "*eligibility: final
gate_k4 > 0.3 and rising; fresh cosine from checkpoint*". P7_DESIGN §6d
(`P7_DESIGN.md:185-195`) also fixes "*No second extension*" and "*Arms ending ≤
0.3 or flat are reported censored-at-cap*". Given R11 (extensions are
load-bearing for the whole ladder), an unstated limit is an open budget.

Credit where due: P8 correctly writes **final** gate_k4, which incorporates
R1f(5)'s disclosure that the norope-s1x launch used max-of-last-4 = 0.3125
against a final gate of 0.281 (`P7_RESULTS.md:281-285`). That correction landed.

**Fix.** Carry the two missing clauses verbatim, and note that §6d's threshold
was calibrated on stock BDH trajectories — B1a/B3 gate curves are unknown, so
the eligibility rule may need an arm-specific restatement before launch.

---

## R26 — MINOR — "instruments we already have" overstates; rebind episodes are not constructible with the committed generator

**Evidence.** `P8_DESIGN.md:129-131` lists `battery.py`, `ledger.py`,
`capacity.py`, `surgery.py`, `n_layer_override` as sufficient for 8A
(`n_layer_override` verified at `p7/modeling.py:211,214,223,226`). But 8A.1
needs repeated keys, which `make_episode` structurally forbids —
`keys = rng.sample(KEY_NOUNS, K)` and `vals = rng.sample(V.nonces, K)`
(`p7/data.py:85-86`) draw without replacement, and downstream fields
(`probe_i`, `fact_val_pos`, `dist`, `p7/battery.py:121,134`) assume one fact per
key. 8A.2 needs bare-key insertion into filler and 8A.4 needs a code-kernel
scan; neither exists.

**Fix.** Say which 8A tests need new generators/analysis, and pre-register that
the new episode builder ships with an identity check against `make_episode` in
the degenerate (no-rebind) case — the same gating pattern P7 used for surgery.

---

## R27 — MINOR — 8C.2's fixed-L control outcome is already in the record

**Evidence.** `P8_DESIGN.md:263-264` predicts "*fixed-L arm stays ≤ 0.2 off its
trained depth*" while evaluating "*3-hop … at L up to 14*". R4 already
established that L ≥ 12 collapses to ~0 in every probed arm
(`P7_RESULTS.md:287-296`). The fixed-L arm's behavior at L=14 is a replication,
not a prediction, and should be labeled as one so the informative content of
8C.2 stays with the variable-L arm.

## R28 — MINOR — 8C.1's plateau bar presumes an acquisition rate the record does not support

**Evidence.** `P8_DESIGN.md:255`: "*plateau = K4 EM ≥ 0.9 at every L in the
trained range on ≥2 seeds*", on B0-architecture denom arms whose cold
acquisition to K4 ≥ 0.9 was 1/4 in P7 (`P7_RESULTS.md:271-273`). A seed that
never acquires produces a flat-zero L-curve, which is neither dome nor plateau.

**Fix.** Condition the plateau bar on REC criterion being met (same rule as
R11), and report the L-curve only for acquired seeds.

## R29 — MINOR — 8C's per-step cost factor

`P8_DESIGN.md:331` assumes "*~1.5× per-step cost*" for L ~ U{4..10}; the mean
of that range is 7 against a trained L of 6, i.e. ~1.17× for the recurrent
levels. Minor, but it flows into the same §9 total as R10/R11.

## R30 — MINOR — 8A.5 does not name its checkpoints, and the cited result is near-ceiling

`P8_DESIGN.md:176-177`: "*in ≥2 of 3 checkpoints tested*" — the three are never
named, which leaves post-hoc selection available. Separately, the result it
extends (`P7_RESULTS.md:225-227`: on s0x "*static-only carries 1.00*") is at
ceiling, so per-key variance in slow-band mass share may be too compressed on
that checkpoint to support a Spearman ρ test. Name the three tags in the
pre-registration and state the expected spread.

---

## §V — checked and clean

These were audited against the record and are accurate; recording them so the
ledger is not one-sided.

- **F3 curriculum parameters.** "*gap 0 for t<2k, linear ramp 0→8 over 2k–10k,
  long tail after*" (`P8_DESIGN.md:100-101`) matches P7_DESIGN §6c F3.3
  (`P7_DESIGN.md:177-182`) and the trainer verbatim (`p7/train.py:174-179`),
  including that the long tail activates only after 10k.
- **Warm-extension eligibility.** "*final gate_k4 > 0.3 and rising; fresh cosine
  from checkpoint*" matches §6d and, notably, uses **final** gate — the form
  R1f(5) had to correct after the fact. (Missing clauses noted at R25.)
- **1/4 cold acquisition** (`P8_DESIGN.md:230`) matches R1f
  (`P7_RESULTS.md:271-273`).
- **Depth dome boundaries** "*collapse at L≤3/L≥12, dome peaked at trained
  L=6*" (`P8_DESIGN.md:252-253`) matches R4 verbatim (`P7_RESULTS.md:288-292`),
  including the R6-corrected framing.
- **crc32 held-out discipline** (`P8_DESIGN.md:109`) matches
  `p7/data.py:53-55`. (Extension gap noted at R6.)
- **Burden-matched nulls** (`P8_DESIGN.md:105-107`) correctly carries R2's
  sign-reversed correction (`P7_RESULTS.md:199-208`), including the template
  burden and the measured key→value route.
- **Single step-accounting convention** (`P8_DESIGN.md:104`) matches R1f's
  criterion-met convention (`P7_RESULTS.md:238-240`).
- **Ops lessons** (`P8_DESIGN.md:112-117`): unique checkpoint path per tag and
  never editing a live queue script both trace to R1f's disclosure
  (`P7_RESULTS.md:256-264`); the two power-loss crash generations match R7
  (`P7_RESULTS.md:300-302`); the 4090-only power constraint is carried
  correctly.
- **Velocity table, three of four rows.** Transformer ~8.8 it/s, mult-128
  ~103 min, pre-velocity 2.0 it/s / 200 min all reproduce exactly from the
  committed jsonl. (Mult-32 row and the implied speedup at R10.)
- **Theory citations.** The mirror's 6e-8 validation
  (`bdh-investigation/README.md:7`), C4's mass-war-with-crossover-at-parity
  (`bdh-investigation/README.md:45`), T4's no-retraction and the
  decay-as-soft-reset reading (`theory/formalization.md:99-118`), P1–P5 and
  E1–E5 (`ANALYSIS.md:333-371`), and "below abelian"
  (`README.md:20`) are all quoted faithfully; T-A3's B2 acquisition prediction
  is honestly flagged as P8's own addition rather than the theory's.
- **Task-write burden.** "~7 writes/fact" is exact: `the word for K is V .`
  tokenizes to 7 (`p7/data.py:58`), matching R2/R3's usage.
- **Deferrals with reasons.** §8's three non-goals (RoPE re-litigation, the
  parity theorem, log-depth constructions) are each reasoned and consistent with
  R1d's censored ≠ cannot scoping (`P7_RESULTS.md:155-168`). The problem is the
  fourth candidate that is not there at all (R4).
