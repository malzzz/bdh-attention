# C-ii natural-distractor binding probe — pilot results (n=3 BDH vs n=2 control)

**Instrument**: `results/p8/prereg/cii_probe.md`, pre-registered and frozen
at commit `1759081` *before this harness existed* and before any checkpoint
was scored. That document fixes the construction, the metric, the pools
(sha-pinned), the ceilings, the six-part bar and the reading order. Nothing
below re-opens any of it.

**Harness**: `p8probes/cii_recall.py` (new file; the prereg §9 names it as
"not built yet … must be committed before the first score"). Stages:
`pool` (CPU) → `gates` (GPU) → `score` (GPU, one checkpoint per locked
command) → `report` / `diag` (CPU).

**Verdict, stated first**: **O5 — "no separation at the pre-registered
bar."** BDH is ahead of the control, both arms are far above the trivial
floor, and 4 of the 6 §7.4 conditions hold — but **(a) margin** and
**(d) beats-seed-noise** fail. Realised Δ = **+0.0170** against a bar of
Δ ≥ 0.05. Under §8/O5 the tier is **resolved-but-sub-bar**, because (c)
held while (a) failed: a real, per-episode-significant, but small effect.
**C-ii axis-1 is not met.**

**Run conditions**: local 4090, every CUDA invocation through
`flock -w 7200 /data/repos/bdh-attention/.gpu.lock`, one checkpoint per
locked command (longest 438 s). **An unrelated `qwen38-qua-moe` process was
co-resident on the GPU outside our lock for the whole battery.** No number
in this file is a timing measurement; the wall-clock figures are recorded
only to show the chunking obligation was met. Correctness is unaffected
(G-H4 requires bit-identical re-scoring and got it on all five
checkpoints).

---

## 1. Subjects actually scored

| tag | arm | seed | checkpoint | 8Z `val_bpb` |
|---|---|---|---|---|
| `bdh_s0` | byte-BDH | 0 | `results/p8/ckpt_8zp_bdh_s0.pt` | 0.57047 |
| `bdh_s1` | byte-BDH | 1 | `results/p8/fleet/ckpt_8zf_bdh_s1.pt` | 0.57088 |
| `bdh_s2` | byte-BDH | 2 | `results/p8/fleet/ckpt_8zf_bdh_s2.pt` | 0.57071 |
| `gpt_s0` | byte-gptrope | 0 | `results/p8/ckpt_8zp_gpt_s0.pt` | 0.61292 |
| `gpt_s1` | byte-gptrope | 1 | `results/p8/fleet/ckpt_8zf_gpt_s1.pt` | 0.61572 |

`ckpt_8zf_gpt_s2.pt` was re-checked on disk, in `~/bdh-mirror/p8/fleet/`
and on `/mnt/lacie` at score time: **still absent**, although
`8zf_gpt_s2.log` ends `val_bpb 0.61112`. The control arm is n=2, exactly as
prereg §1/§10.1 anticipated. Open issue 10.1 stands unchanged.

---

## 2. Gates

### 2.1 G-POOL (§7.1) — before any model was loaded

| check | result |
|---|---|
| pool sha256 reproduce (§4.3) | **PASS** — `cii_name_pool.jsonl` `fcaf7171…7bfcb`, `cii_cal_pool.jsonl` `337fbcdd…ac067c` |
| one episode per document | **PASS** — 3,930/3,930 distinct documents |
| every scored sequence ≤ 512 B, G-H5 prefix identity | **PASS** — 3,930/3,930 NAME + 1,024/1,024 CAL; realised max 485 B |
| the four construction-exact readouts = 0.5000 | **PASS** — 0.5000 0.5000 0.5000 0.5000 |
| no enumerated forced-choice readout > 0.56 | **PASS** — max 0.5555 (emit-first-introduced) |

Stronger than required: re-running `p8ops/cii_recon.py` produced output
**byte-identical** to the frozen `results/p8/prereg/cii_recon.txt` (only
the two `dumped …` lines differ, since the frozen file elides the dump
path). The pool is the pool the prereg describes.

### 2.2 G-HARNESS (§7.2)

| id | check | bar | realised | verdict |
|---|---|---|---|---|
| G-H1 | CAL forced-choice, both arms, every seed | ≥ 0.85 | 0.9053 – 0.9238 | **PASS** |
| G-H2 | batched right-padded vs per-episode unpadded, 64 eps | < 1e-4 | logits ≤ 4.01e-5; scores ≤ 7.99e-6 | **PASS** |
| G-H3 | BDH `need_state=False` fast vs stateful, 64 eps | < 1e-4 | ≤ 1.14e-5 (all 3 BDH seeds) | **PASS** |
| G-H4 | re-score one checkpoint twice, fp32 | bit-identical | bit-identical on **all five** | **PASS** |
| G-H5 | two scored sequences differ only in the final `L_i` bytes | 3,930/3,930 | 3,930/3,930 | **PASS** |
| — | bf16-vs-fp32 decision flips | reported, not a gate | 5 / 7 / 5 (BDH s0/s1/s2), 6 / 8 (control s0/s1) = 0.13 – 0.20 % | reported |

Ties: **0** on both pools for all five checkpoints, as §3.1 expected.
bf16 BAcc differs from fp32 by ≤ 0.0007 in every case — the flips are real
but do not move the aggregate; the fp32 choice was still the right one, and
it is what every number here uses.

Numerics as run: fp32, `torch.no_grad()`, no autocast, and **TF32
explicitly disabled** for both matmul and cuDNN so that "fp32" means fp32
(the prereg said fp32 without naming TF32; disabling it is the strict
reading and is recorded here rather than left implicit). Eval batch B = 8
as pre-registered; peak VRAM 1,752 MB (BDH) / 336 MB (control).

**Indexing clarification (implementation note, not an amendment).** §3.1
writes the candidate score as `Σ_j log softmax(logits[|P| + j − 1])[c_j]`.
Under the standard next-token convention (`logits[t]` scores token `t+1`)
the distribution over candidate byte *j* — which sits at sequence index
`|P|+j−1` — is `logits[|P|+j−2]`, i.e. the prefix's final position supplies
the first candidate byte. That is what is implemented. The literal reading
would consume a logit predicting a byte one past the end of the scored
span, which does not exist in the sequence. Either way nothing after the
candidate span is scored, which is the property §3.1 was protecting.

---

## 3. Ceiling / trivial-readout table (recomputed by the harness on the frozen pool, before any checkpoint was loaded)

Chance = 0.500. Measurement file: `results/p8/cii/ceilings.json`.

| readout | plain | FIRST-adj | PRIOR-adj | 24-cell |
|---|---|---|---|---|
| emit-more-recent-of-pair | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| emit-less-recent-of-pair | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| emit-more-frequent-of-pair (coin on tie) | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| frequency-then-recency | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| **emit-first-introduced-of-pair** | **0.5555** | 0.5000 | 0.5538 | 0.5000 |
| emit-corpus-prior (globally commoner name) | 0.5313 | 0.4997 | 0.5000 | 0.5000 |
| local-exclusion @ 8 / 16 / 32 B | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| local-exclusion @ 48 B | 0.4872 | 0.4973 | 0.4884 | 0.4997 |
| local-exclusion @ 64 B | 0.5000 | 0.5105 | 0.5022 | 0.5087 |
| local-exclusion @ 96 B | 0.5272 | 0.5226 | 0.5294 | 0.5141 |
| local-exclusion @ 128 B | 0.5242 | 0.5180 | 0.5269 | 0.5278 |
| *EM*: copy-nearest-name | 0.4850 | 0.4858 | 0.4853 | 0.4860 |
| *EM*: most-frequent-name-in-episode | 0.5412 | 0.4935 | 0.5374 | 0.4930 |
| *EM*: global constant `'Tim'` | 0.2595 | 0.2308 | 0.2332 | 0.2043 |

Reproduces the prereg §6 table exactly. **No trivial readout clears the
bar**, so the probe was not stopped and models were scored. Max residual
readout under the primary estimator = **0.5555**, which is the §7.3 floor.

**Unregistered instrument check (added by this track; carries no claim and
cannot change any reading).** Same configs, same scoring path, **untrained
weights**: NAME BAcc **0.4789** (BDH config) and **0.5051** (control
config); CAL 0.3945 / 0.5723. The scoring path does not itself favour the
answer span — the 0.87 below is in the weights, not in the harness.
Measurement files `results/p8/cii/scores_{bdh_s0,gpt_s0}_randinit.json`.

---

## 4. Per-checkpoint scores

Primary metric `BAcc` (§5.1), plain mean over the 3,930-episode balanced
pool. Wilson 95% half-width at n=3,930 is 0.0156.

| tag | BAcc (plain) | Wilson 95% | PRIOR-adj | FIRST-adj | 24-cell | CAL | EM | EM byte acc | median margin (nats) |
|---|---|---|---|---|---|---|---|---|---|
| `bdh_s0` | 0.8817 | [0.8712, 0.8914] | 0.8790 | 0.8660 | 0.8720 | 0.9092 | 0.6967 | 0.7367 | 3.255 |
| `bdh_s1` | 0.8796 | [0.8691, 0.8894] | 0.8763 | 0.8699 | 0.8734 | 0.9111 | 0.7326 | 0.7693 | 3.091 |
| `bdh_s2` | 0.8893 | [0.8791, 0.8987] | 0.8870 | 0.8718 | 0.8773 | 0.9238 | 0.7148 | 0.7523 | 3.677 |
| `gpt_s0` | 0.8651 | [0.8541, 0.8755] | 0.8621 | 0.8546 | 0.8564 | 0.9053 | 0.6888 | 0.7302 | 3.168 |
| `gpt_s1` | 0.8679 | [0.8570, 0.8782] | 0.8656 | 0.8631 | 0.8643 | 0.9082 | 0.7158 | 0.7549 | 3.094 |

| arm | seed-mean BAcc | Wilson 95% of the seed-mean |
|---|---|---|
| byte-BDH (n=3) | **0.8835** | [0.8731, 0.8932] |
| byte-gptrope (n=2) | **0.8665** | [0.8555, 0.8768] |

**Δ = mean_BDH − mean_control = +0.0170.**

Estimator table (§5.3), all four Δ positive:

| estimator | BDH | control | Δ |
|---|---|---|---|
| plain (primary) | 0.8835 | 0.8665 | **+0.0170** |
| PRIOR-adjusted | 0.8808 | 0.8639 | +0.0169 |
| FIRST-adjusted | 0.8692 | 0.8588 | +0.0104 |
| 24-cell reweighted (fragile, min cell n=2) | 0.8742 | 0.8603 | +0.0139 |

**Both arms are enormously above the 0.5555 floor.** The reading is
therefore not O2/O7: at 30 M on TinyStories bytes, *both* byte
architectures do balanced two-alternative in-context name binding at
~0.87, against a pool where every enumerated recency/frequency rule scores
exactly 0.500 and the best residual discourse heuristic scores 0.5555.
That is the largest single fact in this file, and it is a fact about both
arms, not about BDH.

---

## 5. Seed variance, obtained not assumed (§7.5)

- Pooled within-arm SD of `BAcc`, **3 df**: `s_seed` = **0.00432**.
- Upper 95% χ² bound: `s_seed^{95%}` = **0.01260**; `3 · s_seed^{95%}` = **0.0378**.
- Within-arm pairwise margins (the direct analogue of 8Z's ±0.0002 bpb
  spread, and the thing a referee should look at first):

| pair | margin |
|---|---|
| `bdh_s0` − `bdh_s1` | +0.00204 |
| `bdh_s0` − `bdh_s2` | −0.00763 |
| `bdh_s1` − `bdh_s2` | −0.00967 |
| `gpt_s0` − `gpt_s1` | −0.00280 |

The largest within-arm spread (0.0097) is smaller than the smallest
cross-arm margin (0.0117) — which is what produces complete separation —
but the 3-df χ² inflation that §7.5 *pre-registered* (precisely so that a
badly-estimated SD could not be leaned on) puts the (d) threshold at
0.0378, well above the realised 0.0170. Condition (d) fails on the bound
the prereg chose, and that is the correct reading of it.

Per-episode seed agreement: 0.9099 within BDH (all three seeds identical),
0.9204 within the control.

These seeds vary `seed_init` and `seed_data` **together** (8Z convention),
so this is a **joint init⊕stream variance** and is not comparable to
8D.1's decomposition. Scoring contributes no variance (G-H4).

---

## 6. The bar, condition by condition (§7.4)

| # | condition | required | realised | verdict |
|---|---|---|---|---|
| (a) | margin | Δ ≥ 0.05 | **Δ = 0.0170** | **FAIL** |
| (b) | separation | min BDH > max control | 0.8796 > 0.8679 | PASS |
| (c) | every cross-arm pairing | 6/6 paired bootstrap 95 % CI excludes 0 | 6/6, all favouring BDH | PASS |
| (d) | beats seed noise | Δ > 3·`s_seed^{95%}` = 0.0378 | 0.0170 | **FAIL** |
| (e) | confound-proof sign | Δ>0 under all 4 estimators **and** in both FIRST and both PRIOR strata | all 4 estimators +, all 4 strata + | PASS |
| (f) | not one bin | Δ>0 in ≥3 of 4 load bins | 4 of 4 | PASS |

**Near-floor clause (a) did not engage**: the control's own margin over
chance is 0.8665 − 0.5 = 0.3665, far above the 0.10 trigger. Recorded
explicitly because it is the kind of clause that invites motivated
reading — and it would not have rescued (a) anyway: the realised
margin-over-chance ratio is 1.046 (bar 1.5) and Δ = 0.0170 (relaxed bar
0.03). Both halves of the relaxed clause fail too.

### (c) — paired-over-episodes bootstrap, 10,000 resamples, seed 20260816

| pairing | Δ | 95 % CI | excludes 0 |
|---|---|---|---|
| `bdh_s0` − `gpt_s0` | +0.0165 | [+0.0087, +0.0249] | yes |
| `bdh_s0` − `gpt_s1` | +0.0137 | [+0.0048, +0.0229] | yes |
| `bdh_s1` − `gpt_s0` | +0.0145 | [+0.0059, +0.0229] | yes |
| `bdh_s1` − `gpt_s1` | +0.0117 | [+0.0028, +0.0201] | yes |
| `bdh_s2` − `gpt_s0` | +0.0242 | [+0.0160, +0.0323] | yes |
| `bdh_s2` − `gpt_s1` | +0.0214 | [+0.0127, +0.0298] | yes |

Cross-arm McNemar over episodes agrees on every pairing (BDH-only wins
165–197, control-only 92–143; χ² 6.89 – 31.67, p 8.7e-3 – 1.8e-8). The
**episode axis** is unambiguous. The **seed axis** is not, and cannot be:
at 3 v 2 the exact one-sided rank test floors at 1/C(5,3) = **0.10**, and
complete separation was in fact achieved, so 0.10 is exactly the p-value
available. Per the program law that per-cell n=1 outcomes are not claims,
the episode-level significance does **not** upgrade this to a
protocol-level claim; it is a within-instrument fact about 3,930 shared
episodes and five checkpoints.

### (e) — within-stratum, where the heuristic is constant

| stratum | n | BDH | control | Δ |
|---|---|---|---|---|
| FIRST=0 (answer introduced first) | 2,183 | 0.9563 | 0.9430 | +0.0134 |
| FIRST=1 (foil introduced first) | 1,747 | 0.7926 | 0.7710 | +0.0216 |
| PRIOR=0 (answer globally commoner) | 2,088 | 0.9186 | 0.8994 | +0.0192 |
| PRIOR=1 (foil globally commoner) | 1,842 | 0.8438 | 0.8293 | +0.0146 |

The BDH edge survives inside every stratum, so it is not "BDH internalised
the protagonist heuristic better". Note also how large the FIRST main
effect is for **both** arms (0.95 vs 0.79): both models lean hard on
discourse-first, which is why §4.2's balance and the FIRST-adjusted
estimator were worth their cost — the FIRST-adjusted Δ (+0.0104) is the
most conservative of the four and is still positive.

### (f) — load bins (§4.5), raw arm means

| bin | `gap_first` | n | BDH | control | Δ | note |
|---|---|---|---|---|---|---|
| 0 | [32, 96) | 635 | 0.8357 | 0.8307 | +0.0050 | not balance-estimable |
| 1 | [96, 160) | 595 | 0.8840 | 0.8571 | +0.0269 | not balance-estimable |
| 2 | [160, 256) | 946 | 0.8502 | 0.8330 | +0.0173 | |
| 3 | [256, 481) | 1,754 | 0.9187 | 0.9008 | +0.0179 | |

4 of 4 positive; the win is not confined to one bin. Stratum-weighted
logistic slope on `gap_first`, per 100 bytes: BDH +0.214 / +0.132 / +0.258,
control +0.195 / +0.209 — **positive for both arms**, see §8.1.

---

## 7. Reading (§8)

**O5 — "no separation at the pre-registered bar."** Failing conditions:
**(a)** realised Δ = 0.0170 against a bar of 0.05, and **(d)** 0.0170
against 3·`s_seed^{95%}` = 0.0378.

Under O5 the outcome is recorded as **resolved-but-sub-bar**, because (c)
held while (a) failed — *"a real but small effect, useful for the phase
ledger, useless as a claim."* That is precisely the situation: BDH is
ahead on all five per-seed values, all six pairings, all four estimators,
all four strata and all four load bins, by about **1.7 accuracy points on
a 0.87 baseline**, which is roughly a **13 % reduction in the error rate**
(0.1335 → 0.1165). Nothing here licenses "BDH exceeds the control on
in-context recall under natural distractors" as a C-ii claim.

Branches explicitly **not** taken, and why:

- not **O1** — every gate passed;
- not **O2/O7** — both arms are ~0.31 above the floor, so the probe
  discriminates; the instrument is calibrated at this scale;
- not **O3** — (a) and (d) fail, so C-ii axis-1 is not provisionally met;
- not **O4** — the control does not equal or exceed BDH;
- not **O6** — the seeds do not disagree; separation is complete;
- not **O8** — the EM secondary moves the same way as the primary
  (+0.0124), so this is not an EM-only result; EM is barred from the claim
  regardless.

**C-ii is a disjunction over three axes.** This result neither satisfies
nor falsifies C-ii: it closes axis-1 as *not met at the pre-registered
bar*, at one scale, on one corpus, with the two other axes (fact update,
state editability) untouched. Per O4/O5's standing instruction, the number
goes in the phase's cost column and the axis is not dropped quietly.

---

## 8. Unregistered outcomes and contradicted assumptions

The prereg is silent on these; they are recorded here rather than folded
silently into the reading. None of them changes the §8 branch.

### 8.1 The load axis runs the wrong way, and is confounded with prefix length

Accuracy **increases** with `gap_first` (pooled over all five checkpoints:
bin0 0.8337 → bin3 0.9115), and the logistic slope is positive for both
arms. `gap_first` correlates **0.640** with the slot offset, i.e. with how
much narrative the model has read before the probe. So the pre-registered
"load" axis is not a clean difficulty axis: longer binding→probe distance
mostly means *more evidence*, not *harder recall*. `gap_last` (last
mention → probe) shows no monotone trend either (0.887 / 0.860 / 0.879 /
0.880 across its quartiles).

Consequence: condition (f) is satisfied honestly (4/4 bins) and its stated
purpose — forbidding a win confined to the shortest-distance bin — is
served. But the **slope must not be read as a distance-robustness result**,
and "recall under natural distractors" should not be inferred from the
bin-3 numbers. A genuine load axis would have to hold prefix length fixed
while varying `gap_first`; this pool does not.

### 8.2 Intervening competitor mentions help rather than hurt

§2.4 framed intervening mentions of the other character as the
interference. Empirically, pooled accuracy rises with them: `n_mid`=0 →
0.8400 (n=1,906), `n_mid`=1 → 0.9108 (n=1,367), `n_mid`≥2 → 0.9126
(n=657). More competitor mentions evidently mean a more established
discourse structure, not more confusion. The BDH edge is present in all
three bands (+0.0148 / +0.0171 / +0.0231).

### 8.3 §6.3's EM prediction was wrong

The prereg asserted the EM metric "has almost no headroom above its
trivial family" (best trivial EM readout 0.5412). Realised EM is
0.6888 – 0.7326 — roughly 0.17 of real headroom above the trivial ceiling.
The prediction was pessimistic. The **rule** it justified still binds and
is honoured: EM is reported as a secondary, carries no claim, and did not
need to (BDH leads on the primary too).

### 8.4 The arms are not matched on general LM quality

§5 controls episode length, fact→probe distance, surface frequency and
discourse salience — all *episode-level* confounds — and closes each one.
It does not control **arm-level LM quality**: the BDH arm is 0.0436 bpb
better than the control on the same held-out split (mean `val_bpb` over
the *scored* checkpoints: 0.57069 BDH n=3 vs 0.61432 control n=2; 0.61325
if the lost `8zf_gpt_s2` run is included from its log). A +0.017
forced-choice edge alongside a 0.044 bpb edge is
entirely consistent with "BDH is simply the better byte LM here", with no
binding-specific advantage. This probe cannot separate those two
explanations, and no pre-registered condition attempts to. Any future
version of the claim needs a bpb-matched comparison point (e.g. an
earlier BDH checkpoint at the control's bpb); that is a design question
for the coordinator, not a silent knob here.

### 8.5 Answerability, still without an oracle

231 of 3,930 episodes (5.9 %) are wrong for **all five** checkpoints and
3,109 (79.1 %) are right for all five. That is a description of
checkpoint agreement, **not** a ceiling estimate — five models sharing a
corpus and a scale share failure modes. §6.4's open issue stands: the
achievable ceiling on this pool is unknown, which is why every number here
is comparative.

---

## 9. Obligations this run does not discharge

1. **The 5 v 5 confirmatory is unconditional** (§7.5, restated in O5) and
   **has not been launched by this track** — no cloud lane from here.
   Required: 2 × byte-BDH (`8zf_bdh_s3`, `8zf_bdh_s4`) and 3 ×
   byte-gptrope (`8zf_gpt_s2b`, `8zf_gpt_s3`, `8zf_gpt_s4`) at the frozen
   8Z config, one run per pod. This is owed regardless of the O5 reading;
   escalation here is *not* outcome-selected, and skipping it because the
   pilot came in sub-bar would be exactly the M4 error §7.5 named. At 5 v 5
   complete separation would give p = 0.004 on the seed axis; nothing at
   3 v 2 can go below 0.10.
2. **`ckpt_8zf_gpt_s2.pt` remains lost** (re-verified at score time). Its
   run completed and is quoted in the replication table; the checkpoint
   was never mirrored, so `mirror.sh`'s no-delete guarantee never applied.
   Mirror-coverage question for the coordinator.
3. **The NOUN cell (§10.3)** is now *triggerable*: G-POOL and G-HARNESS
   both passed. It needs its own append-only amendment to `cii_probe.md`
   before it is generated or scored, and it carries no C-ii claim.
4. **A bpb-matched comparison point** (§8.4) would be needed before any
   future version of this axis could attribute a margin to binding rather
   than to general LM quality.

---

## 10. Measurement files

Every number above comes from these; all are regenerable from
`p8probes/cii_recall.py` plus the sha-pinned corpus.

| file | contents |
|---|---|
| `results/p8/cii/cii_name_pool.jsonl` | frozen NAME pool, n=3,930, sha256 `fcaf7171905e19571c1142a751e17e39e30d27a15d96ba40be65e96f04bf7ecb` |
| `results/p8/cii/cii_cal_pool.jsonl` | frozen CAL pool, n=1,024, sha256 `337fbcdd0f4d228d7387d532f42f0c2f3313bfd68601c44e56fb3357ac067ce2` |
| `results/p8/cii/ceilings.json` | §3 ceiling table + G-POOL verdict |
| `results/p8/cii/gates_{bdh_s0,bdh_s1,bdh_s2,gpt_s0,gpt_s1}.json` | G-H2 / G-H3 |
| `results/p8/cii/scores_<tag>.json` | per-episode `score_a`, `score_f`, `correct`, EM hits, CAL, bf16 flips, G-H4, peak VRAM |
| `results/p8/cii/scores_{bdh_s0,gpt_s0}_randinit.json` | §3 untrained-weight instrument check (unregistered) |
| `results/p8/cii/summary.json` | §4–§6: estimators, Wilson, bootstrap, `s_seed`, the six conditions |
| `results/p8/cii/diagnostics.txt` | §6(e)(f), §8.1–§8.5 |

Reproduce:

```
PYTHONPATH=/data/repos/bdh-attention /data/repos/bdh-poc/.venv/bin/python \
    p8probes/cii_recall.py pool                       # CPU, G-POOL
flock -w 7200 /data/repos/bdh-attention/.gpu.lock -c '... cii_recall.py gates --tag bdh_s0'
flock -w 7200 /data/repos/bdh-attention/.gpu.lock -c '... cii_recall.py score --tag bdh_s0 --em --bf16 --repeat'
PYTHONPATH=... python p8probes/cii_recall.py report   # CPU
PYTHONPATH=... python p8probes/cii_recall.py diag      # CPU
```

**Ownership**: this track wrote only new files (`p8probes/cii_recall.py`,
this record, `results/p8/cii/*`). Nothing under `p7/` was modified or
staged; `p8ops/cii_recon.py` was imported read-only and is unchanged.
