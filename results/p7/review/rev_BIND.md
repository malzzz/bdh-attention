VERDICT: **WEAKENED** — corrected statement: "bdh32d_f3_s0x exhibits key-conditioned content addressing (reproduced within CI on fresh seeds). The s1 clause is unverifiable and contradicted by the committed artifact: ckpt_bdh32d_f3_s1.pt (step 24000) is query-blind (K4 EM 0.275, query_blind_rate 0.99); the 17k checkpoint the published s1 battery evaluated no longer exists, and the repo's own s1 log documents an unreported same-config 24k run that never acquired binding."

**s0x half: SURVIVES (attack failed).** Re-ran core (K∈{1,4}), key_sensitivity, and state_isolation on `results/p7/ckpt_bdh32d_f3_s0x.pt` using the committed instrument's own functions (p7/battery.py:60-176), n=200, fresh 77000-series seeds:

| metric | published (battery_bdh32d_f3_s0x.json) | fresh re-run |
|---|---|---|
| K1 EM | 1.000 [.981–1.0] | 0.995 [.972–.999] |
| K4 EM | 0.960 [.923–.980] | 0.985 [.957–.995] |
| query_blind_rate | 0.00 (n=100) | 0.00 (n=200) |
| all4_track | 0.88 | 0.885 |
| wrongkey_stored_leak | 0.29 | 0.30 |
| full/reset/nofact | .945/.00/.01 | .960/.01/.00 |
| identity gate | 8.6e-6 | 1.1e-5 |

CIs overlap everywhere; not seed-cherry-picked.

**s1 half: FAILS verification.** Same battery, fresh 78000-series seeds, on the committed `ckpt_bdh32d_f3_s1.pt`: K4 EM **0.275** [.218–.341], query_blind_rate **0.99**, wrongkey leak 0.995, state_isolation full **0.24**. Published (battery_bdh32d_f3_s1.json: `"step": 17000`) claims K4 0.905, blind 0.00 — but the committed checkpoint is `step: 24000`. Forensics:

- `results/p7/bdh32d_f3_s1.log` (line 1: `git=26f1cf8`, seed 1, recipe f3; last lines: `done ... it=24000 censored=True`) is a complete 24k run whose gate_k4 **never exceeded 0.36** — it row-by-row mismatches `bdh32d_f3_s1.jsonl` (35 rows, ends it=17000, k4 ≈0.90 from 14.5k on) at every step. Two different runs share the tag.
- mtimes: ckpt+log written 08:22:52 (the failed local run, launched after commit 26f1cf8 07:47); jsonl+battery json copied in 08:28:08 (the 3090 lane per P7_RESULTS.md:260-262) and committed together at e736483. The successful run's checkpoint was never preserved; the failed run's checkpoint overwrote the tag's path.
- Consequence 1: the published s1 numbers rest solely on a JSON no artifact can reproduce.
- Consequence 2 (worse): the committed log is an **unreported failed replication** — same config, same seed 1, 24k steps, censored query-blind. P7_RESULTS.md:220-221 reports s1 as "17k (cold)" success and R1f Reading 1 (P7_RESULTS.md:227-229, "Content addressing replicates across both BDH seeds") nowhere discloses that the seed-1 configuration went 1-for-2. This also contaminates Reading 2's seed-variance estimate (17k vs 36.5k; the true spread includes a ≥24k non-acquisition) and raises an unexamined confound: the failed re-run used the R5 fast path (dt ≈47ms/step), whose training-equivalence gating (P7_RESULTS.md:255-260) did not prevent a qualitatively different outcome.

**Standing caveat even for s0x:** the pre-registered H7 bar (P7_DESIGN.md:99-104) requires wrong-key leakage ≤0.10 and key-tracking ≥0.90; s0x shows leak 0.29-0.30 and all4_track 0.88 — the claim's text silently omits the co-primary components it fails or sits marginal on. The R1f table does print the leak values, so this is a framing weakness, not concealment.

Scripts: `/tmp/claude-1000/-data-repos-bdh-attention/aa599943-f07d-4f55-95a2-c725f8173e49/scratchpad/refute_cbind.py` (s0x, 77000-series) and `refute_cbind_s1.py` (s1, 78000-series). GPU used within limits (14.4GB free before run; single job).