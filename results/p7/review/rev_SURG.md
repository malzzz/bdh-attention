VERDICT: SURVIVES

The claim's three legs all replicate on a different checkpoint (ckpt_bdh32d_f3_s0x.pt, the warm-extended sibling), fresh seed 424242 (disjoint from the committed 1000+K/2000/3000/11000 series), n=60, K=2 — and the missing control I added comes out exactly where the claim needs it.

Side-by-side (published: results/p7/surgery_bdh32d_f3_s0.json, s0, seed 11000, n=100; attack: s0x, seed 424242, n=60):

| condition | published EM (gold logit) | attack EM (gold logit) |
|---|---|---|
| noop | 0.95 (9.84) | 1.000 (12.95) |
| del_fact | 0.000 (−15.38) | 0.000 (−3.31) |
| del_filler (matched count) | 0.94 (9.76) | 1.000 (13.06) |
| transplant | 0.98 (8.81) | 1.000 (12.74) |
| **donor_only (NEW control)** | — | **0.000 (−2.65)** |
| keep_static_only | 0.36 (5.89) | 1.000 (12.98) |
| keep_rot_only | 0.06 (−14.59) | 0.083 (−2.70) |

Evidence:

1. **Deletion collapse replicates exactly.** Removing the probed fact's 7-token write span (p7/surgery.py:91-92, span = vpos−5..vpos+1) drives EM 1.000 → 0.000 on 60/60 episodes; deleting 7 matched filler tokens (surgery.py:94-101) leaves EM at 1.000. Gold-logit drop is smaller on s0x (−3.3 vs −15.4) — checkpoint-dependent logit scale — but the EM collapse is total on both.

2. **The added donor_only control kills my best attack.** If the filler-only donor state already produced high EM (e.g., because FILLER text leaks answers, or the probe alone suffices), the 0.98 transplant number would be vacuous. It is not: the donor state probed with no transplant scores 0.000 EM, gold logit −2.65 — statistically indistinguishable from del_fact (−3.31). Adding only the 7 fact writes (surgery.py:139-149) takes that same state from 0.000 to 1.000 (60/60). The binding demonstrably travels in the write-set, not in the donor state or the probe.

3. **Identity gate fires and is tight.** The per-episode gate (surgery.py:112-114: rebuilt-from-ledger state must match the plain forward pass) passed all 60 episodes; max identity error observed: **6.68e-6 absolute (7.18e-7 relative)** — four orders of magnitude inside the 1e-2 tolerance stated in P7_RESULTS.md:199. The ledger-rebuild machinery all conditions share is exact, so the counterfactual states are genuine arithmetic, not approximation artifacts.

Caveats (do not weaken C-SURGERY as stated, but the authors should note them):

- **The neighboring R3 channel-split bullet is checkpoint-fragile.** On s0x, keep_static_only is 1.000 vs the published 0.36 on s0 (P7_RESULTS.md:207-209): after warm extension the quasi-static channels alone carry the binding fully. The "content channels alone 0.36" figure is a property of the 24k-step s0 checkpoint, not of the trained model class. C-SURGERY itself makes no channel claim, so this is out of scope for the verdict, but R3's channel-split sentence should be flagged as s0-specific.
- The transplant is position-matched by construction (donor context has identical length T_ctx, fact writes retain original rotations; surgery.py:133-136). The claim says "portable," not "position-independent," so this is not an overreach — but the re-rotation variant mentioned in the docstring (surgery.py:8-9) was never run.

Attack script: /tmp/claude-1000/-data-repos-bdh-attention/aa599943-f07d-4f55-95a2-c725f8173e49/scratchpad/attack_surgery.py
Claim source: /data/repos/bdh-attention/P7_RESULTS.md:198-206; instrument: /data/repos/bdh-attention/p7/surgery.py; published table: /data/repos/bdh-attention/results/p7/surgery_bdh32d_f3_s0.json.