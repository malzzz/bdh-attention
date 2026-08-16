# T1 task-generator package — decisions where the prereg was silent (DRAFT for T3 to bind)

2026-08-16 · Package T1 (U/FF/PAR generators) · Code: `p7/data_tasks.py`,
`p7/data.py` (extension point), `p7/test_tasks.py`, branch `fable-phase8`.
**Status: NOT yet binding — the T3 package binds these into the prereg;
this file records what T1 implemented so T3 has one place to accept or
amend.** The full statements live in the `p7/data_tasks.py` module
docstring (D1–D11); this is the index plus the measured self-test facts.

## Decisions (D1–D11, stated in the module docstring)

1. **D1 — rebind surface form**: rebinds reuse the exact bind template
   ("the word for K is V .") — no lexical update cue; the erase decision
   in delta arms must be content-based (erasure-by-lookalike), and
   bind/rebind stay surface-symmetric for the R2 decorrelation cells.
2. **D2 — U probe coin**: rebound key w.p. 1/2, else uniform over
   distractors (`probe_kind` latest/retain = the T4 endpoint split).
3. **D3 — length constancy mechanism**: fixed token target
   U_TARGET=FF_TARGET=300; probe-side final gap drawn with the P7
   stage-8 rule identically across cells; interior gaps budget-filled.
   NO length-rejection resampling exists (R13's conditioning bias removed
   by construction); long-tail episodes exceed the target identically
   across R up to a few tokens of truncation asymmetry (measured in
   `test_tasks.py::test_u_lengths`: |Δmean| < 12 tokens between K=2,R=1
   and K=4,R=4).
4. **D4 — held-out draw**: values drawn from each key's
   held_out-filtered candidate list directly (train: none held out,
   eval: all held out) instead of P7's episode-level rejection loop —
   exact exclusion, zero resampling; all values distinct within episode.
5. **D5 — no U/FF curriculum**: U/FF geometry fixed at the hardest stage
   (gap_hi=8, long_tail=True); the F3 set_stage curriculum applies to the
   REC component of the mixture only.
6. **D6 — U training distribution**: K ~ F3_K_WEIGHTS {2,3,4},
   R ~ uniform{1..4}, straddle rate 0.15 (structure in-distribution for
   the T5 eval cell). Eval cells fix (K, R); primary cell K=2, R=1 (R5).
7. **D7 — straddle mechanics**: first distractor's fact once before the
   first rebind, restated (same pairing) after the last rebind; straddle
   retain-probes probe the straddled key; straddle eval cells use
   force_post=None (realized `post_writes` metadata splits the cell).
8. **D8 — FF semantics**: first command per register is SET k v; later
   commands 50/50 SET-fresh-nonce / RESET; command surface
   "`<set>` k v ." / "`<reset>` k ."; probe reuses P7 probe templates;
   answer = current value nonce or "`<unset>`" if last command was
   RESET. Held-out discipline binds every SET pairing (RESET carries no
   pairing). Train R ~ uniform{3..6}, per-register commands ~
   uniform{1..3}; eval R explicit, ≤ 12 (register-count sweep past
   n_head=8 is the T10 discriminating axis).
9. **D9 — PAR geometry**: body fixed at 384 tokens (192 content + 192
   `<ref>` in the unary variant); k ~ uniform{0..k_hi} at train (k=0
   legal, parity even); last marker's content position uniform over the
   fixed band [Lc−96, Lc−1] independent of k; other k−1 markers uniform
   below it; markers overwrite filler tokens; probe "parity ? answer :",
   answer "even"/"odd". Decorrelation self-test (pre-registered in the
   task spec) passes: |corr(k, last_marker_pos)| < 0.1 over 2000
   episodes, length exactly constant.
10. **D10 — PAR stream mix**: PAR rows 0.75 / LM rows 0.25,
    episode-aligned rows only.
11. **D11 — mixture accounting**: proportions are per-episode-draw (the
    P7 recall_frac convention): REC .375 / U .1875 / FF .1875 / LM .25;
    `MixedStreamer.counts` exposes realized draws; U rows queue during
    packed refills and emit as aligned batches whenever B accumulate, so
    realized proportions equal draw fractions exactly.

## Vocabulary

**VocabV3.1** = V3 + append-only tokens, order frozen:
`<set> <reset> <unset> <mark> <ref> parity even odd` (V3.size 573 →
V3.1 size 581). Ids 0..V3.size−1 identical to V3 (prefix-compatible
embeddings; REC/LM episodes encode byte-identically under either vocab —
asserted in tests). All Phase-8 mixture arms train with
vocab_size = V31.size; no cross-vocab number is quoted vs P7 (R24).

## Verified invariants (test_tasks.py, this commit)

- REC under default flags is **byte-identical** to the pre-refactor
  streamer: sha256 golden over 40 (B=8, T=512) batches, recipes f1 and
  f3, recorded pre-edit at f6d5362 and asserted post-edit.
- Single-probe invariant: every U/FF training row carries exactly one
  supervised token (R3).
- Held-out property tests over every pairing class (current, superseded,
  distractor, FF SET — R6).
- force_post=True ⇒ post_writes ≥ 1; False ⇒ 0; default eval cell
  realizes ≥ 1/3 post-final-write episodes (R2).
- PAR k reconstruction from tokens, parity answers, band property,
  unary-ref structure (T22).

Amendments (append-only) below this line.

---
**2026-08-16 (PR4).** Superseded as draft by
`results/p8/prereg/task_designs.md` §2 (T3, commit `a2178c9`), which
adopted D1–D11 verbatim and is the binding record — the status header
above is stale; task_designs.md governs. D7 was subsequently amended
(D7′: K=2 straddle forced post-restate write, finding SH-U2) by the
task_designs.md fix-pass amendment of this date.
