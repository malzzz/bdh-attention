# Phase-8 ops incidents

Short, factual records of process failures and environment anomalies that
affect how a measurement should be read. Kept because "the number is wrong
and nobody knows why" is the expensive failure; "the number is wrong and
here is the timestamped reason" is a footnote.

---

## 2026-08-17 05:30Z — unlocked GPU run (vg3-specs agent), self-reported

**What happened.** While probing for the anchor-bench command, the
vg3-specs package ran `python results/p8/bench/bench_delta_v2.py --help`
expecting an argparse dump. That script has no argparse: it executed the
full benchmark on the local 4090 for ~58 s **without `.gpu.lock`**, a
direct CLAUDE.md violation. The agent reported it immediately, unprompted,
and refused to file the numbers it produced.

**The numbers, and why they are not a record.** baseline 50.4 ms /
delta-orig 128.3 ms against the committed anchors 46.4 / 118.7 — +8.6% and
+8.1% on the same box and wheel. That is the co-residency signature. They
are **not** an anchor measurement and must never be copied into
`results/p8/bench/`.

**Contamination scope (checked, not assumed).** `p7/test_harness.py` does
not call `p7/test_gates.py::test_speed_smoke`; the timing assertion runs
only when `test_gates.py` is invoked as `__main__`. No agent invoked it in
that window. Every other measurement taken between 05:00–06:00Z was
correctness (EM, sha256, stream identity), which co-residency does not
move. **No committed number requires re-taking.**

**Standing environment note.** An unrelated repo (`qwen38-qua-moe`) has had
a process resident on this 4090 since ~02:00Z on 2026-08-17. Our
`.gpu.lock` governs this repo's agents only, so the local box has NOT been
a clean timing environment overnight. Consequence adopted: the F6 anchor
bench runs on a fresh cloud instance, not locally, and no local timing
measurement is filed without re-checking residency first.

**Corrective actions.** (1) The anchor bench moved out of the fleet
manifest — LPT sorts by `-est_minutes`, so a 6-minute row at spec index 0
is scheduled *last*; it now runs as an explicit pre-worker step on a fresh
instance. (2) `p8ops/anchor_bench.py` created with a drift test, because
`vast_setup.sh` rsyncs with `--exclude 'results/'` and the original bench
script is therefore never present on a pod — a manifest row invoking it
would have failed instantly.

**Handling assessment.** Correct throughout: immediate disclosure, numbers
disowned by the agent that produced them, no further GPU work taken. The
convention did its job the moment it was noticed; the reporting is the part
that made it cheap.

---

## 2026-08-17 — R0 returned a FALSE HALT that would have stopped the U wave

**What happened.** `p8diag/u_overfit.py`, the pre-registered R0 rung that
gates *all* U ladder spend (§A3.7 R0: "No other row is read until this
rung is green"), returned **HALT** on its first execution: train-set EM
0.0000 against a bar of 0.99. Under the filed reading that means "an
optimization defect in the aligned single-token lane makes every lever
reading uninterpretable" — a claim about the trainer, and grounds to
cancel five cloud rows.

**Why it was not believed.** The trajectory was arithmetically
impossible: loss fell smoothly to **exactly 0.0** while EM stayed at
**0.0**. A loss of zero at the supervised positions means the model
assigns ~1.0 probability to the supervised target, so EM at that position
must be 1.0. Both cannot describe the same slot.

**The defect.** A U row ends `[..., answer, terminator]`. `to_tensors`
supervised the answer correctly (x-position `L-3`, since `m[j] =
mask[j+1]`), but set `last = L-2` and `gold = ids[-1]` — the slot that
predicts the **terminator**, which carries no supervision at all. So the
scorer graded a token the model was never trained on. Measured directly
before any fix: masked positions equal to `last` on **0 of 512 rows**,
while `y[last] == gold` on 512/512 (the scorer was internally consistent
and consistently wrong).

**Fix.** The scored slot is now DERIVED from the mask rather than assumed
(`sup_j` = the single index with `mask[j+1]`, `gold = ids[sup_j+1]`),
with two asserts that fail loudly rather than reporting an
uninterpretable EM: the scored slot must be supervised, and gold must be
the supervised target. Regression test:
`p8diag/test_u_drift.py::test_r0_scores_the_supervised_slot`.

**Outcome.** Re-run at the identical registered protocol (`registered:1`,
`off_protocol: []`): **R0 = GREEN, train EM 1.0000**, loss 0.0. The
control fits the aligned single-token lane perfectly; there is no
optimization defect. The U ladder is cleared to launch.

**Why this is the second off-by-one of the same class this session.** The
C-ii probe's frozen §3.1 metric formula was also off by one at the span
boundary (caught by its verifier; the implementation was right and the
prose wrong). Both were found only because someone checked a scorer
against the thing it scores. Standing lesson for any new gate
instrument: **assert that the scored position is the supervised
position** — it is one line, and it is the difference between a gate and
a coin flip.

---

## 2026-08-16 — checkpoint lost to teardown (8zf_gpt_s2)

**What happened.** Run `8zf_gpt_s2` completed on a cloud pod
(val_bpb 0.61112, recorded in its jsonl) but `ckpt_8zf_gpt_s2.pt` was never
rsynced off the instance before it was destroyed. The mirrors are intact
and never held it — `mirror.sh` can only back up what was pulled to local
disk, so a mirror pass reports green while the artifact is already gone.

**Cost.** The C-ii binding probe ran with an n=2 control arm instead of
n=3 (`results/p8/cii_probe_pilot.md`). The pre-registered 5v5 confirmatory
(`p8ops/specs/cii_confirmatory.json`) includes `8zf_gpt_s2b` to replace it.

**Root cause.** `vast_setup.sh` had no fetch path at all, and `destroy`
had no precondition — so the only thing standing between a completed
checkpoint and permanent loss was an operator remembering to rsync.

**Corrective action.** A `fetch <label>` subcommand plus a `destroy`
refusal unless that label has been fetched (`--force` to override).
