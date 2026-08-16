# 8Z replication complete — BDH beats the matched transformer, 3 seeds each

2026-08-16. Byte-level TinyStoriesV2, 30.4M params both arms (±0.14%
non-embedding), B=16 T=512, 48k steps ≈ 393M bytes, identical schedule.
Pilot pre-registered in 8z_configs.md; fleet seeds 1–2 per arm.

| seed | byte-BDH bpb | gptrope bpb | BDH advantage |
|---|---|---|---|
| 0 (pilot) | 0.5705 | 0.6129 | 6.9% |
| 1 | 0.5709 | 0.6157 | 7.3% |
| 2 | 0.5707 | 0.6111 | 6.6% |

ICL scores −0.093..−0.096 across all six runs (context use equal). Seed
spread: BDH ±0.0002 bpb, control ±0.0023 — the instrument is far tighter
than the effect, and the effect is uniform (BDH ahead at every logged
checkpoint of every pairing).

**C-i (P8_DESIGN §0) is met with the sign reversed at pilot scale, n=3**:
BDH is not "within 10%" of the transformer — it is ~7% ahead at matched
params and tokens. Standing caveats carried from the pilot record: one
shared un-tuned lr/schedule (fair-by-protocol, optimal for neither);
BDH pays ~5.9x wall-clock per step (per-FLOP the control wins; C-i is a
per-parameter-per-token claim); TinyStories is a simple corpus; the
natural-distractor binding probe (C-ii axis) remains unbuilt.

Loss curves smooth in all 6 runs — no acquisition-lottery signature on
natural text (consistent with the basin being a synthetic-task-family
property). Checkpoints on disk + mirrors.
