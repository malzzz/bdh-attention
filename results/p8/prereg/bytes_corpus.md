# Pre-registration: 8Z byte corpus, loader, and ICL-score eval

**Scope**: the corpus/loader half of Track 8Z (P8_DESIGN §3, §A1 "8Z
prerequisite"; perf_review item 7). Committed before any 8Z run launches.
Code: `p8ops/prep_corpus.py` (build), `p7/data_bytes.py` (loader),
`p7/test_bytes.py` (validation). Corpus artifacts live outside the repo at
`/data/corpora/tinystories/` and are pinned by sha256 in its `meta.json`.

## 1. Corpus construction (frozen)

- **Source**: HF dataset `roneneldan/TinyStories`, files
  `TinyStoriesV2-GPT4-train.txt` / `TinyStoriesV2-GPT4-valid.txt`
  (GPT-4-only V2 data; repo revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
  at download, 2026-08-16). Source sha256:
  train `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443`,
  valid `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`.
- **Delimiter rule**: every literal `<|endoftext|>` (13 bytes) is replaced
  by the single byte **0x00**; every other source byte is kept verbatim
  (UTF-8 left as raw bytes); the sources are asserted 0x00-free before
  replacement, so byte 0 is exclusively the document separator.
  Surrounding newlines are ordinary corpus bytes and are retained.
- **Split**: train = the train file, val = the valid file — the natural
  upstream split, contiguous, no leakage by construction. No shuffling,
  no resplitting, no filtering.
- **Result** (meta.json, binding): train.bin 2,195,140,774 bytes,
  2,717,699 separators + 1 trailing un-terminated doc (the upstream train
  file ends mid-sentence; recorded, immaterial at 1 of 2,717,700 docs);
  val.bin 22,171,041 bytes, 27,630 separators + 1 trailing doc.
  Separator density (train) 2,717,699 / 2,195,140,774 = **1.238e-3**
  (mean doc ≈ 808 bytes). Bin sha256 in meta.json.
- **Vocab**: 256 (all byte values; model IDs = byte values).

## 2. Training-stream sampling distribution (frozen)

- Window starts are drawn **uniformly over {0, …, N−T−1}** (N = train
  bytes, T = block), i.i.d. across batch rows and steps, sampled **with
  replacement** — no epoch bookkeeping, no curriculum (`set_stage` is a
  no-op). RNG: NumPy PCG64 (`np.random.default_rng(seed)`), seed taken by
  the `ByteStreamer` constructor; the run's seed policy is stated by the
  8Z wiring pre-registration, not here.
- Each draw yields **T+1 bytes** [s, s+T+1); x = w[:T], y = w[1:], so
  y[t] is the byte after x[t] (train.py's shifting convention).
- **Doc-boundary rule**: windows MAY cross 0x00 separators; the separator
  is an ordinary visible token — no attention reset, no loss masking at
  boundaries. Measured at T=512: ~64% of windows contain ≥1 boundary
  (consistent with near-regular ~808-byte doc spacing, 513/808 ≈ 0.63).
- **Mask semantics (LM-on-everything)**: m ≡ 1 over all T target
  positions — because windows carry T+1 bytes, every target position has
  a real target and none is dropped; under train.py's
  `(ce·m).sum()/m.sum()` this equals plain mean CE (asserted in
  `test_bytes.py`, alongside shape/dtype/contiguity equality with
  `p7.data.Streamer`'s contract).

## 3. Val protocol (frozen)

- `val_iter(B, T)` yields **sequential non-overlapping** windows: window
  j has inputs = val bytes [jT, (j+1)T) and targets = val bytes
  [jT+1, (j+1)T+1); n_win = ⌊(N_val−1)/T⌋. Inputs are disjoint and tile
  the file; every val byte except byte 0 and the tail fragment is scored
  **exactly once**. At T=512: 43,302 windows, 22,170,624 target bytes,
  416 tail bytes dropped; at T=1024: 21,651 windows, the same 22,170,624
  targets and 416-byte tail. Deterministic; full sweep, no subsampling.
- **bits/byte** = (Σ ce·m / Σ m) / ln 2 over the full sweep, fp32
  accumulation. This is the C-i endpoint's measurement form; the
  matched-tokens comparison points are set by the 8Z wiring prereg.

## 4. ICL score (exact bins, frozen)

P8_DESIGN §3's induction-emergence readout ("loss at token ~500 minus
~50"), made exact:

- **Early bin**: target positions **40–103 inclusive**; **late bin**:
  target positions **448–511 inclusive** (0-indexed into the length-T
  target vector; position t scores the prediction of window byte t+1).
  Both bins 64 wide. Early starts at 40 to sit past the near-zero-context
  ramp; late ends at the window edge.
- **ICL score = mean CE(late bin) − mean CE(early bin)**, in nats (bits
  = /ln 2 alongside), computed over ALL windows of the §3 val sweep.
  Negative = long-context advantage (induction/ICL); ~0 at init (random
  model measured −0.005 nats, smoke record §6).
- Bins are **absolute positions**, unchanged whichever T ∈ {512, 1024}
  the 8Z pilot freezes (requires T ≥ 512); scores at different T are
  reported with their T and only same-T scores are compared.

## 5. Token accounting

tokens/step = B·T (all T positions carry loss). Corpus = 2,195,140,774
train bytes. Expected epochs at the 8Z candidate geometries (pilot
freezes one B and one T for all arms; caps as pre-registered per claim):

| B | T | tokens/step | 24k steps | epochs | 48k steps | epochs |
|---|---|---|---|---|---|---|
| 16 | 512 | 8,192 | 196.6M | 0.090 | 393.2M | 0.179 |
| 24 | 512 | 12,288 | 294.9M | 0.134 | 589.8M | 0.269 |
| 32 | 512 | 16,384 | 393.2M | 0.179 | 786.4M | 0.358 |
| 16 | 1024 | 16,384 | 393.2M | 0.179 | 786.4M | 0.358 |
| 24 | 1024 | 24,576 | 589.8M | 0.269 | 1,179.6M | 0.537 |
| 32 | 1024 | 32,768 | 786.4M | 0.358 | 1,572.9M | 0.717 |

Every 8Z budget is **sub-epoch**: with-replacement uniform sampling at
the largest geometry/cap still leaves e^(−0.717) ≈ 49% of train bytes
never seen, so repeated-data effects are negligible and no epoch
boundary logic exists to tune.

## 6. Validation record

- `p7/test_bytes.py` (2026-08-16, all green): seeded determinism; window
  bounds ⊂ [0, N); val windows disjoint/non-overlapping/deterministic
  with exact tiling; Streamer-contract match (shapes, dtypes, y-shift,
  all-ones mask, contiguity for train.py's `.view(-1)`, masked-loss ≡
  mean-CE); real-corpus 0x00 exact count on val + sampled train density
  1.27e-3 vs meta 1.24e-3, 413/640 windows crossing a boundary.
- `p8ops/prep_corpus.py` replacement pass unit-tested exact against a
  reference `bytes.replace` at chunk sizes {1, 2, 7, 13, 14, 64, 1M}
  (delimiter-straddling boundaries included); build idempotent (re-run
  skips on matching sha256 + sizes); harness `p7/test_harness.py` green
  after landing (no trainer-imported file was modified).
- GPU smoke (not a run; local 4090, lock held): ByteStreamer → BDH
  mult-32 raw vocab-256 through the exact train.py loss path, 60 steps:
  8.25 → 3.54 bits/byte; val_iter + ICL bins execute (init ICL −0.005
  nats). Records the plumbing works end-to-end before 8Z wiring.

**Out of scope, goes with the 8Z wiring prereg**: trainer flag plumbing
(`--data bytes`), B/T pilot freeze, caps and matched-token points, the
natural-distractor recall probe, gate replacements for byte runs.
