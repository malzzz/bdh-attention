# P8 pre-registration: certificate harness — mirror gate + B0/B1a certificates (package K3 — BINDING)

2026-08-16 · branch `fable-phase8` · Code: `p7/certs/{mirror_ext,
gate_mirror, cert_b0_antiwrite, cert_b1a_ff, test_certs}.py` · Outputs:
`results/p8/certs/{gate_mirror, cert_b0_antiwrite, cert_b1a_ff}.json` ·
Discharges: pre_launch_obligations restated row 3 (B0 anti-write
certificate before any 8B launch, R14 gate first). The bdh-investigation
repo was imported read-only (`sys.path`); nothing there was modified.
Append-only; amendments below the line.

## 1. Mirror equivalence gate (rev_residue R14) — PASS

The R14 requirement: certificates count only if the mirror they are built
on reproduces `p7/modeling.py`'s forward — both norms, RoPE on, stated
tolerance, output committed. The bdh-investigation README's 6e-8 is vs
the *official* repo at toy scale; the numbers below are vs OUR trainer
and are the ones the certificates inherit.

**Gate bar (frozen here): max relative logit error ≤ 1e-4 per row, and
zero argmax flips on trained checkpoints.** Measured
(`results/p8/certs/gate_mirror.json`; mirror fp64 vs p7 fp32, CPU):

| lane | what | worst max\|Δlogit\| | worst rel | argmax flips |
|---|---|---|---|---|
| A | pristine `bdh_level.BDHLevel` vs p7 stateful, nh=1/raw, L∈{1,2}, T=200, 3 seeds | 1.03e-06 | 4.8e-07 | 0 |
| B | `MirrorBDH` vs p7 stateful **and** fast, {raw, denom} × nh {1,8}, L=6, T=200, 3 seeds | 1.45e-06 | 6.4e-07 | 0 |
| C | `MirrorBDH` vs p7 stateful on TRAINED ckpts `bdh32r_f3_s0` (raw) + `bdh32d_f3_s0x` (denom), held-out K=4 episodes, T≤364 | 1.07e-04 | 2.1e-06 | 0 / 1714 positions, 0 / 6 answers |

Worst relative error anywhere: **2.1e-06**, two orders under the bar.
Lane B covers the chunk-boundary crossing of the stateful path (T=200 >
C=128) and the trainer's actual nh=8 shape; lane C is the trained-scale
gate at both norms. The pristine mirror (lane A) is itself validated vs
our trainer, so constructions inherited from bdh-investigation (C4/C6
style) carry over without re-derivation.

Equivalence tests pinned in `p7/certs/test_certs.py` (run standalone,
ALL CERT TESTS PASS): delta path with s≡0 ≡ additive path ≤ 1e-12 (raw +
denom — the identity tying the K1 extension to the gated mirror); delta
recurrence vs an independent naive re-derivation ≤ 1e-10 (read, S, s);
erase completeness/isolation/erase-mass on a hand analytic case ≤ 1e-12;
`MirrorBDH` ≡ pristine `BDHLevel` at nh=1/raw (0.0 — identical fp64 op
order); `from_p7` vs p7 stateful both norms ≤ 1e-4.

**Scope stated**: the gate covers full-pass forwards (`pos0=0`); the
mirrors carry no state-carry API, and no certificate uses one. The K1
delta rule exists only in `MirrorBDH` (fp64 token-sequential — the §A1
"reference form"); the production chunked kernel remains an open
obligation (pre_launch_obligations rows 1–2) and MUST be
equivalence-tested against `MirrorBDH._delta_read` when it lands.

## 2. B0 anti-write certificate (rev_theory T8) — PASS, with a measured boundary

**Question**: does the UNMUTATED architecture express retrieve-then-speak
erasure — the anti-write the theory licenses (ANALYSIS §4: payloads are
exactly cancelable; the eraser must look like what it erases) — strongly
enough to flip a U-style episode from old to new binding?

**Construction** (`cert_b0_antiwrite.py`; MirrorBDH nh=1/raw/RoPE-on,
L=2, d=64, n=8192, hand-set weights via the bdh-investigation
WeightBuilder; C6's two-phase structure used for erasure): at the update
token, level 1's read at addr(A) retrieves the old value; a
**value-agnostic retract family** (one rule per value, opened by the upd
marker, ReLU-gated on the *retrieved* value — the episode's content
selects which fires) asserts −g·value into the residual; level 2's
ordinary **additive** write deposits the anti-payload at the same
address; the probe's say rules are m2-conjunctive (the mark rule stamps
m2 into every level-1 output, so only level-2 state values carry it) and
therefore read the cancelled level-2 state. Constants grid-searched on
the primary cell, then frozen in the file (g=2.0, gU=0.6; gU is the
addr response to upd that gives one anti-write ≈ two binds of mass).

**Outcomes** (margin bar 0.2 = C6's; `cert_b0_antiwrite.json`):

| cell | result |
|---|---|
| 1 flip (bind D→E; bind A→B ×2; upd A→C; probe A) @g* | ansC−ansB **+0.653** — answers the NEW binding |
| 2 mass-war control: same episode, retract gain 0 | ansB−ansC **+0.364** — old wins; the flip is the anti-write's doing (the C write path is identical; only −B changes) |
| 3 value symmetry (bind A→C ×2; upd A→B) | **+0.653** (exact mirror) |
| 4 no-update | **+1.253** (retraction quiescent without upd) |
| 5 isolation (probe D) | **+0.696**, readE +2.61 (D→E untouched) |
| 6 state-space | L2-read old-payload projection +2.118 → **−0.032** = **98.5% cancellation**; new-value projection intact |
| pristine cross-check | 0.0 (same construction on bdh-investigation's own BDHLevel) |

**The measured boundary** (reported, no bar — it *is* the finding): at
fixed retract gain, margins vs old-binding mass m1=1..4 are
+1.879 / +0.653 / +0.050 / −0.274 — the anti-write cancels ≤ 2 binds and
fails at 3+. Mechanism: the retraction magnitude is bounded by the LN'd
read (the retrieved payload saturates), so a fixed-gain eraser cannot
scale with stored mass, while the store's old mass grows linearly.
Rebind chains (each update anti-writing the previous value) work to
R=2 (+1.263, +0.753) and fail at R=3 (−0.029). Gap-robust (margin
+0.653 → +0.580 over T=11 → 55; slow-pair placement, coherent band).

## 3. B1a flip-flop certificate — PASS

**Construction** (`cert_b1a_ff.py`; MirrorBDH nh=1/raw/RoPE-on with the
§1 K1 delta rule — normalized erase direction, raw write k): registers
K1..K4 on slow-pair one-hot addresses (E responds to Kᵢ only, so a RESET
token's code *is* the register address: k̂ = e_addr and the erase is
projection-exact with zero cross-register collateral); SET writes the
value, RESET drives s_t → 1 via the hand-set gate wire
w = (c1·RST − c2·common)/d and deposits the zr (<unset>) evidence;
probes answer by argmax over {ansV1..V4, ansU}.

**Outcomes** (`cert_b1a_ff.json`):

- Exhibit (re-set after reset → V2; SET×3 then RESET → unset; early SET
  never reset → V4): all-correct at L=1 (min margin +1.28) **and L=2**
  (+1.68) — T21 verified live: the shared w yields s = 1.0000 at RESET
  on *both* levels' residuals, ≤ 7e-11 elsewhere.
- Randomized battery (100 episodes, 3–4 registers, 5–9 interleaved
  commands, random probe order): **1.00 episode-all-correct**, gate
  saturation s_drive ≥ 0.999999 / s_other ≤ 5e-15.
- **s≡0 ablation (identical weights)**: 0.30 episodes, 0.712 registers;
  final-SET registers 0.960 but final-RESET registers **0.099** — the
  leak_stale mass-war signature, localized exactly where the erase
  operator is the only mechanism.
- Rider: the "cmd" gate variant (erase-before-write on every command)
  also scores 1.00 on a grammar with superseded SETs — the delta rule's
  rebind semantics, relevant to U (not just FF).
- Instruments: the O7 erase-mass probe s_t·‖k̂ᵀS_{t−1}‖ fires only at
  erase events (exhibit: 3.86 and 11.57 at the two RESETs — the second
  larger because it removes 3 SETs of mass — vs ≤ 1e-14 elsewhere),
  validating it as the B1 mechanism readout before any training run
  needs it.

As predicted in the tasking, this was markedly easier than §2: the delta
erase is a projection — **magnitude-exact at any accumulated mass** —
where the B0 anti-write is budget-bounded. The FF money cell (RESET
after mass 3) sits deliberately beyond the B0 certificate's measured
old-mass bound.

## 4. What the outcomes mean for the 8B matrix (P8_DESIGN §0/§4)

1. **B0's U_latest cell is a reachability question, not architectural.**
   The A\*-typed "fail as state mechanism" entry cannot be read as a
   class-placement test at low load: the anti-write is now
   *demonstrated* expressible in the unmutated architecture, with
   behavioral flip and 98.5% state-space cancellation. A trained B0 that
   passes U at the primary cell (K=2, R=1) falsifies nothing; a B0 that
   fails says training didn't reach a construction that exists (R-type
   reading). The §4 anti-write probe on U-trained B0/B2 checkpoints is
   now the load-bearing instrument, and this certificate is its
   **positive control**: the probe's decision rule (opposing-sign write
   detection at shared addresses) must detect the constructed −B deposit
   before its verdicts on trained checkpoints are interpreted.
2. **The load slope stays the discriminator — sharpened.** The certified
   anti-write has a *measured* budget: ≤ 2 old-mass units / chain R ≤ 2
   at fixed gain, because LN saturates the retrieved payload. A trained
   B0 with ~zero U slope through the load sweep would therefore exceed
   the fixed-gain mechanism certified here (it would need gain scaling
   with load, or Route-0 readout compilation — the §0 signature
   separation applies). The slope prediction in §4's matrix (negative
   B0, ~zero B1a) survives T8 intact; only the *level* reading changed.
3. **B1a's FF cell is certified expressible under the exact
   pre-registered rule** (normalized erase direction, raw write k — the
   T2≡O1 option-1 form, not the bench's normalized-write shortcut). A
   trained-B1a FF failure is a reachability/recipe result, never "the
   prime doesn't function in the isms" — the erasure-by-lookalike
   question of §4's headline has a constructive yes at the mechanism
   level. The certified contrast (ablation final-RESET acc 0.099 vs
   1.00) also fixes what the FF cell's leak_stale key should show if a
   trained arm's erase gate never learns to fire.
4. **Certificate scope, honestly**: constructions are single-head
   (the gate covers nh=8, the constructions use nh=1), raw norm (the §2
   default for all training arms; denom is gate-covered but no denom
   certificate exists), B1a mode only (B1b's s∈(0,2) regime untested),
   coherent-band (slow-pair) code placement — consistent with §1's T3
   conditionality: erase efficacy tracks K(Δ)/K(0), and these
   certificates live where K(Δ)/K(0) ≈ 1 by design. Fast-band erase
   efficacy is the training-arm instrument's job, not this one's.
   Hand-set Hadamard codes are not trained codes; expressibility, not
   reachability, is what is certified — in both directions.

Amendments (append-only) below this line.

---

**Amendment 1 (2026-08-16, kernel referee fix pass — F3 discharge;
commit `1478640`).** The §1 scope clause's binding obligation — the
production chunked kernel "MUST be equivalence-tested against
`MirrorBDH._delta_read` when it lands" (restated in
pre_launch_obligations and K3's open issues) — is **DISCHARGED**:
`p7/certs/test_certs.py::test_production_vs_mirror_delta` drives the
production `erase_scan` (chunked WY fast path, multi-chunk T=96/C=32 —
cross-chunk kS exercised) AND `_attend_erase` (token-sequential dual,
with the O7 erase-mass probe) against `MirrorBDH._delta_read` (fp64)
on the same keys. Keys run at **trained-key scale** (‖k‖ ~ 25–35, the
rev_ops O1 regime) per the K1-referee finding 6: the kernel's
`k/(‖k‖+1e-6)` convention is a 3.4e-8 rescale there but ~1e-6 at
random-init scale, where a spec-text mirror shows a spurious marginal
failure. Both modes, raw norm (the §2 phase default). Measured (CPU,
fp32 production vs fp64 mirror, gate ≤1e-4): b1a fast o/S
2.53e-07/2.05e-07, sequential o/S 2.13e-07/1.93e-07, erase-mass
3.09e-07; b1b 3.40e-07/2.33e-07, 2.71e-07/2.90e-07, 2.11e-07 — worst
**3.4e-07**, three orders inside the gate. ALL CERT TESTS PASS at
`1478640`. Scope: the denom post-division read is not mirror-compared
(it is the shared `out/(den+eps)` instrument amplifier per the
K1-referee finding 4); the kernel's denom-lane numerics are covered
pre-division by `test_erase_fp64_reference` at the same commit
(den/z 1.54e-07 — kernel_b1.md Amendment 1).
**Amendment (2026-08-16, K-fix pass; commit `1478640`).** The §1 scope
clause's binding obligation — *"the production chunked kernel … MUST be
equivalence-tested against `MirrorBDH._delta_read` when it lands"*
(restated in pre_launch_obligations rows 1–2 and K3's open issues;
referee finding F3) — is **DISCHARGED**:
`p7/certs/test_certs.py::test_production_vs_mirror_delta` drives the
production `erase_scan` (chunked WY fast path, fp32, multi-chunk T=96
C=32) **and** `_attend_erase` (token-sequential dual, + the O7
erase-mass probe) against `MirrorBDH._delta_read` (fp64) on the same
keys at trained-key scale (‖k‖ ~ 25–35 — the xcheck finding-6
protection against the `k/(‖k‖+1e-6)` convention term masquerading as a
marginal failure at random-init scale), both modes, raw norm (the §2
phase default). Measured worst rel (gate ≤ 1e-4): b1a fast o/S
2.53e-07 / 2.05e-07, sequential 2.13e-07 / 1.93e-07, erase-mass
3.09e-07; b1b 3.40e-07 / 2.33e-07, 2.71e-07 / 2.90e-07, 2.11e-07 —
three orders inside the bar. ALL CERT TESTS PASS at `1478640`. Note:
the kernel under test at `1478640` carries the F1 fix (host-side
realized-max observable, kernel_b1.md Amendment 1); the delta algebra
is unchanged from `92cdf16`.
