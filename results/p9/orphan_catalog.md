# Orphan catalog — claims withdrawn in one document, still asserted in another

Two independent passes, low overlap. Neither is a superset of the other.
Manual pass (Claude, grep-driven, 2026-08-21) found 6. Corpus pass
(gemini-3.7-flash, full 969 KB corpus in one context, prompt_tokens=351,235)
found 8, of which 7 verified and 4 were new. The L6 closure then found
O11/O12/O14 during its own positive controls, and sweeping those turned up
O13/O15/O16. Running union is 19, and it has not converged. O17 was found by
RE-DERIVING a surviving headline claim rather than by any sweep.

| # | source | file:line | live text | retracted by |
|---|---|---|---|---|
| O1 | both | `results/p9/q0x_geometry.md:1` | TITLE: "IMPORTANT in the deep layers, and Q-02 got the layer profile backwards" | PHASE9_CLOSE.md:66 |
| O2 | manual | `results/p9/q0x_geometry.md:22` | "important in the deep layers … the endpoints DISAGREE" | PHASE9_CLOSE.md:66 |
| O3 | manual | `results/p9/semantic_ledger.md:263` | "k_hi = 16 **passes** its gate (0.5410 < 0.55) … certified design" | PHASE9_CLOSE.md:93-95 (wrong gate; 0.7061) |
| O4 | both | `results/p9/idle_queue.md:139` | "Outcome: (c) partial contributor, with a strong depth gradient" | PHASE9_CLOSE.md:32 |
| O5 | manual | `P9_REFRAME.md:1194,1265` | "depth gradient — not the dominant term shallow, clearly important deep" | PHASE9_CLOSE.md:32-44 |
| O6 | manual | `q0x_geometry.md:38`, `q0x_gamma.md:83`, `q0x_freeze_and_protocol.md:393` | coverage "~91–95 %" | measured 90.667–94.667, ALL below nominal |
| O7 | gemini | `P9_REFRAME.md:896` | "short and remarkably uniform — 1.3 to 12.7" | PHASE9_CLOSE.md:120 |
| O8 | gemini | `results/p9/pc1_falsification_brief.md:124` | "Q-02 … (the decisive arm)" | PHASE9_CLOSE.md:112 (Q-02 withdrawn in full) |
| O9 | gemini | `results/p9/e0c_alignment_causal.md:68` | table row "5.4× / 10.1× / 5.8×" | PHASE9_CLOSE.md:118 |
| O10 | gemini | `results/p9/q0x_geometry.md:171` | "exactly **35 documents** ≥ 512 tokens; that is the whole corpus" | PHASE9_CLOSE.md:158 ("37 docs / 35 articles") — needs adjudication |
| O11 | L6 closure | `results/p9/q02b_order_and_instability.md:1` | TITLE: "order sensitivity is NOT established" | failure_ledger_adjudicated.md:217 — REVERSED, q02b's null underpowered at n=48 |
| O12 | L6 closure | `results/p9/pc1_falsification_brief.md:142` | "Ratios **5.4×, 10.1×, 5.8×**" | PHASE9_CLOSE.md:118 |
| O13 | manual | `results/p9/pc1_falsification_brief.md:111` | null CI "[0.47, 2.55]" | withdrawn τ=512 value; live τ=384 is [0.51, 2.29] |
| O14 | L6 closure | `results/p9/e0c_alignment_causal.md:6` | "a 5.4×, 10.1× and 5.8×" in the doc's own summary | PHASE9_CLOSE.md:118 |
| O15 | manual sweep | `q02_counterfactual_replay.md:12,18`, `idle_queue.md:152`, `P9_REFRAME.md:1109` | null CI "[0.47, 2.55]" | same stale-τ defect as O13 |
| O16 | manual sweep | `results/p9/q0x_freeze_and_protocol.md:175` | null interval "[0.47, 2.55]" | same; PRE-REGISTRATION — Amendment 10, append-only |
| O17 | re-verification | `PHASE9_CLOSE.md:105`, `P9_REFRAME.md:890`, `e0a_key_alignment.md:145`, `q02b:123`, `q0x_freeze_and_protocol.md:90`, `e0_provenance.md:64` | "β = 1.0 in 33 of 48 layers, 0.895 % of head-steps" | welds the >0.99 FRACTION to the =1.0 CLAIM (10.2× overstatement); full frame is 39/48 at 0.0869 % — `q0x_annihilation.md` |
| O18 | L5 sweep | `q0x_geometry.md:81`, `idle_queue.md:146` | L57 isotropic CI "[8.06, 10.26]" | artifact says **[8.02, 10.41]**; geometry.md quotes the CORRECT value at line 12 and the unbacked one at 81 |
| O19 | L5 sweep | `q0x_geometry.md:105-113` | the six-row cross-layer comparison table with CIs | **no committed artifact or script produces it** — the [8.04, 10.15] class, still open |

**Not fixable in place:** `q0x_freeze_and_protocol.md` is the Phase-9 pre-registration.
E5 was already violated by editing it in place at `81e5cf1`. Its share of O6 takes an
append-only amendment, not a string replacement.

## Instrument note

gemini-3.7-flash scored **2/6 against a frozen answer key, with 1 fabricated cite** —
a FAIL against the pre-registered bar, which is recorded as such. But the bar assumed
the manual list was the population. It was a sample: the manual method could only
search for withdrawals its author remembered, and Gemini found four it had forgotten.
Neither pass has adequate recall. That argues for a mechanical corpus-closure rule in
`q0x_lint` L6 over any model-based sweep, with model passes as candidate generators.
