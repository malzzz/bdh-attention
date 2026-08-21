# Adversarial failure ledger — Q-0x + PAR state graph

Compact enumeration of every way the currently-written inferential claims
could fail to be licensed by the design. **This is the audit target, not
the codebase.** Each item is dispatched to an independent reviewer
(`gpt-5.6-sol` at `max` effort) one class at a time, with the claim, the exact
implementing code, and the strongest known objection — and with the
standing instruction to **treat the markdown as advocacy and verify from
executable code and artifacts**.

**Severity classes**

| | meaning |
|---|---|
| **A** | invalidates a reported result |
| **B** | changes interpretation |
| **C** | changes uncertainty or required wording |
| **D** | implementation bug with no effect on reported results |
| **E** | historical / stale-document consistency |

---

## Class 1 — unit of analysis and power

**F1 · class B (A for the shallow-layer labels)**
*Claim.* "n ≥ 768 per arm *(since SUPERSEDED — that figure was derived at the withdrawn tau=512 and under the wrong starts geometry)* is powered" (`q0x_estimator_rebuild.md` §3,
`q0x_freeze_and_protocol.md` §8), and the four verdicts in
`q0x_geometry.md`.
*Code.* `p9/q0x_survival.py::n_for_margin`, `::make_sampler`,
`::validate` §5–§6; `p9/q0x_geometry.py::main` (cluster use).
*Objection.* **The power analysis and the experiment do not share a
sampling unit.** `make_sampler` draws iid units; the experiment's
defensible unit is the document (35 clusters, design effect 1.5×–3.3×).
The n = 768 calculation therefore licenses nothing about this design. The
`unresolved` labels on layers 0 and 1 may be a power artifact of the
35-cluster ceiling rather than a statement about the effect; `important`
on 28 and 57 is plausibly robust but **unverified at cluster level**.
*Required.* Re-run power under a hierarchical DGP that preserves the
observed heads × starts within-document dependence, and report the
classification rate at true ratios {1.0, 1.25, 2.0, 3.0, 9.0}.

**F2 · class C (coordinator-directed)**
*Claim.* "n = 6720 units per (layer, arm) against Q-02's 24."
*Objection.* Invites exactly the pseudoreplication reading the cluster
bootstrap exists to prevent.
*Required wording.* "**35 independent document clusters, yielding 6,720
within-document survival observations per condition.**" Applies to
`q0x_geometry.md`, `P9_REFRAME.md` §16, `idle_queue.md`, and the commit
message's standing text.

## Class 2 — estimator and censoring

**F3 · class D (believed resolved; verify)**
*Claim.* KM is correct, quantiles are refused when inestimable, RMST
refuses to extrapolate, intervals cover at nominal rate.
*Code.* `p9/q0x_survival.py::kaplan_meier` (vectorised via
`np.add.reduceat`), `::km_quantile`, `::rmst`, `::bootstrap`.
*Objection.* The `reduceat` rewrite is subtle — ties, a single distinct
time, all-censored input, and the `at_risk = n - first` identity all
depend on a stable sort. Verified equal to a naive reference on 300 random
datasets, but **not on adversarial edge cases**.

## Class 3 — algebraic reduction (load-bearing)

**F4 · class A if false**
*Claim.* `M_t = u_t v_0ᵀ`, hence `‖M_t‖/‖M_0‖` is independent of `v`;
therefore `v` need not be captured and the replay is a vector recurrence.
*Code.* `p9/q0x_capture.py` docstring; `p9/q0x_geometry.py::transport`.
*Objection.* This is the reduction that makes the enlarged experiment
feasible, so it is maximally load-bearing. **Does `v` remain a fixed
factorisable right factor under every operator actually on the path** —
`g` gating, `β` scaling, the L2 key normalisation applied at capture,
chunked vs recurrent kernels, head mixing, and the chosen definition of
"transported contribution"? A 4.3e-15 numerical check on one layer is
reassuring, not a proof.

## Class 4 — threshold sensitivity and scalar framing

**F5 · class B**
*Claim.* A scalar "geometry effect" of 1.99× / 2.00× / 3.18× / 9.04×.
*Code.* `p9/q0x_geometry.py::transport` (`thresh`), `q0x_geometry.md` §3.
*Objection.* Three of four layers change verdict across
τ ∈ {0.25, 0.50, 0.75}, and layer 1's median is **unmoved (2 → 2)** while
p90 goes **127 → 342**. The intervention changes the *shape* of the
survival distribution; there is no single characteristic lifetime to
multiply. **Reducing this to a half-life ratio was conceptually
underspecified from the start**, and the pre-registered scalar may be the
wrong estimand rather than a fragile one.

## Class 5 — state-graph support claims

**F6 · class C (coordinator-directed)**
*Claim.* "The transformer's behavioural repertoire is a **strict subset**
of BDH's."
*Code.* `p9/par_state_graph.py::build`, `::classify`;
`results/p9/par_state_graph.md`; `P9_REFRAME.md` §14; commit `313dc1e`.
*Objection.* "Repertoire" and "strict subset" are **population** claims;
the evidence is *observed support nesting over sampled trajectories*.
Worse, uncertainty is quoted at **gate** level (582 gates) when the
independent replicate is the **row/trajectory** (6 per arm) — the same
pseudoreplication error as F1, in the result currently billed as the
cleanest.
*Required wording.* "Across the observed trajectories, transformer
empirical state support is almost entirely contained within BDH support;
mixed-parity competent states occur at 0/582 transformer gates and 68–72 %
of BDH gates at all three thresholds," with uncertainty estimated at
row level.

## Class 6 — corpus sampling

**F7 · class C/B**
*Claim.* Verdicts generalise beyond the captured corpus.
*Code.* `p9/q0x_capture.py::select_docs`.
*Objection.* 35 documents is the **entire** wikitext-2-raw corpus at
≥ 512 tokens, not a sample of a larger pool — so the cluster ceiling
cannot be raised without changing corpus, and equivalence power for the
shallow layers may be **unattainable in principle here**. One corpus, one
length, one checkpoint, 4 of 64 layers chosen non-randomly.

## Class 7 — pre-registration chronology

**F8 · class E**
*Claim.* The RMST 512 → 384 amendment (§9) was filed **before** any data.
*Objection.* **Git does not show this.** The amendment and the results it
governs are in the *same* commit, `71a4411`. The ordering is only provable
from the session transcript: §9 appended `10:57:47Z`, capture launched
`10:58:44Z`, measurement `11:01:16Z` — a 57-second margin, in-session.
A reviewer auditing git alone **cannot verify the claim**, and the
protocol does not record where the evidence lives.
*Required.* Record hashes and transcript timestamps in the protocol; in
future commit the amendment before running.

## Class 8 — stale claims and orphans

**F9 · class E (confirmed live)**
Three documents still assert the now-falsified ordering `0 > 28 > {1,57}`
as a **surviving** claim: `q0x_freeze_and_protocol.md:86` (§5 "what stays
live"), `q02_counterfactual_replay.md:10`, `P9_REFRAME.md:1005`. Only
Amendment 8 records that L1 ≈ L28 and L1 sits 6× above L57. Same
audit-the-retreat pattern as the `n ≥ 300` orphans.

**F10 · class C**
`q0x_geometry.md` headline says "unresolved in the shallow ones" while the
**pre-registered secondary endpoint calls layer 0 important** (+32.8 pp at
h = 128). Reported in §4 but absent from the headline and from
`P9_REFRAME.md` §16.

**F11 · class D**
`ratio_bootstrap`'s docstring described a `paired=True` parameter that
never existed (fixed); `q0x_geometry.py` consumes one `torch.Generator`
across arms in sequence, so arm draws are order-coupled — deterministic
under seed, but not independently reproducible per arm.
