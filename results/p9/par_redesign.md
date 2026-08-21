# PAR redesign — all four candidates broken, and the useful one broke differently

**Four designers, four shortcut hunters, one synthesis. Every design was
broken.** That is the point: each designer stated a ceiling and *computed
evidence for it*, and an adversary beat three of them within minutes. Had
any gone out on its author's own audit — which is exactly what happened to
the `k_hi=8` wave — a fleet wave would have trained on a solvable task.

| design | claimed ceiling | hunter achieved | how it fell |
|---|---:|---:|---|
| PAR-XOR | 0.5 | **1.0000** | theorem true; the sentence turning it into a ceiling was false |
| PAR-S | 0.5797 | **0.9823** | product of two families it bounded *separately* |
| XPAR | 0.5 | 0.7511 | theorem's quantifier excluded the class shortcuts live in |
| PARX | 0.5982 | 0.6553 | union of correct theorems with a gap between them |

---

## 1. The unifying failure: per-class ceilings do not compose

Every design proved something true. Every attack came from **outside or
across** the proved classes.

- **PAR-XOR** — the site-blindness theorem held tightly (all 63 in-class
  members landed 0.4965–0.5028). It fell to two OR gates exploiting small
  `k`: "does any `<mark>` occur before the probe" is exactly `1/2 + 2^-k`.
- **XPAR** — the involution held with 0 violations over 24,000 coupled
  pairs. Its quantifier said "T *strictly* inside {1..n}", which excludes
  precisely where this project's shortcuts have always lived.
- **PARX** — invariants I1/I2/I3 all verified. It fell to a *hybrid*:
  read some marker bits exactly, threshold the rest. Worse, **its own
  anchor invariant handed over the attack** — pinning markers to constant
  addresses 0 and `Lc-1` gives two free bits at the cheapest addresses a
  transformer has, the terminal one being the token immediately before the
  probe.
- **PAR-S** — the theorem is correct and every number reproduced exactly.
  It fell to `R₁(352) = (count in [0,352)) × (position of last mark)` — the
  **product** of two families it bounded *separately*, at 0.9823 against a
  0.9 criterion bar. The hunter's own words: *"the mirror of a member
  already enumerated, which is verbatim the defect this design was built
  to retire."*

**Bounding family A at 0.50 and family B at 0.50 says nothing about A×B.**
That is a sharper statement of the standing rule than the rule itself, and
it generalises past parity tasks.

## 2. Why PAR-S is still the recommendation — chain, not union

PARX bounds a **union** of classes. Unions have gaps, and the attacker
walked through in one step. PAR-S bounds a **chain**: nested classes
indexed by `w` = the number of body positions the reader depends on, where
`⋃_{w≤384}` is *all readers* and `V(384) = 1.0`. **A chain has no gap to
fall into.** Reading `s` positions exactly is already inside the bound at
`w = s`, so PARX's free parameter does not exist as an escape here.

And PAR-S's "break" is a **reporting error, not a design error.** 0.5797 is
`V(288)` — a bound on readers restricted to 288 of 384 positions. The
attacking reader uses 352+, so it sits legitimately higher on the same
curve. Quoting `V(288)` as "the ceiling" is the error.

**The change itself is one line:** `pos = rng.sample(range(Lc), k)`
replaces the band draw. No vocabulary change, identical `ep_len` 390,
identical one-supervised-token lane, identical constant-output plateau
(0.5294 at k_hi=16). The defect family that broke PAR collapses to chance
under it — 0.5043 / 0.5018, against the instrument reproducing PAR's own
0.6077 as a positive control.

## 3. What replaces the launch-block number

Not a scalar. A **curve plus a necessary condition**:

| criterion | V(288) | V(352) | V(382) | min w for 0.9 | terminal tokens ignorable |
|---|---:|---:|---:|---:|---:|
| k_hi=8 | 0.5786 | 0.6956 | 0.9604 | **379** | 5 |
| k_hi=16 | 0.5797 | 0.6594 | 0.9248 | **382** | 2 |
| full sweep | 0.5351 | 0.5883 | 0.7813 | **384** | 0 |

> **A `gate_par` pass at 0.9 requires a readout depending on ≥379 (k_hi=8)
> / ≥382 (k_hi=16) of the 384 body positions.**

This cannot be silently optimistic the way `0.55` was, because it is an
**upper bound over a chain whose union is all readers**, not a maximum over
an enumerated family.

**And that distinction is a difference in kind, not degree.** PAR's
committed 0.5117 and corrected 0.6138 are *maxima over enumerated
families* — i.e. **lower** bounds on PAR's true ceiling, which no further
searching can close. PAR-S's 0.5786 is an **upper** bound over a class.
Putting them in one column invites "PAR-S is 0.036 better". PAR's true
ceiling is unknown and unknowable by that method.

## 4. The trap — and it would have passed a ceiling-only audit

**PARX at `k_hi=8` is solvable at exactly 1.0000 by a fixed-width parallel
read of 7 rank-addressed bits.** No accumulator. No held state.

That violates **none** of PARX's theorems — T3 explicitly licenses it,
since it reads every bit. An audit asking only "is the ceiling below 0.9?"
would have passed it. The task would have kept its criterion, its
curriculum and its cells, and **quietly stopped measuring the thing PAR
exists to measure** — on the exact `k_hi` 16→8 shrink axis this project is
already pulling.

Under PAR-S the answer is the parity of a count over 384 positions at every
`k`, so arity is 384 regardless of `k_hi` and no shrink converts it into a
parallel read.

PARX also presents as the safest design in the set — three named
invariants, three theorems, exact 0.5000 derivations, and an explicit claim
of structural immunity to the recorded defect. **It names the failure mode,
claims immunity, and then commits it.** A design whose hole-closing clause
opens another is the signature of this class.

## 5. What PAR-S still cannot guarantee

- **No single ceiling below 0.9 holds for all readers.** `V` reaches 1.0 at
  w=384, so the bound is **vacuous for full attention** — a transformer
  head reads all 384 positions. It is a *necessary condition*, not a
  hardness result, and says nothing about how hard depending on 379
  positions is.
- **It does not force reading to the end** — only bounds coverage. A
  passing model may ignore the final 5 (k_hi=8) or 2 (k_hi=16) body tokens.
  Stronger than the band, but not a guarantee.
- **This pass cannot certify it**, per the standing rule. The correct
  reading of any PAR-S pass is *none of the derived classes explains this
  result*.
- **Trainability is unmeasured.** No PAR-S row has been trained. A ~6000-step
  smoke at k_hi=8 should gate any wave.
- **The parity-class attractor is unchanged** — continuity, not improvement.
- **Cross-task comparability is lost.** Every `PAR_POOL_SHAS` entry is
  invalidated; none of the 24 committed PAR rows tabulates against PAR-S.

## 6. Status

**Recommendation only. Nothing is implemented and no GPU was used.**
Amendments are the coordinator's; `P8_DESIGN.md` is frozen and append-only.
The prereg sketch — the law, the `V(w)` table as the launch statement, and
three regression tests putting exchangeability in code rather than prose —
is in the workflow output.
