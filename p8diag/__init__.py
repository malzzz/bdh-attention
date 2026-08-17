"""vg3 U diagnostic instruments (task_designs.md Amendment 3 §A3.9).

  u_overfit.py    R0, the rung that gates all ladder spend: can the
                  ladder's own control model fit 512 fixed gate-cell
                  episodes at all? (optimization sanity, not a capability
                  read — it trains on the episodes it scores.)
  u_loadsweep.py  the R2/R2b mandatory re-score: a fired row licenses
                  nothing until its retained checkpoint is scored on the
                  plain load-sweep cells, because the frozen primary cell
                  is w3-degenerate (§A3.2).
  u_decompose.py  the basin decomposition (§A3C.3(c)): which readout
                  family member each emission is consistent with, over
                  the primary cell AND the load sweep. DESCRIPTIVE AND
                  DECISION-FREE — no bar, no verdict, and no branch of
                  the reading order takes input from it.

All three are LOCAL instruments under `.gpu.lock`; none touches the
frozen eval pools, the criterion, or any trainer default. The first two
adjudicate (R0 halts the wave; R2 classifies L0/L1/L2); the third never
does, and its test asserts that it cannot.
"""
