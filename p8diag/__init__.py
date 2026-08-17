"""vg3 U diagnostic instruments (task_designs.md Amendment 3 §A3.9).

  u_overfit.py    R0, the rung that gates all ladder spend: can the
                  ladder's own control model fit 512 fixed gate-cell
                  episodes at all? (optimization sanity, not a capability
                  read — it trains on the episodes it scores.)
  u_loadsweep.py  the R2/R2b mandatory re-score: a fired row licenses
                  nothing until its retained checkpoint is scored on the
                  plain load-sweep cells, because the frozen primary cell
                  is w3-degenerate (§A3.2).

Both are LOCAL instruments under `.gpu.lock`; neither touches the frozen
eval pools, the criterion, or any trainer default.
"""
