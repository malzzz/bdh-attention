# Superseded captures

`q02_streams.pt` — the **concatenated** capture (4 documents joined along the
time axis into one 2048-token stream). Writes near the end of one document
were transported through operators belonging to the next, which the model
never applied to them. Replaced by `p9/q0x_capture.py`, which keeps every
document separate and right-censors at the document edge.

Moved here so that re-executing a committed recipe cannot silently pick up
the superseded input. Retained rather than deleted because Q-02 / Q-02b
results were computed from it and must remain reproducible as history.

`q0x_cluster_power.json` — the AFT-scaling power analysis. Retired for two
independent reasons: its null row is a tautology (`scaled_arm` at c=1.0
returns arm B bit-identical to arm A), and it was computed from the capture
that predates the `l2norm` fidelity fix and never regenerated. Replaced by
`p9/q0x_null_power.py`, whose null is two independent isotropic draws.
