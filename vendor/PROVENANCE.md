# Vendored: NVIDIA-NeMo/Emerging-Optimizers

- Source: https://github.com/NVIDIA-NeMo/Emerging-Optimizers
- Pinned commit: `83537ba67cb4c998251567f78a534776fecb1965` (branch
  `main`; copied 2026-08-28 from the identical vendored tree in the
  sibling detour repo `/data/alchemical-rabbit/bdh-optimizers/vendor/`,
  where it was cloned, pinned, and import-tested on 2026-08-26)
- License: Apache-2.0 (upstream `LICENSE`)

**FROZEN.** Never edit anything under `Emerging-Optimizers/`. Consumed
via PYTHONPATH/sys.path — nothing is pip-installed into the bdh-poc
venv beyond its one declared missing runtime dep `absl-py==2.5.0`
(installed 2026-08-26, recorded in bdh-optimizers NOTEBOOK entry 001).

Provenance chain: the optimizer-detour battery
(bdh-optimizers `NOTEBOOK.md` entries 000–009) validated this exact
pinned tree — bit-exact equivalence obligations against
`p7/optim_heads.py`'s MuonBdh/SOAPHeads, harness green, and the
4/4-vs-1/4-vs-0/4 battery verdict (entry 008) that motivated the
adoption recorded in this repo's P10_NOTEBOOK entry 023.
