# Conventions for agents working in this repo

- **GPU**: ALL CUDA work on this box — training, benches, tests, even
  seconds-long probes — goes through the serialization lock:
  `flock -w 7200 /data/alchemical-rabbit/bdh-attention/.gpu.lock -c '<cmd>'`.
  One GPU process at a time. Timing-sensitive test assertions
  (e.g. `p7/test_gates.py::test_speed_smoke`) go red under co-residency,
  and a device-side assert kills only its own context but corrupts any
  co-resident benchmark. `.gpu.lock` is an empty flock target; this file
  is its documentation.
- **Git**: wrap `git add`/`commit` in
  `flock -w 600 /data/alchemical-rabbit/bdh-attention/.git.lock -c '<cmd>'`; commit
  with explicit paths only (never `-A`/`.`); do not push unless the
  session coordinator does it.
- **Frozen**: never modify `results/p7/` (Phase-7 artifacts) or
  `P8_DESIGN.md` (pre-registration; amendments are append-only and go
  through the coordinator). Pre-registration notes go in
  `results/p8/prereg/`.
- **Checkpoints** (`*.pt`) are disk-only artifacts — never committed;
  `p8ops/mirror.sh all` is their backup path.
- **Python**: `/data/alchemical-rabbit/bdh-poc/.venv/bin/python` with
  `PYTHONPATH=/data/alchemical-rabbit/bdh-attention`. After changing anything the
  trainer imports, run `p7/test_harness.py` (must end
  `ALL HARNESS TESTS PASS`).
- Fleet/cloud conventions: `p8ops/README.md` and
  `results/p8/prereg/fleet_ops.md`.
- **Staging**: before `git add`, check `git status` for unexpected
  modified paths — explicit-path staging still sweeps up another agent's
  in-flight edits to a file you both touch.
