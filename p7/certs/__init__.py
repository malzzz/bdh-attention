"""P8 certificate harness (P8_DESIGN §0 bracket; pre_launch_obligations).

Standalone package: nothing in p7/train.py or the eval instruments imports
it. Order of operations is binding (R14): gate_mirror.py runs and its JSON
is committed BEFORE any certificate below is read as evidence.

  mirror_ext.py        multi-head / denom / delta extension of the
                       bdh-investigation mirror (fp64 reference forms)
  gate_mirror.py       R14 equivalence gate vs p7/modeling.py (both norms,
                       RoPE on, random weights + trained checkpoints)
  cert_b0_antiwrite.py T8: retrieve-then-speak erasure in unmutated B0
  cert_b1a_ff.py       B1a: multi-register flip-flop under the K1 delta rule
  test_certs.py        equivalence tests (run with the harness)

Outputs: results/p8/certs/*.json; pre-registration:
results/p8/prereg/certificates.md.
"""
