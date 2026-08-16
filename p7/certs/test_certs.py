"""Certificate-harness equivalence tests (repo discipline: every math
change gets an equivalence test). Standalone; nothing here is imported by
the trainer. Run: PYTHONPATH=/data/repos/bdh-attention python p7/certs/test_certs.py
"""

import sys

import torch

sys.path.insert(0, "/data/repos/bdh-attention")
sys.path.insert(0, "/data/repos/bdh-investigation/constructions")  # READ-ONLY

from p7.modeling import BDH, BDHConfig                      # noqa: E402
from p7.certs.mirror_ext import MirrorBDH, from_p7          # noqa: E402


def _rand_mirror(seed, nh, norm, delta=None, n_layer=2, d=32, mult=16):
    torch.manual_seed(seed)
    n = mult * d // nh
    E = torch.randn(nh, d, n, dtype=torch.float64) * 0.02
    Ev = torch.randn(nh, d, n, dtype=torch.float64) * 0.02
    Dc = torch.randn(nh * n, d, dtype=torch.float64) * 0.02
    return MirrorBDH(E, Ev, Dc, n_layer=n_layer, norm=norm, rope=True,
                     delta=delta), d


def test_delta_s0_reduction():
    """K1 delta with s ≡ 0 must equal the additive architecture exactly
    (the identity that ties the delta path to the gated mirror)."""
    for norm in ("raw", "denom"):
        for nh in (1, 4):
            m0, d = _rand_mirror(7, nh, norm)
            md, _ = _rand_mirror(7, nh, norm, delta={"s_override": 0.0})
            h = torch.randn(40, d, dtype=torch.float64)
            a = m0.forward(h)
            b = md.forward(h)
            err = (a - b).abs().max().item()
            assert err < 1e-12, f"s=0 reduction {norm} nh={nh}: {err:.3e}"
    print("delta s=0 reduction OK (raw+denom, nh 1/4, <=1e-12)")


def test_delta_vs_naive():
    """MirrorBDH's delta read vs an independent naive recurrence."""
    torch.manual_seed(11)
    nh, T, n, d = 2, 24, 16, 8
    QR = torch.randn(nh, T, n, dtype=torch.float64)
    x = torch.randn(T, d, dtype=torch.float64)
    w = torch.randn(nh, d, dtype=torch.float64)
    m, _ = _rand_mirror(0, nh, "raw", delta={"w": w, "mode": "b1a"},
                        d=d, mult=4)
    read, dtr = m._delta_read(QR, x)
    # naive re-derivation, one head/token at a time
    s_ref = torch.sigmoid(w @ x.t())                        # (nh, T)
    for h in range(nh):
        S = torch.zeros(n, d, dtype=torch.float64)
        for t in range(T):
            k = QR[h, t]
            o = S.t() @ k
            assert (o - read[h, t]).abs().max() < 1e-12, "read mismatch"
            kn = k.norm()
            if kn > 0:
                khat = k / kn
                S = S - s_ref[h, t] * torch.outer(khat, S.t() @ khat)
            S = S + torch.outer(k, x[t])
        assert (S - dtr["S_final"][h]).abs().max() < 1e-10, "S mismatch"
    assert (dtr["s"] - s_ref).abs().max() < 1e-14, "s mismatch"
    print("delta vs naive recurrence OK (read/S/s <=1e-10)")


def test_erase_completeness_and_isolation():
    """s=1 erase along k̂ removes the stored component at that address
    exactly and leaves an orthogonal address untouched."""
    n, d = 8, 4
    k1 = torch.zeros(n, dtype=torch.float64); k1[0] = 3.0
    k2 = torch.zeros(n, dtype=torch.float64); k2[3] = 2.0
    v1 = torch.tensor([1., 2., 3., 4.], dtype=torch.float64)
    v2 = torch.tensor([-1., 0., 1., 0.], dtype=torch.float64)
    QR = torch.stack([k1, k2, k1]).unsqueeze(0)             # write,write,erase
    x = torch.stack([v1, v2, torch.zeros(d, dtype=torch.float64)])
    m, _ = _rand_mirror(0, 1, "raw", delta={"s_override":
                                            torch.tensor([0., 0., 1.])},
                        d=d, mult=8)
    read, dtr = m._delta_read(QR, x)
    S = dtr["S_final"][0]
    # address 0: old k1⊗v1 erased, only the t=2 write (k1⊗0 = 0) remains
    assert S[0].abs().max() < 1e-12, "erase incomplete at target address"
    # address 3: k2⊗v2 untouched (orthogonal to erase direction)
    assert (S[3] - 2.0 * v2).abs().max() < 1e-12, "collateral erase"
    # erase-mass probe fired exactly at t=2: s*||k̂ᵀS|| = ||3·v1|| pre-erase
    em = dtr["erase_mass"][0]
    assert em[0] == 0 and em[1] == 0
    assert abs(em[2] - 3.0 * v1.norm()) < 1e-12, "erase-mass probe wrong"
    print("erase completeness + isolation + erase-mass probe OK")


def test_mirror_vs_pristine():
    """MirrorBDH at nh=1/raw ≡ the pristine bdh-investigation BDHLevel."""
    from bdh_level import BDHLevel
    torch.manual_seed(3)
    d, n = 32, 512
    E = torch.randn(d, n, dtype=torch.float64) * 0.02
    Ev = torch.randn(d, n, dtype=torch.float64) * 0.02
    Dc = torch.randn(n, d, dtype=torch.float64) * 0.02
    h = torch.randn(30, d, dtype=torch.float64)
    a = BDHLevel(E, Ev, Dc, n_layer=2, rope=True).forward(h)
    b = MirrorBDH(E.unsqueeze(0), Ev.unsqueeze(0), Dc, n_layer=2,
                  norm="raw", rope=True).forward(h)
    err = (a - b).abs().max().item()
    assert err < 1e-12, f"pristine mismatch: {err:.3e}"
    print(f"MirrorBDH == pristine BDHLevel OK ({err:.1e})")


def test_p7_random_weights():
    """from_p7 mirror vs p7 stateful forward, both norms (fast re-check of
    the gate at reduced size; the committed gate JSON is the record)."""
    for norm in ("raw", "denom"):
        torch.manual_seed(5)
        cfg = BDHConfig(n_layer=3, n_embd=32, n_head=4,
                        mlp_internal_dim_multiplier=16, vocab_size=17,
                        norm=norm, rope=True)
        m = BDH(cfg).eval()
        idx = torch.randint(0, 17, (1, 150))
        with torch.no_grad():
            lp7, _ = m(idx)
        out = from_p7(m).forward(m.embed(idx)[0].detach())
        lm = out @ m.lm_head.weight.detach().double().t()
        err = (lp7[0].double() - lm).abs().max().item()
        assert err < 1e-4, f"{norm}: {err:.3e}"
    print("from_p7 vs p7 stateful OK (raw+denom <=1e-4)")


if __name__ == "__main__":
    test_delta_s0_reduction()
    test_delta_vs_naive()
    test_erase_completeness_and_isolation()
    test_mirror_vs_pristine()
    test_p7_random_weights()
    print("ALL CERT TESTS PASS")
