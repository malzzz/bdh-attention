"""Regression test for the event decomposition's attribution rule.

THIS TEST EXISTS TO STOP A FUTURE SIMPLIFICATION.

The intuitive attribution -- each write's share of the state as
||C_i|| / sum_j ||C_j|| -- is wrong, because ||S_T|| != sum_j ||C_j||. The
transported writes reinforce and cancel:

    ||S_T||^2_F = sum_i ||C_i||^2_F + 2 sum_{i<j} <C_i, C_j>_F

On this fixed instance the naive share sums to ~2.525 rather than 1, and 13 of
40 events carry NEGATIVE signed contribution. A positive percentage measure
over-counts by 2.5x and erases every cancelling term.

Pre-registered rule (`results/p9/prereg_event_decomposition.md` S3):

    p_i = <C_i, S_T>_F / ||S_T||^2_F      sums to 1 EXACTLY

Negative p_i and |p_i| > 1 are features. Clipping, absolutising or
renormalising them into a non-negative percentage is a protocol violation.

Run:  PYTHONPATH=. python p9/test_decomposition.py
"""
import sys

import torch


def build(T=40, Dk=16, Dv=12, seed=0):
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float64)
    k = torch.nn.functional.normalize(torch.randn(T, Dk), dim=-1)
    v = torch.randn(T, Dv)
    beta = torch.rand(T)
    g = torch.rand(T) * 0.4 + 0.6
    I = torch.eye(Dk)
    A = [g[t] * (I - beta[t] * torch.outer(k[t], k[t])) for t in range(T)]
    B = [beta[t] * torch.outer(k[t], v[t]) for t in range(T)]
    S = torch.zeros(Dk, Dv)
    for t in range(T):
        S = A[t] @ S + B[t]
    C = []
    for i in range(T):
        M = torch.eye(Dk)
        for t in range(i + 1, T):
            M = A[t] @ M
        C.append(M @ B[i])
    return S, C


def main():
    S, C = build()
    fails = []

    resid = (S - torch.stack(C).sum(0)).norm().item()
    print(f"  decomposition residual        {resid:.3e}")
    if resid > 1e-12:
        fails.append("decomposition is not exact")

    ST2 = (S * S).sum()
    p = torch.tensor([(Ci * S).sum() / ST2 for Ci in C])
    close = (p.sum() - 1).abs().item()
    print(f"  |sum p_i - 1|                 {close:.3e}")
    if close > 1e-12:
        fails.append("signed projection does not close to 1")

    neg = int((p < 0).sum())
    print(f"  negative contributions        {neg} of {len(p)}")
    if neg == 0:
        fails.append("no cancellation on an instance built to contain it")

    nrm = torch.stack([Ci.norm() for Ci in C])
    naive = (nrm.sum() / S.norm()).item()
    print(f"  naive norm share sum          {naive:.3f}   (must NOT be 1)")
    if abs(naive - 1.0) < 0.5:
        fails.append("naive norm share is near 1 -- the instance no longer "
                     "exercises cancellation, so it cannot guard the rule")

    kappa = (nrm.sum() / S.norm()).item()
    print(f"  kappa (conditioning)          {kappa:.3f}")

    if fails:
        print("\nFAIL:")
        for f in fails:
            print("   -", f)
        return 1
    print("\nALL DECOMPOSITION TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
