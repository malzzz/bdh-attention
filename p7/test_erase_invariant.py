"""Executable form of F1 (results/p8/bench/xcheck_b1_report.md): the B1
erase-invariant contract, as a regression test.

The invariant a faithful kernel must implement (referee contract, from
the fp64 measurements in xcheck_b1_report.md §D — Gauntlet: s = 1.0 is
better-conditioned than s = 0.5; s = 2.0 equals s = 2 - 1e-6 to four
significant figures; divergence begins strictly ABOVE 2):

  1. ACCEPT the closed bound. Realized s_t = smax exactly (1.0 b1a,
     2.0 b1b) is a benign, reachable state — fp32 sigmoid saturates to
     exactly 1.0 at w.x ~ 16.6, and the U/FF tasks reward complete
     erase — so both paths (erase_scan, _attend_erase) must run it
     without raising AND without altering its algebra (no clamp: a
     silent s.clamp(max=smax - delta) "fix" is caught by the
     exact-arithmetic test below, 40x above its tolerance).
  2. REJECT out-of-spec realized scale. s > smax + tol is unreachable
     through the sigmoid parameterization, so observing it means the
     implementation broke (mis-scaled beta, broken ||k|| guard — the
     rev_ops O1 case). It must produce a host-observable violation:
     a catchable Python exception, an extra realized-max return, or a
     module-level observable — not silence.
  3. HOST-SIDE, always. A trip must never take the form of a CUDA
     device-side assert (context poisoned, run unrecoverable, message
     lost). After a trip is observed, the CUDA context must still work.

Status at 92cdf16 (committed kernel): tests 1-3 FAIL — the committed
`torch._assert_async(max s < smax - ERASE_DELTA)` raises on the benign
bound. That failure IS finding F1; do not "fix" this file to match the
kernel. Test 4 (rejection) passes at 92cdf16 and must SURVIVE the fix —
it catches the opposite failure mode (assert deleted outright). Test 5
needs CUDA and self-skips on CPU.

Status after the F1 fix (kernel_b1.md Amendment 1): all five tests PASS.
The fix took the report's recommended shape: no assert in the kernel;
erase_scan returns the realized max s_t as a 5th value (signal shape (b)
below), both paths fold it into the model buffer `erase_smax_real`, the
sequential path additionally raises a host-side RuntimeError above
smax + ERASE_TOL, and train.py reads/logs/checks the buffer at gate
cadence. Per the ownership note, only `_run_scan`'s unpack changed here
at fix-verification time; the five tests' pass/fail semantics did not.

Run: python p7/test_erase_invariant.py   (repo __main__ convention;
exit 0 iff all non-skipped tests pass). Tests 1-4 are CPU; test 5
touches CUDA when available, so on a shared box run the whole file
under the repo GPU lock:
  flock -w 7200 .gpu.lock -c 'python p7/test_erase_invariant.py'
(the convention of p7/test_gates.py and p8ops/README.md).

Ownership note: the CONTRACT above is frozen (it is the referee
finding); the call surface is not. If the fix changes erase_scan's
signature (e.g. returns a realized-max record or takes an out-param),
the referee updates the call sites here at fix-verification time —
the pass/fail semantics of the five tests must not change.
"""
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

import p7.modeling as M
from p7.modeling import BDH, BDHConfig, BDHState, ERASE_DELTA, erase_scan

SMAX = {"b1a": 1.0, "b1b": 2.0}
TOL_EXACT = 1e-7      # exact-arithmetic case; a delta=1e-6 clamp lands ~4e-6
TOL_SEQ = 1e-4        # sequential path carries the +1e-6 ||k|| guard (F6)
REJECT_MARGIN = 0.5   # rejection is tested at smax + 0.5, far above any tol


def _exact_scan_inputs(mode, chunk, dev="cpu"):
    """T=2, N=4, D=3, k_hat = e0 both tokens, c = 1, integer values:
    every op in erase_scan is exact in fp32, so the expected outputs are
    closed-form and the comparison tolerance can sit below any clamp.

      token 1: s=0,     v1 = (1,-2,4)  ->  S1 = e0 v1^T,  o1 = 0
      token 2: s=smax,  v2 = 0         ->  o2 = k2.S1 = v1
               S2 = (I - smax e0 e0^T) S1 = (1 - smax) e0 v1^T
                    (b1a: exact zero — complete erase, the U-task rebind
                     in miniature; b1b: exact reflection -e0 v1^T)
    """
    smax = SMAX[mode]
    B, nh, T, N, D = 1, 1, 2, 4, 3
    kn = torch.zeros((B, nh, T, N), device=dev)
    kn[..., 0] = 1.0                                   # e0, both tokens
    c = torch.ones((B, nh, T), device=dev)
    v = torch.zeros((B, nh, T, D), device=dev)
    v1 = torch.tensor([1.0, -2.0, 4.0], device=dev)
    v[:, :, 0] = v1
    s = torch.zeros((B, nh, T), device=dev)
    s[:, :, 1] = smax
    S0 = torch.zeros((B, nh, N, D), device=dev)
    eye = torch.eye(chunk, device=dev)
    o_exp = torch.zeros((B, nh, T, D), device=dev)
    o_exp[:, :, 1] = v1
    S_exp = torch.zeros((B, nh, N, D), device=dev)
    S_exp[:, :, 0] = (1.0 - smax) * v1
    return (kn, c, v, s, S0, None, chunk, eye, smax), o_exp, S_exp


def _run_scan(args):
    o, den, S, z, _s_real = erase_scan(*args)
    return o, S


def _observed_violation(fn, smax):
    """Run fn (a kernel call carrying out-of-spec s) and return a string
    describing the host-observable violation signal, or None if the call
    completed silently. Accepted signal shapes (any faithful fix):
      (a) a Python exception at the call, or at materialization of the
          returned tensors (a compiled/deferred host check surfaces
          there) — but on CUDA a *device-side* assert also surfaces at
          sync; test 5 separates those by checking context survival;
      (b) erase_scan returning >4 values whose extra scalar records a
          realized max >= smax;
      (c) a module-level observable on p7.modeling (name matching
          ERASE.*(MAX|SMAX|TRIP|VIOL)) holding a value/tensor >= smax
          or a truthy trip flag after the call.
    """
    pat = re.compile(r"ERASE.*(MAX|SMAX|TRIP|VIOL)", re.I)
    names = [n for n in dir(M) if pat.search(n) and n != "ERASE_DELTA"]
    before = {n: getattr(M, n) for n in names}
    try:
        ret = fn()
    except Exception as e:                             # noqa: BLE001
        return f"exception at call: {type(e).__name__}"
    try:
        for t in (ret if isinstance(ret, tuple) else (ret,)):
            if torch.is_tensor(t):
                t.float().sum().item()                 # forces device sync
    except Exception as e:                             # noqa: BLE001
        return f"exception at sync: {type(e).__name__}"
    if isinstance(ret, tuple) and len(ret) > 4:
        for extra in ret[4:]:
            if torch.is_tensor(extra) and extra.numel() and \
                    extra.max().item() >= smax:
                return "extra return: realized max-s >= smax"
    for n in dir(M):
        if not pat.search(n) or n == "ERASE_DELTA":
            continue
        val = getattr(M, n)
        if torch.is_tensor(val) and val.numel():
            val = val.max().item()
        if isinstance(val, (int, float, bool)) and (
                n not in before or val != before[n]) and (
                val is True or (not isinstance(val, bool) and val >= smax)):
            return f"module observable: {n} = {val}"
    return None


def test_accepts_bound_fast():
    """Contract 1a, fast path: erase_scan at realized s = smax exactly
    (and at smax - ERASE_DELTA) completes with finite outputs. FAILS at
    92cdf16: the committed assert requires s < smax - delta strictly."""
    torch.manual_seed(0)
    for mode in ("b1a", "b1b"):
        smax = SMAX[mode]
        B, nh, T, N, D, chunk = 2, 2, 12, 16, 8, 4
        k = torch.randn(B, nh, T, N).abs()             # positive cone
        c = k.norm(dim=-1)
        kn = k / (c.unsqueeze(-1) + 1e-6)
        v = torch.randn(B, nh, T, D)
        s = torch.rand(B, nh, T) * smax * 0.5
        s[..., -1] = smax                              # closed bound, exact
        s[..., -2] = smax - ERASE_DELTA
        assert (s <= smax).all(), "test bug: s must be in-spec here"
        S0 = torch.zeros(B, nh, N, D)
        o, S = _run_scan((kn, c, v, s, S0, None, chunk,
                          torch.eye(chunk), smax))
        assert torch.isfinite(o).all() and torch.isfinite(S).all(), \
            f"{mode}: non-finite output at the benign bound"
        print(f"accepts-bound fast {mode}: OK "
              f"(max|o| {o.abs().max():.3e}, max|S| {S.abs().max():.3e})")


def test_bound_algebra_exact_fast():
    """Contract 1b, fast path: at s = smax the algebra must be EXACT on
    an integer-valued case — o and S match the closed form to <= 1e-7.
    This is the anti-clamp tripwire: s.clamp(max=smax - 1e-6) would pass
    the acceptance test but shift S here by ~4e-6, 40x the tolerance.
    b1a at the bound is complete erase (S row -> exact 0); b1b is exact
    reflection. Covers chunk=128 (single chunk) and chunk=1 (cross-chunk
    kS path). FAILS at 92cdf16 (assert raises before comparison)."""
    for mode in ("b1a", "b1b"):
        for chunk in (128, 1):
            args, o_exp, S_exp = _exact_scan_inputs(mode, chunk)
            o, S = _run_scan(args)
            do = (o - o_exp).abs().max().item()
            dS = (S - S_exp).abs().max().item()
            print(f"bound-algebra {mode} chunk={chunk}: "
                  f"|o-o_exp| {do:.1e} |S-S_exp| {dS:.1e}")
            assert do <= TOL_EXACT and dS <= TOL_EXACT, \
                f"{mode} chunk={chunk}: algebra at s=smax altered " \
                f"(clamped or rescaled) — do={do:.2e} dS={dS:.2e}"


def test_accepts_bound_sequential():
    """Contract 1, sequential path (_attend_erase, the O6 dual): a gate
    forced to smax exactly completes, persists a finite state, and — for
    the same e0/integer case — lands within TOL_SEQ of the closed form
    (the +1e-6 ||k|| guard makes this path inexact by ~2e-6, report F6).
    FAILS at 92cdf16 (line-279 assert)."""
    for mode in ("b1a", "b1b"):
        smax = SMAX[mode]
        cfg = BDHConfig(n_layer=1, n_embd=32, n_head=2,
                        mlp_internal_dim_multiplier=4, vocab_size=64,
                        norm="raw", erase=mode)
        m = BDH(cfg).eval()
        nh, N, D, T = cfg.n_head, m.N, cfg.n_embd, 2
        Q = torch.zeros((1, nh, T, N))
        Q[..., 0] = 1.0                                # e0 raw keys, c=1
        Vv = torch.zeros((1, nh, T, D))
        Vv[:, :, 0, :3] = torch.tensor([1.0, -2.0, 4.0])
        s = torch.zeros((1, nh, T))
        s[:, :, 1] = smax
        st = BDHState(cfg.n_layer)
        with torch.no_grad():
            o = m._attend_erase(Q, Vv, 0, st, s)
        S = st.S[0]
        assert torch.isfinite(o).all() and torch.isfinite(S).all()
        S_exp = torch.zeros_like(S)
        S_exp[:, :, 0, :3] = (1.0 - smax) * torch.tensor([1.0, -2.0, 4.0])
        dS = (S - S_exp).abs().max().item()
        do = (o[:, :, 1, :3] -
              torch.tensor([1.0, -2.0, 4.0])).abs().max().item()
        print(f"accepts-bound sequential {mode}: |S-S_exp| {dS:.1e} "
              f"|o2-v1| {do:.1e}")
        assert dS <= TOL_SEQ and do <= TOL_SEQ, \
            f"{mode} sequential: state at s=smax off closed form"


def test_rejects_divergent():
    """Contract 2: realized s = smax + 0.5 — unreachable through the
    sigmoid gate, so by definition an implementation error, and measured
    genuinely divergent (report §D: 1.28e5 by T=512 at s=2.05) — must
    produce a host-observable violation on both arms. PASSES at 92cdf16
    (the committed assert does fire here, synchronously on CPU) and must
    survive the F1 fix — deleting the check outright fails this test."""
    torch.manual_seed(1)
    for mode in ("b1a", "b1b"):
        smax = SMAX[mode]
        args, _, _ = _exact_scan_inputs(mode, 128)
        kn, c, v, s, S0, z, chunk, eye, _ = args
        s_bad = s.clone()
        s_bad[:, :, 1] = smax + REJECT_MARGIN
        sig = _observed_violation(
            lambda: erase_scan(kn, c, v, s_bad, S0, z, chunk, eye, smax),
            smax)
        print(f"rejects-divergent {mode}: {sig}")
        assert sig is not None, \
            f"{mode}: s = smax + {REJECT_MARGIN} ran with NO " \
            f"host-observable violation — the invariant is gone"


def test_trip_is_host_side_cuda():
    """Contract 3 (CUDA only; the CPU _assert_async raises synchronously
    so the context question does not arise there): after a violation is
    observed, the CUDA context must still execute kernels. FAILS at
    92cdf16 on a GPU box: torch._assert_async lowers to a device-side
    assert, which poisons the context — the matmul below then dies with
    'CUDA error: device-side assert triggered'. Run LAST for exactly
    that reason. Returns 'SKIP' without CUDA."""
    if not torch.cuda.is_available():
        print("trip-host-side: SKIP (no CUDA runtime)")
        return "SKIP"
    mode, smax = "b1b", SMAX["b1b"]
    args, _, _ = _exact_scan_inputs(mode, 128, dev="cuda")
    kn, c, v, s, S0, z, chunk, eye, _ = args
    s_bad = s.clone()
    s_bad[:, :, 1] = smax + REJECT_MARGIN
    sig = _observed_violation(
        lambda: erase_scan(kn, c, v, s_bad, S0, z, chunk, eye, smax),
        smax)
    assert sig is not None, "no violation observed on CUDA"
    try:
        a = torch.randn(8, 8, device="cuda")
        ((a @ a).sum()).item()
        torch.cuda.synchronize()
    except Exception as e:                             # noqa: BLE001
        raise AssertionError(
            f"CUDA context dead after invariant trip ({type(e).__name__}) "
            f"— the trip is a device-side assert, not a host-side check"
        ) from e
    print(f"trip-host-side cuda: {sig}; context alive")


if __name__ == "__main__":
    tests = [test_accepts_bound_fast,
             test_bound_algebra_exact_fast,
             test_accepts_bound_sequential,
             test_rejects_divergent,
             test_trip_is_host_side_cuda]        # context-killer runs last
    results = []
    for t in tests:
        try:
            r = t()
            results.append((t.__name__, "SKIP" if r == "SKIP" else "PASS",
                            ""))
        except Exception as e:                         # noqa: BLE001
            results.append((t.__name__, "FAIL",
                            f"{type(e).__name__}: {e}"))
    print("\n== F1 invariant contract (xcheck_b1_report.md) ==")
    for name, status, detail in results:
        print(f"  {status:4s}  {name}" + (f"  [{detail[:120]}]"
                                          if detail else ""))
    failed = [r for r in results if r[1] == "FAIL"]
    if failed:
        print(f"\n{len(failed)} FAILING — at 92cdf16 this is EXPECTED "
              "(it is finding F1 in executable form); after the fix it "
              "is a regression.")
        sys.exit(1)
    print("\nALL INVARIANT CONTRACT TESTS PASS")
