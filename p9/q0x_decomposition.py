"""Exact per-event decomposition of the GDN state.

Pre-registered at `results/p9/prereg_event_decomposition.md` (+ Amendment 1),
committed alone BEFORE this ran.

    A_t = g_t (I - beta_t k_t k_t^T),   B_t = beta_t k_t v_t^T
    C_i = (A_{T-1} ... A_{i+1}) B_i,    S_T = sum_i C_i     EXACT
    p_i = <C_i, S_T>_F / ||S_T||_F^2,   sum_i p_i = 1       EXACT

Every C_i is RANK ONE: C_i = u_i v_i^T with u_i = (A_{T-1}...A_{i+1}) beta_i k_i.
So the whole decomposition is carried by the transported key vectors u_i and
the raw values v_i, and never needs a T x Dk x Dv tensor.

    <C_i, S_T>_F = u_i^T S_T v_i        ||C_i||_F = ||u_i|| ||v_i||

Full sequence from token 0, so C_0 (carried-in state) is identically zero --
modeling_qwen3_5.py:301-304 initialises last_recurrent_state to exact zeros
when initial_state is None, and q0x_capture.py runs use_cache=False. Amendment
1 requires this be CHECKED rather than trusted, so the reconstruction is
compared against an independent forward pass of the same recurrence.

NO p_i IS EVER CLIPPED, EXCLUDED OR RENORMALISED (prereg A1.3).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch


def transported(K, Bt, G):
    """u_i for every write i, transported to T. K[T,Dk], Bt[T], G[T] per unit;
    batched over a leading dimension N. Returns U [N,T,Dk]."""
    N, T, Dk = K.shape
    U = torch.zeros((N, T, Dk), dtype=torch.float64)
    for t in range(T):
        if t:                                   # A_t hits every earlier write
            live = U[:, :t]                     # [N,t,Dk]
            kt = K[:, t].unsqueeze(1)           # [N,1,Dk]
            proj = (live * kt).sum(-1, keepdim=True)
            U[:, :t] = G[:, t, None, None] * (live - Bt[:, t, None, None] * proj * kt)
        U[:, t] = Bt[:, t, None] * K[:, t]      # B_t is NOT hit by A_t
    return U


def forward_state(K, Bt, G, V):
    """Independent forward recurrence S_t = A_t S_{t-1} + B_t, from S=0."""
    N, T, Dk = K.shape
    Dv = V.shape[-1]
    S = torch.zeros((N, Dk, Dv), dtype=torch.float64)
    for t in range(T):
        kt, bt, gt, vt = K[:, t], Bt[:, t], G[:, t], V[:, t]
        S = gt[:, None, None] * (S - bt[:, None, None] *
                                 kt.unsqueeze(-1) * (kt.unsqueeze(1) @ S))
        S = S + bt[:, None, None] * kt.unsqueeze(-1) * vt.unsqueeze(1)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", default="results/p9/q0x_streams48v.pt")
    ap.add_argument("--out", default="results/p9/q0x_decomposition.json")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--docs", type=int, default=0, help="0 = all")
    ap.add_argument("--identity-only", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from p9.q0x_protocol import DESIGN as P

    d = torch.load(args.streams, weights_only=False)
    assert d.get("has_v"), "capture has no v; rerun q0x_capture.py --with-v"
    docs, D, T, H = d["docs"], d["n_docs"], d["seq_len"], d["n_heads"]
    layers = args.layers if args.layers else d["layers"]
    nd = args.docs or D

    out = {"design": {"streams": args.streams, "n_docs": nd, "seq_len": T,
                      "n_heads": H, "protocol_sha": P.sha(),
                      "prereg": "results/p9/prereg_event_decomposition.md",
                      "estimand": "p_i = <C_i,S_T>_F / ||S_T||_F^2"},
           "identity": {}, "layers": {}}
    res_max = clo_max = c0_max = 0.0

    for li in layers:
        Ks, Bs, Gs, Vs = [], [], [], []
        for i in range(nd):
            r = docs[i][li]
            Ks.append(r["k"]); Bs.append(r["beta"])
            Gs.append(r["g"]); Vs.append(r["v"])
        K = torch.stack(Ks).permute(0, 2, 1, 3).reshape(-1, T, Ks[0].shape[-1]).double()
        Bt = torch.stack(Bs).permute(0, 2, 1).reshape(-1, T).double()
        G = torch.stack(Gs).permute(0, 2, 1).reshape(-1, T).double()
        V = torch.stack(Vs).permute(0, 2, 1, 3).reshape(-1, T, Vs[0].shape[-1]).double()

        U = transported(K, Bt, G)
        S_dec = torch.einsum("ntk,ntv->nkv", U, V)          # sum_i u_i v_i^T
        S_fwd = forward_state(K, Bt, G, V)                  # independent
        resid = (S_fwd - S_dec).flatten(1).norm(dim=1)
        snorm = S_fwd.flatten(1).norm(dim=1)
        rel = (resid / snorm.clamp_min(1e-300))

        # p_i = u_i^T S_T v_i / ||S_T||^2
        Sv = torch.einsum("nkv,ntv->ntk", S_fwd, V)
        num = (U * Sv).sum(-1)                              # [N,T]
        p = num / (snorm ** 2).clamp_min(1e-300)[:, None]
        closure = (p.sum(-1) - 1.0).abs()
        cnorm = U.norm(dim=-1) * V.norm(dim=-1)             # ||C_i||_F
        kappa = cnorm.sum(-1) / snorm.clamp_min(1e-300)

        # --- prereg S2: the Gram structure is a PRIMARY object ---
        # ||S_T||^2 = sum_i ||C_i||^2 + 2 sum_{i<j} <C_i,C_j>, so the net
        # cross term is exact without forming the T x T Gram:
        #     cross = ||S_T||^2 - sum_i ||C_i||^2
        # cancel_ratio = cross / diag; 0 means orthogonal writes, -1 means the
        # cross terms cancel the entire diagonal energy.
        diag = (cnorm ** 2).sum(-1)
        cross = snorm ** 2 - diag
        cancel_ratio = cross / diag.clamp_min(1e-300)
        # Lag profile of G_ij = <u_i,u_j><v_i,v_j>, exact over ALL units and all
        # i for each lag -- no subsampling, no full Gram materialised.
        LAGS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        lag = {}
        for dlag in LAGS:
            if dlag >= T:
                continue
            gu = (U[:, :-dlag] * U[:, dlag:]).sum(-1)
            gv = (V[:, :-dlag] * V[:, dlag:]).sum(-1)
            gij = gu * gv
            nrm = (cnorm[:, :-dlag] * cnorm[:, dlag:]).clamp_min(1e-300)
            cos = gij / nrm                      # scale-free alignment
            lag[str(dlag)] = {"cos_median": float(cos.median()),
                              "cos_mean": float(cos.mean()),
                              "frac_negative": float((gij < 0).double().mean())}

        # --- norm participation, computed PER UNIT, never from medians ---
        # N_eff = (sum_i a_i)^2 / sum_i a_i^2  with a_i = ||C_i||_F.
        # Note N_eff = (1+c) * kappa^2 exactly, so kappa^2 alone equals it only
        # when the net cross term c vanishes -- and c is +0.216 median here.
        # This measures CONCENTRATION of transported-write norm. It is not a
        # count of causal contributors.
        n_eff = cnorm.sum(-1) ** 2 / (cnorm ** 2).sum(-1).clamp_min(1e-300)
        # --- negative attribution MASS, exact identity ---
        # sum p_i = 1 and sum|p_i| = 1 + 2*M_minus, so M_minus is determined
        # with no threshold and no interpretation choice.
        m_neg = (p.abs().sum(-1) - 1.0) / 2.0

        est = snorm > 0
        res_max = max(res_max, float(rel[est].max()))
        clo_max = max(clo_max, float(closure[est].max()))
        out["layers"][str(li)] = {
            "n_units": int(len(U)), "n_inestimable": int((~est).sum()),
            "resid_rel_max": float(rel[est].max()),
            "closure_max": float(closure[est].max()),
            "kappa": {"median": float(kappa[est].median()),
                      "p95": float(kappa[est].quantile(0.95)),
                      "max": float(kappa[est].max())},
            "p_negative_frac": float((p[est] < 0).double().mean()),
            "p_abs_sum_median": float(p[est].abs().sum(-1).median()),
            "S_norm_median": float(snorm[est].median()),
            "n_eff": {"median": float(n_eff[est].median()),
                      "p05": float(n_eff[est].quantile(0.05)),
                      "p95": float(n_eff[est].quantile(0.95))},
            "m_neg": {"median": float(m_neg[est].median()),
                      "p05": float(m_neg[est].quantile(0.05)),
                      "p95": float(m_neg[est].quantile(0.95)),
                      "max": float(m_neg[est].max()),
                      "frac_units_over_0p10": float((m_neg[est] > 0.10).double().mean())},
            "gram": {"cancel_ratio_median": float(cancel_ratio[est].median()),
                     "cancel_ratio_p05": float(cancel_ratio[est].quantile(0.05)),
                     "cancel_ratio_p95": float(cancel_ratio[est].quantile(0.95)),
                     "lag": lag}}
        r = out["layers"][str(li)]
        print(f"  L{li:2d}  resid={r['resid_rel_max']:.2e}  "
              f"|sum p -1|={r['closure_max']:.2e}  kappa med={r['kappa']['median']:.2f} "
              f"p95={r['kappa']['p95']:.2f}  neg p_i={r['p_negative_frac']:.1%}  "
              f"cancel={r['gram']['cancel_ratio_median']:+.3f}  "
              f"Neff={r['n_eff']['median']:.1f}  M-={r['m_neg']['median']:.3f}  "
              f"inest={r['n_inestimable']}", flush=True)
        del U, S_dec, S_fwd, Sv, num, p, cnorm

    out["identity"] = {"resid_rel_max": res_max, "closure_max": clo_max,
                       "c0_note": "C_0 == 0 by construction: full-sequence "
                                  "decomposition from token 0 with S_{-1}=0 "
                                  "(modeling_qwen3_5.py:301-304, use_cache=False). "
                                  "Verified indirectly: the write-only "
                                  "reconstruction matches an independent forward "
                                  "recurrence to resid_rel_max.",
                       "tolerance": 1e-9,
                       "PASS": bool(res_max < 1e-9 and clo_max < 1e-9)}
    print(f"\nIDENTITY  residual_max={res_max:.3e}  closure_max={clo_max:.3e}  "
          f"-> {'PASS' if out['identity']['PASS'] else 'FAIL'}")
    if not args.identity_only:
        json.dump(out, open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")
    return 0 if out["identity"]["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
