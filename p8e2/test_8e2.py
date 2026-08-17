"""Self-tests for the 8E.2 instrument.  CPU-only (P8E2_DEV=cpu).

Run:  PYTHONPATH=. P8E2_DEV=cpu CUDA_VISIBLE_DEVICES= python p8e2/test_8e2.py
Must end 'ALL 8E2 TESTS PASS'.
"""

from __future__ import annotations

import random
import sys

import numpy as np
import torch

from p7.modeling import BDH, BDHConfig
from p7.ledger import run_with_ledger, ledger_identity_check
from p7.data import V

import p8e2.causal as CA
import p8e2.monosem as MS
from p8e2 import corpora as CO

DEV = CA.DEV
OK = []


def check(name, cond, info=""):
    OK.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + ("  " + str(info) if info
                                                   else ""))


def tiny(norm="raw", rope=True, seed=0):
    torch.manual_seed(seed)
    cfg = BDHConfig(n_layer=3, n_embd=32, n_head=4, vocab_size=V.size,
                    mlp_internal_dim_multiplier=4, norm=norm, rope=rope,
                    chunk=128)
    return BDH(cfg).to(DEV).eval()


def test_probe_read(norm):
    m = tiny(norm)
    rng = random.Random(3)
    ep = CO.build_episode(rng, 4, "eval", force_key="cat")
    ids = V.enc(ep["toks"])
    ctx, probe = ids[:ep["ctx_len"]], ids[ep["ctx_len"]:]
    x = torch.tensor([ctx], device=DEV)
    _, st = m(x)
    ref = m(torch.tensor([probe], device=DEV), state=st, write=False,
            pos0=len(ctx))[0][0, -1].float()
    got = CA.probe_read(m, st, probe, len(ctx))
    d = float((ref - got).abs().max())
    check(f"probe_read matches forward ({norm})", d < 1e-3, f"maxdiff {d:.2e}")


def test_ledger_state(norm):
    m = tiny(norm)
    rng = random.Random(5)
    ep = CO.build_episode(rng, 4, "eval")
    ids = V.enc(ep["toks"])
    full = torch.tensor([ids], device=DEV)
    err = ledger_identity_check(m, full)
    check(f"ledger identity ({norm})", err < 1e-3, f"rel {err:.2e}")
    ctx = ids[:ep["ctx_len"]]
    _, st_ref = m(torch.tensor([ctx], device=DEV))
    _, _, led = run_with_ledger(m, torch.tensor([ctx], device=DEV))
    st = CA.base_state(m, led, len(ctx))
    e = max(float((st.S[l] - st_ref.S[l]).abs().max()
                  / st_ref.S[l].abs().max()) for l in range(m.config.n_layer))
    check(f"base_state == forward state ({norm})", e < 1e-3, f"rel {e:.2e}")


def test_row_ops():
    m = tiny("raw")
    rng = random.Random(7)
    ep = CO.build_episode(rng, 4, "eval")
    ids = V.enc(ep["toks"])
    ctx = ids[:ep["ctx_len"]]
    _, _, led = run_with_ledger(m, torch.tensor([ctx], device=DEV))
    st = CA.base_state(m, led, len(ctx))
    N = m.N
    units = [3, 7, N + 5, N + 9]
    hh = [u // N for u in units]
    nn = [u % N for u in units]
    st0 = CA.with_rows(st, 1, hh, nn, "zero")
    check("zero clears rows", float(st0.S[1][0, hh, nn, :].abs().max()) == 0.0)
    check("zero leaves other levels", st0.S[0] is st.S[0])
    p = [1, 0, 3, 2]
    stp = CA.with_rows(st, 1, hh, nn, "perm", perm_idx=p)
    a = st.S[1][0, hh, nn, :]
    b = stp.S[1][0, hh, nn, :]
    check("perm preserves the row multiset",
          float((b - a[p]).abs().max()) == 0.0)
    check("perm preserves total mass",
          abs(float(stp.S[1].sum()) - float(st.S[1].sum())) < 1e-2)
    # write_delta: removing every ctx token must empty the level
    dS, _ = CA.write_delta(led, 1, list(range(len(ctx))))
    e = float((st.S[1][0] - dS).abs().max()) / float(st.S[1].abs().max())
    check("write_delta(all) == S", e < 1e-4, f"rel {e:.2e}")


def test_labels():
    rng = random.Random(11)
    ep = CO.build_episode(rng, 4, "disc", force_key="cat")
    check("force_key present and probed",
          ep["keys"][ep["probe_i"]] == "cat")
    lab = np.asarray(CO.episode_labels(ep))
    ctx = np.asarray(CO.ctx_mask(ep))
    check("label columns", lab.shape[1] == CO.N_FAM)
    # every fact-span token carries KEY and VAL of its own fact
    s, e = ep["spans"][ep["probe_i"]]
    kk = lab[s:e, 1] - CO.OFF["KEY"]
    check("fact-span KEY label",
          set(kk.tolist()) == {CO.KEY_IDX["cat"]})
    vp = ep["val_pos"][ep["probe_i"]]
    check("val token excluded from ctx set", not ctx[vp])
    check("key token excluded from ctx set",
          not ctx[s + CO.fact_tokens("cat", ep["vals"][ep["probe_i"]])
                  .index("cat")])
    # disjointness of the pairing halves
    inter = 0
    for k in CO.POOLS["disc"]:
        inter += len(set(CO.POOLS["disc"][k]) & set(CO.POOLS["eval"][k]))
    check("D/E pairings disjoint", inter == 0)
    check("D/E totals 1229/1260",
          sum(len(v) for v in CO.POOLS["disc"].values()) == 1229
          and sum(len(v) for v in CO.POOLS["eval"].values()) == 1260)
    check("20 frozen concepts", CO.CONCEPTS20[0] == "grass"
          and len(CO.CONCEPTS20) == 20)


def test_purity_chance():
    """Balanced purity of a label-independent unit sits at 1/|family|."""
    rng = np.random.default_rng(0)
    T, U = 6000, 8
    lab = np.full((T, CO.N_FAM), -1, dtype=np.int32)
    keys = rng.integers(0, 62, T)
    lab[:, 1] = CO.OFF["KEY"] + keys
    lab[:, 3] = CO.OFF["ROLE"] + 0
    keep = np.ones(T, dtype=bool)
    A = torch.from_numpy(rng.random((T, U)).astype(np.float16))
    cnt = MS.concept_counts(lab, keep)
    M = MS.mass_matrix(A, lab, keep, blk=2048, dev=DEV)
    pi = MS.balanced_purity(M, torch.from_numpy(cnt).to(DEV).float())
    kb = pi[CO.OFF["KEY"]:CO.OFF["KEY"] + 62]
    check("KEY balanced purity at chance 1/62",
          abs(float(kb.mean()) - 1 / 62) < 1e-6, float(kb.mean()))
    check("ROLE single-populated family purity == 1",
          abs(float(pi[CO.OFF["ROLE"]].mean()) - 1.0) < 1e-6)


def test_auc():
    rng = np.random.default_rng(1)
    T = 4000
    keep = np.ones(T, dtype=bool)
    pos = np.zeros(T, dtype=bool)
    pos[:400] = True
    a = np.zeros((T, 2), dtype=np.float32)
    a[pos, 0] = 1.0                      # perfect detector
    a[:, 1] = rng.random(T)              # chance
    A = torch.from_numpy(a.astype(np.float16))
    out = MS.auc_units(A, keep, [0, 1], pos, dev=DEV, sub=10000)
    check("AUC perfect detector ~1", abs(out[0] - 1.0) < 1e-3, out[0])
    check("AUC chance unit ~0.5", abs(out[1] - 0.5) < 0.05, out[1])


def test_level0_theorem():
    """§7.3 / V-2: at level 0 x_sparse is an exact function of token id."""
    m = tiny("raw")
    rng = random.Random(13)
    e1 = CO.build_episode(rng, 4, "eval")
    ids = V.enc(e1["toks"])
    x = MS.level_sparse(m, torch.tensor([ids], device=DEV), 0)
    tok = np.asarray(ids)
    bad = 0.0
    for t in np.unique(tok):
        w = np.nonzero(tok == t)[0]
        if len(w) > 1:
            v = x[:, w, :]
            bad = max(bad, float((v - v[:, :1]).abs().max()))
    check("level-0 x_sparse is a function of token id alone", bad < 1e-5, bad)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    test_labels()
    test_purity_chance()
    test_auc()
    for nm in ("raw", "denom"):
        test_probe_read(nm)
        test_ledger_state(nm)
    test_row_ops()
    test_level0_theorem()
    n_bad = sum(1 for _, o in OK if not o)
    print(f"\n{len(OK) - n_bad}/{len(OK)} passed")
    if n_bad:
        sys.exit(1)
    print("ALL 8E2 TESTS PASS")
