"""Self-tests for the 8E.2 instrument.  CPU-only (P8E2_DEV=cpu).

Run:  PYTHONPATH=. P8E2_DEV=cpu CUDA_VISIBLE_DEVICES= python p8e2/test_8e2.py
Must end 'ALL 8E2 TESTS PASS'.
"""

from __future__ import annotations

import random
import sys

import numpy as np
import torch

from p7.modeling import BDH, BDHConfig, rope as rope_fn
from p7.ledger import run_with_ledger, ledger_identity_check
from p7.data import V

import p8e2.causal as CA
import p8e2.monosem as MS
import p8e2.power as PW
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


def test_row_ops_positive_control():
    """P1: `with_rows('zero')` must reach the READOUT, not just the state.

    Every headline zero in this battery (abl_m*, tp_m*, rand*, shuf_abl,
    paper_abl, absent_abl) comes from this one call, and the original
    `test_row_ops` above only checks that the rows are cleared IN S.  A
    silently inert intervention -- wrong level, a copy that never reaches
    the probe read, a state object that is not the one scored -- would
    have produced exactly the committed table of zeros.  Three checks:
    the empty set is bit-identically a no-op; zeroing the whole level
    moves the logits materially; and zeroing the single highest-read-mass
    address moves the readout by a strictly nonzero amount."""
    m = tiny("raw")
    rng = random.Random(23)
    ep = CO.build_episode(rng, 4, "eval")
    ids = V.enc(ep["toks"])
    ctx, probe = ids[:ep["ctx_len"]], ids[ep["ctx_len"]:]
    _, _, led = run_with_ledger(m, torch.tensor([ctx], device=DEV))
    st = CA.base_state(m, led, len(ctx))
    lv = m.config.n_layer - 1
    N, H = m.N, m.config.n_head
    base, q = CA.probe_read(m, st, probe, len(ctx), capture_level=lv)

    empty = CA.with_rows(st, lv, [], [], "zero")
    d0 = float((CA.probe_read(m, empty, probe, len(ctx)) - base).abs().max())
    check("with_rows('zero') on the empty set is a no-op", d0 == 0.0, d0)

    allu = torch.arange(N * H, device=DEV)
    whole = CA.with_rows(st, lv, allu // N, allu % N, "zero")
    dall = float((CA.probe_read(m, whole, probe, len(ctx))
                  - base).abs().max())
    check("with_rows('zero') at the whole level moves the readout",
          dall > 1e-3, f"max|dlogit| {dall:.3e}")

    score = (q.abs() * st.S[lv][0].norm(dim=-1)).reshape(-1)
    u1 = int(score.argmax())
    one = CA.with_rows(st, lv, [u1 // N], [u1 % N], "zero")
    d1 = float((CA.probe_read(m, one, probe, len(ctx)) - base).abs().max())
    check("with_rows('zero') on the top read-mass address is not inert",
          d1 > 0.0, f"max|dlogit| {d1:.3e}")


def test_probe_read_capture():
    """The power lane ranks addresses by the level's read query; check the
    captured object is that query and that capturing changes nothing."""
    m = tiny("raw")
    rng = random.Random(29)
    ep = CO.build_episode(rng, 4, "eval")
    ids = V.enc(ep["toks"])
    ctx, probe = ids[:ep["ctx_len"]], ids[ep["ctx_len"]:]
    _, _, led = run_with_ledger(m, torch.tensor([ctx], device=DEV))
    st = CA.base_state(m, led, len(ctx))
    plain = CA.probe_read(m, st, probe, len(ctx))
    lg, q = CA.probe_read(m, st, probe, len(ctx), capture_level=0)
    check("capture leaves the logits bit-identical",
          float((lg - plain).abs().max()) == 0.0)
    check("captured query shape", tuple(q.shape) == (m.config.n_head, m.N))
    # level 0's query is a closed form: RoPE(relu(LN(embed(tok)) @ enc))
    t = torch.tensor([probe], device=DEV)
    T = t.shape[1]
    xs = m.ln(m.embed(t))
    xsp = torch.relu(torch.einsum("btd,hdn->bhtn", xs, m.encoder))
    ph = (torch.arange(len(ctx), len(ctx) + T, device=DEV).view(1, 1, -1, 1)
          .to(m.freqs.dtype) * m.freqs)
    ref = rope_fn(ph, xsp.to(torch.float32))[0, :, -1, :]
    e = float((ref - q).abs().max())
    check("captured query == the level-0 read query in closed form",
          e < 1e-5, f"maxdiff {e:.2e}")


def test_cross_addr_swap():
    """N3 AS PRE-REGISTERED: rows permuted across addresses within the
    (level, head).  Preserves the level's row-norm multiset exactly and,
    unlike the within-set permutation the battery ran, is not the identity
    at m = 1."""
    m = tiny("raw")
    rng = random.Random(31)
    ep = CO.build_episode(rng, 4, "eval")
    ids = V.enc(ep["toks"])
    ctx = ids[:ep["ctx_len"]]
    _, _, led = run_with_ledger(m, torch.tensor([ctx], device=DEV))
    st = CA.base_state(m, led, len(ctx))
    N = m.N
    units = np.array([3, 7, N + 5, N + 9, 2 * N + 1])
    hh, nn = units // N, units % N
    dn = CA.cross_addr_swap(hh, nn, N, seed=5)
    check("swap destinations avoid the source addresses",
          all(int(a) != int(b) for a, b in zip(nn, dn)))
    sw = CA.with_row_swap(st, 1, hh, nn, hh, dn)
    a = torch.sort(st.S[1][0].norm(dim=-1).reshape(-1)).values
    b = torch.sort(sw.S[1][0].norm(dim=-1).reshape(-1)).values
    check("swap preserves the level's row-norm multiset",
          float((a - b).abs().max()) < 1e-4)
    check("swap preserves the level's total mass",
          abs(float(sw.S[1].sum()) - float(st.S[1].sum())) < 1e-2)
    # m = 1: the within-set permutation is the identity, the swap is not
    p1 = CA.with_rows(st, 1, hh[:1], nn[:1], "perm", perm_idx=[0])
    check("within-set perm at m=1 IS the identity (the committed control)",
          float((p1.S[1] - st.S[1]).abs().max()) == 0.0)
    d1 = CA.cross_addr_swap(hh[:1], nn[:1], N, seed=5)
    s1 = CA.with_row_swap(st, 1, hh[:1], nn[:1], hh[:1], d1)
    check("cross-address swap at m=1 is NOT the identity",
          float((s1.S[1] - st.S[1]).abs().max()) > 0.0)


def test_power_shares():
    """The reachability lane's two share statistics: the whole address set
    captures 1.0 of the fact's contribution and of the level's read, the
    empty set captures 0."""
    H, N, D = 2, 8, 4
    g = torch.Generator().manual_seed(3)
    q = torch.randn(H, N, generator=g).abs()
    S = torch.randn(H, N, D, generator=g)
    dS = torch.randn(H, N, D, generator=g)
    contrib = PW.fact_contrib(q, dS)
    allh = torch.arange(H).repeat_interleave(N)
    alln = torch.arange(N).repeat(H)
    check("captured_share(all) == 1",
          abs(PW.captured_share(contrib, allh, alln) - 1.0) < 1e-5)
    check("captured_share(empty) == 0",
          PW.captured_share(contrib, torch.tensor([], dtype=torch.long),
                            torch.tensor([], dtype=torch.long)) == 0.0)
    check("removed_read_share(all) == 1",
          abs(PW.removed_read_share(q, S, allh, alln) - 1.0) < 1e-5)
    sc = PW.fact_oracle_scores(contrib)
    check("fact oracle score == per-address contribution norm",
          float((sc - contrib.norm(dim=-1).reshape(-1)).abs().max()) < 1e-6)
    check("crossing returns the smallest m reaching the fraction",
          PW.crossing([1, 4, 16], [0.0, 0.3, 0.9], 0.25) == 4
          and PW.crossing([1, 4, 16], [0.0, 0.3, 0.9], 0.95) is None)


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
    test_row_ops_positive_control()
    test_probe_read_capture()
    test_cross_addr_swap()
    test_power_shares()
    test_level0_theorem()
    n_bad = sum(1 for _, o in OK if not o)
    print(f"\n{len(OK) - n_bad}/{len(OK)} passed")
    if n_bad:
        sys.exit(1)
    print("ALL 8E2 TESTS PASS")
