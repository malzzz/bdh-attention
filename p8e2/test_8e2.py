"""Self-tests for the 8E.2 instrument.  CPU-only (P8E2_DEV=cpu).

Run:  PYTHONPATH=. P8E2_DEV=cpu CUDA_VISIBLE_DEVICES= python p8e2/test_8e2.py
Must end 'ALL 8E2 TESTS PASS'.
"""

from __future__ import annotations

import contextlib
import io
import json
import random
import sys
import tempfile
from argparse import Namespace

import numpy as np
import torch

from p7.modeling import BDH, BDHConfig, rope as rope_fn
from p7.ledger import run_with_ledger, ledger_identity_check
from p7.data import V

import p8e2.analyze_rand as RA
import p8e2.causal as CA
import p8e2.monosem as MS
import p8e2.power as PW
import p8e2.run_8e2 as R8
import p8e2.run_power as RP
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


# ------------------------------------- P3 / P4 lanes (correction pass 2)
# `run_power.py randbig|padset` and `analyze_rand.py` were added after the
# battery ran and shipped without coverage.  The address sets those stages
# build are NOT written to their JSONs, so the only way to check that the
# construction is the one the record describes is to record the calls the
# stage makes into `causal.with_rows`.  The stages themselves are driven
# unmodified on a tiny CPU model, with only the m/pad grids scaled to the
# toy level (the committed grids address 32 768 addresses; this one has
# 128) -- the RNG streams, the set construction and the scoring path are
# the committed code.


class _Calls:
    """Every (state, level, mode, units) with_rows was called with, in call
    order, and every episode build_episode returned."""

    def __init__(self):
        self.rows = []
        self.eps = []


def _units(hh, nn, N):
    hh = torch.as_tensor(hh).reshape(-1).cpu().numpy().astype(np.int64)
    nn = torch.as_tensor(nn).reshape(-1).cpu().numpy().astype(np.int64)
    return hh * N + nn


def _drive_stage(stage, tmp, consts, arm="i1", nep=6, c0=0, c1=2):
    model = tiny("raw", seed=17)
    calls = _Calls()
    save_rp = {k: getattr(RP, k) for k in list(consts) + ["OUT",
                                                          "_load_lstar"]}
    save_load, save_wr, save_be = R8.load_arm, CA.with_rows, CO.build_episode

    def wr(st, lv, hh, nn, mode, **kw):
        calls.rows.append((st, lv, mode, _units(hh, nn, model.N)))
        return save_wr(st, lv, hh, nn, mode, **kw)

    def be(*a, **k):
        ep = save_be(*a, **k)
        calls.eps.append(tuple(ep["toks"]))
        return ep

    try:
        for k, v in consts.items():
            setattr(RP, k, v)
        RP.OUT = tmp
        RP._load_lstar = lambda: model.config.n_layer - 1
        R8.load_arm = lambda a: (model, {}, {})
        CA.with_rows, CO.build_episode = wr, be
        fn = {"randbig": RP.stage_randbig, "padset": RP.stage_padset}[stage]
        with contextlib.redirect_stdout(io.StringIO()):
            fn(Namespace(arm=arm, c0=c0, c1=c1, nep=nep, force=True))
    finally:
        for k, v in save_rp.items():
            setattr(RP, k, v)
        R8.load_arm, CA.with_rows, CO.build_episode = (save_load, save_wr,
                                                       save_be)
    return model, calls


def test_randbig_lane():
    """P3: the random m-set must be drawn from a stream that is independent
    of the episode RNG (so the lane scores the causal leg's own episodes),
    reproducible from `RAND_SEED + ci`, and paired with the oracle's top-m
    at the same size inside the same episode -- the pairing is what makes
    the comparison matched."""
    ms, bands = [4, 16], [(32, 64)]
    with tempfile.TemporaryDirectory() as tmp:
        model, calls = _drive_stage("randbig", tmp,
                                    {"M_RAND": ms, "BANDS": bands})
        A = model.N * model.config.n_head
        per_ep = len(ms) * 2 + len(bands)
        used = [json.load(open(f"{tmp}/randbig_i1_c{ci}.json"))["n_used"]
                for ci in (0, 1)]
        check("randbig scores episodes and calls with_rows once per set",
              all(u > 0 for u in used)
              and len(calls.rows) == sum(used) * per_ep,
              f"n_used {used}, {len(calls.rows)} calls")

        seeded = matched = same_ep = nested = band_ok = True
        first = []
        k = 0
        for ci, n in zip((0, 1), used):
            nrng = np.random.default_rng(RP.RAND_SEED + ci)
            per_c = []
            for _ in range(n):
                perm = nrng.permutation(A)
                blk = calls.rows[k:k + per_ep]
                k += per_ep
                same_ep &= all(b[0] is blk[0][0] for b in blk)
                for j, m in enumerate(ms):
                    r_u, f_u = blk[2 * j][3], blk[2 * j + 1][3]
                    seeded &= np.array_equal(r_u, perm[:m])
                    matched &= (len(r_u) == m and len(f_u) == m
                                and len(set(r_u.tolist())) == m
                                and len(set(f_u.tolist())) == m
                                and r_u.max() < A and f_u.max() < A)
                nested &= (set(blk[0][3].tolist()) <= set(blk[2][3].tolist())
                           and set(blk[1][3].tolist())
                           <= set(blk[3][3].tolist()))
                b_u = blk[-1][3]
                band_ok &= (len(b_u) == bands[0][1] - bands[0][0]
                            and not set(b_u.tolist()) & set(
                                blk[3][3].tolist()))
                per_c.append(blk[0][3])
            first.append(per_c)

        check("random address sets replay np.random.default_rng"
              "(RAND_SEED + ci)", seeded)
        check("random and oracle sets are matched in size, m distinct "
              "addresses of the level", matched)
        check("the m-grid sets are nested prefixes of one ranking", nested)
        check("the rank band is sized b1-b0 and disjoint from the top-m",
              band_ok)
        check("the random and oracle sets at each m hit the SAME episode "
              "state", same_ep)
        drawn = [tuple(u.tolist()) for u in first[0]]
        check("a fresh random set is drawn per episode",
              len(set(drawn)) == len(drawn))
        check("the address seed varies with the concept",
              first[0][0].tolist() != first[1][0].tolist())
    return calls


def test_padset_lane():
    """P4: the padded set is the oracle's own top-k padded from its inert
    tail -- disjoint from the ranks it pads past, free of duplicates, and
    exactly PAD_M addresses.  §6A.5 reads the result as a same-size
    competitor, which is only true if the set really is same-size."""
    consts = {"PAD_M": 32, "PAD_HEAD": 8, "PAD_FROM": 64}
    with tempfile.TemporaryDirectory() as tmp:
        model, calls = _drive_stage("padset", tmp, consts)
        A = model.N * model.config.n_head
        used = [json.load(open(f"{tmp}/padset_i1_c{ci}.json"))["n_used"]
                for ci in (0, 1)]
        check("padset scores episodes and ablates three sets per episode",
              all(u > 0 for u in used) and len(calls.rows) == sum(used) * 3,
              f"n_used {used}")
        size = uniq = pads = tail = same_ep = True
        for i in range(0, len(calls.rows), 3):
            head, orc, pad = (r[3] for r in calls.rows[i:i + 3])
            same_ep &= all(r[0] is calls.rows[i][0]
                           for r in calls.rows[i:i + 3])
            size &= (len(head) == consts["PAD_HEAD"]
                     and len(orc) == consts["PAD_M"]
                     and len(pad) == consts["PAD_M"])
            uniq &= (len(set(pad.tolist())) == consts["PAD_M"]
                     and pad.max() < A)
            pads &= set(head.tolist()) <= set(pad.tolist())
            tail &= not (set(pad.tolist()) - set(head.tolist())
                         ) & set(orc.tolist())
        check("the padded set is exactly PAD_M addresses", size)
        check("the padded set has no duplicate address", uniq)
        check("the padded set contains the oracle's top PAD_HEAD", pads)
        check("its padding is drawn from beyond the oracle's own top PAD_M",
              tail)
        check("all three padset sets are scored in the same episode",
              same_ep)
    check("the COMMITTED pad constants build a same-size set from the "
          "oracle's inert tail",
          (RP.PAD_M, RP.PAD_HEAD, RP.PAD_FROM) == (8192, 2048, 16384)
          and RP.PAD_M - RP.PAD_HEAD == 6144
          and RP.PAD_FROM >= RP.PAD_M
          and RP.PAD_FROM + (RP.PAD_M - RP.PAD_HEAD) <= 32768,
          f"ranks [0,{RP.PAD_HEAD}) + [{RP.PAD_FROM},"
          f"{RP.PAD_FROM + RP.PAD_M - RP.PAD_HEAD})")
    return calls


def test_stage_episode_streams(rb, pad):
    """The P3 lane's claim that it scores the causal leg's own episodes
    rests on the random ADDRESS draws not perturbing the episode RNG.
    `randbig` draws from numpy per episode and `padset` draws nothing; on
    the same seeds their episode streams must be identical."""
    check("the address stream leaves the episode stream untouched "
          "(randbig episodes == padset episodes)",
          len(rb.eps) > 0 and rb.eps == pad.eps,
          f"{len(rb.eps)} episodes")


# --------------------------------------------- analyze_rand aggregation
# Two synthetic concepts with hand-chosen per-episode arrays.  Concept 0
# has 4 episodes, concept 1 has 2, so an episode-pooled mean and a mean of
# concept means differ -- which is the aggregation rule under test.  With
# exactly two clusters the concept-clustered bootstrap resamples
# {00, 01, 10, 11}, each pair at probability 1/4..1/2, so its 2.5/97.5
# quantiles are the single-concept statistics exactly, hand-computable
# without replaying the resampler.
_EM = {
    0: {"noop": [1, 1, 1, 1], "delfact_l": [0, 0, 0, 0],
        "fact_abl_m4": [1, 1, 1, 0], "rand_abl_m4": [1, 1, 1, 1],
        "fact_abl_m16": [0, 0, 0, 0], "rand_abl_m16": [1, 1, 0, 0],
        "band_abl_32_64": [1, 1, 1, 1]},
    1: {"noop": [1, 1], "delfact_l": [0, 0],
        "fact_abl_m4": [0, 0], "rand_abl_m4": [1, 1],
        "fact_abl_m16": [0, 0], "rand_abl_m16": [1, 0],
        "band_abl_32_64": [1, 1]},
}
_CAP = {0: 0.2, 1: 0.8}
_PAD_EM = {
    0: {"noop": [1, 1, 1, 1], "delfact_l": [0, 0, 0, 0],
        "orc_m2048": [1, 1, 1, 1], "orc_m8192": [1, 1, 1, 1],
        "pad_m8192": [0, 0, 0, 0]},
    1: {"noop": [1, 1], "delfact_l": [0, 0], "orc_m2048": [1, 1],
        "orc_m8192": [1, 1], "pad_m8192": [0, 0]},
}


def _synth(tmp):
    ms, bands = [4, 16], [[32, 64]]
    for ci in (0, 1):
        n = len(_EM[ci]["noop"])
        sh = {}
        for m in ms:
            for tag in ("rand", "fact"):
                sh[f"{tag}_cap_m{m}"] = [_CAP[ci]] * n
                sh[f"{tag}_rem_m{m}"] = [_CAP[ci] / 2] * n
        sh["band_cap_32_64"] = [0.0] * n
        sh["band_rem_32_64"] = [0.0] * n
        with open(f"{tmp}/randbig_i1_c{ci}.json", "w") as f:
            json.dump({"arm": "i1", "ci": ci, "lstar": 5, "n_used": n,
                       "m_grid": ms, "bands": bands, "n_addr_level": 32768,
                       "em": _EM[ci], "shares": sh}, f)
        with open(f"{tmp}/padset_i1_c{ci}.json", "w") as f:
            json.dump({"arm": "i1", "ci": ci, "n_used": n, "pad_m": 8192,
                       "pad_head": 2048, "pad_from": 16384,
                       "em": _PAD_EM[ci],
                       "shares": {k + "_cap": [_CAP[ci]] * n
                                  for k in _PAD_EM[ci]}}, f)
        # the committed causal leg, for the within-episode identity check:
        # concept 0 disagrees on one episode, concept 1 on none
        com = list(_EM[ci]["noop"])
        if ci == 0:
            com[-1] = 0
        with open(f"{tmp}/causal_i1_c{ci}.json", "w") as f:
            json.dump({"ci": ci, "em": {"noop": com}}, f)


def _with_out(tmp, fn):
    old = RA.OUT
    try:
        RA.OUT = tmp
        with contextlib.redirect_stdout(io.StringIO()):
            return fn()
    finally:
        RA.OUT = old


def test_analyze_rand_aggregate():
    with tempfile.TemporaryDirectory() as tmp:
        _synth(tmp)
        rep = _with_out(tmp, RA.rand_report)
        a = rep["arms"]["i1"]
        check("analyze_rand pools EPISODES across concepts, not concept "
              "means", a["n_episodes"] == 6 and a["n_concepts"] == 2
              and a["noop"] == 1.0 and a["delfact_l"] == 0.0
              and a["ceiling"] == 1.0)
        f4 = a["by_m"]["4"]["fact"]
        check("Delta/Ceiling is computed on the pooled episodes",
              abs(f4["em_abl"] - 0.5) < 1e-12
              and abs(f4["ratio"] - 0.5) < 1e-12, f4["ratio"])
        check("captured/removed shares pool episode-wise too",
              abs(f4["captured_share_of_fact_contribution"] - 0.4) < 1e-12
              and abs(f4["removed_share_of_level_read"] - 0.2) < 1e-12,
              f4["captured_share_of_fact_contribution"])
        check("the CI is the CONCEPT-clustered bootstrap "
              "(hand-computed [0.25, 1.0] from the two clusters)",
              abs(f4["ratio_ci"][0] - 0.25) < 1e-12
              and abs(f4["ratio_ci"][1] - 1.0) < 1e-12, f4["ratio_ci"])
        r16 = a["by_m"]["16"]["rand"]
        check("a statistic equal in both concepts gets a degenerate CI",
              abs(r16["ratio"] - 0.5) < 1e-12
              and r16["ratio_ci"] == [0.5, 0.5], r16["ratio_ci"])
        recs = _with_out(tmp, lambda: RA._load("randbig", "i1"))
        pt = RA._ratio_ci(recs, "fact_abl_m4")[0]
        check("the reported ratio is the bootstrap's own point estimate",
              abs(pt - f4["ratio"]) < 1e-12, pt)
        bd = a["bands"]["32_64"]
        check("the band row carries its size and its own ratio",
              bd["size"] == 32 and bd["ratio"] == 0.0
              and bd["em_abl"] == 1.0)
        check("the per-episode noop identity is counted against the "
              "committed causal leg",
              a["per_episode_noop_identity_vs_committed_causal"] == [5, 6])
        check("the reading block reads the largest m on the grid",
              a["reading"]["m"] == 16
              and a["reading"]["random_ratio"] == r16["ratio"]
              and a["reading"]["size_confound_excluded"] is False)
        pad = _with_out(tmp, RA.pad_report)["arms"]["i1"]
        check("pad_report scores the same-size competitor against the "
              "oracle's own top-m",
              pad["sets"]["pad_m8192"]["size"] == 8192
              and abs(pad["margin_pad_minus_oracle"] - 1.0) < 1e-12
              and pad["same_size_set_beats_the_oracle"] is True,
              pad["margin_pad_minus_oracle"])


def test_analyze_rand_leaves_power_curve():
    """The record states as a deliberate property that the P3/P4
    aggregator does not rewrite `power_curve.json`, whose committed values
    the record and an independent referee have already checked.  Enforced
    here rather than promised: main() runs with a sentinel in place."""
    with tempfile.TemporaryDirectory() as tmp:
        _synth(tmp)
        sentinel = b'{"committed": "do not touch"}'
        with open(f"{tmp}/power_curve.json", "wb") as f:
            f.write(sentinel)
        _with_out(tmp, RA.main)
        with open(f"{tmp}/power_curve.json", "rb") as f:
            after = f.read()
        check("analyze_rand.main does NOT write power_curve.json",
              after == sentinel)
        got = json.load(open(f"{tmp}/randbig.json"))
        check("analyze_rand.main writes randbig.json with both blocks",
              "i1" in got["arms"] and "P4_oracle_is_not_a_supremum" in got)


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
    _rb = test_randbig_lane()
    _pad = test_padset_lane()
    test_stage_episode_streams(_rb, _pad)
    test_analyze_rand_aggregate()
    test_analyze_rand_leaves_power_curve()
    n_bad = sum(1 for _, o in OK if not o)
    print(f"\n{len(OK) - n_bad}/{len(OK)} passed")
    if n_bad:
        sys.exit(1)
    print("ALL 8E2 TESTS PASS")
