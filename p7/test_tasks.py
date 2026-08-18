"""P8 task-generator validation (package T1), run before any mixture/PAR
training (repo method: instrument validation before interpretation).
Covers: V3.1 prefix-compatibility, REC byte-identity through the
_draw_episode refactor (golden hashes recorded on the pre-edit code at
commit f6d5362), generator determinism, held-out discipline property
tests (R6), single-probe invariant (R3), recency-decorrelation forcing
(R2), length constancy across rebind counts (R13), FF replay ground
truth + randomized command->probe distance (R2/T10), PAR decorrelation
statistics (R15) incl. the unary-reference variant (T22), the
mixture/aligned batching contracts, and the family-pure umix/ffmix
mixture configurations (task_designs.md §3) incl. golden-hash
byte-identity of the frozen §4 `mix` stream through them."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from p7.data import V, EOS, Streamer, held_out, lm_episode
from p7.data_tasks import (P8_TOKENS, V31, FF_FLIPS_HI, FF_S1_END,
                           FF_S2_END, GAP_HI, LONG_TAIL, MIX_FRACS,
                           MIX_REC, MIX_U, MIX_FF, MIX_LM, PAR_BODY,
                           PAR_BAND, PAR_RAMP_END, PAR_RUN_C_EVEN,
                           PAR_RUN_C_ODD, PAR_RUN_P_HI, PAR_RUN_P_LO,
                           PAR_WARM_END, PAR_WARM_HI, PAR_WARM_LO,
                           U_RAMP_END, U_ROW_MAX, U_STAGE0_END,
                           U_STAGE0_GEOM, U_TARGET,
                           MixedStreamer, ParStreamer,
                           ff_eval_episodes, ff_stage_v1, ff_train_row,
                           make_ff_episode, make_par_episode,
                           make_par_running_episode, make_u_episode,
                           par_eval_episodes, par_row, par_running_row,
                           par_running_eval_episodes, par_stage_v1,
                           u_eval_episodes, u_stage_v1, u_train_row)

# sha256 over 40 (B=8, T=512) cpu batches (x, y, m), recorded by
# scratchpad/golden_stream.py on the PRE-refactor p7/data.py at commit
# f6d5362 (branch fable-phase8) — REC under default flags must stay
# byte-identical through the P8 extension point.
GOLDEN_F1_SEED2 = "58530fd21c2bce6b1984a8ad73f1f19405bc8b0b6b8e8cf9c2eedc7e4bf7039e"
GOLDEN_F3_SEED1 = "8d39f754004d98ef5e5e734f595798ca90ce4dec38897f2ea4a2f8a8324faa81"

# Same, over 40 MixedStreamer("mix") batches. SUPERSEDED ONCE, by an
# INTENTIONAL distribution change, not by drift: the Amendment 2 lane
# change moved FF from the packed lane to the episode-aligned lane, which
# re-tiles every packed window, so the pre-change goldens
#   seed 17  27bfc54a9d3b04d6899a9eb1c0e7a7c304f206d3447d965aac083fa7237032e4
#   seed 23  5462ffd21771596b06d3bf2105710bf0175418724028f8e35c576c4e151ef340
# (recorded at 775761b, and correctly unchanged by the umix/ffmix
# generalization at 9208d9c — that one WAS byte-identical) are retired
# here. Any future mismatch against the values below is drift again and
# must be treated as a regression, not regenerated.
GOLDEN_MIX_SEED17 = "932b321bfdf8f4a129df0ccfb3cd132e02e601173c3cd52d42c2f546dd811ef0"
GOLDEN_MIX_SEED23 = "791b8875a93edf99eb9cdbdc2bc44e9c331746e93adcb5d4418fc815143655b5"

# Same, over 40 family-pure MixedStreamer batches. Recorded on the
# PRE-vg3 tree (commit 0f14deb) and re-verified byte-identical after the
# vg3 U-ladder knobs landed: with every knob at its default the U train
# lane consumes the identical rng sequence. These are the drift tripwire
# for the family-pure validity instrument (there was no umix/ffmix
# golden before vg3 — umix tests were structural only).
GOLDEN_UMIX_SEED31 = "4a96873ce14ec19561849a530aeb243cd07091cd9ec9b4f2ab5b61fab0999d23"
GOLDEN_FFMIX_SEED31 = "5664b4b917401d0877c57cf98053aeaf96871a4e56ed05f91c94771b82b505cb"

# vg3 FF wave (remedy_proposals_draft.md §2): NEW recipe names, so these
# are ADDED goldens and nothing above is retired — the four hashes above
# are re-asserted unchanged by test_family_pure_mixtures. ffcur at its
# TERMINAL stage (flips_hi = FF_FLIPS_HI = the binding D8 law) is
# byte-identical to ffmix at the same seed, which is the vector-identity
# claim made executable; S1/S2 are the curriculum's own streams.
GOLDEN_FFMIX90_SEED31 = "dc66602fb9ef771cb6ed56b6df1c0fac0c15e7dcc14ff3a4822d69587f4ac249"
GOLDEN_FFCUR_S1_SEED31 = "fa8db1499150cbacc50876373c4fe66ad36cef3df8ae90b7f1f8f8ce41160985"
GOLDEN_FFCUR_S2_SEED31 = "ca230dda6e8c1100c5e39f8c0a9fd4e5f12d6dd2c1dc44b226288052c59c9afc"

# sha256 over the FF EVAL pools' (ctx, probe, answer, probe_key, R, dist,
# ep_len) — the Amendment-2 byte-identity procedure applied to FF, since
# make_ff_episode is shared by the eval path (ff_eval_episodes) and the
# vg3 flips_hi knob passes through it. All ten R cells of the §4.2 sweep
# formula seed = 777 + 200 + R; the six COMMITTED cells (task_designs.md
# §4.2: R in {3,4,6,8,10,12} -> 980/981/983/985/987/989) are a subset.
# Recorded on the pre-vg3-FF tree (commit d2994a0) and re-verified after
# the wiring landed.
FF_POOL_SHAS = {
    (980, 3): "0f34baf382ea69c461caf1e689422d0041660dd2efe1c31203888f8b97c0eb92",
    (981, 4): "36da03f34290e7a03d3e5ddaf4eaa2ab33ec411eb50ede483b7ba9716977582d",
    (982, 5): "776c8edf041814021a35c2bf64b603f0e2ff7212eb9b5ed371729f8c63bf9a80",
    (983, 6): "d7488b55de0c00d6965523aa843bdf20a7c6264d15a56fbff2f7762870fe7b5b",
    (984, 7): "d34aa44c9cf656e8786ed0bca433a60c319d726c8e90371fa4249d5e5136bbc1",
    (985, 8): "b12dbe9329faf4abfe9ec8e02f79ed00dce8e63fa24a7cc012723015f112b122",
    (986, 9): "22b7dad0c4609d3b88a087c641a1de527689eef7fb5eca723e46bfb58cb3571e",
    (987, 10): "72b0947e51de9cb548d9deb7b1cd825b3574f33da1457925ba0fe996d62e6791",
    (988, 11): "ed1e833cd1d98b92422fb5154a9da5f67cbcca9a2b629f26d32685343d216c6c",
    (989, 12): "4285d774a0ae49ccd795aa2dad90f47ae99c5e0ac00eed6e9e2a31b8d713d9a2",
}
FF_COMMITTED_CELLS = (980, 981, 983, 985, 987, 989)

# sha256 over the U EVAL pools' (ctx, probe, answer, probe_kind,
# post_writes) — the Amendment-2 byte-identity procedure, pinned in the
# suite because make_u_episode is shared by the eval path (u_eval_
# episodes) and every vg3 knob passes through it. Six plain gate cells
# (seed = 777 + 100 + 10K + R) + the two committed straddle cells.
U_POOL_SHAS = {
    (898, 2, 1): "29ba97eed01605807bea1fa65d9a3c668a18132a89e3654f6dbcb67e08378856",
    (899, 2, 2): "4d9f85be17c01e8e969a7bf242b0fdd26c947b560b03d1a3a007091bda1a5caa",
    (900, 2, 3): "8afae5f4349cf08f7ba435db2c656f833d2c522f6abdc129e5d76df059c4a3d7",
    (901, 2, 4): "f9f6450d9642184ab163629f53d2d3c2ae0f776d62ab9ffc3f0608b3de93d1f3",
    (908, 3, 1): "2b15d187f14dc527626feef7840c8e493172ac209caca1d67afe22b21f2f7765",
    (918, 4, 1): "e0759ca5dd4d7fa6381754184dda0de5f0e13037c855ba81bc58a40e00ad26af",
}
U_STRADDLE_SHAS = {
    (948, 2, 1): "2f6a873228853f64727a33a4c7014ed629e558db81515e7c72eca80dc6089232",
    (951, 2, 4): "11caf652f4142a3b8d8f4f7287bd01fcb9af5d59dc52dc22c317429b321a721f",
}

# vg3 PAR head-to-head (remedy_proposals_draft.md §3). sha256 over the
# PAR EVAL pools' (ctx, probe, answer, k, last_mark_pos, ep_len) at every
# committed §4.3 curve cell (seed = 777 + 300 + k), plain AND unary,
# n=256 — RECORDED ON THE PRE-vg3-PAR TREE (commit 6dbedb5) and
# re-verified after the k-curriculum / running-parity wiring landed. Both
# arms are TRAIN-lane changes: make_par_episode's k_lo reaches the draw
# path only (eval passes k explicitly) and the running law is a separate
# generator, so every byte here must be unchanged. The same table is
# printed by results/p8/bench/par_curriculum_shortcuts.py PART E.
PAR_CELLS = (0, 1, 3, 4, 7, 8, 15, 16, 23, 24, 31, 32, 47, 48, 63, 64)
PAR_POOL_SHAS = {
    (1077, 0): "8af0f2a0e0cd65a25688609848a1923eff065dd9ca25cfd69bd4f982614e6417",
    (1078, 1): "9b20d7616e9c42ef9c2ede6d32ae8870ddd571b29a7899778b97ee5dd5f33f17",
    (1080, 3): "d7ac88551854a8d600d716fb633ec66c5d803e63ff53fe13231f42f9be5982fb",
    (1081, 4): "5dad45c4490ba83a665e8b0c5f760c5fb468aa1c812b848aa6e96786c329c062",
    (1084, 7): "83718c6d2f1ef2d9f807ce6cd9485a9c8ffce24381c61011cce29896ff452525",
    (1085, 8): "39f6e0cacee2b596a8fcf613ba1283891b2e552d1601c8c3a3783e9767bda39b",
    (1092, 15): "15a29a39abe51282517febc5b3e14a51633a3e323be2a1dad5207b5d2519feac",
    (1093, 16): "080f27b41a04051664bcb271825db6d23ff6651625b186c0e72d42bcee69a18e",
    (1100, 23): "687bf72becb1f1f27ba0a6eaa98f7718b97a4aa49f7187671d3d55f2e2783760",
    (1101, 24): "9a82c17c65d9eda02577263228cfba8f67269df51faffe750f84cc0151871676",
    (1108, 31): "c6bc1d9590f32a7d630168c91579706944890e6f676efca271c99fca38bd5c7d",
    (1109, 32): "7dc0d88f0e0879d777997e4313c0f7472fe15e267970b9c514d18d832f91e1a1",
    (1124, 47): "3f949400221f4ec2e87b0f93dae4f62e62b846dbbff8667f20e60cd7b483cbb5",
    (1125, 48): "4f78b9b8a399d8daf606efc54de48388cc535567e9af992b1de7a09396651d35",
    (1140, 63): "e50aaf1c27558791eb661b4ca1b1940ba42442e28c21498a213b2265493f039e",
    (1141, 64): "adfadfde18e65d0a783023fb43118c94e0af4e5b1b20bdb81eb6c501b6b80bb6",
}
PAR_UNARY_POOL_SHAS = {
    (1077, 0): "d31daa43b865500833a2c110160dba60b2e92dd332ca110686c2d8a5b29d5e16",
    (1078, 1): "f67b04bd2dfedab6ad718ce2f00a14cf7a053f86e7ab3a6bbd2a1e66a678413f",
    (1080, 3): "dd61c5ff5828e4103b0f672232a2476f07ee43e0c2b4b552bb4d8bb9fcb89fe7",
    (1081, 4): "17a0f51f32656026175b5752464978c3f1d22b5ddae6f7713bed6554095d8a59",
    (1084, 7): "0fdf7cf261702586903a880987cd941d982d040ea316684a3ceb32dfd02c7ffd",
    (1085, 8): "93612a26a8ec720997e2cfa85d10dc4358d5e34b7166f98e7c3d43bdbd8f89ae",
    (1092, 15): "2e58a99397b9af131347cd6f24e0a82f2d3a73976bae36c49502ce21f0a99c90",
    (1093, 16): "b15ba6732f7411d8d3606874941473c33aedb835df68bef09ac4c28026a313d0",
    (1100, 23): "0356d901fe9b698d2d207e16aebe9cbcf4154d4957c18e396a1e0af84044eca2",
    (1101, 24): "8f1ab8cca715754911c01b9807f421635917800e80be9b45450dc17a8490088c",
    (1108, 31): "b0350f66197209545900ec7003f2f0e0633829b43a540dbe272b34b7818867b5",
    (1109, 32): "111391bdc21d3517bf1f439764ee0995e287db7070ec84008603565303c30419",
    (1124, 47): "0ac9a6b7a50bd992de98b619f55a0e9e4777b7ead02251e94cf607022f594fdc",
    (1125, 48): "97a1acdd4b4fbbc595ef0bdbc062aec51b2b18f78c7c106f238d951ce78b0c56",
    (1140, 63): "99063226b1aad690ecd75ce2e773ee2c41eab8b37eb52b222407e73bfcf257cf",
    (1141, 64): "f0893bff0c9b893fad1db012cf195eef427ab4eeb643bb5a79b9dae83ec3af20",
}

# sha256 over 40 (B=8, T=512) ParStreamer batches, the _stream_sha
# geometry. NO PAR stream golden existed before vg3 (test_par_streamer
# was statistical only), so these are ADDED, never retired — the first
# two are RECORDED ON THE PRE-vg3-PAR TREE (6dbedb5) and re-asserted
# here: k_lo defaults to 0 and the running coin is only drawn when
# running_frac > 0, so the default PAR stream is bit-exact through both
# arms. The third is the vg3 PAR2 remedy configuration's own golden.
GOLDEN_PAR_SEED31 = "738413cd070d81aca70799b64c4945956b4f21d3491a008e08fdaec530a76f2b"
GOLDEN_PAR_UNARY_SEED31 = "b3b3963c7186fb0d92fa869624b00dd56afb6b4235880d6dcd86fc1e6e4e80fb"
GOLDEN_PAR_RUN50_SEED31 = "5fbff9cb0169f937c2e7f2a43b3499a8066d488ace5c5efa75362aec539d0af0"


def _u_pairings(ep):
    """Every pairing in a U episode: current, superseded, distractor
    (R6's 'every pairing' predicate surface)."""
    return [(ep["a_key"], v) for v in ep["a_vals"]] + ep["d_pairs"]


def test_vocab_v31():
    assert V31.size == V.size + len(P8_TOKENS)
    for i in range(V.size):
        assert V31.itos[i] == V.itos[i], f"prefix broken at id {i}"
    for j, w in enumerate(P8_TOKENS):
        assert V31.stoi[w] == V.size + j, "append-only order broken"
    # REC/LM token strings encode identically under either vocab
    rng = random.Random(0)
    for _ in range(20):
        ids, _ = lm_episode(rng)
        toks = [V.itos[i] for i in ids]
        assert V31.enc(toks) == ids
    print(f"vocab v3.1 OK: {V.size} -> {V31.size} "
          f"(+{len(P8_TOKENS)} appended, prefix identical)")


def test_rec_byte_identity():
    import hashlib
    for seed, recipe, want in ((2, "f1", GOLDEN_F1_SEED2),
                               (1, "f3", GOLDEN_F3_SEED1)):
        s = Streamer(seed) if recipe == "f1" else Streamer(seed,
                                                           recipe=recipe)
        h = hashlib.sha256()
        for _ in range(40):
            x, y, m = s.batch(8, 512, "cpu")
            h.update(x.numpy().tobytes())
            h.update(y.numpy().tobytes())
            h.update(m.numpy().tobytes())
        assert h.hexdigest() == want, \
            f"REC stream changed ({recipe} seed={seed}) — refactor broke " \
            "byte-identity with the pre-edit streamer"
    print("REC byte-identity OK (f1+f3 golden hashes match pre-refactor)")


def test_determinism():
    a = u_eval_episodes(5, 2, 1, 50)
    b = u_eval_episodes(5, 2, 1, 50)
    assert a == b, "u_eval_episodes not deterministic"
    assert ff_eval_episodes(7, 4, 50) == ff_eval_episodes(7, 4, 50)
    assert par_eval_episodes(9, 17, 50) == par_eval_episodes(9, 17, 50)
    s1, s2 = MixedStreamer(11), MixedStreamer(11)
    for _ in range(30):
        x1, y1, m1 = s1.batch(8, 512, "cpu")
        x2, y2, m2 = s2.batch(8, 512, "cpu")
        assert torch.equal(x1, x2) and torch.equal(y1, y2) \
            and torch.equal(m1, m2), "MixedStreamer not deterministic"
    p1, p2 = ParStreamer(13), ParStreamer(13)
    for _ in range(10):
        x1, _, m1 = p1.batch(8, 512, "cpu")
        x2, _, m2 = p2.batch(8, 512, "cpu")
        assert torch.equal(x1, x2) and torch.equal(m1, m2)
    print("determinism OK (U/FF/PAR evals, MixedStreamer, ParStreamer)")


def _parse_facts(toks):
    """Independent replay of 'the word for K is V .' writes from raw
    context tokens (ground truth for answers and post_writes)."""
    out = []
    for i in range(len(toks) - 6):
        if (toks[i:i + 3] == ["the", "word", "for"]
                and toks[i + 4] == "is" and toks[i + 6] == "."):
            out.append((toks[i + 3], toks[i + 5], i + 5))
    return out


def test_u_generator():
    rng = random.Random(1)
    kinds = {"latest": 0, "retain": 0}
    for _ in range(400):
        K, R = rng.randint(2, 4), rng.randint(1, 4)
        ep = make_u_episode(rng, K, R, pool="train")
        assert not any(held_out(k, v) for k, v in _u_pairings(ep)), \
            "train episode contains a held-out pairing (R6)"
        # replay ground truth from raw tokens
        facts = _parse_facts(ep["ctx"])
        assert len(facts) == len(ep["events"])
        final = {}
        for k, v, _p in facts:
            final[k] = v
        assert ep["answer"] == final[ep["probe_key"]], "answer wrong"
        last_p = max(p for k, v, p in facts if k == ep["probe_key"])
        post = sum(1 for k, v, p in facts if p > last_p)
        assert post == ep["post_writes"], "post_writes metadata wrong"
        assert ep["dist"] == len(ep["ctx"]) + len(ep["probe"]) - last_p
        kinds[ep["probe_kind"]] += 1
        # single-probe invariant (R3): one supervised token per row
    frac = kinds["latest"] / sum(kinds.values())
    assert 0.4 < frac < 0.6, f"probe coin off: latest frac {frac}"
    for _ in range(100):
        ids, mask = u_train_row(rng)
        assert sum(mask) == 1 and mask[-2] == 1, "single-probe broken"
        assert ids[-1] == V31.stoi["<eos>"]
    # held-out pool: EVERY pairing held out (R6)
    for ep in u_eval_episodes(3, 4, 4, 60):
        assert all(held_out(k, v) for k, v in _u_pairings(ep)), \
            "eval episode has a non-held-out pairing (R6)"
    # force_post forcing (R2)
    for _ in range(100):
        K, R = rng.randint(2, 4), rng.randint(1, 4)
        assert make_u_episode(rng, K, R, force_post=True)[
            "post_writes"] >= 1
        assert make_u_episode(rng, K, R, force_post=False)[
            "post_writes"] == 0
    eps = u_eval_episodes(4, 2, 1, 300)
    decor = sum(1 for e in eps if e["post_writes"] >= 1) / len(eps)
    assert decor >= 1 / 3, f"decorrelation cell frac {decor} < 1/3 (R2)"
    # straddle (T5): d1 before first rebind AND after last rebind; at
    # K=2 a forced post-restate same-pairing write of the non-probed
    # key follows the restate (SH-U2 / D7 amended), so the restate is
    # never the final fact and neither probe kind is a 2-fact read
    for _ in range(100):
        ep = make_u_episode(rng, 2, 2, pool="train", straddle=True)
        d1, v1 = ep["d_pairs"][0]
        occ = [i for i, e in enumerate(ep["events"]) if e[0] == d1]
        a_idx = [i for i, e in enumerate(ep["events"])
                 if e[0] == ep["a_key"]]
        chain = a_idx[:3]           # R=2 -> 3 chain (rebind) events
        assert occ[0] < chain[1] <= chain[-1] < occ[1], \
            "straddle evidence does not straddle the rebind block"
        if ep["probe_kind"] == "retain":
            assert ep["probe_key"] == d1, "straddle retain probes d1"
            assert len(occ) == 2 and len(a_idx) == 4
            assert ep["events"][-1] == (ep["a_key"], ep["a_vals"][-1]), \
                "forced post-restate a-write missing (SH-U2)"
            assert ep["post_writes"] >= 1, \
                "emit-latest survives on straddle-retain (SH-U2)"
        else:
            assert len(occ) == 3 and len(a_idx) == 3
            assert ep["events"][-1] == (d1, v1) \
                and ep["events"][-2] == (d1, v1), \
                "restate + forced d1-write missing (SH-U2)"
    # SH-U2 eval-cell regression at the committed straddle seeds: the
    # positional readouts the referee measured at EM 1.000 are dead
    for seed, R in ((948, 1), (951, 4)):
        eps = u_eval_episodes(seed, 2, R, 128, straddle=True)
        ret = [e for e in eps if e["probe_kind"] == "retain"]
        lat = [e for e in eps if e["probe_kind"] == "latest"]
        assert all(e["events"][-1][1] != e["answer"] for e in ret), \
            "emit-latest solves straddle-retain (SH-U2)"
        assert all(e["events"][-2][1] != e["answer"] for e in lat), \
            "emit-second-latest solves straddle-latest (SH-U2)"
        assert all(e["post_writes"] >= 1 for e in eps)
    print(f"U generator OK: 400 replayed (latest frac {frac:.2f}), "
          f"heldout/train pools, force_post, decor frac {decor:.2f}, "
          "straddle geometry, single-probe rows")


def test_u_lengths():
    stats = {}
    for K, R in ((2, 1), (4, 4)):
        rng = random.Random(42)
        lens, dists = [], []
        for _ in range(400):
            ep = make_u_episode(rng, K, R, pool="train")
            lens.append(ep["ep_len"])
            dists.append(ep["dist"])
        lens.sort()
        stats[(K, R)] = (sum(lens) / len(lens), lens[len(lens) // 2],
                         lens[-1], sorted(dists)[len(dists) // 2])
        assert lens[-1] <= 460
    (m1, md1, mx1, dd1), (m2, md2, mx2, dd2) = stats[(2, 1)], stats[(4, 4)]
    print(f"U length constancy: K2R1 mean/med/max = {m1:.1f}/{md1}/{mx1} "
          f"(med dist {dd1}), K4R4 = {m2:.1f}/{md2}/{mx2} (med dist {dd2})")
    assert abs(m1 - m2) < 12, f"mean length drifts with R: {m1} vs {m2}"
    assert abs(md1 - md2) <= 8, "median length drifts with R (R13)"


def test_ff_generator():
    rng = random.Random(2)
    probed, dists, unset = {}, [], 0
    for _ in range(600):
        R = rng.randint(3, 6)
        ep = make_ff_episode(rng, R, pool="train")
        assert not any(held_out(k, v) for k, v in ep["set_pairs"]), \
            "train FF episode contains a held-out SET pairing (R6)"
        # replay ground truth from raw command tokens
        state, toks = {}, ep["ctx"]
        for i, t in enumerate(toks):
            if t == "<set>":
                state[toks[i + 1]] = toks[i + 2]
            elif t == "<reset>":
                state[toks[i + 1]] = "<unset>"
        assert ep["answer"] == state[ep["probe_key"]], "FF answer wrong"
        probed[ep["probe_key"]] = probed.get(ep["probe_key"], 0) + 1
        dists.append(ep["dist"])
        unset += ep["answer"] == "<unset>"
        assert ep["ep_len"] <= 512
    assert unset > 30, "RESET-final answers never occur"
    assert 600 - unset > 300, "value answers rare"
    mean = sum(dists) / len(dists)
    sd = (sum((d - mean) ** 2 for d in dists) / len(dists)) ** 0.5
    assert sd > 15 and len(set(dists)) > 30, \
        f"command->probe distance not randomized (sd {sd:.1f}) (R2)"
    for ep in ff_eval_episodes(6, 5, 60):
        assert all(held_out(k, v) for k, v in ep["set_pairs"]), \
            "eval FF episode has a non-held-out SET pairing (R6)"
    # register count sweepable past n_head=8 (T10 load axis)
    ep = make_ff_episode(random.Random(3), R=10, pool="heldout")
    assert len(ep["keys"]) == 10 and ep["ep_len"] <= 512
    for _ in range(50):
        ids, mask = ff_train_row(rng)
        assert sum(mask) == 1 and mask[-2] == 1, "FF single answer broken"
    print(f"FF generator OK: 600 replayed, unset-answers {unset}, "
          f"dist sd {sd:.1f}, probes over {len(probed)} keys, R=10 cell")


def _corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx = (sum((x - mx) ** 2 for x in xs)) ** 0.5
    sy = (sum((y - my) ** 2 for y in ys)) ** 0.5
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def test_par_generator():
    for unary in (False, True):
        rng = random.Random(4)
        Lc = PAR_BODY // 2 if unary else PAR_BODY
        ks, lasts, answers = [], [], set()
        for _ in range(2000):
            ep = make_par_episode(rng, k_hi=16, unary_ref=unary)
            assert len(ep["ctx"]) == PAR_BODY, "PAR length not fixed"
            assert ep["ctx"].count("<mark>") == ep["k"]
            assert ep["answer"] == ("even" if ep["k"] % 2 == 0 else "odd")
            answers.add(ep["answer"])
            if ep["k"] > 0:
                last = max(i for i, t in enumerate(ep["ctx"])
                           if t == "<mark>")
                assert last == ep["last_mark_pos"]
                lc_last = last // 2 if unary else last
                assert Lc - PAR_BAND <= lc_last < Lc, "band broken"
                ks.append(ep["k"])
                lasts.append(last)
            else:
                assert ep["last_mark_pos"] is None
            if unary:
                assert ep["ctx"].count("<ref>") == Lc
                assert all(t == "<ref>" for t in ep["ctx"][1::2])
        r = _corr(ks, lasts)
        assert abs(r) < 0.1, \
            f"corr(k, last_marker_pos) = {r:.3f} not ~0 (R15)"
        assert answers == {"even", "odd"}
        # eval sweep reaches k=64 (M11 curve criterion)
        for ep in par_eval_episodes(8, 64, 20, unary_ref=unary):
            assert ep["k"] == 64 and ep["ctx"].count("<mark>") == 64
        print(f"PAR generator OK (unary_ref={unary}): 2000 eps, "
              f"corr(k, last_pos) = {r:+.3f}, fixed len {PAR_BODY}, "
              "k=64 cell constructible")
    rng = random.Random(5)
    for _ in range(50):
        ids, mask = par_row(rng)
        assert sum(mask) == 1 and mask[-2] == 1
        assert ids[-2] in (V31.stoi["even"], V31.stoi["odd"])


def test_mixture():
    s = MixedStreamer(17)
    aligned = packed = 0
    B, T = 16, 512
    for _ in range(80):
        x, y, m = s.batch(B, T, "cpu")
        assert x.shape == y.shape == m.shape == (B, T)
        row_sums = m.sum(1)
        if torch.all(row_sums == 1):
            aligned += 1
            for b in range(B):
                j = int(m[b].argmax())
                assert y[b, j] >= 2, "supervised target is pad/eos"
                assert y[b, j + 1] == V31.stoi["<eos>"]
                assert x[b, 0] >= 2, "aligned row does not start at ep"
                assert torch.all(x[b, j + 2:] == 0), "pad tail not zero"
                assert torch.all(m[b, j + 1:] == 0)
        else:
            packed += 1
    assert aligned > 0, "no aligned U/FF batches emitted"
    assert packed > 0, "no packed batches emitted"
    tot = sum(s.counts.values())
    fr = {k: v / tot for k, v in s.counts.items()}
    print(f"mixture: {tot} draws -> rec {fr['rec']:.3f} u {fr['u']:.3f} "
          f"ff {fr['ff']:.3f} lm {fr['lm']:.3f}; "
          f"{aligned} aligned / {packed} packed batches")
    for key, want in (("rec", MIX_REC), ("u", MIX_U), ("ff", MIX_FF),
                      ("lm", MIX_LM)):
        assert abs(fr[key] - want) < 0.03, f"{key} frac {fr[key]}"
    s.set_stage(0, False)     # REC-only curriculum hook stays callable
    s.batch(B, T, "cpu")
    # max id in any batch stays under V31.size (model vocab contract)
    assert int(x.max()) < V31.size and int(y.max()) < V31.size


def test_ff_aligned_lane():
    """Amendment 2 lane change: EVERY drawn FF answer token reaches the
    loss. Pre-change FF rode the packed lane and its single terminal
    answer survived the O2 severing mask only 0.425 of the time (the
    measurement, incl. the length/distance bias that came with it, is
    results/p8/bench/ff_severing_survival.py). On the aligned lane no
    supervised token is severable at all, so the invariant to pin is the
    routing plus the accounting: no FF (or U) episode ever reaches the
    packed buffer, and every FF episode drawn is either already emitted
    in an aligned row or still queued — never lost."""
    for mixture in ("mix", "ffmix"):
        s = MixedStreamer(3, mixture=mixture)
        orig = s._draw_episode
        queued, packed_kinds = [], []

        def wrapped():
            pre = dict(s.counts)
            out = orig()
            kind = next(k for k in s.counts if s.counts[k] != pre.get(k))
            (packed_kinds if out is not None else queued).append(kind)
            return out
        s._draw_episode = wrapped
        emitted = {"u": 0, "ff": 0}
        B, T = 16, 512
        for _ in range(40):
            x, y, m = s.batch(B, T, "cpu")
            if bool(torch.all(m.sum(1) == 1)):
                assert int(m.sum()) == B, "aligned batch lost supervision"
                for k in queued[:B]:
                    emitted[k] += 1
                del queued[:B]
        assert "ff" not in packed_kinds, \
            f"{mixture}: an FF episode reached the packed (severable) lane"
        assert "u" not in packed_kinds, \
            f"{mixture}: a U episode reached the packed (severable) lane"
        assert set(packed_kinds) <= {"rec", "lm"}, packed_kinds[:5]
        assert emitted["ff"] > 0, f"{mixture}: no FF rows emitted"
        for fam in ("u", "ff"):
            if s.counts[fam]:
                assert s.counts[fam] - emitted[fam] == queued.count(fam), \
                    f"{mixture}: {fam} draws lost (drawn != emitted + queued)"
        print(f"{mixture} FF lane OK: {emitted['ff']} FF + {emitted['u']} U "
              f"answers emitted aligned, survival 1.000 (packed lane holds "
              f"only {sorted(set(packed_kinds))})")


def _stream_sha(s, n=40, B=8, T=512):
    import hashlib
    h = hashlib.sha256()
    for _ in range(n):
        x, y, m = s.batch(B, T, "cpu")
        h.update(x.numpy().tobytes())
        h.update(y.numpy().tobytes())
        h.update(m.numpy().tobytes())
    return h.hexdigest()


def test_family_pure_mixtures():
    """umix/ffmix are MixedStreamer CONFIGURATIONS (task_designs.md §3:
    U .75 / LM .25 and FF .75 / LM .25, the D10 PAR convention applied
    to U and FF): the absent families are never drawn, U rows stay
    episode-aligned and FF rows stay packed, and the frozen §4 `mix`
    stream is byte-identical through the generalization."""
    assert MIX_FRACS["umix"] == (0.0, 0.75, 0.0, 0.25)
    assert MIX_FRACS["ffmix"] == (0.0, 0.0, 0.75, 0.25)
    for seed, want in ((17, GOLDEN_MIX_SEED17), (23, GOLDEN_MIX_SEED23)):
        assert _stream_sha(MixedStreamer(seed)) == want, \
            f"mix stream changed (seed {seed}) — see the golden-hash " \
            "supersession note; drift is a regression"
    # family-pure goldens (vg3): the U-ladder knobs are default-off and
    # must leave the validity instrument's own stream bit-for-bit
    for mixture, want in (("umix", GOLDEN_UMIX_SEED31),
                          ("ffmix", GOLDEN_FFMIX_SEED31)):
        assert _stream_sha(MixedStreamer(31, mixture=mixture)) == want, \
            f"{mixture} stream changed (seed 31) — the vg3 U-ladder " \
            "defaults are supposed to be rng-neutral"
    raised = False
    try:                       # fail closed, like criterion_keys (PR1)
        MixedStreamer(0, mixture="nosuch")
    except AssertionError:
        raised = True
    assert raised, "unknown mixture did not raise"

    B, T = 16, 512
    for mixture, fam in (("umix", "u"), ("ffmix", "ff")):
        s = MixedStreamer(31, mixture=mixture)
        aligned = packed = sup = 0
        for _ in range(60):
            x, y, m = s.batch(B, T, "cpu")
            assert x.shape == y.shape == m.shape == (B, T)
            assert int(x.max()) < V31.size and int(y.max()) < V31.size
            sup += int(m.sum())
            if bool(torch.all(m.sum(1) == 1)):
                aligned += 1
                for b in range(B):
                    j = int(m[b].argmax())
                    assert y[b, j] >= 2, "supervised target is pad/eos"
                    assert y[b, j + 1] == V31.stoi["<eos>"]
                    assert x[b, 0] >= 2, "aligned row does not start at ep"
                    assert torch.all(x[b, j + 2:] == 0), "pad tail nonzero"
            else:
                packed += 1
        tot = sum(s.counts.values())
        fr = {k: v / tot for k, v in s.counts.items()}
        absent = [k for k in ("rec", "u", "ff") if k != fam]
        for k in absent:
            assert s.counts[k] == 0, f"{mixture} drew {k} episodes"
        assert abs(fr[fam] - 0.75) < 0.03, f"{mixture} {fam} frac {fr[fam]}"
        assert abs(fr["lm"] - 0.25) < 0.03, f"{mixture} lm frac {fr['lm']}"
        assert sup > 0, f"{mixture} emitted no supervised tokens"
        # U AND FF rows ride the aligned lane (Amendment 2); only
        # the LM filler is packed, so both mixtures emit both kinds
        assert aligned > 0 and packed > 0, \
            f"{mixture} must emit both aligned {fam} and packed LM batches"
        print(f"{mixture} OK: {tot} draws -> {fam} {fr[fam]:.3f} / lm "
              f"{fr['lm']:.3f}; {aligned} aligned / {packed} packed "
              f"batches, {sup} supervised tokens")


def _u_pool_sha(eps):
    import hashlib
    h = hashlib.sha256()
    for e in eps:
        h.update(repr([e["ctx"], e["probe"], e["answer"],
                       e["probe_kind"], e["post_writes"]]).encode())
    return h.hexdigest()


def test_u_eval_pool_bytes():
    """Amendment-2 byte-identity procedure, pinned as a regression:
    make_u_episode is shared by u_eval_episodes, so ANY train-lane
    parameterization (the vg3 U ladder's target/fixed_cell/multiprobe)
    must leave every eval pool bit-for-bit unchanged. Splits on the
    primary cell stay 129/127/83."""
    for (seed, K, R), want in U_POOL_SHAS.items():
        eps = u_eval_episodes(seed, K, R, 256)
        assert _u_pool_sha(eps) == want, \
            f"U eval pool changed at seed {seed} (K={K} R={R})"
    for (seed, K, R), want in U_STRADDLE_SHAS.items():
        assert _u_pool_sha(u_eval_episodes(seed, K, R, 128,
                                           straddle=True)) == want, \
            f"U straddle pool changed at seed {seed}"
    eps = u_eval_episodes(898, 2, 1, 256)
    splits = (sum(e["probe_kind"] == "latest" for e in eps),
              sum(e["probe_kind"] == "retain" for e in eps),
              sum(e["probe_kind"] == "latest" and e["post_writes"] >= 1
                  for e in eps))
    assert splits == (129, 127, 83), f"primary-cell splits {splits}"
    print(f"U eval pools byte-identical: {len(U_POOL_SHAS)} plain + "
          f"{len(U_STRADDLE_SHAS)} straddle cells, primary splits "
          f"{splits[0]}/{splits[1]}/{splits[2]}")


def test_u_stage_table():
    """vg3 U1: the frozen v1 staged-geometry table. It is a PURE
    function of `it` (no stream state -> --resume-full is stage-exact
    by the F3 mechanism), monotone, and lands on the BINDING D3/D5
    endpoint at U_RAMP_END and forever after."""
    assert u_stage_v1(0) == U_STAGE0_GEOM == (0, False, 120)
    assert u_stage_v1(U_STAGE0_END - 1) == U_STAGE0_GEOM
    end = (GAP_HI, LONG_TAIL, U_TARGET)
    for it in (U_RAMP_END, U_RAMP_END + 1, 48000, 96000):
        assert u_stage_v1(it) == end, f"endpoint drift at it={it}"
    assert u_stage_v1(U_STAGE0_END) == (0, False, 120)
    prev = u_stage_v1(0)
    for it in range(0, U_RAMP_END + 1, 25):
        g, lt, t = u_stage_v1(it)
        assert g >= prev[0] and t >= prev[2], f"ramp not monotone at {it}"
        assert 0 <= g <= GAP_HI and 120 <= t <= U_TARGET
        assert lt is (it >= U_RAMP_END)   # F3 convention: tail last
        prev = (g, lt, t)
    mid = u_stage_v1((U_STAGE0_END + U_RAMP_END) // 2)
    assert mid == (4, False, 210), f"mid stage {mid}"
    print(f"U stage table OK: v1 {u_stage_v1(0)} -> {mid} @15000 -> "
          f"{end} @{U_RAMP_END} (pure function of it, monotone)")


def test_u_ladder_rows():
    """vg3 U2/U3 train-row laws: the eval-law cell and STRICT-SUBSET
    multiprobe. Pins the three properties the critics made mandatory —
    probe 1's distribution equals the single-probe train law exactly
    (byte-prefix identity under a shared rng), at least one key is
    never probed (the elimination readout is never determined), and the
    row bound is the DERIVED one, not an empirical max."""
    # U2: the eval cell's own law, on the train pool
    Ks, Rs, strad, decor = set(), set(), 0, 0
    rng = random.Random(7)
    for _ in range(400):
        ep = make_u_episode(rng, 2, 1, pool="train",
                            force_post=True if rng.random() < 0.5
                            else None)
        Ks.add(ep["K"]), Rs.add(ep["R"])
        strad += ep["straddle"]
        decor += ep["post_writes"] >= 1
        assert not any(held_out(k, v) for k, v in _u_pairings(ep)), \
            "U2 cell row carries a held-out pairing (R6)"
    assert Ks == {2} and Rs == {1} and strad == 0
    assert decor / 400 >= 1 / 3, f"U2 decor frac {decor / 400} < 1/3 (R2)"
    # U3: first-probe identity — multiprobe only APPENDS, so the row is
    # a byte-prefix of the single-probe row drawn from the same rng
    n_probes, unprobed, longest = [], [], 0
    for seed in range(300):
        a, _ = u_train_row(random.Random(seed))
        b, mb = u_train_row(random.Random(seed), multiprobe=True)
        assert b[:len(a) - 1] == a[:-1], \
            "multiprobe changed probe 1 (first slot must match eval)"
        assert b[-1] == a[-1] == V31.stoi["<eos>"]
        # every supervised position is an answer token, never pad/eos
        toks = [V31.itos[i] for i in b]
        sup = [i for i, m in enumerate(mb) if m]
        assert sup and all(toks[i] in V31.nonces for i in sup), \
            "supervised token is not a value nonce"
        assert all(mb[i] == 0 for i in range(len(mb)) if i not in sup)
        # probed key = the token after the LAST "for" before the answer
        probed = {toks[max(j for j in range(i) if toks[j] == "for") + 1]
                  for i in sup}
        ep_keys = {k for k, _v, _p in _parse_facts(toks)}
        assert len(probed) == len(sup), "a key was probed twice"
        assert probed < ep_keys, "multiprobe probed every key"
        n_probes.append(len(sup))
        unprobed.append(len(ep_keys) - len(probed))
        longest = max(longest, len(b))
        assert len(b) <= U_ROW_MAX <= 511, f"row {len(b)} > {U_ROW_MAX}"
    assert max(n_probes) == 3 and min(n_probes) == 1, \
        f"probe counts {sorted(set(n_probes))} != K-1 over K in 2..4"
    assert set(unprobed) == {1}, \
        f"unprobed-key counts {sorted(set(unprobed))} != exactly 1"
    print(f"U ladder rows OK: U2 cell law fixed (K2 R1, decor "
          f"{decor / 400:.2f}); U3 probes/row {sorted(set(n_probes))}, "
          f"first slot byte-identical to single-probe, max row "
          f"{longest} <= {U_ROW_MAX}")


def _u_stream_state(s):
    """train.py's stream_state for a MixedStreamer, verbatim."""
    return {"rng": s.rng.getstate(), "buf_ids": list(s.buf_ids),
            "buf_mask": list(s.buf_mask), "buf_dist": list(s.buf_dist),
            "gap_hi": s.gap_hi, "long_tail": s.long_tail,
            "align_queue": [(list(i), list(m)) for i, m in s.align_queue],
            "counts": dict(s.counts)}


def test_u_curriculum_resume_exact():
    """vg3 U1 resume exactness ACROSS a stage boundary: because the
    stage is recomputed from `it` (never checkpointed), restoring
    train.py's stream_state and re-applying u_stage_v1(it) reproduces
    the uninterrupted stream bit-for-bit — the F3 mechanism, tested
    where it matters (the it=6000 stage-0 exit)."""
    B, T, it0, step = 8, 512, U_STAGE0_END - 400, 200

    def sched(k):
        """Compressed step->it map: 40 batches sweep 5600..13400, so the
        stage changes many times (incl. the stage-0 exit) inside a
        40-batch test instead of every 100th step of a real run."""
        return it0 + k * step

    def run(s, lo, hi, out):
        for k in range(lo, hi):
            s.set_u_stage(*u_stage_v1(sched(k)))
            x, y, m = s.batch(B, T, "cpu")
            out.append((x.numpy().tobytes(), y.numpy().tobytes(),
                        m.numpy().tobytes()))
    a, b = [], []
    sa = MixedStreamer(5, mixture="umix")
    run(sa, 0, 40, a)
    sb = MixedStreamer(5, mixture="umix")
    run(sb, 0, 20, b)
    st = _u_stream_state(sb)
    sc = MixedStreamer(5, mixture="umix")
    sc.rng.setstate(st["rng"])
    sc.buf_ids, sc.buf_mask = list(st["buf_ids"]), list(st["buf_mask"])
    sc.buf_dist = list(st["buf_dist"])
    sc.set_stage(st["gap_hi"], st["long_tail"])
    sc.align_queue = [(list(i), list(m)) for i, m in st["align_queue"]]
    sc.counts = dict(st["counts"])
    run(sc, 20, 40, b)
    assert a == b, "u-curriculum resume is not stream-exact"
    stages = {u_stage_v1(sched(k)) for k in range(40)}
    assert len(stages) > 3 and u_stage_v1(sched(0)) == U_STAGE0_GEOM, \
        f"test swept too few stages: {sorted(stages)}"
    print(f"U curriculum resume OK: 40 batches over it "
          f"{sched(0)}..{sched(39)} ({len(stages)} distinct stages, "
          f"incl. the it={U_STAGE0_END} exit); restore at +20 "
          "reproduces the stream exactly")


def test_u_mix_refuses_ladder():
    """The frozen `mix` recipe refuses every U-lane knob: propagation
    into the production mixture retires the mix golden hashes and is
    its own amendment."""
    for kw in ({"u_cell": (2, 1)}, {"u_multiprobe": True}):
        raised = False
        try:
            MixedStreamer(0, mixture="mix", **kw)
        except AssertionError:
            raised = True
        assert raised, f"mix accepted {kw}"
        MixedStreamer(0, mixture="umix", **kw)     # allowed
    raised = False
    try:
        MixedStreamer(0, mixture="mix").set_u_stage(0, False, 120)
    except AssertionError:
        raised = True
    assert raised, "mix accepted set_u_stage"
    s = MixedStreamer(0, mixture="umix")
    assert (s.u_gap_hi, s.u_long_tail, s.u_target) == \
        (GAP_HI, LONG_TAIL, U_TARGET), "default u-stage is not the law"
    s.set_u_stage(*u_stage_v1(0))
    assert (s.u_gap_hi, s.u_long_tail, s.u_target) == U_STAGE0_GEOM
    print("mix refuses U-lane knobs (u_cell / u_multiprobe / "
          "set_u_stage); umix accepts, defaults = frozen law")


def _ff_pool_sha(eps):
    import hashlib
    h = hashlib.sha256()
    for e in eps:
        h.update(repr([e["ctx"], e["probe"], e["answer"], e["probe_key"],
                       e["R"], e["dist"], e["ep_len"]]).encode())
    return h.hexdigest()


def test_ff_eval_pool_bytes():
    """vg3 FF byte-identity: make_ff_episode is shared by
    ff_eval_episodes, so the flips_hi curriculum knob (train lane only)
    must leave EVERY frozen FF eval pool bit-for-bit unchanged — the
    0.30859 floor rider, the gate cell and the whole R-sweep carry over.
    Also pins the gate cell's answer-type composition, which is the
    denominator of the vg3 audit split."""
    for (seed, R), want in FF_POOL_SHAS.items():
        assert _ff_pool_sha(ff_eval_episodes(seed, R, 256)) == want, \
            f"FF eval pool changed at seed {seed} (R={R})"
    assert all(s in {k[0] for k in FF_POOL_SHAS}
               for s in FF_COMMITTED_CELLS)
    eps = ff_eval_episodes(983, 6, 256)
    unset = sum(e["answer"] == "<unset>" for e in eps)
    assert unset == 79, f"gate-cell <unset> share {unset}/256 != 79/256"
    # the copy route's ceiling: <unset> is NEVER a context token, so a
    # pure copy/induction circuit cannot emit it (the FF mechanism)
    assert not any("<unset>" in e["ctx"] for e in eps), \
        "<unset> appeared in an episode body — the context-absence fact " \
        "the vg3 FF diagnosis rests on is broken"
    in_ctx = sum(e["answer"] in e["ctx"] for e in eps)
    assert in_ctx == 256 - unset == 177, f"answer-in-ctx {in_ctx}"
    # the eval generator's vg3 flips_hi knob defaults to the binding D8
    # law, so every frozen cell above is drawn identically; the ONLY
    # consumer of a non-default value is the ffcur S1-surface diagnostic
    # cell (gates.gate_ff_s1), a NEW pool on its own seed band whose
    # constant-readout floor is 0.000 by construction
    assert ff_eval_episodes(983, 6, 256, flips_hi=FF_FLIPS_HI) == eps
    s1 = ff_eval_episodes(1683, 6, 256, flips_hi=1)
    assert not any(e["answer"] == "<unset>" for e in s1), \
        "an S1-surface eval episode carries the constant answer"
    assert all(e["answer"] in e["ctx"] for e in s1), \
        "an S1-surface answer is not copyable from context"
    assert all(len(e["events"]) == e["R"] for e in s1)
    print(f"FF eval pools byte-identical: {len(FF_POOL_SHAS)} cells "
          f"(R=3..12, six committed); gate cell {unset}/256 = "
          f"{unset / 256:.5f} <unset>, answer-in-ctx {in_ctx}/256; "
          f"S1-surface cell 0/256 <unset> (floor 0.000)")


def test_ff_stage_table():
    """vg3 FF2: the frozen v1 command-depth table. A PURE function of
    `it` (no stream state -> --resume-full is stage-exact by the F3
    mechanism), monotone, idempotent, and it lands on the BINDING D8
    law at FF_S2_END and forever after."""
    assert ff_stage_v1(0) == 1 and ff_stage_v1(FF_S1_END - 1) == 1
    assert ff_stage_v1(FF_S1_END) == 2 and ff_stage_v1(FF_S2_END - 1) == 2
    for it in (FF_S2_END, FF_S2_END + 1, 48000, 96000):
        assert ff_stage_v1(it) == FF_FLIPS_HI, f"endpoint drift at {it}"
    prev = 0
    for it in range(0, FF_S2_END + 2000, 25):
        s = ff_stage_v1(it)
        assert s >= prev and 1 <= s <= FF_FLIPS_HI, f"not monotone at {it}"
        prev = s
    # the endpoint leaves the pre-registered tail at the binding law
    assert 48000 - FF_S2_END == 20000, "S3 tail is not 20k of the 48k cap"
    print(f"FF stage table OK: v1 1 -> 2 @{FF_S1_END} -> {FF_FLIPS_HI} "
          f"@{FF_S2_END} (binding D8 law for the last 20k of a 48k cap)")


def test_ff_curriculum_rows():
    """vg3 FF2 train-row law. S1 (flips_hi=1) is the whole mechanism:
    the first command per register is always SET, so P(`<unset>`) = 0
    BY CONSTRUCTION and the constant-answer basin does not exist while
    the retrieval circuit forms. S3 == the binding D8 law, byte-for-byte
    identical to today's ff_train_row."""
    for seed in range(200):        # S3 == the frozen default, exactly
        a, ma = ff_train_row(random.Random(seed))
        b, mb = ff_train_row(random.Random(seed), flips_hi=FF_FLIPS_HI)
        assert a == b and ma == mb, "flips_hi default is not the D8 law"
    stats = {}
    for flips_hi in (1, 2, FF_FLIPS_HI):
        rng = random.Random(11)
        unset = cmds = n = 0
        lens = []
        for _ in range(2000):
            ep = make_ff_episode(rng, rng.randint(3, 6), pool="train",
                                 flips_hi=flips_hi)
            unset += ep["answer"] == "<unset>"
            cmds += len(ep["events"])
            n += 1
            lens.append(ep["ep_len"])
            assert ep["ep_len"] <= 512
            per_reg = {k: sum(1 for c in ep["events"] if c[1] == k)
                       for k in ep["keys"]}
            assert max(per_reg.values()) <= flips_hi, \
                "a register exceeded the stage's command depth"
            if flips_hi == 1:
                assert set(per_reg.values()) == {1}
                assert all(c[0] == "set" for c in ep["events"]), \
                    "S1 emitted a RESET (the <unset> class must not exist)"
        stats[flips_hi] = (unset / n, sum(lens) / n)
    assert stats[1][0] == 0.0, \
        f"S1 P(<unset>) = {stats[1][0]} != 0 — the S1 law is broken"
    assert 0.20 < stats[2][0] < 0.30 and 0.30 < stats[3][0] < 0.37
    # D3 budget-fill holds episode length stage-invariant, so the
    # aligned-lane economics are identical at every stage (measured in
    # results/p8/bench/ff_mixture_economics.txt PART B)
    assert max(abs(stats[i][1] - stats[3][1]) for i in (1, 2)) < 2.0, \
        f"stage lengths drift: {[stats[i][1] for i in (1, 2, 3)]}"
    # the streamer routes the stage into the train lane and nowhere else
    s = MixedStreamer(5, mixture="ffcur")
    assert s.ff_flips_hi == FF_FLIPS_HI, "default stage is not the law"
    s.set_ff_stage(1)
    s.set_ff_stage(1)                                  # idempotent
    assert s.ff_flips_hi == 1
    unset_rows = 0
    for _ in range(40):
        x, y, m = s.batch(16, 512, "cpu")
        if bool(torch.all(m.sum(1) == 1)):
            for b in range(16):
                j = int(m[b].argmax())
                unset_rows += int(y[b, j]) == V31.stoi["<unset>"]
    assert unset_rows == 0, \
        f"{unset_rows} <unset> answers reached the loss at stage S1"
    print(f"FF curriculum rows OK: P(<unset>) "
          f"{stats[1][0]:.4f}/{stats[2][0]:.4f}/{stats[3][0]:.4f} at "
          f"S1/S2/S3, ep_len {stats[1][1]:.1f}/{stats[2][1]:.1f}/"
          f"{stats[3][1]:.1f} (stage-invariant), S3 == the frozen law")


def test_ff_recipes():
    """vg3 FF wiring: two ADDED MIX_FRACS rows, zero edits to existing
    ones. ffcur's vector is ffmix's verbatim (density and LM share held
    fixed to isolate the task lever), so at the terminal stage its
    stream is byte-identical to ffmix's; ffmix90 is the .90/.10
    economics row. Plus the LM > 0 hang guard: with LM = 0 every draw
    routes to the aligned queue and Streamer._refill loops forever
    (measured in results/p8/bench/ff_mixture_economics.txt PART D)."""
    assert MIX_FRACS["ffmix90"] == (0.0, 0.0, 0.90, 0.10)
    assert MIX_FRACS["ffcur"] == MIX_FRACS["ffmix"] == (0.0, 0.0, 0.75,
                                                        0.25)
    for name, fr in MIX_FRACS.items():
        assert fr[3] > 0.0, f"{name} has LM fraction 0 (streamer hang)"
    assert _stream_sha(MixedStreamer(31, mixture="ffmix90")) == \
        GOLDEN_FFMIX90_SEED31, "ffmix90 stream changed (seed 31)"
    for stage, want in ((1, GOLDEN_FFCUR_S1_SEED31),
                        (2, GOLDEN_FFCUR_S2_SEED31),
                        (FF_FLIPS_HI, GOLDEN_FFMIX_SEED31)):
        s = MixedStreamer(31, mixture="ffcur")
        s.set_ff_stage(stage)
        got = _stream_sha(s)
        assert got == want, f"ffcur stream changed at flips_hi={stage}"
    assert _stream_sha(MixedStreamer(31, mixture="ffcur")) == \
        GOLDEN_FFMIX_SEED31, \
        "unstaged ffcur != ffmix — the vector-identity claim is false"
    B, T = 16, 512
    for mixture, want_ff in (("ffmix90", 0.90), ("ffcur", 0.75)):
        s = MixedStreamer(31, mixture=mixture)
        aligned = packed = 0
        for _ in range(80):
            x, y, m = s.batch(B, T, "cpu")
            if bool(torch.all(m.sum(1) == 1)):
                aligned += 1
            else:
                packed += 1
        tot = sum(s.counts.values())
        fr = {k: v / tot for k, v in s.counts.items()}
        assert s.counts["rec"] == s.counts["u"] == 0, \
            f"{mixture} drew a non-FF family"
        assert abs(fr["ff"] - want_ff) < 0.03, f"{mixture} ff {fr['ff']}"
        assert aligned > 0 and packed > 0, \
            f"{mixture} must emit both aligned FF and packed LM batches"
        print(f"{mixture} OK: {tot} draws -> ff {fr['ff']:.3f} / lm "
              f"{fr['lm']:.3f}; {aligned} aligned / {packed} packed")


def test_ff_curriculum_resume_exact():
    """vg3 FF2 resume exactness ACROSS a stage boundary: because the
    stage is recomputed from `it` (never checkpointed), restoring
    train.py's stream_state and re-applying ff_stage_v1(it) reproduces
    the uninterrupted stream bit-for-bit — the F3 mechanism, tested
    where it matters (the it=20000 S1 exit)."""
    B, T, it0, step = 8, 512, FF_S1_END - 400, 200

    def sched(k):
        """Compressed step->it map: 40 batches sweep 19600..27400, so
        the S1->S2 transition falls inside the test."""
        return it0 + k * step

    def run(s, lo, hi, out):
        for k in range(lo, hi):
            s.set_ff_stage(ff_stage_v1(sched(k)))
            x, y, m = s.batch(B, T, "cpu")
            out.append((x.numpy().tobytes(), y.numpy().tobytes(),
                        m.numpy().tobytes()))
    a, b = [], []
    run(MixedStreamer(5, mixture="ffcur"), 0, 40, a)
    sb = MixedStreamer(5, mixture="ffcur")
    run(sb, 0, 20, b)
    st = _u_stream_state(sb)
    sc = MixedStreamer(5, mixture="ffcur")
    sc.rng.setstate(st["rng"])
    sc.buf_ids, sc.buf_mask = list(st["buf_ids"]), list(st["buf_mask"])
    sc.buf_dist = list(st["buf_dist"])
    sc.set_stage(st["gap_hi"], st["long_tail"])
    sc.align_queue = [(list(i), list(m)) for i, m in st["align_queue"]]
    sc.counts = dict(st["counts"])
    run(sc, 20, 40, b)
    assert a == b, "ff-curriculum resume is not stream-exact"
    stages = {ff_stage_v1(sched(k)) for k in range(40)}
    assert stages == {1, 2}, f"test swept stages {sorted(stages)}"
    print(f"FF curriculum resume OK: 40 batches over it {sched(0)}.."
          f"{sched(39)} (incl. the it={FF_S1_END} S1 exit); restore at "
          "+20 reproduces the stream exactly")


def test_ff_mix_refuses_stage():
    """The frozen `mix` recipe refuses the FF curriculum for the same
    reason it refuses the U ladder: propagation into the production
    mixture retires the mix golden hashes and is its own amendment."""
    raised = False
    try:
        MixedStreamer(0, mixture="mix").set_ff_stage(1)
    except AssertionError:
        raised = True
    assert raised, "mix accepted set_ff_stage"
    for mixture in ("ffmix", "ffmix90", "ffcur"):
        MixedStreamer(0, mixture=mixture).set_ff_stage(1)   # allowed
    bad = False
    try:
        MixedStreamer(0, mixture="ffcur").set_ff_stage(0)
    except AssertionError:
        bad = True
    assert bad, "set_ff_stage accepted flips_hi=0"
    print("mix refuses set_ff_stage; ffmix/ffmix90/ffcur accept, "
          "flips_hi < 1 refused")


def _par_pool_sha(eps):
    import hashlib
    h = hashlib.sha256()
    for e in eps:
        h.update(repr([e["ctx"], e["probe"], e["answer"], e["k"],
                       e["last_mark_pos"], e["ep_len"]]).encode())
    return h.hexdigest()


def test_par_eval_pool_bytes():
    """vg3 PAR byte-identity (Amendment-2 procedure): BOTH arms are
    train-lane changes, so every committed §4.3 curve cell — plain and
    unary — must be bit-for-bit what vg1/vg2 scored. make_par_episode's
    k_lo cannot reach the eval path (k is explicit there) and the
    running law is a separate generator on its own seed."""
    for table, unary in ((PAR_POOL_SHAS, False),
                         (PAR_UNARY_POOL_SHAS, True)):
        for (seed, k), want in table.items():
            eps = par_eval_episodes(seed, k, 256, unary_ref=unary)
            assert _par_pool_sha(eps) == want, \
                f"PAR eval pool changed at seed {seed} (k={k}, " \
                f"unary={unary})"
            assert all(e["k"] == k and e["ep_len"] == 390 for e in eps)
        assert {k for _s, k in table} == set(PAR_CELLS)
    # the gate cells are a subset of the committed curve cells, and the
    # criterion reads them unchanged
    from p7.gates import PAR_SEED_OFF, par_gate_ks
    for k in par_gate_ks(16):
        assert (777 + PAR_SEED_OFF + k, k) in PAR_POOL_SHAS
    print(f"PAR eval pools byte-identical: {len(PAR_POOL_SHAS)} plain + "
          f"{len(PAR_UNARY_POOL_SHAS)} unary cells (k={PAR_CELLS[0]}.."
          f"{PAR_CELLS[-1]}, n=256), gate cells {par_gate_ks(16)} "
          "unchanged")


def test_par_stage_table():
    """vg3 PAR1: the frozen v1 k-window table. A PURE function of `it`
    (no stream state -> --resume-full is window-exact by the F3
    mechanism), and it lands on the BINDING D9 law at PAR_RAMP_END and
    forever after, leaving 30k of a 48k cap there."""
    assert par_stage_v1(0) == (PAR_WARM_LO, PAR_WARM_HI) == (2, 5)
    assert par_stage_v1(PAR_WARM_END - 1) == (2, 5)
    # the ramp is continuous at the warm exit (hi = 5 + round(11 f), f=0)
    # and the top starts moving one rounding step later
    assert par_stage_v1(PAR_WARM_END) == (2, 5)
    assert par_stage_v1(PAR_WARM_END + 1000) == (2, 6)
    assert par_stage_v1(PAR_RAMP_END - 1) == (2, 16)
    for it in (PAR_RAMP_END, PAR_RAMP_END + 1, 48000, 96000):
        assert par_stage_v1(it) == (0, 16), f"endpoint drift at {it}"
    prev = (2, 5)
    for it in range(0, PAR_RAMP_END + 2000, 25):
        lo, hi = par_stage_v1(it)
        assert 0 <= lo <= hi <= 16 and hi >= prev[1] and lo <= prev[0], \
            f"window not monotone at {it}: {(lo, hi)}"
        prev = (lo, hi)
    # the warm window holds two even and two odd values, so BOTH
    # constant readouts are pinned at exactly 0.5 on-train
    warm = range(PAR_WARM_LO, PAR_WARM_HI + 1)
    assert sum(k % 2 for k in warm) * 2 == len(list(warm)) == 4
    # k_lo = 2 kills marker-presence on-train: every warm episode has
    # markers (presence scores 1.000 on a naive U{0..1} warm stage)
    assert PAR_WARM_LO >= 2
    assert 48000 - PAR_RAMP_END == 30000, "the frozen-law tail is not 30k"
    # a smaller trained range degrades gracefully (no window inversion)
    assert par_stage_v1(0, k_hi=4) == (2, 4) and \
        par_stage_v1(PAR_RAMP_END, k_hi=4) == (0, 4)
    print(f"PAR stage table OK: v1 U{{2..5}} to {PAR_WARM_END}, ramp to "
          f"U{{2..16}} at {PAR_RAMP_END}, then the binding D9 law "
          f"U{{0..16}} for the last 30k of a 48k cap")


def test_par_curriculum_rows():
    """vg3 PAR1 train-row law: k_lo touches the DRAW path only, the
    default is byte-identical, and inside every window the R15
    decorrelation and the fixed length survive."""
    for seed in range(200):        # default == the frozen draw law
        a, ma = par_row(random.Random(seed))
        b, mb = par_row(random.Random(seed), k_lo=0)
        assert a == b and ma == mb, "k_lo default is not the D9 draw law"
    for lo, hi in ((2, 5), (2, 10), (0, 16)):
        rng = random.Random(7)
        ks, lasts = [], []
        for _ in range(2000):
            ep = make_par_episode(rng, k_hi=hi, k_lo=lo)
            assert lo <= ep["k"] <= hi, "draw left the window"
            assert len(ep["ctx"]) == PAR_BODY and ep["ep_len"] == 390
            assert ep["ctx"].count("<mark>") == ep["k"]
            if ep["k"] > 0:
                assert PAR_BODY - PAR_BAND <= ep["last_mark_pos"] < PAR_BODY
                ks.append(ep["k"])
                lasts.append(ep["last_mark_pos"])
        r = _corr(ks, lasts)
        assert abs(r) < 0.1, f"corr(k, last_pos) = {r:.3f} on U{{{lo}..{hi}}}"
        print(f"  window U{{{lo}..{hi}}}: 2000 eps, corr(k, last_pos) = "
              f"{r:+.3f}, ep_len 390 fixed")
    s = ParStreamer(5)
    assert (s.k_lo, s.k_hi) == (0, 16), "default window is not the law"
    s.set_k_window(*par_stage_v1(0))
    s.set_k_window(*par_stage_v1(0))                   # idempotent
    assert (s.k_lo, s.k_hi) == (2, 5)
    eo = (V31.stoi["even"], V31.stoi["odd"])
    seen = set()
    for _ in range(40):
        x, y, m = s.batch(16, 512, "cpu")
        for b in range(16):
            if int(m[b].sum()) == 1:
                j = int(m[b].argmax())
                assert int(y[b, j]) in eo
                seen.add(int(x[b, :j + 1].eq(V31.stoi["<mark>"]).sum()))
    assert seen <= {2, 3, 4, 5} and len(seen) == 4, \
        f"warm-window rows carried marker counts {sorted(seen)}"
    bad = False
    try:
        ParStreamer(5).set_k_window(5, 2)
    except AssertionError:
        bad = True
    assert bad, "set_k_window accepted an inverted window"
    print(f"PAR curriculum rows OK: default byte-identical, warm rows "
          f"carry k in {sorted(seen)}, inverted window refused")


def _par_stream_state(s):
    """train.py's stream_state for a ParStreamer, verbatim (rng only —
    the window is recomputed from `it`, never checkpointed)."""
    return {"rng": s.rng.getstate()}


def test_par_curriculum_resume_exact():
    """vg3 PAR1 resume exactness ACROSS phase boundaries: the window is
    recomputed from `it` (never checkpointed), so restoring train.py's
    stream_state and re-applying par_stage_v1(it) reproduces the
    uninterrupted stream bit-for-bit. The k-curriculum critic's repair —
    the schedule constants are module-level, so this test can sweep `it`
    over BOTH the warm exit (6000) and the ramp exit (18000) instead of
    living inside phase A like a 10-step trainer test."""
    B, T, it0, step = 8, 512, PAR_WARM_END - 400, 400

    def sched(k):
        """Compressed step->it map: 40 batches sweep 5600..21200, so both
        phase transitions fall inside the test."""
        return it0 + k * step

    def run(s, lo, hi, out):
        for k in range(lo, hi):
            s.set_k_window(*par_stage_v1(sched(k)))
            x, y, m = s.batch(B, T, "cpu")
            out.append((x.numpy().tobytes(), y.numpy().tobytes(),
                        m.numpy().tobytes()))
    a, b = [], []
    run(ParStreamer(5), 0, 40, a)
    sb = ParStreamer(5)
    run(sb, 0, 20, b)
    st = _par_stream_state(sb)
    sc = ParStreamer(5)
    sc.rng.setstate(st["rng"])
    run(sc, 20, 40, b)
    assert a == b, "par-curriculum resume is not stream-exact"
    windows = {par_stage_v1(sched(k)) for k in range(40)}
    assert (2, 5) in windows and (0, 16) in windows and len(windows) > 5, \
        f"test swept too few windows: {sorted(windows)}"
    print(f"PAR curriculum resume OK: 40 batches over it {sched(0)}.."
          f"{sched(39)} ({len(windows)} distinct windows, incl. the "
          f"it={PAR_WARM_END} warm exit AND the it={PAR_RAMP_END} ramp "
          "exit); restore at +20 reproduces the stream exactly")


def test_stage_break_overrides():
    """vg4 schedule re-cuts, at the schedule-function level (train.py
    --ff-stage-breaks / --par-stage-breaks). `breaks` is a run-level
    CONFIG argument passed on every call, exactly like par_stage_v1's
    k_hi — never module state — so both schedules stay PURE functions of
    `it` under a re-cut and --resume-full needs no new stream state.

    Pins (a) DEFAULT identity: absent the argument, and with the shipped
    constants passed explicitly, the tables are the same function at
    every step of a 48k cap; (b) the two PRE-REGISTERED cuts actually
    move the schedule — Amendment 7's FF [28000, 36000] and §A5 R5's
    PAR "double the warm" [12000, 24000]; (c) both keep the properties
    the pre-registration reads them under (monotone, endpoint == the
    binding law, and a tail at that law inside the cap)."""
    # ---- (a) default identity over a whole 48k cap
    for it in range(0, 48001, 7):
        assert ff_stage_v1(it) == ff_stage_v1(it, (FF_S1_END, FF_S2_END)), \
            f"FF default is not the shipped cut pair at it={it}"
        assert par_stage_v1(it, 16) == \
            par_stage_v1(it, 16, (PAR_WARM_END, PAR_RAMP_END)), \
            f"PAR default is not the shipped cut pair at it={it}"
    # ---- (b) the FF re-cut (Amendment 7): S1 runs 8000 steps longer
    ffb = (28000, 36000)
    assert ff_stage_v1(27999, ffb) == 1 and ff_stage_v1(28000, ffb) == 2
    assert ff_stage_v1(35999, ffb) == 2
    for it in (36000, 36001, 48000, 96000):
        assert ff_stage_v1(it, ffb) == FF_FLIPS_HI, f"endpoint drift at {it}"
    # the shipped schedule is at S2 where the re-cut is still at S1 —
    # the re-cut is not a relabelling of the same trajectory
    assert ff_stage_v1(27999) == 2 and ff_stage_v1(20000) == 2
    assert ff_stage_v1(20000, ffb) == 1
    prev = 0
    for it in range(0, 48000, 25):
        s = ff_stage_v1(it, ffb)
        assert s >= prev and 1 <= s <= FF_FLIPS_HI, f"not monotone at {it}"
        prev = s
    assert 48000 - ffb[1] == 12000, "the re-cut endpoint tail is not 12k"
    # ---- (c) the PAR re-cut (§A5 R5): the warm PHASE doubles
    pb = (12000, 24000)
    assert par_stage_v1(11999, 16, pb) == (PAR_WARM_LO, PAR_WARM_HI) == (2, 5)
    assert par_stage_v1(11999, 16) == (2, 10), \
        "the shipped schedule is not mid-ramp at 11999 (the contrast the " \
        "re-cut is read against)"
    # at the warm exit the ramp is CONTINUOUS by construction (f = 0, so
    # hi = warm_hi); the ramp branch is what it enters, and the first
    # rounding step lands strictly inside the ramp window
    assert par_stage_v1(12000, 16, pb) == (2, 5)
    first = next(it for it in range(pb[0], pb[1])
                 if par_stage_v1(it, 16, pb)[1] > PAR_WARM_HI)
    assert pb[0] < first < pb[1], first
    assert par_stage_v1(23999, 16, pb) == (2, 16)
    for it in (24000, 24001, 48000, 96000):
        assert par_stage_v1(it, 16, pb) == (0, 16), f"endpoint drift at {it}"
    prev = (2, 5)
    for it in range(0, 48000, 25):
        lo, hi = par_stage_v1(it, 16, pb)
        assert 0 <= lo <= hi <= 16 and hi >= prev[1] and lo <= prev[0], \
            f"window not monotone at {it}: {(lo, hi)}"
        prev = (lo, hi)
    assert 48000 - pb[1] == 24000, "the re-cut frozen-law tail is not 24k"
    warm_steps = [sum(1 for it in range(48000)
                      if par_stage_v1(it, 16, b) == (2, 5))
                  for b in (None, pb)]
    # the warm PHASE doubles exactly (6000 -> 12000); the steps actually
    # DRAWN at the warm window are those plus the ramp's first rounding
    # step, so they nearly double too
    assert warm_steps[1] > 1.9 * warm_steps[0], warm_steps
    # ---- the streamers realize the re-cut window, not the shipped one
    s = ParStreamer(5)
    s.set_k_window(*par_stage_v1(11999, 16, pb))
    assert (s.k_lo, s.k_hi) == (2, 5)
    s.set_k_window(*par_stage_v1(11999, 16))
    assert (s.k_lo, s.k_hi) == (2, 10), "the shipped window is not restored"
    m = MixedStreamer(5, mixture="ffcur")
    m.set_ff_stage(ff_stage_v1(27999, ffb))
    assert m.ff_flips_hi == 1
    m.set_ff_stage(ff_stage_v1(27999))
    assert m.ff_flips_hi == 2, "the shipped stage is not restored"
    # ---- a non-increasing / non-positive cut pair fails closed
    for fn, bad in ((lambda b: ff_stage_v1(0, b), (5, 5)),
                    (lambda b: ff_stage_v1(0, b), (0, 10)),
                    (lambda b: par_stage_v1(0, 16, b), (10, 5)),
                    (lambda b: par_stage_v1(0, 16, b), (-1, 10))):
        raised = False
        try:
            fn(bad)
        except AssertionError:
            raised = True
        assert raised, f"stage function accepted breaks {bad}"
    print(f"stage-break overrides OK: default == shipped cuts at every "
          f"it in 0..48000; FF re-cut {list(ffb)} holds S1 to 27999 "
          f"(shipped is at S2 there) and leaves 12k at flips_hi "
          f"{FF_FLIPS_HI}; PAR re-cut {list(pb)} holds U{{2..5}} to "
          f"11999 (shipped is at U{{2..10}}), first ramp step at "
          f"{first}, endpoint (0,16) from 24000, warm-valued steps "
          f"{warm_steps[0]} -> {warm_steps[1]}")


def test_par_running_law():
    """vg3 PAR2 running-parity law (the CRITIQUE'S repaired one). The
    self-tests the amendment binds: fixed length 390, exactly one
    supervised token at the mid-row answer index, all c markers in the
    prefix and none after the probe, the prefix-scaled band, parity
    balance per p-octile, and corr(c, p) = 0 by construction."""
    rng = random.Random(3)
    ps, cs, odd = [], [], []
    for _ in range(4000):
        ep = make_par_running_episode(rng)
        p, c = ep["p"], ep["c"]
        assert PAR_RUN_P_LO <= p <= PAR_RUN_P_HI, "p out of range"
        assert c in (PAR_RUN_C_EVEN if c % 2 == 0 else PAR_RUN_C_ODD)
        assert len(ep["ctx"]) == p and len(ep["ctx"]) + len(ep["tail"]) \
            == PAR_BODY, "running body length changed"
        assert ep["ep_len"] == 390, "running ep_len != the terminal 390"
        assert ep["ctx"].count("<mark>") == c, "prefix marker count != c"
        assert ep["tail"].count("<mark>") == 0, "a marker follows the probe"
        assert p - PAR_BAND <= ep["last_mark_pos"] <= p - 1, \
            "prefix-scaled band broken"
        assert ep["answer"] == ("even" if c % 2 == 0 else "odd")
        ps.append(p)
        cs.append(c)
        odd.append(c % 2)
    r = _corr(ps, cs)
    assert abs(r) < 0.05, f"corr(c, p) = {r:.3f} (must be 0 by design)"
    frac = sum(odd) / len(odd)
    assert 0.47 < frac < 0.53, f"P(odd) = {frac}"
    oct_hits = [[] for _ in range(8)]
    span = PAR_RUN_P_HI - PAR_RUN_P_LO + 1
    for p, o in zip(ps, odd):
        oct_hits[min(7, (p - PAR_RUN_P_LO) * 8 // span)].append(o)
    for i, v in enumerate(oct_hits):
        po = sum(v) / len(v)
        assert 0.42 <= po <= 0.58, f"octile {i} P(odd) = {po:.3f}"
    # presence is dead (c >= 1 always) and both constants sit at ~0.5
    assert min(cs) >= 1 and max(cs) <= 16
    ids, mask = par_running_row(random.Random(11))
    ep = make_par_running_episode(random.Random(11))
    assert len(ids) == 390 and sum(mask) == 1
    assert mask[ep["p"] + 4] == 1, "supervised token is not the answer"
    assert ids[ep["p"] + 4] in (V31.stoi["even"], V31.stoi["odd"])
    assert ids[-1] == V31.stoi["<eos>"]
    # the gate pool encodes ctx+probe only: under strict causality the
    # marker-free tail cannot change the logits at the answer position
    pool = par_running_eval_episodes(1177, 256)
    assert len({(tuple(e["ctx"]), e["c"]) for e in pool}) == 256
    print(f"PAR running law OK: 4000 eps, P(odd) {frac:.3f}, corr(c,p) "
          f"{r:+.3f}, p in [{min(ps)},{max(ps)}], c in [{min(cs)},"
          f"{max(cs)}], ep_len 390, 1 supervised token at p+4")


def test_par_streams():
    """vg3 PAR stream goldens. The DEFAULT PAR stream is bit-exact
    through both arms (k_lo defaults to 0 and the running coin is drawn
    only when running_frac > 0 — no golden retires, two are added on the
    pre-vg3 values), and the remedy configuration gets its own."""
    assert _stream_sha(ParStreamer(31)) == GOLDEN_PAR_SEED31, \
        "the default PAR stream changed (seed 31) — the vg3 PAR arms " \
        "are supposed to be rng-neutral at their defaults"
    assert _stream_sha(ParStreamer(31, unary_ref=True)) == \
        GOLDEN_PAR_UNARY_SEED31, "the unary PAR stream changed (seed 31)"
    assert _stream_sha(ParStreamer(31, running_frac=0.5)) == \
        GOLDEN_PAR_RUN50_SEED31, "the running_frac=0.5 stream changed"
    assert _stream_sha(ParStreamer(31, running_frac=0.0)) == \
        GOLDEN_PAR_SEED31, "running_frac=0.0 is not the frozen stream"
    # one lever per row, enforced at the library level too
    bad = False
    try:
        ParStreamer(0, unary_ref=True, running_frac=0.5)
    except AssertionError:
        bad = True
    assert bad, "ParStreamer accepted unary_ref x running_frac"
    # realized composition at the remedy value: PAR .75 (half terminal,
    # half running) / LM .25 — the terminal-exposure halving, executable
    s = ParStreamer(31, running_frac=0.5)
    term = run = lm = 0
    for _ in range(60):
        x, y, m = s.batch(16, 512, "cpu")
        for b in range(16):
            if int(m[b].sum()) != 1:
                lm += 1
            elif int(m[b].argmax()) == 387:      # terminal answer index
                # (ids index 388 = the 390-token row's answer; the batch
                # is shifted by one, and a running answer lands at
                # p + 3 <= 386, so 387 identifies the terminal law)
                term += 1
            else:
                run += 1
    tot = term + run + lm
    print(f"PAR streams OK: default + unary goldens preserved, "
          f"running_frac=0.5 golden added; realized rows "
          f"terminal {term / tot:.3f} / running {run / tot:.3f} / "
          f"lm {lm / tot:.3f}")
    assert abs(term / tot - 0.375) < 0.03 and abs(run / tot - 0.375) < 0.03
    assert abs(lm / tot - 0.25) < 0.03


def test_par_streamer():
    s = ParStreamer(19)
    par_rows = lm_rows = 0
    eo = (V31.stoi["even"], V31.stoi["odd"])
    for _ in range(60):
        x, y, m = s.batch(8, 512, "cpu")
        assert x.shape == (8, 512)
        for b in range(8):
            if m[b].sum() == 1:
                par_rows += 1
                j = int(m[b].argmax())
                assert int(y[b, j]) in eo, "PAR answer target not parity"
            else:
                lm_rows += 1
                assert m[b].sum() > 1, "empty row"
    frac = par_rows / (par_rows + lm_rows)
    assert 0.65 < frac < 0.85, f"par row frac {frac} != ~0.75"
    print(f"ParStreamer OK: {par_rows} PAR / {lm_rows} LM rows "
          f"(frac {frac:.2f})")


def test_train_smoke():
    """Tiny-BDH CPU smoke: both batch kinds from both P8 streamers feed
    the trainer's masked-CE at vocab_size=V31.size (end-to-end id-range
    + shape contract)."""
    import torch.nn.functional as F
    from p7.modeling import BDH, BDHConfig
    torch.manual_seed(0)
    cfg = BDHConfig(n_layer=2, n_embd=32, n_head=4,
                    mlp_internal_dim_multiplier=4, vocab_size=V31.size)
    model = BDH(cfg)
    s = MixedStreamer(23)
    seen = set()
    for _ in range(12):
        x, y, m = s.batch(4, 512, "cpu")
        seen.add("aligned" if bool(torch.all(m.sum(1) == 1)) else "packed")
        lg = model(x, need_state=False)[0]
        ce = F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1),
                             reduction="none")
        loss = (ce * m.view(-1)).sum() / m.sum().clamp_min(1)
        loss.backward()
        assert torch.isfinite(loss), "mixture loss not finite"
        if seen == {"aligned", "packed"}:
            break
    assert seen == {"aligned", "packed"}, f"kinds seen: {seen}"
    x, y, m = ParStreamer(29).batch(4, 512, "cpu")
    lg = model(x, need_state=False)[0]
    ce = F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1),
                         reduction="none")
    loss = (ce * m.view(-1)).sum() / m.sum().clamp_min(1)
    assert torch.isfinite(loss)
    print(f"train smoke OK: {'+'.join(sorted(seen))} mixture batches and "
          f"a PAR batch through BDH @ vocab {V31.size}")


def test_u_loadsweep_bars():
    """The R2 licensing bars (task_designs.md Amendment 3 correction
    §A3C.2) are pinned here as well as inside p8diag/u_loadsweep.py: the
    frozen primary cell is w3-degenerate, so what a U pass licenses is
    decided on the LOAD SWEEP, and those bars must not drift silently
    with a generator change. cell_envelope() re-derives the key-blind
    envelope and the w3 ceiling from the frozen generators and asserts
    them against the committed u_plateau_readouts.txt table; this test
    also pins the two structural facts the classification rests on."""
    from p8diag.u_loadsweep import (LOAD_SWEEP, MARGIN, PINNED, PRIMARY,
                                    cell_envelope, classify, informative,
                                    readout_scores, row_class)
    from p7.data_tasks import u_eval_episodes
    from p7.gates import U_GATE_DECOR, U_SEED_OFF
    for K, R in [PRIMARY] + LOAD_SWEEP:
        counts, env, w3, facts = cell_envelope(K, R)   # asserts vs PINNED
        assert facts == [K + R], \
            f"facts/episode on cell K{K}R{R} is {facts}, not K+R"
        assert env[0] == 1.0 and env[2] == 1.0, \
            (f"cell K{K}R{R}: a query-blind readout no longer saturates "
             "latest/decor — those splits would now discriminate and "
             "§A3C.2's retain-only rule needs re-deriving")
        assert sum(counts[:2]) == 256, counts
    assert cell_envelope(*PRIMARY)[2][1] == 1.0, \
        "the primary cell is no longer w3-degenerate — §A3.2 and the " \
        "whole R2 re-score obligation rest on it"
    # §A3C2.1: at K=2 the RETAIN answer is query-blind-determined — the
    # chain key is written R+1 >= 2 times and the single distractor
    # once, so the min-write-count key is unique and its value IS the
    # answer. Proved per episode, not asserted: this is the fact that
    # takes cells 898/899/900/901 out of the classification.
    for K, R in [PRIMARY] + LOAD_SWEEP:
        if K != 2:
            continue
        eps = u_eval_episodes(777 + U_SEED_OFF + 10 * K + R, K, R, 256,
                              decor_frac=U_GATE_DECOR)
        n_ret = 0
        for e in eps:
            if e["probe_kind"] != "retain":
                continue
            n_ret += 1
            cnt, last = {}, {}
            for k, v in e["events"]:
                cnt[k] = cnt.get(k, 0) + 1
                last[k] = v
            lo = min(cnt.values())
            S = [k for k in cnt if cnt[k] == lo]
            assert len(S) == 1 and last[S[0]] == e["answer"], \
                (f"cell K{K}R{R}: the K=2 retain degeneracy no longer "
                 "holds — §A3C2.1's exclusion of the K=2 cells needs "
                 "re-deriving")
            assert readout_scores(e)["singleton-uniform"] == 1.0
        assert n_ret > 0
    # bars: degenerate cells never classify; informative cells have
    # reachable, ordered, non-overlapping bands
    n_inf = 0
    for K, R in LOAD_SWEEP:
        _, kb, w3 = PINNED[(K, R)]
        if K == 2:
            assert kb == 1.0 and not informative(kb, w3), (K, R, kb)
            assert classify(1.0, kb, w3) == "DEGEN"
            continue
        n_inf += 1
        assert informative(kb, w3), (K, R, kb, w3)
        assert kb + MARGIN <= 1.0 and kb < w3, (K, R, kb, w3)
        assert classify(kb + MARGIN - 1e-9, kb, w3) == "L0"
        assert classify(kb + MARGIN, kb, w3) == "L1"
        assert classify(w3 + MARGIN, kb, w3) == "L2"
    assert n_inf == 2, n_inf
    # the row rule runs over the informative cells only, and a sweep
    # with none does not discharge R2
    assert row_class(["DEGEN"] * 3 + ["L2", "L2"]) == "L2"
    assert row_class(["DEGEN"] * 3 + ["L0", "L0"]) == "L0"
    assert row_class(["DEGEN"] * 3 + ["L1", "L0"]) == "L1"
    assert row_class(["DEGEN"] * 5) == "UNCLASSIFIABLE"
    # the blocker itself: the best QUERY-BLIND readout must land L0 on
    # every informative cell, or the corrected floor is still too low
    for K, R in LOAD_SWEEP:
        _, kb, w3 = PINNED[(K, R)]
        if K == 2:
            continue
        assert classify(kb, kb, w3) == "L0", (K, R)
    print("U load-sweep bars OK: facts/ep = K+R on all 6 plain cells, "
          "primary w3-degenerate, latest/decor query-blind-saturated on "
          "every cell, K=2 retain query-blind-determined episode-by-"
          f"episode (cells excluded), {n_inf} informative cells with "
          f"L0/L1/L2 bands ordered at margin {MARGIN}, query-blind "
          "envelope classifies L0 on both")


if __name__ == "__main__":
    test_vocab_v31()
    test_rec_byte_identity()
    test_determinism()
    test_u_generator()
    test_u_lengths()
    test_ff_generator()
    test_par_generator()
    test_mixture()
    test_ff_aligned_lane()
    test_family_pure_mixtures()
    test_u_eval_pool_bytes()
    test_u_stage_table()
    test_u_ladder_rows()
    test_u_curriculum_resume_exact()
    test_u_mix_refuses_ladder()
    test_u_loadsweep_bars()
    test_ff_eval_pool_bytes()
    test_ff_stage_table()
    test_ff_curriculum_rows()
    test_ff_recipes()
    test_ff_curriculum_resume_exact()
    test_ff_mix_refuses_stage()
    test_par_eval_pool_bytes()
    test_par_stage_table()
    test_par_curriculum_rows()
    test_par_curriculum_resume_exact()
    test_stage_break_overrides()
    test_par_running_law()
    test_par_streams()
    test_par_streamer()
    test_train_smoke()
    print("ALL TASK TESTS PASS")
