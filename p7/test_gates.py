"""Gate fast-lane validation (P8_DESIGN §A1; perf_review items 1+3) +
P8 task-family gates and the criterion conjunction (package T2;
P8_DESIGN §2.8/O3; results/p8/prereg/gate_families.md).

Run: PYTHONPATH=. python p7/test_gates.py   (GPU; under the .gpu.lock)

Asserts: (1) episode-draw semantics — n=256 is a superset of the P7 n=64
draw, gap_hi/long_tail actually select a different eval stage (O17);
(2) fast lane == original P7 loop under fp32, exact per-episode argmax
match, on a trained checkpoint, both BDH and ropegpt, compiled and eager,
default and non-default stage (fp32 compile reordering stayed below every
argmax margin on the swept checkpoints — results/p8/prereg/gate_dtype.md;
any future failure here is a numerics regression, not a tolerance to
widen); (3) speed smoke — bf16 fast lane > 2x over the P7 eager-fp32 loop
on GPU (review measured 3.85x mult-32); (4) family-pool semantics — fixed
per-family eval seeds, prefix-stable draws in n, split fractions incl.
the R2 decor cell >= 1/3, cells fit the pad; (5) gate_u/gate_ff/gate_par
fp32 fast lane == the sequential no-pad eager reference exactly (0 argmax
flips) on both model families at vocab V3.1, with split EMs recomputed
independently from episode metadata; (6) the Criterion conjunction:
synthetic gate sequences -> stop decisions (P7-verbatim single key, mix
conjunction, par min-curve, streak reset, resume-carried consec);
(7) --recipe mix full resume is exact (align_queue + counts in the stream
state; CPU subprocess, the trainer-side half of package T2); (8) the
family-pure validity recipes on real runs — vocab 581 (task_designs.md
§3 R24 pin), the §5 logged-key set (umix logs the gate_u family only,
ffmix gate_ff only, no REC keys), the §5 criterion conjunction in the
run header, and exact --resume-full for the umix configuration;
(9) the vg3 PAR2 running-parity diagnostic gate_par_run — its frozen
seed-1177 pool, its p-quartile and effective-count splits recomputed
from the pool's own metadata, and the standing rule that neither PAR
arm's diagnostic can ever enter a criterion (a 1.000 gate_par_run with
gate_par 0.0 must not fire the stopping rule).
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from p7.data import V, eval_episodes
from p7.data_tasks import (FF_FLIPS_HI, FF_S1_END, FF_S2_END, V31,
                           ff_eval_episodes, ff_stage_v1,
                           par_eval_episodes, par_running_eval_episodes,
                           u_eval_episodes)
from p7.gates import (FF_GATE_R, FF_S1_SEED_OFF, FF_SEED_OFF, PAD_T,
                      PAR_RUN_C_BINS, PAR_RUN_SEED, PAR_SEED_OFF,
                      U_GATE_DECOR, U_GATE_K, U_GATE_R, U_SEED_OFF,
                      Criterion, GateRunner, clean_gate_ref, criterion_keys,
                      family_gate_ref, par_gate_ks)
from p7.modeling import BDH, BDHConfig

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "review"))
from gpt_rope import RoPEGPT, RoPEGPTConfig

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results/p7")
BDH_CKPT = f"{RES}/ckpt_bdh32d_f3_s0x.pt"
GPT_CKPT = f"{RES}/ckpt_ropegpt_f3_s0.pt"


def test_episode_semantics():
    """CPU: raised gate n stays comparable to P7 (same rng stream => the
    n=256 draw extends the n=64 draw); stage args reach eval_episodes."""
    for K in (1, 4):
        e64 = eval_episodes(777 + K, K, 64, pool="heldout")
        e256 = eval_episodes(777 + K, K, 256, pool="heldout")
        assert [e["ctx"] for e in e256[:64]] == [e["ctx"] for e in e64]
        assert [e["answer"] for e in e256[:64]] == [e["answer"] for e in e64]
    hard = eval_episodes(778, 1, 64, pool="heldout", gap_hi=8, long_tail=True)
    easy = eval_episodes(778, 1, 64, pool="heldout", gap_hi=0, long_tail=False)
    lh = sum(len(e["ctx"]) for e in hard)
    le = sum(len(e["ctx"]) for e in easy)
    assert le < lh, "gap_hi=0 stage did not shorten episodes"
    print(f"episode semantics OK: n=256 extends n=64; stage-0 ctx tokens "
          f"{le} < stage-8 {lh}")


def load_bdh():
    ck = torch.load(BDH_CKPT, map_location="cpu", weights_only=False)
    m = BDH(BDHConfig(**ck["cfg"])).cuda()
    m.load_state_dict(ck["model"])
    return m.eval()


def load_gpt():
    ck = torch.load(GPT_CKPT, map_location="cpu", weights_only=False)
    m = RoPEGPT(RoPEGPTConfig(**ck["cfg"])).cuda()
    m.load_state_dict(ck["model"])
    return m.eval()


def eq(model, is_bdh, runner, label, n=256, **stage):
    for K in (1, 4):
        rp, rg = clean_gate_ref(model, K, n=n, is_bdh=is_bdh, device="cuda",
                                return_preds=True, **stage)
        fp, fg = runner.preds(K, n=n, **stage)
        fp, fg = fp.tolist(), fg.tolist()
        assert fg == rg, f"{label} K={K}: gold mismatch"
        flips = sum(a != b for a, b in zip(rp, fp))
        em_r = sum(p == g for p, g in zip(rp, rg)) / n
        em_f = runner.gate(K, n=n, **stage)
        print(f"{label} K={K}: EM ref={em_r:.4f} fast={em_f:.4f} "
              f"pred flips={flips}/{n}")
        assert flips == 0, f"{label} K={K}: fp32 fast lane != original loop"
        assert abs(em_f - em_r) < 1e-9


def test_fp32_equality():
    m = load_bdh()
    eq(m, True, GateRunner(m, True, fp32=True, compile=True),
       "bdh32d_f3_s0x fp32-compiled")
    eq(m, True, GateRunner(m, True, fp32=True, compile=False),
       "bdh32d_f3_s0x fp32-eager", n=64)
    eq(m, True, GateRunner(m, True, fp32=True, compile=True),
       "bdh32d_f3_s0x fp32-compiled stage(2,False)", n=64,
       gap_hi=2, long_tail=False)
    del m
    torch.cuda.empty_cache()
    g = load_gpt()
    eq(g, False, GateRunner(g, False, fp32=True, compile=True),
       "ropegpt_f3_s0 fp32-compiled")


def test_speed_smoke():
    m = load_bdh()
    fast = GateRunner(m, True, fp32=False, compile=True)
    n, reps = 256, 5
    fast.gate(1, n=n); fast.gate(4, n=n)             # compile + cache warmup
    clean_gate_ref(m, 1, n=n, is_bdh=True, device="cuda")
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        clean_gate_ref(m, 1, n=n, is_bdh=True, device="cuda")
        clean_gate_ref(m, 4, n=n, is_bdh=True, device="cuda")
    torch.cuda.synchronize(); dt_ref = (time.time() - t) / reps
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        fast.gate(1, n=n); fast.gate(4, n=n)
    torch.cuda.synchronize(); dt_fast = (time.time() - t) / reps
    sp = dt_ref / dt_fast
    print(f"speed smoke n={n}: ref {dt_ref * 1000:.1f} ms/pair, "
          f"fast bf16 {dt_fast * 1000:.1f} ms/pair, {sp:.2f}x")
    assert sp > 2.0, "gate fast lane below 2x"


U_SEED = 777 + U_SEED_OFF + 10 * U_GATE_K + U_GATE_R    # 898
FF_SEED = 777 + FF_SEED_OFF + FF_GATE_R                 # 983
FF_S1_SEED = 777 + FF_S1_SEED_OFF + FF_GATE_R           # 1683 (vg3)


def test_family_semantics():
    """CPU: family eval pools are deterministic, prefix-stable in n,
    fit the fixed pad, and realize the pre-registered splits (T4/R2)."""
    eps = u_eval_episodes(U_SEED, U_GATE_K, U_GATE_R, 256,
                          decor_frac=U_GATE_DECOR)
    e64 = u_eval_episodes(U_SEED, U_GATE_K, U_GATE_R, 64,
                          decor_frac=U_GATE_DECOR)
    assert eps[:64] == e64, "U pool not prefix-stable in n"
    n_lat = sum(e["probe_kind"] == "latest" for e in eps)
    n_dec = sum(e["probe_kind"] == "latest" and e["post_writes"] >= 1
                for e in eps)
    assert 0.35 < n_lat / 256 < 0.65, "U probe coin off at the gate seed"
    assert n_dec / len(eps) >= 1 / 3 * (n_lat / 256), \
        "decor cell too small"
    assert n_dec >= 256 // 6, f"decor cell {n_dec}/256 (< 1/6 of pool)"
    ffs = ff_eval_episodes(FF_SEED, FF_GATE_R, 128)
    assert ff_eval_episodes(FF_SEED, FF_GATE_R, 32) == ffs[:32]
    lens = [len(e["ctx"]) + len(e["probe"]) for e in eps + ffs]
    for k in par_gate_ks(16):
        ps = par_eval_episodes(777 + PAR_SEED_OFF + k, k, 64)
        assert all(e["k"] == k for e in ps)
        lens += [len(e["ctx"]) + len(e["probe"]) for e in ps]
    assert max(lens) <= PAD_T, f"family episode exceeds pad: {max(lens)}"
    assert par_gate_ks(16) == (7, 8, 15, 16)
    for kh in (1, 2, 4, 8, 16, 64):
        parities = {k % 2 for k in par_gate_ks(kh)}
        assert parities == {0, 1}, \
            f"par_gate_ks({kh}) single-parity: a constant readout passes"
    print(f"family semantics OK: U splits latest {n_lat}/256 (decor "
          f"{n_dec}), pools prefix-stable, max len {max(lens)} <= {PAD_T}, "
          f"par cells parity-paired")


def test_criterion():
    """CPU: the pre-registered stopping conjunctions (gate_families.md)
    against synthetic gate sequences."""
    assert criterion_keys("f1", "episodes") == ("gate_k4",)
    assert criterion_keys("f3", "episodes") == ("gate_k4",)
    assert criterion_keys("mix", "episodes") == (
        "gate_k4", "gate_u_latest", "gate_u_retain")   # SH-U1
    assert criterion_keys("umix", "episodes") == (
        "gate_u_latest", "gate_u_retain", "gate_u_decor")
    assert criterion_keys("ffmix", "episodes") == ("gate_ff",)
    # vg3 FF wave: new recipe NAMES on the unchanged gate cell — same
    # criterion, same bar, so their gate_ff is comparable to vg1/vg2's
    assert criterion_keys("ffmix90", "episodes") == ("gate_ff",)
    assert criterion_keys("ffcur", "episodes") == ("gate_ff",)
    assert criterion_keys("f1", "par") == ("gate_par",)
    try:                       # PR1: unknown recipes fail closed
        criterion_keys("nosuch", "episodes")
        raise AssertionError("unknown recipe did not raise")
    except ValueError:
        pass

    def feed(keys, seq, consec=0):
        c = Criterion(keys, consec=consec)
        return [c.update(500 * i, dict(r)) for i, r in enumerate(seq)]

    # P7-verbatim single key: 0.9 counts (>=), twice consecutively -> +2k
    out = feed(("gate_k4",), [{"gate_k4": v}
                              for v in (0.85, 0.9, 0.95, 0.99)])
    assert out == [None, None, 1000 + 2000, 1500 + 2000], out
    # streak resets on a dip
    out = feed(("gate_k4",), [{"gate_k4": v}
                              for v in (0.92, 0.89, 0.92, 0.92)])
    assert out[:3] == [None, None, None] and out[3] == 1500 + 2000
    # mix conjunction: k4 at ceiling never fires alone
    seq = [{"gate_k4": 0.95, "gate_u_latest": u, "gate_u_retain": 0.95,
            "gate_ff": 0.0}
           for u in (0.85, 0.85, 0.92, 0.91)]
    out = feed(criterion_keys("mix", "episodes"), seq)
    assert out == [None, None, None, 1500 + 2000], out
    # ... and u_latest alone doesn't either (conjunction, not disjunction)
    seq = [{"gate_k4": 0.5, "gate_u_latest": 0.95, "gate_u_retain": 0.95}
           for _ in range(4)]
    assert feed(criterion_keys("mix", "episodes"), seq) == [None] * 4
    # SH-U1 regression: the query-blind chain-tracking signature
    # (latest/decor at 1.0, retain at 0.0) must NEVER fire the mix
    # criterion — only retain recovering does
    seq = [{"gate_k4": 0.95, "gate_u_latest": 1.0, "gate_u_decor": 1.0,
            "gate_u_retain": r, "gate_ff": 0.0}
           for r in (0.0, 0.0, 0.92, 0.91)]
    out = feed(criterion_keys("mix", "episodes"), seq)
    assert out == [None, None, None, 1500 + 2000], out
    # par: min-over-curve is the caller's job (gate_par key); rule is same
    out = feed(("gate_par",), [{"gate_par": v, "gate_par_k16": 1.0}
                               for v in (0.91, 0.89, 0.9, 0.9)])
    assert out == [None, None, None, 1500 + 2000]
    # resume-carried consec: one more passing gate fires immediately
    out = feed(("gate_k4",), [{"gate_k4": 0.95}], consec=1)
    assert out == [0 + 2000]
    # vg3 PAR: neither arm's diagnostic can ever gate. gate_par_run at
    # 1.000 with gate_par at 0 is the pre-stated count-resolution
    # signature, NOT partial validity — the rule must not fire on it.
    seq = [{"gate_par": 0.0, "gate_par_run": 1.0, "gate_par_k3": 1.0,
            "gate_par_k4": 1.0} for _ in range(4)]
    assert feed(criterion_keys("f1", "par"), seq) == [None] * 4
    for r in ("f1", "f3", "mix", "umix", "ffmix", "ffcur"):
        for d in ("episodes", "par"):
            assert not any(k.startswith("gate_par_run")
                           or k in ("gate_par_k3", "gate_par_k4")
                           for k in criterion_keys(r, d)), \
                "a vg3 PAR diagnostic key entered a criterion"
    print("criterion OK: conjunction, streak reset, par curve, "
          "resume-carried consec, vg3 PAR diagnostics never gate")


def test_ff_answer_type_audit():
    """CPU: the vg3 FF answer-type audit split (task_designs.md §4.2,
    no separate bar). Asserts (a) gate_ff is UNCHANGED by the split —
    same pool, same predictions, so vg1/vg2 numbers stay comparable;
    (b) gate_ff_value / gate_ff_unset are the EMs on the realized
    answer-type partition, recomputed here from episode metadata; (c)
    the partition is the pre-registered one (177 value / 79 <unset> at
    the frozen gate cell) and the two splits reconstruct gate_ff
    exactly. This is the ffcur S1-end decision instrument: the raw gate
    cannot separate first-SET generalization (0.31641) from the
    constant floor (0.30859)."""
    torch.manual_seed(7)
    m = BDH(BDHConfig(n_layer=2, n_embd=32, n_head=4,
                      mlp_internal_dim_multiplier=4,
                      vocab_size=V31.size)).eval()
    r = GateRunner(m, True, device="cpu", fp32=True, compile=False)
    n = 64
    aud = r.gate_ff_audit(n=n, batch=32)
    assert abs(r.gate_ff(n=n, batch=32) - aud["gate_ff"]) < 1e-12, \
        "the audit lane moved gate_ff"
    pred, gold = (t.tolist() for t in r.preds_ff(n=n, batch=32))
    eps = ff_eval_episodes(FF_SEED, FF_GATE_R, n)
    for key, cond in (("gate_ff_value", lambda e: e["answer"] != "<unset>"),
                      ("gate_ff_unset", lambda e: e["answer"] == "<unset>")):
        idx = [i for i, e in enumerate(eps) if cond(e)]
        em = sum(pred[i] == gold[i] for i in idx) / max(len(idx), 1)
        assert abs(aud[key] - em) < 1e-9, f"{key} split wrong"
    nv = sum(e["answer"] != "<unset>" for e in eps)
    tot = (aud["gate_ff_value"] * nv + aud["gate_ff_unset"] * (n - nv)) / n
    assert abs(tot - aud["gate_ff"]) < 1e-9, "splits do not reconstruct EM"
    full = ff_eval_episodes(FF_SEED, FF_GATE_R, 256)
    comp = (sum(e["answer"] != "<unset>" for e in full),
            sum(e["answer"] == "<unset>" for e in full))
    assert comp == (177, 79), f"gate-cell answer composition {comp}"
    # the ffcur S1-surface diagnostic cell: its own seed band, its own
    # distribution, and a 0.000 constant-readout floor (no `<unset>`
    # answer exists), so S1 mastery reads at its own 1.000 ceiling
    s1 = ff_eval_episodes(FF_S1_SEED, FF_GATE_R, 256, flips_hi=1)
    assert FF_S1_SEED != FF_SEED and s1 != full, "S1 cell is not new"
    assert not any(e["answer"] == "<unset>" for e in s1), \
        "an S1-surface episode carries the constant answer"
    assert all(len(e["events"]) == e["R"] for e in s1), \
        "S1-surface episode has more than one command per register"
    assert abs(r.gate_ff_s1(n=n, batch=32) - r.gate_ff_s1(n=n, batch=32)) \
        < 1e-12
    assert ff_eval_episodes(FF_SEED, FF_GATE_R, 256, flips_hi=FF_FLIPS_HI) \
        == full, "the flips_hi default is not the frozen eval law"
    print(f"FF answer-type audit OK: gate_ff {aud['gate_ff']:.4f} = "
          f"value {aud['gate_ff_value']:.4f} / unset "
          f"{aud['gate_ff_unset']:.4f}; frozen cell composition "
          f"{comp[0]} value / {comp[1]} <unset> (floor "
          f"{comp[1] / 256:.5f})")


def test_par_run_gate():
    """CPU: the vg3 PAR2 running-parity diagnostic (gate_par_run).
    Asserts (a) the pool is the frozen seed-1177 running-law pool and
    nothing else moved, (b) the p-quartile, SPAN-quartile and
    effective-count splits are the EMs on the pool's own (p, c, span)
    metadata, recomputed here from the episodes, (c) the splits
    reconstruct the overall EM, and (d) the key set is exactly the twelve
    logged keys the trainer writes (§A5C.1 added the span profile: the
    overall EM cannot separate a whole-prefix counter from a >= 320-token
    trailing window)."""
    torch.manual_seed(7)
    m = BDH(BDHConfig(n_layer=2, n_embd=32, n_head=4,
                      mlp_internal_dim_multiplier=4,
                      vocab_size=V31.size)).eval()
    r = GateRunner(m, True, device="cpu", fp32=True, compile=False)
    n = 64
    g = r.gate_par_run(n=n, batch=32)
    assert set(g) == {"gate_par_run"} | {f"gate_par_run_p{i}"
                                         for i in (1, 2, 3, 4)} | \
        {f"gate_par_run_s{i}" for i in (1, 2, 3, 4)} | \
        {f"gate_par_run_c{lo}_{hi}" for lo, hi in PAR_RUN_C_BINS}, \
        sorted(g)
    pred, gold = (t.tolist() for t in r.preds_par_run(n=n, batch=32))
    eps = par_running_eval_episodes(PAR_RUN_SEED, n)
    assert len(eps) == n and all(e["ep_len"] == 390 for e in eps)
    em = sum(p == q for p, q in zip(pred, gold)) / n
    assert abs(em - g["gate_par_run"]) < 1e-12
    spans = [e["p"] - e["ctx"].index("<mark>") for e in eps]
    for tag, vals in (("p", [e["p"] for e in eps]), ("s", spans)):
        cuts = [sorted(vals)[int(q * n) - 1] for q in (0.25, 0.5, 0.75)]
        lo = None
        for i, hi in enumerate(cuts + [None]):
            idx = [j for j, v in enumerate(vals)
                   if (lo is None or v > lo) and (hi is None or v <= hi)]
            want = sum(pred[j] == gold[j] for j in idx) / max(len(idx), 1)
            assert abs(g[f"gate_par_run_{tag}{i + 1}"] - want) < 1e-9, \
                f"{tag}-quartile {i + 1} split wrong"
            lo = hi
        assert sum(len([j for j, v in enumerate(vals)
                        if (lo2 is None or v > lo2)
                        and (hi2 is None or v <= hi2)])
                   for lo2, hi2 in zip([None] + cuts, cuts + [None])) == n, \
            f"the {tag}-quartiles do not partition the pool"
    tot = 0
    for clo, chi in PAR_RUN_C_BINS:
        idx = [j for j, e in enumerate(eps) if clo <= e["c"] <= chi]
        want = sum(pred[j] == gold[j] for j in idx) / max(len(idx), 1)
        assert abs(g[f"gate_par_run_c{clo}_{chi}"] - want) < 1e-9, \
            f"count bin {(clo, chi)} split wrong"
        tot += sum(pred[j] == gold[j] for j in idx)
    assert tot == sum(p == q for p, q in zip(pred, gold)), \
        "the count bins do not partition the pool"
    # the running pool is its own distribution on its own seed: it must
    # not collide with, or equal, any committed PAR cell
    for k in par_gate_ks(16):
        assert PAR_RUN_SEED != 777 + PAR_SEED_OFF + k
        assert [e["ctx"] for e in eps[:8]] != \
            [e["ctx"] for e in par_eval_episodes(777 + PAR_SEED_OFF + k,
                                                 k, 8)]
    odd = sum(e["c"] % 2 for e in eps) / n
    print(f"gate_par_run OK: seed {PAR_RUN_SEED} pool, EM {em:.4f}, 4 "
          f"p-quartile + 4 span-quartile + 3 count-bin splits "
          f"reconstruct it; pool P(odd) {odd:.3f} (constant floor "
          f"{max(odd, 1 - odd):.3f}, span median "
          f"{sorted(spans)[n // 2]})")


def _tiny(is_bdh):
    torch.manual_seed(7)
    if is_bdh:
        return BDH(BDHConfig(n_layer=2, n_embd=64, n_head=4,
                             mlp_internal_dim_multiplier=8,
                             vocab_size=V31.size)).cuda().eval()
    return RoPEGPT(RoPEGPTConfig(n_layer=2, n_embd=64, n_head=4,
                                 block_size=513,
                                 vocab_size=V31.size)).cuda().eval()


def test_family_fp32_equality():
    """GPU: gate_u/gate_ff/gate_par fp32 fast lane == the sequential
    no-pad eager reference, exact per-episode argmax, both model
    families at vocab V3.1; split EMs recomputed from metadata."""
    n = 64
    for is_bdh, label in ((True, "bdh-tiny"), (False, "ropegpt-tiny")):
        m = _tiny(is_bdh)
        r = GateRunner(m, is_bdh, fp32=True, compile=True)
        # U: preds + the metadata splits
        eps = u_eval_episodes(U_SEED, U_GATE_K, U_GATE_R, n,
                              decor_frac=U_GATE_DECOR)
        rp, rg = family_gate_ref(m, eps, is_bdh=is_bdh)
        fp, fg = (t.tolist() for t in r.preds_u(n=n))
        assert fg == rg, f"{label} U: gold mismatch"
        flips = sum(a != b for a, b in zip(rp, fp))
        assert flips == 0, f"{label} U: {flips} fp32 flips vs reference"
        gu = r.gate_u(n=n)
        for key, cond in (("gate_u_latest",
                           lambda e: e["probe_kind"] == "latest"),
                          ("gate_u_retain",
                           lambda e: e["probe_kind"] == "retain"),
                          ("gate_u_decor",
                           lambda e: e["probe_kind"] == "latest"
                           and e["post_writes"] >= 1)):
            idx = [i for i, e in enumerate(eps) if cond(e)]
            em = sum(rp[i] == rg[i] for i in idx) / max(len(idx), 1)
            assert abs(gu[key] - em) < 1e-9, f"{label} {key} split wrong"
        # FF
        eps = ff_eval_episodes(FF_SEED, FF_GATE_R, n)
        rp, rg = family_gate_ref(m, eps, is_bdh=is_bdh)
        fp, fg = (t.tolist() for t in r.preds_ff(n=n))
        assert fg == rg and fp == rp, f"{label} FF: fast lane != ref"
        em_ff = sum(p == g for p, g in zip(rp, rg)) / n
        assert abs(r.gate_ff(n=n) - em_ff) < 1e-9
        # PAR curve cells + min semantics
        gp = r.gate_par(16, n=n)
        ems = []
        for k in par_gate_ks(16):
            eps = par_eval_episodes(777 + PAR_SEED_OFF + k, k, n)
            rp, rg = family_gate_ref(m, eps, is_bdh=is_bdh)
            fp, fg = (t.tolist() for t in r.preds_par(k, n=n))
            assert fg == rg and fp == rp, f"{label} PAR k={k} != ref"
            em = sum(p == g for p, g in zip(rp, rg)) / n
            assert abs(gp[f"gate_par_k{k}"] - em) < 1e-9
            ems.append(em)
        assert abs(gp["gate_par"] - min(ems)) < 1e-9, "gate_par != min"
        print(f"{label}: U/FF/PAR fp32 fast lane == sequential ref "
              f"(0 flips; u_latest {gu['gate_u_latest']:.3f} ff "
              f"{em_ff:.3f} par_min {gp['gate_par']:.3f})")
        del m, r
        torch.cuda.empty_cache()


def test_mix_full_resume():
    """CPU subprocess: --recipe mix full resume is exact (the stream
    state carries align_queue + counts — the trainer-side half of T2)."""
    import subprocess, tempfile
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tempfile.mkdtemp(prefix="p8_mix_resume_")
    base = [sys.executable, os.path.join(root, "p7", "train.py"),
            "--model", "bdh", "--mult", "4", "--nh", "4", "--n-embd",
            "64", "--n-layer-bdh", "2", "--batch", "2", "--block", "512",
            "--cap", "10", "--ckpt-every", "5", "--gate-every", "1000",
            "--gate-n", "16", "--recipe", "mix", "--device", "cpu",
            "--no-compile", "--seed", "7", "--outdir", out]
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    for extra in (["--tag", "mixA"],
                  ["--tag", "mixB", "--resume-full",
                   os.path.join(out, "full_mixA.pt")]):
        rr = subprocess.run(base + extra, env=env, capture_output=True,
                            text=True)
        assert rr.returncode == 0, rr.stdout + rr.stderr
    a = torch.load(os.path.join(out, "ckpt_mixA.pt"), map_location="cpu",
                   weights_only=False)
    b = torch.load(os.path.join(out, "ckpt_mixB.pt"), map_location="cpu",
                   weights_only=False)
    f5 = torch.load(os.path.join(out, "full_mixA.pt"),
                    map_location="cpu", weights_only=False)
    assert {"align_queue", "counts"} <= set(f5["stream"]), \
        "mix stream state missing align_queue/counts"
    assert a["step"] == b["step"] == 10
    dmax = max((a["model"][k].float() - b["model"][k].float())
               .abs().max().item() for k in a["model"])
    dmov = max((a["model"][k].float() - f5["model"][k].float())
               .abs().max().item() for k in a["model"])
    assert dmov > 1e-6, "vacuous: no training after the full save"
    assert dmax <= 1e-6, "mix resume diverged from uninterrupted run"
    print(f"mix full resume OK: exact continuation (diff {dmax:.1e}; "
          f"moved {dmov:.1e}; align rows "
          f"{len(f5['stream']['align_queue'])})")


def test_family_pure_runs():
    """CPU subprocess: --recipe umix / ffmix end to end. Pins the two
    contracts the fix pass left to this package (PR1 touchpoints 3+4) on
    REAL runs: the realized model vocab (581 — task_designs.md §3) and
    the logged gate-key set (§5: umix logs gate_u_latest/retain/decor,
    ffmix gate_ff, and neither logs REC keys it never trains), plus
    exact --resume-full for the family-pure stream configuration."""
    import json, subprocess, tempfile
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tempfile.mkdtemp(prefix="p8_famipure_")
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    base = [sys.executable, os.path.join(root, "p7", "train.py"),
            "--model", "bdh", "--mult", "4", "--nh", "4", "--n-embd",
            "64", "--n-layer-bdh", "2", "--batch", "2", "--block", "512",
            "--device", "cpu", "--no-compile", "--outdir", out]

    def run(extra):
        r = subprocess.run(base + extra, env=env, capture_output=True,
                           text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return [json.loads(ln) for ln in r.stdout.splitlines()
                if ln.startswith("{")]

    # every FF-family recipe logs the criterion key plus the vg3 §4.2
    # answer-type audit split (logged, never gating)
    ff_keys = {"gate_ff", "gate_ff_value", "gate_ff_unset"}
    want = {"umix": {"gate_u_latest", "gate_u_retain", "gate_u_decor"},
            "ffmix": ff_keys, "ffmix90": ff_keys,
            "ffcur": ff_keys | {"gate_ff_s1"}}
    for recipe, keys in want.items():
        rows = run(["--recipe", recipe, "--cap", "2", "--gate-every", "1",
                    "--gate-n", "16", "--seed", "3", "--tag", f"fp_{recipe}"])
        hdr = rows[0]
        assert hdr.get("header") == 1
        assert hdr["vocab"] == V31.size, \
            f"{recipe} built at vocab {hdr['vocab']} != {V31.size} (R24)"
        assert tuple(hdr["criterion"]["keys"]) == \
            criterion_keys(recipe, "episodes"), "header criterion wrong"
        assert set(hdr["criterion"]["cells"]) == \
            ({"u"} if recipe == "umix" else {"ff"}), "gate cells wrong"
        gates = [r for r in rows if "it" in r]
        assert len(gates) == 2, f"{recipe}: {len(gates)} gate records"
        for g in gates:
            got = {k for k in g if k.startswith("gate_")}
            assert got == keys, \
                f"{recipe} logged {sorted(got)}, expected {sorted(keys)}"
            assert all(0.0 <= g[k] <= 1.0 for k in got), "EM out of range"
        # vg3 FF2: the ffcur schedule rides the header, the realized
        # stage rides every gate record — and no other recipe carries it
        if recipe == "ffcur":
            assert hdr["ff_stage"] == {
                "table": "v1", "start": 1, "endpoint": FF_FLIPS_HI,
                "breaks": [FF_S1_END, FF_S2_END]}, hdr["ff_stage"]
            assert all(g["ff_stage"] == ff_stage_v1(g["it"])
                       for g in gates), "realized ff_stage not logged"
        else:
            assert hdr.get("ff_stage") is None, \
                f"{recipe} stamped an ff_stage schedule it does not run"
            assert not any("ff_stage" in g for g in gates)
        st = torch.load(os.path.join(out, f"full_fp_{recipe}.pt"),
                        map_location="cpu",
                        weights_only=False)["stream"]
        assert {"align_queue", "counts"} <= set(st), \
            f"{recipe} stream state missing align_queue/counts"
        absent = ("rec", "ff") if recipe == "umix" else ("rec", "u")
        assert all(st["counts"][k] == 0 for k in absent), \
            f"{recipe} drew {absent} episodes"
        print(f"{recipe} run OK: vocab {hdr['vocab']}, criterion "
              f"{hdr['criterion']['keys']}, logged {sorted(keys)}")

    rbase = ["--recipe", "umix", "--cap", "10", "--ckpt-every", "5",
             "--gate-every", "1000", "--gate-n", "16", "--seed", "9"]
    run(rbase + ["--tag", "umixA"])
    rows = run(rbase + ["--tag", "umixB", "--resume-full",
                        os.path.join(out, "full_umixA.pt")])
    assert any(r.get("resumed") == 1 for r in rows), \
        "resume provenance row missing"
    a = torch.load(os.path.join(out, "ckpt_umixA.pt"), map_location="cpu",
                   weights_only=False)
    b = torch.load(os.path.join(out, "ckpt_umixB.pt"), map_location="cpu",
                   weights_only=False)
    f5 = torch.load(os.path.join(out, "full_umixA.pt"), map_location="cpu",
                    weights_only=False)
    assert a["step"] == b["step"] == 10 and f5["it"] == 5
    assert len(f5["stream"]["align_queue"]) > 0, \
        "vacuous: the saved umix queue is empty, so resume never used it"
    dmax = max((a["model"][k].float() - b["model"][k].float())
               .abs().max().item() for k in a["model"])
    dmov = max((a["model"][k].float() - f5["model"][k].float())
               .abs().max().item() for k in a["model"])
    assert dmov > 1e-6, "vacuous: no training after the full save"
    assert dmax <= 1e-6, "umix resume diverged from uninterrupted run"
    print(f"umix full resume OK: exact continuation (diff {dmax:.1e}; "
          f"moved {dmov:.1e}; align rows "
          f"{len(f5['stream']['align_queue'])}, counts {f5['stream']['counts']})")

    # vg3 FF2: the ffcur stage block must not break exact resume (the
    # stage is recomputed from `it`, never checkpointed — the F3
    # mechanism; the stream-level test that CROSSES a stage boundary is
    # test_tasks.py::test_ff_curriculum_resume_exact), and a resume that
    # swaps ffcur <-> ffmix must be refused (`recipe` is CRITICAL_ARGS,
    # and the two train different distributions under the same vector).
    cbase = ["--recipe", "ffcur", "--cap", "10", "--ckpt-every", "5",
             "--gate-every", "1000", "--gate-n", "16", "--seed", "9"]
    run(cbase + ["--tag", "ffcurA"])
    run(cbase + ["--tag", "ffcurB", "--resume-full",
                 os.path.join(out, "full_ffcurA.pt")])
    a = torch.load(os.path.join(out, "ckpt_ffcurA.pt"), map_location="cpu",
                   weights_only=False)
    b = torch.load(os.path.join(out, "ckpt_ffcurB.pt"), map_location="cpu",
                   weights_only=False)
    fc = torch.load(os.path.join(out, "full_ffcurA.pt"), map_location="cpu",
                    weights_only=False)
    dmax = max((a["model"][k].float() - b["model"][k].float())
               .abs().max().item() for k in a["model"])
    dmov = max((a["model"][k].float() - fc["model"][k].float())
               .abs().max().item() for k in a["model"])
    assert dmov > 1e-6, "vacuous: no training after the full save"
    assert dmax <= 1e-6, "ffcur resume diverged from uninterrupted run"
    r = subprocess.run(base + ["--recipe", "ffmix", "--cap", "10",
                               "--gate-every", "1000", "--gate-n", "16",
                               "--seed", "9", "--tag", "ffcurX",
                               "--resume-full",
                               os.path.join(out, "full_ffcurA.pt")],
                       env=env, capture_output=True, text=True)
    txt = r.stdout + r.stderr
    assert r.returncode != 0 and "args.recipe" in txt, \
        "a ffcur checkpoint resumed as ffmix:\n" + txt
    print(f"ffcur full resume OK: exact continuation (diff {dmax:.1e}; "
          f"moved {dmov:.1e}); ffcur->ffmix resume refused")

    # Amendment 2 fail-closed: a checkpoint carrying the OLD u_queue key
    # was trained on the packed-FF distribution under the same --recipe
    # name, which check_cfg cannot see (the mixture changed, its label did
    # not). Forge one and require a refusal, not a silent resume.
    old = dict(f5)
    old["stream"] = dict(f5["stream"])
    old["stream"]["u_queue"] = old["stream"].pop("align_queue")
    src = os.path.join(out, "full_prechange.pt")
    torch.save(old, src)
    r = subprocess.run(base + rbase + ["--tag", "umixOld", "--resume-full",
                                       src], env=env, capture_output=True,
                       text=True)
    txt = r.stdout + r.stderr
    assert r.returncode != 0, "pre-Amendment-2 checkpoint was accepted:\n" + txt
    assert "predates the aligned-FF lane change" in txt, txt[-600:]
    print("pre-Amendment-2 checkpoint refused (silent distribution change "
          "under an unchanged --recipe name is fail-closed)")


if __name__ == "__main__":
    test_episode_semantics()
    test_family_semantics()
    test_criterion()
    test_ff_answer_type_audit()
    test_par_run_gate()
    test_fp32_equality()
    test_family_fp32_equality()
    test_speed_smoke()
    test_mix_full_resume()
    test_family_pure_runs()
    print("ALL GATE TESTS PASS")
