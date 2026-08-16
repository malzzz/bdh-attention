"""P7 instrument validation, run before any training (repo method:
instrument validation before interpretation).

P8 K1 additions (results/p8/prereg/kernel_b1.md): the B1 delta-erase
kernel equivalence suite — golden erase='none' bitwise identity, fast
(chunked WY) vs stateful (sequential) both norms, split-read at pos0,
chunk-size invariance C in {64,128,256}, fp64 token-sequential reference
at trained-key statistics, grad-ckpt parity, and the 0-graph-breaks
compile obligation (O12)."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from p7.data import V, EOS, make_episode, eval_episodes, held_out, Streamer
from p7.modeling import BDH, BDHConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN_B0 = os.path.join(ROOT, "results/p8/bench/golden_b0_logits.pt")
B1_REF_CKPT = os.path.join(ROOT, "results/p7/ckpt_bdh32d_f3_s0x.pt")


def _b1_cfg(norm, mode, chunk=128, n_layer=6, erase_ckpt=False):
    torch.manual_seed(0)
    return BDHConfig(n_layer=n_layer, n_embd=256, n_head=8,
                     mlp_internal_dim_multiplier=32, vocab_size=V.size,
                     norm=norm, erase=mode, chunk=chunk,
                     erase_ckpt=erase_ckpt)

def test_data():
    rng = random.Random(0)
    dists, lens = [], []
    for _ in range(500):
        ep = make_episode(rng, rng.randint(1, 4), pool="train")
        assert not any(held_out(k, v) for k, v in zip(ep["keys"], ep["vals"]))
        assert ep["answer"] == ep["vals"][ep["probe_i"]]
        dists.append(ep["dist"]); lens.append(len(ep["ctx"]) + len(ep["probe"]))
    print(f"train eps: dist min/med/max = {min(dists)}/{sorted(dists)[250]}/{max(dists)}, len max = {max(lens)}")
    for ep in eval_episodes(1, 4, 50, pool="heldout"):
        assert all(held_out(k, v) for k, v in zip(ep["keys"], ep["vals"]))
    s = Streamer(1)
    x, y, m = s.batch(4, 512, "cpu")
    assert x.shape == (4, 512) and m.sum() > 0
    x2, _, _ = s.batch(4, 512, "cpu")
    assert not torch.equal(x, x2)
    print(f"streamer OK, mask frac = {m.mean():.4f}; vocab = {V.size}")

def test_loss_mask_severing():
    """P8 O2: no supervised token in any emitted window has its episode
    start outside that window; exactly the severed ones are zeroed.
    buf_dist is first validated against <eos> ground truth (every episode
    ends with <eos>, so dist==0 iff the previous token is <eos>) — the
    severing check is otherwise circular with the bookkeeping it tests."""
    s = Streamer(3, recipe="f3")
    B, T = 8, 512
    severed = kept = resets = 0
    for _ in range(30):
        s._refill(B * (T + 1) + 1)
        assert len(s.buf_dist) == len(s.buf_ids) == len(s.buf_mask)
        mask0, dist0 = list(s.buf_mask), list(s.buf_dist)
        ids0 = list(s.buf_ids)
        for i in range(1, len(dist0)):   # EOS-delimiter ground truth
            if ids0[i - 1] == EOS:
                assert dist0[i] == 0, "dist not reset after <eos>"
                resets += 1
            else:
                assert dist0[i] == dist0[i - 1] + 1, "dist chain broken"
        _, _, m = s.batch(B, T, "cpu")
        for b in range(B):
            for j in range(T):
                p = b * T + 1 + j
                if mask0[p] and dist0[p] > j + 1:
                    assert m[b, j] == 0, "severed supervised token kept"
                    severed += 1
                else:
                    assert m[b, j] == mask0[p], "non-severed mask altered"
                    kept += mask0[p]
    assert severed > 0, "vacuous: stream produced no severed tokens"
    assert resets > 0, "vacuous: no episode boundaries seen"
    print(f"loss-mask severing OK: {severed} zeroed / {kept} kept "
          f"over {30 * B} windows ({resets} eos-verified dist resets)")

def test_identity(norm, rope):
    """A8 standard: split-state read at true position == single forward."""
    torch.manual_seed(0)
    cfg = BDHConfig(n_layer=6, n_embd=256, n_head=8,
                    mlp_internal_dim_multiplier=32, vocab_size=V.size,
                    norm=norm, rope=rope)
    m = BDH(cfg).cuda().eval()
    ids = torch.randint(2, V.size, (1, 200), device="cuda")
    with torch.no_grad():
        full, _ = m(ids)
        _, st = m(ids[:, :150])
        part, _ = m(ids[:, 150:], state=st, pos0=150)
    d = (full[:, 150:] - part).abs().max().item()
    rel = d / full[:, 150:].abs().max().item()
    print(f"identity norm={norm} rope={rope}: max|dlogit|={d:.2e} rel={rel:.2e}")
    assert rel < 1e-3, "split-read identity FAILED"
    with torch.no_grad():
        ro, _ = m(ids[:, 150:], state=st, write=False, pos0=150)
        ro2, _ = m(ids[:, 150:], state=st, write=False, pos0=150)
    assert torch.equal(ro, ro2), "write=False not idempotent"

def test_depth_override():
    torch.manual_seed(0)
    cfg = BDHConfig(n_layer=6, vocab_size=V.size, n_head=8)
    m = BDH(cfg).cuda().eval()
    ids = torch.randint(2, V.size, (1, 64), device="cuda")
    with torch.no_grad():
        a, _ = m(ids, n_layer_override=3)
        b, _ = m(ids, n_layer_override=12)
    assert not torch.allclose(a, b)
    print("depth override OK")

def test_grad_ckpt():
    torch.manual_seed(0)
    cfg = BDHConfig(n_layer=6, vocab_size=V.size, n_head=8, grad_ckpt=True)
    m = BDH(cfg).cuda()
    ids = torch.randint(2, V.size, (2, 128), device="cuda")
    logits, _ = m(ids)
    logits.sum().backward()
    g1 = m.encoder.grad.clone(); m.zero_grad()
    m.config.grad_ckpt = False
    logits, _ = m(ids)
    logits.sum().backward()
    rel = (g1 - m.encoder.grad).abs().max() / m.encoder.grad.abs().max()
    print(f"grad_ckpt vs plain grad rel diff = {rel:.2e}")
    assert rel < 1e-2

def test_fast_path_equivalence():
    """Fast functional path == stateful path (eval, fp32) and batched
    right-padded gate == sequential reads."""
    import torch
    from p7.modeling import BDH, BDHConfig
    for norm in ("denom", "raw"):
        torch.manual_seed(0)
        cfg = BDHConfig(n_layer=6, n_embd=256, n_head=8,
                        mlp_internal_dim_multiplier=32, vocab_size=V.size,
                        norm=norm)
        m = BDH(cfg).cuda().eval()
        ids = torch.randint(2, V.size, (2, 200), device="cuda")
        with torch.no_grad():
            a, _ = m(ids)                          # stateful
            b, _ = m(ids, need_state=False)        # fast
        rel = (a - b).abs().max() / a.abs().max()
        print(f"fast-vs-stateful norm={norm}: rel={rel:.2e}")
        assert rel < 1e-4
        # right-padding exactness: pad row 0 by 37 junk tokens
        padded = torch.cat([ids, torch.zeros(2, 37, dtype=torch.long,
                                             device="cuda")], dim=1)
        with torch.no_grad():
            c, _ = m(padded, need_state=False)
        rel2 = (c[:, :200] - b).abs().max() / b.abs().max()
        print(f"right-pad causality norm={norm}: rel={rel2:.2e}")
        assert rel2 < 1e-4

def test_train_math_parity():
    """Old (chunked fp32-cast) vs new (fast bf16) training math: loss close,
    grad direction aligned, on identical weights and batch."""
    import torch
    import torch.nn.functional as F
    from p7.modeling import BDH, BDHConfig
    from p7.data import Streamer
    torch.manual_seed(0)
    cfg = BDHConfig(n_layer=6, n_embd=256, n_head=8,
                    mlp_internal_dim_multiplier=32, vocab_size=V.size)
    m = BDH(cfg).cuda()
    s = Streamer(1, recipe="f3")
    xb, yb, mb = s.batch(8, 512, "cuda")
    def loss_of(fast):
        m.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = m(xb, need_state=False)[0] if fast else m(xb)[0]
            ce = F.cross_entropy(lg.view(-1, lg.size(-1)), yb.view(-1),
                                 reduction="none")
            l = (ce * mb.view(-1)).sum() / mb.sum().clamp_min(1)
        l.backward()
        g = m.encoder.grad.detach().clone()
        return float(l), g
    l_old, g_old = loss_of(False)
    l_new, g_new = loss_of(True)
    cos = float(torch.nn.functional.cosine_similarity(
        g_old.flatten(), g_new.flatten(), dim=0))
    print(f"train parity: loss old={l_old:.4f} new={l_new:.4f} "
          f"grad_cos={cos:.5f}")
    assert abs(l_old - l_new) / max(abs(l_old), 1e-6) < 0.02
    assert cos > 0.995


def test_erase_none_golden():
    """K1: erase='none' is bit-identical to the pre-kernel BDH — golden
    logits captured from HEAD 2cb774e before the kernel landed
    (results/p8/bench/golden_b0_logits.pt; RTX 4090, torch 2.13.0+cu126,
    driver 580.178.04 — the phase's pinned platform). Also pins the
    state-dict key set (no erase_w parameter when erase='none')."""
    g = torch.load(GOLDEN_B0, map_location="cpu", weights_only=False)
    ids = g["ids"].cuda()
    for norm in ("raw", "denom"):
        torch.manual_seed(0)
        cfg = BDHConfig(n_layer=6, n_embd=256, n_head=8,
                        mlp_internal_dim_multiplier=32, vocab_size=V.size,
                        norm=norm)
        m = BDH(cfg).cuda().eval()
        assert sorted(m.state_dict().keys()) == g[f"sd_keys_{norm}"], \
            "erase='none' state-dict keys changed vs pre-kernel BDH"
        with torch.no_grad():
            fast, _ = m(ids, need_state=False)
            stf, _ = m(ids)
        assert torch.equal(fast, g[f"fast_{norm}"].cuda()), \
            f"erase='none' fast path not bit-identical (norm={norm})"
        assert torch.equal(stf, g[f"stateful_{norm}"].cuda()), \
            f"erase='none' stateful path not bit-identical (norm={norm})"
    print(f"erase-none golden OK: bitwise on both norms/paths vs "
          f"{g['git']} ({g['gpu']}, torch {g['torch']})")


def test_erase_fast_vs_stateful():
    """K1: chunked-WY fast path == token-sequential stateful path, fp32,
    both norms x both modes, erase on. Gate 1e-5: measured 1.8-4.2e-6 —
    the declared T20 fp-order class (2.92e-6, perf_review §3 flag 3);
    the binding numerics contract is the fp64 trained-key gate below
    (kernel_b1.md §4). Also validates the erase-mass probe surface."""
    for norm in ("raw", "denom"):
        for mode in ("b1a", "b1b"):
            cfg = _b1_cfg(norm, mode)
            m = BDH(cfg).cuda().eval()
            ids = torch.randint(2, V.size, (2, 200), device="cuda")
            probe = []
            with torch.no_grad():
                a, _ = m(ids, erase_mass=probe)          # sequential
                b, _ = m(ids, need_state=False)          # chunked WY
            rel = ((a - b).abs().max() / a.abs().max()).item()
            print(f"erase fast-vs-stateful norm={norm} mode={mode}: "
                  f"rel={rel:.2e}")
            assert rel < 1e-5, "fast/stateful erase paths diverge"
            assert len(probe) == 6 and probe[0].shape == (2, 8, 200)
            for p in probe:                              # s_t*||k^T S|| >= 0
                assert torch.isfinite(p).all() and (p >= 0).all()
            assert max(p.max().item() for p in probe) > 0, \
                "erase-mass probe identically zero (vacuous)"


def test_erase_identity():
    """K1: split-state read at true position == single forward, erase on
    (A8 standard), plus write=False idempotency."""
    for norm in ("raw", "denom"):
        for mode in ("b1a", "b1b"):
            cfg = _b1_cfg(norm, mode)
            m = BDH(cfg).cuda().eval()
            ids = torch.randint(2, V.size, (1, 200), device="cuda")
            with torch.no_grad():
                full, _ = m(ids)
                _, st = m(ids[:, :150])
                part, _ = m(ids[:, 150:], state=st, pos0=150)
                ro, _ = m(ids[:, 150:], state=st, write=False, pos0=150)
                ro2, _ = m(ids[:, 150:], state=st, write=False, pos0=150)
            rel = ((full[:, 150:] - part).abs().max()
                   / full[:, 150:].abs().max()).item()
            print(f"erase split-read norm={norm} mode={mode}: rel={rel:.2e}")
            assert rel < 1e-5, "erase split-read identity FAILED"
            assert torch.equal(ro, ro2), "erase write=False not idempotent"


def test_erase_chunk_invariance():
    """K1: chunk-size invariance C in {64,128,256} — the mandatory
    compensating control (P8_DESIGN §A1 / perf_review §3 flag 4). fp32,
    T=512. Gate 1e-5 pairwise on logits: measured <= 3.9e-6 (fp
    regrouping across chunk boundaries; same class as the declared T20
    fp-order change — kernel_b1.md §4)."""
    for mode, norm in (("b1a", "raw"), ("b1b", "denom")):
        outs = {}
        for C in (64, 128, 256):
            cfg = _b1_cfg(norm, mode, chunk=C)
            m = BDH(cfg).cuda().eval()
            torch.manual_seed(1)
            ids = torch.randint(2, V.size, (2, 512), device="cuda")
            with torch.no_grad():
                outs[C] = m(ids, need_state=False)[0]
        sc = outs[128].abs().max()
        worst = 0.0
        for ca, cb in ((64, 128), (128, 256), (64, 256)):
            worst = max(worst,
                        ((outs[ca] - outs[cb]).abs().max() / sc).item())
        print(f"erase chunk-invariance {mode}/{norm}: worst pairwise "
              f"rel={worst:.2e} over C in (64,128,256)")
        assert worst < 1e-5, "chunk-size invariance FAILED"


def test_erase_fp64_reference():
    """K1: the production split form (raw write k / normalized erase
    direction) vs an INDEPENDENT fp64 token-sequential reference at
    trained-key statistics (method: bench_delta_dtype.py / rev_ops O1;
    ckpt_bdh32d_f3_s0x codes over a packed held-out K=4 stream). Gate:
    fp32 chunk lane <= 1e-4 worst rel on o and S_final over all 6 levels,
    both modes (measured <= 1.2e-6)."""
    import math
    import torch.nn.functional as F
    from p7.modeling import erase_scan, rope_cs
    if not os.path.exists(B1_REF_CKPT):
        raise SystemExit(f"fp64 reference needs {B1_REF_CKPT} (local eval "
                         "box); refusing to pass vacuously")
    Bn, T, C, nh, D = 4, 512, 128, 8, 256
    sd = torch.load(B1_REF_CKPT, map_location="cpu", weights_only=False)
    cfg = BDHConfig(**sd["cfg"])
    m = BDH(cfg).cuda().eval()
    m.load_state_dict(sd["model"])
    N = m.N
    r = (torch.arange(0, T, device="cuda").view(1, 1, -1, 1)
         .to(m.freqs.dtype) * m.freqs)
    ph = (r % 1) * (2 * math.pi)
    cos, sin = torch.cos(ph), torch.sin(ph)
    mask = ~torch.tril(torch.ones(T, T, device="cuda", dtype=torch.bool),
                       diagonal=-1)
    stream = []
    for ep in eval_episodes(777 + 4, 4, 64, pool="heldout"):
        stream += V.enc(ep["ctx"] + ep["probe"] + [ep["answer"]]) + [EOS]
    idx = torch.tensor(stream[:Bn * T], device="cuda").view(Bn, T)
    with torch.no_grad():
        x_levels = []
        x = m.ln(m.embed(idx)).float()
        for _ in range(cfg.n_layer):
            x_levels.append(x.clone())
            x = m._level_fast(x, cos, sin, mask)
    torch.manual_seed(0)
    gate = torch.zeros(nh, D, device="cuda").normal_(std=0.02)
    eye = torch.eye(C, device="cuda", dtype=torch.float32)

    @torch.no_grad()
    def seq_ref64(kn, c, v, s):
        K6, c6, v6, s6 = kn.double(), c.double(), v.double(), s.double()
        S = torch.zeros(Bn, nh, N, D, dtype=torch.float64, device="cuda")
        os_ = torch.empty(Bn, nh, T, D, dtype=torch.float64, device="cuda")
        for t in range(T):
            kt = K6[:, :, t]
            a = torch.einsum("bhn,bhnd->bhd", kt, S)
            os_[:, :, t] = c6[:, :, t].unsqueeze(-1) * a
            u = c6[:, :, t].unsqueeze(-1) * v6[:, :, t] \
                - s6[:, :, t].unsqueeze(-1) * a
            S = S + kt.unsqueeze(-1) * u.unsqueeze(-2)
        return os_, S

    worst = {"b1a": 0.0, "b1b": 0.0}
    with torch.no_grad():
        for lv, xl in enumerate(x_levels):
            xs = F.relu(torch.einsum("btd,hdn->bhtn", xl, m.encoder))
            Kr = rope_cs(cos, sin, xs)
            c = Kr.norm(dim=-1)
            kn = Kr / (c.unsqueeze(-1) + 1e-6)
            v = xl.unsqueeze(1).expand(-1, nh, -1, -1).contiguous()
            s_a = torch.sigmoid(torch.einsum("btd,hd->bht", xl, gate))
            for mode, s in (("b1a", s_a), ("b1b", 2.0 * s_a)):
                smax = 1.0 if mode == "b1a" else 2.0
                o_ref, S_ref = seq_ref64(kn, c, v, s)
                S0 = torch.zeros(Bn, nh, N, D, device="cuda",
                                 dtype=torch.float32)
                o_, _, S_, _ = erase_scan(kn, c, v, s, S0, None, C, eye,
                                          smax)
                ro = ((o_.double() - o_ref).abs().max()
                      / o_ref.abs().max()).item()
                rs = ((S_.double() - S_ref).abs().max()
                      / S_ref.abs().max()).item()
                worst[mode] = max(worst[mode], ro, rs)
    for mode in ("b1a", "b1b"):
        print(f"erase fp64 trained-key reference {mode}: worst rel "
              f"o/S = {worst[mode]:.2e}")
        assert worst[mode] <= 1e-4, "fp64 reference gate FAILED"


def test_erase_grad_ckpt():
    """K1: erase_ckpt fast path produces the same gradients as the plain
    erase fast path (eager fp32)."""
    cfg = _b1_cfg("raw", "b1a", n_layer=2, erase_ckpt=True)
    m = BDH(cfg).cuda().train()
    ids = torch.randint(2, V.size, (2, 256), device="cuda")
    lg, _ = m(ids, need_state=False)
    lg.float().pow(2).mean().backward()
    g1 = m.encoder.grad.clone()
    gw1 = m.erase_w.grad.clone()
    m.zero_grad()
    m.config.erase_ckpt = False
    lg, _ = m(ids, need_state=False)
    lg.float().pow(2).mean().backward()
    rel = ((g1 - m.encoder.grad).abs().max()
           / m.encoder.grad.abs().max()).item()
    relw = ((gw1 - m.erase_w.grad).abs().max()
            / m.erase_w.grad.abs().max()).item()
    print(f"erase_ckpt vs plain grad rel: encoder={rel:.2e} "
          f"erase_w={relw:.2e}")
    assert rel < 1e-4 and relw < 1e-4


def test_erase_compile():
    """K1/O12: the erase fast path traces with 0 graph breaks (verified
    with torch._dynamo.explain per the kernel contract), and a
    fullgraph-compiled train step runs — inductor lowering including the
    per-chunk _assert_async contract check — with finite grads."""
    import torch._dynamo as dyn
    dyn.config.cache_size_limit = 64
    dyn.reset()
    for mode in ("b1a", "b1b"):
        for ck in (False, True):
            cfg = _b1_cfg("raw", mode, n_layer=2, erase_ckpt=ck)
            m = BDH(cfg).cuda().train()
            ids = torch.randint(2, V.size, (4, 256), device="cuda")

            def fwd(x):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return m(x, need_state=False)[0]
            ex = torch._dynamo.explain(fwd)(ids)
            print(f"erase compile explain mode={mode} ckpt={ck}: "
                  f"graphs={ex.graph_count} breaks={ex.graph_break_count}")
            assert ex.graph_break_count == 0, \
                "erase fast path graph-breaks under dynamo (O12)"
    dyn.reset()
    cfg = _b1_cfg("raw", "b1b", n_layer=2)
    m = BDH(cfg).cuda().train()
    fwd = torch.compile(m, fullgraph=True)
    ids = torch.randint(2, V.size, (4, 256), device="cuda")
    for _ in range(2):
        m.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = fwd(ids, need_state=False)
            loss = lg.float().pow(2).mean()
        loss.backward()
    assert torch.isfinite(m.erase_w.grad).all() \
        and torch.isfinite(m.encoder.grad).all()
    print(f"erase fullgraph compiled step OK (loss={loss.item():.4f}, "
          "grads finite)")


def test_full_resume():
    """P8 O8: full-save/resume reproduces an uninterrupted run exactly
    (CPU, tiny model, deterministic); cfg-mismatch assert fires and
    --allow-cfg-change escapes it; --resume alias warns."""
    import subprocess, tempfile
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tempfile.mkdtemp(prefix="p8_resume_")
    base = [sys.executable, os.path.join(root, "p7", "train.py"),
            "--model", "bdh", "--mult", "4", "--nh", "4", "--n-embd", "64",
            "--n-layer-bdh", "2", "--batch", "2", "--block", "64",
            "--cap", "10", "--ckpt-every", "5", "--gate-every", "1000",
            "--recipe", "f3", "--device", "cpu", "--no-compile",
            "--seed", "5", "--outdir", out]
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    def run(extra, expect_fail=False):
        r = subprocess.run(base + extra, env=env, capture_output=True,
                           text=True)
        if expect_fail:
            assert r.returncode != 0, "expected failure:\n" + r.stdout
        else:
            assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout + r.stderr
    run(["--tag", "resA"])            # full ckpts at it=0 (.prev) and it=5
    full = os.path.join(out, "full_resA.pt")
    ob = run(["--tag", "resB", "--resume-full", full])  # continues 6..9
    assert '"resumed": 1' in ob, "resume provenance row missing"
    a = torch.load(os.path.join(out, "ckpt_resA.pt"), map_location="cpu",
                   weights_only=False)
    b = torch.load(os.path.join(out, "ckpt_resB.pt"), map_location="cpu",
                   weights_only=False)
    f5 = torch.load(full, map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 10 and f5["it"] == 5
    dmax = max((a["model"][k].float() - b["model"][k].float())
               .abs().max().item() for k in a["model"])
    dmov = max((a["model"][k].float() - f5["model"][k].float())
               .abs().max().item() for k in a["model"])
    print(f"full resume: N+M vs resumed max param diff = {dmax:.2e} "
          f"(params moved {dmov:.2e} after save)")
    assert dmov > 1e-6, "vacuous: no training happened after the full save"
    assert dmax <= 1e-6, "resumed run diverged from uninterrupted run"
    o = run(["--tag", "resC", "--resume-full", full, "--cap", "12"],
            expect_fail=True)
    assert "mismatch" in o and "args.cap" in o
    o = run(["--tag", "resD", "--resume-full", full, "--cap", "12",
             "--allow-cfg-change"])
    assert "allow-cfg-change" in o
    o = run(["--tag", "resE", "--resume",
             os.path.join(out, "ckpt_resA.pt")])
    assert "deprecated" in o and "stage 0" in o
    # tag-reuse guard: a fresh run may not overwrite an existing tag
    o = run(["--tag", "resA"], expect_fail=True)
    assert "tag-reuse guard" in o
    run(["--tag", "resA", "--clobber"])                 # explicit escape
    # finished-run refusal: a full ckpt at it >= stop_at cannot be resumed
    # (reachable when the criterion step is a multiple of ckpt_every)
    fF = dict(f5)
    fF["stop_at"] = f5["it"]
    fullF = os.path.join(out, "full_resF_src.pt")
    torch.save(fF, fullF)
    o = run(["--tag", "resF", "--resume-full", fullF], expect_fail=True)
    assert "refusing --resume-full" in o and "finished" in o
    # K1 compat: a checkpoint saved before the erase fields existed is an
    # erase='none' model — the cfg assert must accept it via the
    # CFG_COMPAT_DEFAULTS shim, not refuse every pre-kernel resume
    fG = dict(f5)
    fG["cfg"] = {k: v for k, v in f5["cfg"].items()
                 if k not in ("erase", "erase_ckpt")}
    fullG = os.path.join(out, "full_resG_src.pt")
    torch.save(fG, fullG)
    run(["--tag", "resG", "--resume-full", fullG])
    print("full resume OK (exact continuation, cfg assert, alias warns, "
          "tag-reuse guard, finished-run refusal, pre-kernel cfg compat)")


if __name__ == "__main__":
    test_data()
    test_loss_mask_severing()
    test_identity("denom", True)
    test_identity("raw", True)
    test_identity("denom", False)
    test_depth_override()
    test_grad_ckpt()
    test_fast_path_equivalence()
    test_train_math_parity()
    test_erase_none_golden()
    test_erase_fast_vs_stateful()
    test_erase_identity()
    test_erase_chunk_invariance()
    test_erase_fp64_reference()
    test_erase_grad_ckpt()
    test_erase_compile()
    test_full_resume()
    print("ALL HARNESS TESTS PASS")
