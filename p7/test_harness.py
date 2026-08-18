"""P7 instrument validation, run before any training (repo method:
instrument validation before interpretation).

P8 K1 additions (results/p8/prereg/kernel_b1.md): the B1 delta-erase
kernel equivalence suite — golden erase='none' bitwise identity, fast
(chunked WY) vs stateful (sequential) both norms, split-read at pos0,
chunk-size invariance C in {64,128,256}, fp64 token-sequential reference
at trained-key statistics, grad-ckpt parity, and the 0-graph-breaks
compile obligation (O12).

P8 K2 additions (results/p8/prereg/kernel_b3.md): the B3 gated-decay
kernel equivalence suite — fast (GLA fold) vs stateful (sequential)
both norms at gamma~0.9 and ~0.7, split-read, chunk-size invariance
inside the fold's validity envelope, fp64 token-sequential reference at
trained-key statistics in both gamma regimes (the O10 acceptance),
denominator-ordering test (decay BEFORE the denominator sum), the
decay-weight ledger reconstruction (surgery-preservation witness),
grad-ckpt parity, 0-graph-breaks compile, and the trainer flag guards.
gated=False bit-identity is witnessed by test_erase_none_golden (the
golden config is erase='none' AND gated=False)."""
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


# B3 gamma regimes (rev_ops O10 acceptance): bias = logit(gamma) puts the
# random-init gate at gamma ~ 0.9 / ~ 0.7 — the bench_gla.py protocol.
B3_BIAS_09 = 2.1972245773362196     # log(0.9/0.1)
B3_BIAS_07 = 0.8472978603872034     # log(0.7/0.3)


def _b3_cfg(norm, chunk=128, n_layer=6, gated_ckpt=False, bias=2.2):
    torch.manual_seed(0)
    return BDHConfig(n_layer=n_layer, n_embd=256, n_head=8,
                     mlp_internal_dim_multiplier=32, vocab_size=V.size,
                     norm=norm, gated=True, gated_bias=bias, chunk=chunk,
                     gated_ckpt=gated_ckpt)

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
    both modes = b1a AND b1b (measured <= 1.2e-6). Denom lane (the
    K1-referee F2/finding-4 adoption, kernel_b1.md Amendment 1): den and
    z_final are scored PRE-division at the same <= 1e-4 — the
    post-division read out/(den+eps) is a shared instrument amplifier
    (min|den+eps| bottoms at eps; B0 itself pays 6.5e-05 there) and is
    reported by the xcheck record, never gated here."""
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
        """fp64 sequential; also the denom-lane quantities pre-division:
        den_t = c_t*(k_hat_t . z_{t-1}), z_t = z_{t-1} + c_t k_hat_t
        (= raw k; UN-ERASED — T19)."""
        K6, c6, v6, s6 = kn.double(), c.double(), v.double(), s.double()
        S = torch.zeros(Bn, nh, N, D, dtype=torch.float64, device="cuda")
        z = torch.zeros(Bn, nh, N, dtype=torch.float64, device="cuda")
        os_ = torch.empty(Bn, nh, T, D, dtype=torch.float64, device="cuda")
        dn_ = torch.empty(Bn, nh, T, dtype=torch.float64, device="cuda")
        for t in range(T):
            kt = K6[:, :, t]
            a = torch.einsum("bhn,bhnd->bhd", kt, S)
            os_[:, :, t] = c6[:, :, t].unsqueeze(-1) * a
            dn_[:, :, t] = c6[:, :, t] * torch.einsum("bhn,bhn->bh",
                                                      kt, z)
            u = c6[:, :, t].unsqueeze(-1) * v6[:, :, t] \
                - s6[:, :, t].unsqueeze(-1) * a
            S = S + kt.unsqueeze(-1) * u.unsqueeze(-2)
            z = z + c6[:, :, t].unsqueeze(-1) * kt
        return os_, S, dn_, z

    worst = {"b1a": 0.0, "b1b": 0.0}
    worst_dn = {"b1a": 0.0, "b1b": 0.0}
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
                o_ref, S_ref, d_ref, z_ref = seq_ref64(kn, c, v, s)
                S0 = torch.zeros(Bn, nh, N, D, device="cuda",
                                 dtype=torch.float32)
                # z0=0 engages the den lane; o/S are op-identical to the
                # z=None call (den touches neither), so the raw-lane
                # numbers keep their 92cdf16 provenance
                z0 = torch.zeros(Bn, nh, N, device="cuda",
                                 dtype=torch.float32)
                o_, den_, S_, z_, _ = erase_scan(kn, c, v, s, S0, z0, C,
                                                 eye, smax)
                ro = ((o_.double() - o_ref).abs().max()
                      / o_ref.abs().max()).item()
                rs = ((S_.double() - S_ref).abs().max()
                      / S_ref.abs().max()).item()
                rd = ((den_.double() - d_ref).abs().max()
                      / d_ref.abs().max()).item()
                rz = ((z_.double() - z_ref).abs().max()
                      / z_ref.abs().max()).item()
                worst[mode] = max(worst[mode], ro, rs)
                worst_dn[mode] = max(worst_dn[mode], rd, rz)
    for mode in ("b1a", "b1b"):
        print(f"erase fp64 trained-key reference {mode}: worst rel "
              f"o/S = {worst[mode]:.2e}, den/z (pre-division) = "
              f"{worst_dn[mode]:.2e}")
        assert worst[mode] <= 1e-4, "fp64 reference gate FAILED"
        assert worst_dn[mode] <= 1e-4, "fp64 denom-lane gate FAILED"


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
    erase_smax_real buffer fold (the host-side G2' observable that
    replaced the _assert_async, kernel_b1.md Amendment 1) — with finite
    grads. The buffer must carry a sane realized max after the step."""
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
    sm = float(m.erase_smax_real)
    assert 0.0 < sm <= 2.0, \
        f"erase_smax_real not folded sanely under compile: {sm}"
    print(f"erase fullgraph compiled step OK (loss={loss.item():.4f}, "
          f"grads finite, realized max-s {sm:.4f})")


def test_erase_flags():
    """K1 trainer wiring (O12), pinned per referee finding F7 (the
    --gated guard set was harness-pinned by test_gated_flags; the
    --erase set was verified only by hand): --require-compile is forced
    on for --erase arms with the NOTE printed; the model/orphan/compile
    guards refuse."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root)
    base = [sys.executable, os.path.join(root, "p7", "train.py"),
            "--model", "bdh", "--tag", "kx", "--parse-only"]

    def run(extra):
        return subprocess.run(base + extra, env=env, capture_output=True,
                              text=True)
    r = run(["--erase", "b1a"])
    assert r.returncode == 0 and '"require_compile": 1' in r.stdout \
        and "forced on for --erase" in r.stdout, r.stdout + r.stderr
    for extra, frag in (
            (["--model", "gptrope", "--erase", "b1a"],
             "requires --model bdh"),
            (["--erase-ckpt"], "--erase-ckpt without"),
            (["--erase", "b1a", "--no-compile"], "require --compile"),
            (["--require-compile", "--no-compile"], "contradicts")):
        r = run(extra)
        assert r.returncode != 0 and frag in (r.stderr + r.stdout), \
            f"guard missing for {extra}"
    print("erase trainer flags OK (require-compile forced on; "
          "4 guards refuse)")


def test_gated_fast_vs_stateful():
    """K2: GLA fold fast path == token-sequential stateful path, fp32,
    both norms x gamma~{0.9, 0.7} regimes. Gate 1e-5 (fp-order class:
    log-domain cumsum/exp vs sequential multiply — the same declared
    class as K1's T20 deviation, kernel_b3.md §4); the binding numerics
    contract is the fp64 trained-key gate below. Also validates the
    decay-log probe surface. Chunk per regime: C=128 (the production
    default) at gamma~0.9, C=64 at gamma~0.7 — the fold's validity
    envelope couples C to the decay regime (kernel_b3.md §2: at C=128
    the gamma~0.7 per-address tail reaches exp-overflow; the realized
    rebase observable crosses GATE_REBASE_MAX there and the host-side
    gate-cadence check refuses it — Amendment 1)."""
    for norm in ("raw", "denom"):
        for bias, gtag, C in ((B3_BIAS_09, "0.9", 128),
                              (B3_BIAS_07, "0.7", 64)):
            cfg = _b3_cfg(norm, bias=bias, chunk=C)
            m = BDH(cfg).cuda().eval()
            ids = torch.randint(2, V.size, (2, 200), device="cuda")
            log = []
            with torch.no_grad():
                a, _ = m(ids, decay_log=log)             # sequential
                b, _ = m(ids, need_state=False)          # GLA fold
            rel = ((a - b).abs().max() / a.abs().max()).item()
            print(f"gated fast-vs-stateful norm={norm} gamma~{gtag}: "
                  f"rel={rel:.2e}")
            assert rel < 1e-5, "fast/stateful gated paths diverge"
            assert len(log) == 6 and log[0].shape == (2, 8, 200, 1024)
            for p in log:                    # log gamma: finite, < 0
                assert torch.isfinite(p).all() and (p < 0).all()


def test_gated_identity():
    """K2: split-state read at true position == single forward, gated
    (A8 standard), plus write=False idempotency. The sequential
    recurrence is op-order identical across the split, so the gate is
    the shared 1e-5."""
    for norm in ("raw", "denom"):
        cfg = _b3_cfg(norm)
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
        print(f"gated split-read norm={norm}: rel={rel:.2e}")
        assert rel < 1e-5, "gated split-read identity FAILED"
        assert torch.equal(ro, ro2), "gated write=False not idempotent"


def test_gated_chunk_invariance():
    """K2: chunk-size invariance INSIDE the fold's validity envelope
    (kernel_b3.md §2: max per-chunk cumulative log-decay < 80, so the
    admissible C set couples to the gamma regime — at gamma~0.7, C=128
    genuinely overflows the k~ factors at trained/deep-level statistics,
    which the realized-rebase observable reports past GATE_REBASE_MAX;
    those C are excluded BY CONTRACT, not convenience). fp32, T=512,
    both norms crossed with both regimes."""
    for norm, bias, gtag, Cs in (
            ("raw", B3_BIAS_09, "0.9", (64, 128, 256)),
            ("denom", B3_BIAS_09, "0.9", (64, 128, 256)),
            ("raw", B3_BIAS_07, "0.7", (16, 32, 64)),
            ("denom", B3_BIAS_07, "0.7", (16, 32, 64))):
        outs = {}
        for C in Cs:
            cfg = _b3_cfg(norm, chunk=C, bias=bias)
            m = BDH(cfg).cuda().eval()
            torch.manual_seed(1)
            ids = torch.randint(2, V.size, (2, 512), device="cuda")
            with torch.no_grad():
                outs[C] = m(ids, need_state=False)[0]
        sc = outs[Cs[1]].abs().max()
        worst = 0.0
        for i in range(len(Cs)):
            for j in range(i + 1, len(Cs)):
                worst = max(worst, ((outs[Cs[i]] - outs[Cs[j]]).abs()
                                    .max() / sc).item())
        print(f"gated chunk-invariance {norm}/gamma~{gtag}: worst "
              f"pairwise rel={worst:.2e} over C in {Cs}")
        assert worst < 1e-5, "gated chunk-size invariance FAILED"


def test_gated_fp64_reference():
    """K2/O10 acceptance: the production gla_scan fold (fp32) vs an
    INDEPENDENT fp64 token-sequential reference (sigmoid-form gate,
    per-token decay->read->write — the bench_gla.py gla_seq_fp64
    formulation) at trained-key statistics (ckpt_bdh32d_f3_s0x codes
    over a packed held-out K=4 stream), at gamma~0.9 AND gamma~0.7.
    Scored on the PRE-division read o (all columns, denominator column
    included) and S_final — the K1-referee F4 lesson: out/(den+eps) is
    a shared-instrument amplifier, not kernel numerics. Chunk per
    regime (validity envelope, kernel_b3.md §2): C=128 at gamma~0.9,
    C=64 at gamma~0.7. Gate: <= 1e-4 worst rel over all 6 levels
    (bench measured 2.18e-6 / 2.98e-6)."""
    import math
    import torch.nn.functional as F
    from p7.modeling import gla_scan, rope_cs
    if not os.path.exists(B1_REF_CKPT):
        raise SystemExit(f"fp64 reference needs {B1_REF_CKPT} (local eval "
                         "box); refusing to pass vacuously")
    Bn, T, nh, D = 4, 512, 8, 256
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
    gate_u = torch.zeros(nh, D, N, device="cuda").normal_(std=0.02)

    @torch.no_grad()
    def seq_ref64(Kr, xl, bias):
        """fp64 sequential: decay -> strict read -> write, sigmoid gate
        (independent of the production logsigmoid/cumsum form)."""
        K6 = Kr.double()
        gam = torch.sigmoid(
            torch.einsum("btd,hdn->bhtn", xl.double(), gate_u.double())
            + bias)
        v6 = xl.double().unsqueeze(1).expand(-1, nh, -1, -1)
        v6 = torch.cat([v6, torch.ones_like(v6[..., :1])], dim=-1)
        S = torch.zeros(Bn, nh, N, D + 1, dtype=torch.float64,
                        device="cuda")
        os_ = torch.empty(Bn, nh, T, D + 1, dtype=torch.float64,
                          device="cuda")
        for t in range(T):
            S = gam[:, :, t].unsqueeze(-1) * S
            os_[:, :, t] = torch.einsum("bhn,bhnd->bhd", K6[:, :, t], S)
            S = S + K6[:, :, t].unsqueeze(-1) * v6[:, :, t].unsqueeze(-2)
        return os_, S

    for bias, gtag, C in ((B3_BIAS_09, "0.9", 128),
                          (B3_BIAS_07, "0.7", 64)):
        worst = 0.0
        with torch.no_grad():
            for xl in x_levels:
                xs = F.relu(torch.einsum("btd,hdn->bhtn", xl, m.encoder))
                Kr = rope_cs(cos, sin, xs)
                o_ref, S_ref = seq_ref64(Kr, xl, bias)
                lg = F.logsigmoid(
                    torch.einsum("btd,hdn->bhtn", xl, gate_u) + bias)
                c = lg.cumsum(2)
                v = xl.unsqueeze(1).expand(-1, nh, -1, -1)
                v = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)
                S0 = torch.zeros(Bn, nh, N, D + 1, device="cuda",
                                 dtype=torch.float32)
                o_, S_, _ = gla_scan(Kr, c, v.contiguous(), S0, C)
                ro = ((o_.double() - o_ref).abs().max()
                      / o_ref.abs().max()).item()
                rs = ((S_.double() - S_ref).abs().max()
                      / S_ref.abs().max()).item()
                worst = max(worst, ro, rs)
        print(f"gated fp64 trained-key reference gamma~{gtag} C={C}: "
              f"worst rel o/S = {worst:.2e}")
        assert worst <= 1e-4, "gated fp64 reference gate FAILED"


def test_gated_denom_ordering():
    """K2/O10 ordering note: the fold's denominator is the DECAYED score
    mass (decay applied to scores before the denominator sum). The
    denominator column of gla_scan's augmented output is checked against
    an independent fp64 rebase-free direct form
    den_i = sum_{j<i} sum_n q_i[n] k_j[n] exp(c_i[n]-c_j[n]), and the
    test proves its own teeth: at gamma~0.7 the decayed denominator must
    differ from the un-decayed B0 denominator by a large factor."""
    import math
    import torch.nn.functional as F
    from p7.modeling import gla_scan, rope_cs
    Bn, T, nh, D = 2, 256, 8, 256
    cfg = _b3_cfg("denom", chunk=64, bias=B3_BIAS_07)
    m = BDH(cfg).cuda().eval()
    ids = torch.randint(2, V.size, (Bn, T), device="cuda")
    r = (torch.arange(0, T, device="cuda").view(1, 1, -1, 1)
         .to(m.freqs.dtype) * m.freqs)
    ph = (r % 1) * (2 * math.pi)
    cos, sin = torch.cos(ph), torch.sin(ph)
    with torch.no_grad():
        x0 = m.ln(m.embed(ids)).float()
        xs = F.relu(torch.einsum("btd,hdn->bhtn", x0, m.encoder))
        Kr = rope_cs(cos, sin, xs)
        lg = m._gate_lgamma(x0)
        c = lg.cumsum(2)
        v = x0.unsqueeze(1).expand(-1, nh, -1, -1)
        v = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)
        S0 = torch.zeros(Bn, nh, m.N, D + 1, device="cuda",
                         dtype=torch.float32)
        o, _, _ = gla_scan(Kr, c, v.contiguous(), S0, cfg.chunk)
        den = o[..., D].double()                     # decayed denominator
        # independent fp64 direct form (global q~/k~, no rebase — fp64
        # has the range; c_256 ~ -92)
        K6, c6 = Kr.double(), c.double()
        A = K6 * c6.exp()
        Bq = K6 * (-c6).exp()
        W = torch.matmul(A, Bq.transpose(-1, -2))
        W = torch.tril(W, -1)
        den_ref = W.sum(-1)
        # un-decayed (B0) denominator — the teeth control
        W0 = torch.tril(torch.matmul(K6, K6.transpose(-1, -2)), -1)
        den0 = W0.sum(-1)
    rel = ((den - den_ref).abs().max() / den_ref.abs().max()).item()
    # teeth: from the second chunk on, decayed and un-decayed denominators
    # must be far apart (gamma~0.7 forgets ~everything across a chunk)
    ratio = (den[:, :, 128:] / den0[:, :, 128:].clamp_min(1e-9))
    print(f"gated denom-ordering: rel vs fp64 direct = {rel:.2e}; "
          f"decayed/undecayed median ratio (t>=128) = "
          f"{ratio.median().item():.3f}")
    assert rel <= 1e-4, "denominator is not the decayed score mass"
    assert ratio.median().item() < 0.5, \
        "vacuous: decayed and un-decayed denominators indistinguishable"


def test_gated_decay_ledger():
    """K2 surgery-preservation witness (kernel_b3.md §3): S_T is the
    per-address-reweighted sum of writes,
    S_T = sum_s diag(w_{s->T}) k_s v_s^T with w = exp(sum lg) from the
    per-step decay log — reconstructed here from the logged lg alone and
    compared to the recurrence's own final state (S and z), level 0,
    full production shape. This is the property that keeps
    ledger/surgery EXACT on B3 (P8_DESIGN §4's surgery column; contrast
    B1, where the sum decomposition is false and O7 replaced it)."""
    import math
    import torch.nn.functional as F
    from p7.modeling import rope
    cfg = _b3_cfg("denom", bias=B3_BIAS_07)
    m = BDH(cfg).cuda().eval()
    ids = torch.randint(2, V.size, (2, 96), device="cuda")
    log = []
    with torch.no_grad():
        _, st = m(ids, decay_log=log)
        assert len(log) == 6 and log[0].shape == (2, 8, 96, 1024)
        # rebuild level-0 keys/values exactly as _level does
        x0 = m.ln(m.embed(ids)).float()
        xs = F.relu(torch.einsum("btd,hdn->bhtn", x0, m.encoder))
        r = (torch.arange(0, 96, device="cuda").view(1, 1, -1, 1)
             .to(m.freqs.dtype) * m.freqs)
        Kr = rope(r, xs)
        c = log[0].cumsum(2)
        W = (c[:, :, -1:] - c).exp()                 # w_{s->T} [B,nh,T,N]
        S_rebuilt = torch.einsum("bhtn,bhtd->bhnd", W * Kr,
                                 x0.unsqueeze(1).expand(-1, 8, -1, -1))
        z_rebuilt = (W * Kr).sum(2)
    relS = ((S_rebuilt - st.S[0]).abs().max() / st.S[0].abs().max()).item()
    relz = ((z_rebuilt - st.z[0]).abs().max() / st.z[0].abs().max()).item()
    print(f"gated decay ledger: reconstruction rel S={relS:.2e} "
          f"z={relz:.2e}")
    assert relS < 1e-5 and relz < 1e-5, \
        "decay log does not reconstruct the state (surgery broken)"


def test_gated_grad_ckpt():
    """K2: gated_ckpt fast path produces the same gradients as the plain
    gated fast path (eager fp32)."""
    cfg = _b3_cfg("raw", n_layer=2, gated_ckpt=True)
    m = BDH(cfg).cuda().train()
    ids = torch.randint(2, V.size, (2, 256), device="cuda")
    lg, _ = m(ids, need_state=False)
    lg.float().pow(2).mean().backward()
    g1 = m.encoder.grad.clone()
    gu1 = m.gate_u.grad.clone()
    m.zero_grad()
    m.config.gated_ckpt = False
    lg, _ = m(ids, need_state=False)
    lg.float().pow(2).mean().backward()
    rel = ((g1 - m.encoder.grad).abs().max()
           / m.encoder.grad.abs().max()).item()
    relu_ = ((gu1 - m.gate_u.grad).abs().max()
             / m.gate_u.grad.abs().max()).item()
    print(f"gated_ckpt vs plain grad rel: encoder={rel:.2e} "
          f"gate_u={relu_:.2e}")
    assert rel < 1e-4 and relu_ < 1e-4


def test_gated_compile():
    """K2/O12: the gated fast path traces with 0 graph breaks (both
    norms x ckpt on/off — denom adds the augmented column and division
    to the graph), and a fullgraph-compiled train step runs — inductor
    lowering including the gate_rebase_real buffer fold (the host-side
    G2' observable that replaced the _assert_async, kernel_b3.md
    Amendment 1) — with finite grads including gate_u. The buffer must
    carry a sane realized rebase after the step."""
    import torch._dynamo as dyn
    dyn.config.cache_size_limit = 64
    dyn.reset()
    for norm in ("raw", "denom"):
        for ck in (False, True):
            cfg = _b3_cfg(norm, n_layer=2, gated_ckpt=ck)
            m = BDH(cfg).cuda().train()
            ids = torch.randint(2, V.size, (4, 256), device="cuda")

            def fwd(x):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return m(x, need_state=False)[0]
            ex = torch._dynamo.explain(fwd)(ids)
            print(f"gated compile explain norm={norm} ckpt={ck}: "
                  f"graphs={ex.graph_count} breaks={ex.graph_break_count}")
            assert ex.graph_break_count == 0, \
                "gated fast path graph-breaks under dynamo (O12)"
    dyn.reset()
    cfg = _b3_cfg("denom", n_layer=2)
    m = BDH(cfg).cuda().train()
    fwd = torch.compile(m, fullgraph=True)
    ids = torch.randint(2, V.size, (4, 256), device="cuda")
    for _ in range(2):
        m.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = fwd(ids, need_state=False)
            loss = lg.float().pow(2).mean()
        loss.backward()
    assert torch.isfinite(m.gate_u.grad).all() \
        and torch.isfinite(m.encoder.grad).all()
    from p7.modeling import GATE_REBASE_MAX
    rb = float(m.gate_rebase_real)
    assert 0.0 < rb < GATE_REBASE_MAX, \
        f"gate_rebase_real not folded sanely under compile: {rb}"
    print(f"gated fullgraph compiled step OK (loss={loss.item():.4f}, "
          f"grads finite, realized rebase {rb:.1f})")


def test_gated_rebase_observable():
    """K2 Amendment 1 (the F1-class mechanism on B3): an out-of-envelope
    decay regime must be HOST-observable — gla_scan returns realized
    max(base - c) >= GATE_REBASE_MAX as a first-class value instead of a
    device-side assert (which poisoned the CUDA context and lost the
    message), and the CUDA context survives the trip. An in-envelope
    regime reports below the bound (no false trips)."""
    from p7.modeling import GATE_REBASE_MAX, gla_scan
    torch.manual_seed(0)
    B, nh, T, N, D, C = 1, 2, 256, 32, 8, 128
    qk = torch.randn(B, nh, T, N, device="cuda").abs()
    v = torch.randn(B, nh, T, D, device="cuda")
    S0 = torch.zeros(B, nh, N, D, device="cuda")
    with torch.no_grad():
        lg_ok = torch.full((B, nh, T, N), -0.1, device="cuda")  # g~0.9
        _, _, r_ok = gla_scan(qk, lg_ok.cumsum(2), v, S0.clone(), C)
        # persistent strong decay: |log g| = 0.8 -> rebase 0.8*127 ~ 102
        lg_bad = torch.full((B, nh, T, N), -0.8, device="cuda")
        _, _, r_bad = gla_scan(qk, lg_bad.cumsum(2), v, S0.clone(), C)
    r1, r2 = float(r_ok), float(r_bad)
    assert r1 < GATE_REBASE_MAX, f"in-envelope regime reported {r1:.1f}"
    assert r2 >= GATE_REBASE_MAX, \
        f"out-of-envelope regime not host-observable ({r2:.1f})"
    a = torch.randn(8, 8, device="cuda")
    assert torch.isfinite((a @ a).sum()).item(), \
        "CUDA context dead after trip (device-side assert regressed)"
    print(f"gated rebase observable OK: in-envelope {r1:.1f} < "
          f"{GATE_REBASE_MAX:.0f} <= tripped {r2:.1f}; context alive")


def test_gated_flags():
    """K2 trainer wiring (O12): --require-compile is forced on for
    --gated arms; the composition/model/inert-flag guards refuse."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root)
    base = [sys.executable, os.path.join(root, "p7", "train.py"),
            "--model", "bdh", "--tag", "kx", "--parse-only"]

    def run(extra):
        return subprocess.run(base + extra, env=env, capture_output=True,
                              text=True)
    r = run(["--gated"])
    assert r.returncode == 0 and '"require_compile": 1' in r.stdout \
        and "forced on for --gated" in r.stdout, r.stdout + r.stderr
    for extra, frag in ((["--gated", "--erase", "b1a"],
                         "mutually exclusive"),
                        (["--gated", "--no-compile"], "require --compile"),
                        (["--gated-ckpt"], "--gated-ckpt without"),
                        (["--gated-bias", "1.0"], "--gated-bias without"),
                        # REF-K12-2: the O10 acceptance is T=512-bound;
                        # fp32 cumsum error grows ~linearly with
                        # block*|log gamma| (kernel_b3.md Amendment 1)
                        (["--gated", "--block", "1024"], "block > 512")):
        r = run(extra)
        assert r.returncode != 0 and frag in (r.stderr + r.stdout), \
            f"guard missing for {extra}"
    print("gated trainer flags OK (require-compile forced on; "
          "5 guards refuse)")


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
    # K1/K2 compat: a checkpoint saved before the erase/gated fields
    # existed is an erase='none', gated=False model — the cfg assert must
    # accept it via the CFG_COMPAT_DEFAULTS shim, not refuse every
    # pre-kernel resume
    fG = dict(f5)
    fG["cfg"] = {k: v for k, v in f5["cfg"].items()
                 if k not in ("erase", "erase_ckpt", "gated",
                              "gated_ckpt", "gated_bias")}
    fullG = os.path.join(out, "full_resG_src.pt")
    torch.save(fG, fullG)
    run(["--tag", "resG", "--resume-full", fullG])
    print("full resume OK (exact continuation, cfg assert, alias warns, "
          "tag-reuse guard, finished-run refusal, pre-kernel cfg compat)")


def test_par_arm_flags():
    """vg3 PAR head-to-head, trainer side (CPU subprocess). Pins the two
    repairs the k-curriculum critic required and the RP critic's
    mandatory instrument:

    (a) the REAL check_cfg comparison catches a flipped --par-curriculum
        on resume (the design claimed CRITICAL_ARGS already did; it does
        — but only for checkpoints that HAVE the key), and
    (b) a checkpoint that PREDATES the flag (no 'par_curriculum' in its
        saved args — check_cfg's `k in pa` guard is blind to it) is
        REFUSED outright when the flag is on, and still resumes when it
        is off. This is the hazard the design mis-stated as covered.
    (c) --par-running-frac > 0 logs gate_par_run (mandatory, never a
        criterion term) with its (p, c) splits, and the composition
        guards refuse the un-pre-registered arms.

    The stream-level test that crosses a schedule phase boundary is
    test_tasks.py::test_par_curriculum_resume_exact (a 10-step trainer
    run cannot reach it=6000)."""
    import json, subprocess, tempfile
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tempfile.mkdtemp(prefix="p8_par_arms_")
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    base = [sys.executable, os.path.join(root, "p7", "train.py"),
            "--model", "bdh", "--mult", "4", "--nh", "4", "--n-embd", "64",
            "--n-layer-bdh", "2", "--batch", "2", "--block", "512",
            "--data", "par", "--device", "cpu", "--no-compile",
            "--gate-n", "8", "--outdir", out]

    def run(extra, expect=None):
        r = subprocess.run(base + extra, env=env, capture_output=True,
                           text=True)
        txt = r.stdout + r.stderr
        if expect is None:
            assert r.returncode == 0, txt
        else:
            assert r.returncode != 0 and expect in txt, \
                f"missing refusal {expect!r}:\n{txt[-800:]}"
        return txt

    cur = ["--par-curriculum", "--cap", "10", "--ckpt-every", "5",
           "--gate-every", "1000", "--seed", "5"]
    run(cur + ["--tag", "parA"])
    full = os.path.join(out, "full_parA.pt")
    run(cur + ["--tag", "parB", "--resume-full", full])
    a = torch.load(os.path.join(out, "ckpt_parA.pt"), map_location="cpu",
                   weights_only=False)
    b = torch.load(os.path.join(out, "ckpt_parB.pt"), map_location="cpu",
                   weights_only=False)
    f5 = torch.load(full, map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 10 and f5["it"] == 5
    assert set(f5["stream"]) == {"rng"}, \
        "ParStreamer state is no longer rng-only (the curriculum must " \
        "stay a pure function of `it` — no checkpoint-format change)"
    dmax = max((a["model"][k].float() - b["model"][k].float())
               .abs().max().item() for k in a["model"])
    dmov = max((a["model"][k].float() - f5["model"][k].float())
               .abs().max().item() for k in a["model"])
    assert dmov > 1e-6, "vacuous: no training after the full save"
    assert dmax <= 1e-6, "par-curriculum resume diverged"
    # (a) the real CRITICAL_ARGS comparison
    run(cur[1:] + ["--no-par-curriculum", "--tag", "parC",
                   "--resume-full", full], expect="args.par_curriculum")
    # (b) a checkpoint that predates the flag: refused with it, fine
    #     without it (the `k in pa` blind spot, closed)
    old = dict(f5)
    old["args"] = {k: v for k, v in f5["args"].items()
                   if k not in ("par_curriculum", "par_running_frac")}
    pre = os.path.join(out, "full_prefla.pt")
    torch.save(old, pre)
    run(cur + ["--tag", "parD", "--resume-full", pre],
        expect="PREDATES the flag")
    run(["--par-running-frac", "0.5", "--cap", "10", "--gate-every",
         "1000", "--seed", "5", "--tag", "parE", "--resume-full", pre],
        expect="PREDATES the flag")
    run(["--cap", "10", "--gate-every", "1000", "--seed", "5",
         "--tag", "parF", "--resume-full", pre])
    # (c) gate_par_run is mandatory on a running row, and never gates
    rows = [json.loads(ln) for ln in
            run(["--par-running-frac", "0.5", "--cap", "2",
                 "--gate-every", "1", "--seed", "5", "--tag", "parG"]
                ).splitlines() if ln.startswith("{")]
    hdr = rows[0]
    assert hdr["criterion"]["keys"] == ["gate_par"], \
        "the PAR criterion changed"
    assert hdr["criterion"]["cells"]["par"]["run_seed"] == 1177
    assert hdr["par_stage"] is None and hdr["args"]["par_running_frac"] \
        == 0.5
    gates = [r for r in rows if "it" in r]
    assert gates, "no gate records"
    for g in gates:
        keys = {k for k in g if k.startswith("gate_par_run")}
        # 12 keys since §A5C.1: overall + 4 p-quartiles + 4 SPAN
        # quartiles + 3 count bins (the span profile is what separates a
        # whole-prefix counter from a wide trailing window)
        assert "gate_par_run" in keys and len(keys) == 12, sorted(keys)
        assert {f"gate_par_run_s{i}" for i in (1, 2, 3, 4)} <= keys, \
            sorted(keys)
        assert "gate_par" in g and "par_stage" not in g
    # the curriculum run stamps the schedule and the realized window
    rows = [json.loads(ln) for ln in
            run(["--par-curriculum", "--cap", "2", "--gate-every", "1",
                 "--seed", "5", "--tag", "parH"]).splitlines()
            if ln.startswith("{")]
    hdr = rows[0]
    assert hdr["par_stage"]["breaks"] == [6000, 18000]
    assert hdr["par_stage"]["endpoint"] == [0, 16]
    for g in [r for r in rows if "it" in r]:
        assert g["par_stage"] == [2, 5], g.get("par_stage")
        assert {"gate_par_k3", "gate_par_k4"} <= set(g), sorted(g)
        assert not any(k.startswith("gate_par_run") for k in g)
    # composition / scope guards (no silently inert flag)
    run(["--par-curriculum", "--par-running-frac", "0.5", "--cap", "1",
         "--tag", "parX"], expect="HEAD-TO-HEAD")
    run(["--par-unary", "--par-running-frac", "0.5", "--cap", "1",
         "--tag", "parX"], expect="unary-reference stream")
    # the fourth pair (§A5C.6): it used to be ACCEPTED silently
    run(["--par-unary", "--par-curriculum", "--cap", "1",
         "--tag", "parX"], expect="stage laws are audited")
    run(["--par-running-frac", "1.5", "--cap", "1", "--tag", "parX"],
        expect="out of range")
    r = subprocess.run(
        [sys.executable, os.path.join(root, "p7", "train.py"), "--model",
         "bdh", "--par-curriculum", "--parse-only", "--tag", "parX"],
        env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "require --data par" in r.stderr
    print(f"PAR arm flags OK: curriculum resume exact (diff {dmax:.1e}, "
          f"moved {dmov:.1e}), flipped flag refused by CRITICAL_ARGS, "
          "pre-flag checkpoint refused with the flag / accepted without, "
          "gate_par_run mandatory (12 keys) + never gating, 5 "
          "composition guards")


def test_u_ladder_flags():
    """vg3 U ladder, trainer side (CPU subprocess). Pins the three
    repairs the U verifier required (task_designs.md Amendment 3
    correction §A3C.1/§A3C.5/§A3C.7):

    (a) a checkpoint that PREDATES the U flags — none of u_cell /
        u_multiprobe / u_curriculum / crit_arm_it in its saved args,
        i.e. EVERY vg1/vg2 U checkpoint — is REFUSED with any of them
        on and still resumes with them off. check_cfg's `k in pa`
        comparison is blind to a key the checkpoint never saved, and
        §A3.3 called that blindness a feature; it is the same hazard
        the PAR arms closed one commit earlier (test_par_arm_flags).
    (b) a flipped knob on a post-vg3 checkpoint is refused by the real
        CRITICAL_ARGS comparison AND is not downgradeable by
        --allow-cfg-change — the escape hatch §A3.7 R7's 96k
        continuation needs for cap/lr_horizon must not carry the train
        law with it.
    (c) --crit-arm-it disarms the stopping rule below its step: the
        unchanged conjunction is still evaluated and logged every gate
        read (crit_pass / crit_armed) but Criterion.update is NOT
        called, proven by a resumed streak that a failing gate leaves
        at 1 while disarmed and resets to 0 in the identical run armed.
        This is what makes §A3.7 R2b executable (the filed remedy —
        "re-run to cap under the frozen endpoint law" — had no path in
        the shipped tree: no flag armed the criterion, the loop hard
        breaks at stop_at, and --resume-full refuses a finished run).
    (d) one lever per row: EVERY pair of the three knobs refuses (the
        shipped tree refused only u_cell x u_curriculum), and
        --crit-arm-it refuses where it would be inert."""
    import json, subprocess, tempfile
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tempfile.mkdtemp(prefix="p8_u_ladder_")
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    base = [sys.executable, os.path.join(root, "p7", "train.py"),
            "--model", "bdh", "--mult", "4", "--nh", "4", "--n-embd", "64",
            "--n-layer-bdh", "2", "--batch", "2", "--block", "512",
            "--recipe", "umix", "--device", "cpu", "--no-compile",
            "--gate-n", "8", "--seed", "5", "--outdir", out]
    U_KEYS = ("u_cell", "u_multiprobe", "u_curriculum", "crit_arm_it")

    def run(extra, expect=None):
        r = subprocess.run(base + extra, env=env, capture_output=True,
                           text=True)
        txt = r.stdout + r.stderr
        if expect is None:
            assert r.returncode == 0, txt
        else:
            assert r.returncode != 0 and expect in txt, \
                f"missing refusal {expect!r}:\n{txt[-800:]}"
        return txt

    # ---- (a) the pre-vg3 checkpoint (no U keys in its saved args)
    plain = ["--cap", "10", "--ckpt-every", "5", "--gate-every", "1000"]
    run(plain + ["--tag", "uA"])
    full = os.path.join(out, "full_uA.pt")
    f5 = torch.load(full, map_location="cpu", weights_only=False)
    assert f5["it"] == 5 and all(k in f5["args"] for k in U_KEYS)
    old = dict(f5)
    old["args"] = {k: v for k, v in f5["args"].items() if k not in U_KEYS}
    pre = os.path.join(out, "full_upre.pt")
    torch.save(old, pre)
    for i, knob in enumerate([["--u-cell", "2,1"], ["--u-multiprobe"],
                              ["--u-curriculum", "v1"],
                              ["--crit-arm-it", "5"]]):
        run(plain + knob + ["--tag", f"uP{i}", "--resume-full", pre],
            expect="PREDATES the flag")
    run(plain + ["--tag", "uPok", "--resume-full", pre])   # off: fine
    # ---- (b) flipped knob on a post-vg3 checkpoint: refused, and the
    #          refusal survives --allow-cfg-change
    mp = plain + ["--u-multiprobe"]
    run(mp + ["--tag", "uB"])
    fullB = os.path.join(out, "full_uB.pt")
    run(plain + ["--tag", "uB2", "--resume-full", fullB],
        expect="args.u_multiprobe")
    run(plain + ["--tag", "uB3", "--resume-full", fullB,
                 "--allow-cfg-change"], expect="NOT downgradeable")
    # ...while the hatch still buys a warm extension (cap is not a
    # train-law key — R7 depends on this staying true)
    o = run(mp + ["--tag", "uB4", "--resume-full", fullB, "--cap", "12",
                  "--allow-cfg-change"])
    assert "WARNING --allow-cfg-change" in o and "args.cap" in o
    # ---- (c) the criterion is armed only at/after --crit-arm-it.
    # Both rows are the SAME deterministic run; only the arm point
    # differs. Gates land at it=8 (cadence) and it=11 (cap-1); the
    # resume writes its last full checkpoint at it=9, i.e. after the
    # it=8 gate, so the saved streak reports whether update() ran.
    seen = {}
    for arm, want in ((11, 1), (7, 0)):
        tag = f"uC{arm}"
        o = run(["--cap", "12", "--ckpt-every", "6", "--gate-every", "4",
                 "--crit-arm-it", str(arm), "--tag", tag])
        rows = [json.loads(ln) for ln in o.splitlines()
                if ln.startswith("{")]
        assert rows[0]["criterion"]["arm_it"] == arm
        for g in [r for r in rows if "it" in r]:
            assert g["crit_armed"] == int(g["it"] >= arm), g
            assert g["crit_pass"] == int(all(
                g[k] >= rows[0]["criterion"]["bar"]
                for k in rows[0]["criterion"]["keys"])), g
        fc = torch.load(os.path.join(out, f"full_{tag}.pt"),
                        map_location="cpu", weights_only=False)
        assert fc["it"] == 6, fc["it"]
        fc["consec"] = 1                    # one passing gate already in
        seeded = os.path.join(out, f"full_{tag}_seed.pt")
        torch.save(fc, seeded)
        run(["--cap", "12", "--ckpt-every", "3", "--gate-every", "4",
             "--crit-arm-it", str(arm), "--tag", f"{tag}r",
             "--resume-full", seeded])
        rc = torch.load(os.path.join(out, f"full_{tag}r.pt"),
                        map_location="cpu", weights_only=False)
        assert rc["it"] == 9, rc["it"]
        seen[arm] = rc["consec"]
        assert rc["consec"] == want, \
            (f"--crit-arm-it {arm}: streak {rc['consec']} after a FAILING "
             f"gate at it=8, want {want} (disarmed must not call "
             "Criterion.update; armed must reset)")
    assert seen[11] != seen[7], "vacuous: arming made no difference"
    # a changed arm point on resume is a stopping-rule change: refused
    run(["--cap", "12", "--ckpt-every", "3", "--gate-every", "4",
         "--crit-arm-it", "9", "--tag", "uCx", "--resume-full",
         os.path.join(out, "full_uC11_seed.pt")],
        expect="NOT downgradeable")
    # ---- (d) composition / scope guards (no silently accepted pair)
    for a, b, frag in (
            (["--u-cell", "2,1"], ["--u-curriculum", "v1"], "--u-cell"),
            (["--u-cell", "2,1"], ["--u-multiprobe"], "--u-cell"),
            (["--u-curriculum", "v1"], ["--u-multiprobe"],
             "--u-curriculum")):
        r = subprocess.run(base + a + b + ["--parse-only", "--tag", "uX"],
                           env=env, capture_output=True, text=True)
        assert r.returncode != 0 and "one lever per row" in r.stderr \
            and frag in r.stderr, r.stderr[-400:]
    for bad in (["--crit-arm-it", "0"], ["--crit-arm-it", "48000"]):
        r = subprocess.run(base + bad + ["--parse-only", "--tag", "uX"],
                           env=env, capture_output=True, text=True)
        assert r.returncode != 0 and "out of range" in r.stderr
    r = subprocess.run(
        [sys.executable, os.path.join(root, "p7", "train.py"), "--model",
         "bdh", "--data", "bytes", "--crit-arm-it", "10", "--parse-only",
         "--tag", "uX"], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "no criterion" in r.stderr
    print("U ladder flags OK: pre-vg3 checkpoint refused with each of "
          "the 4 keys / accepted without, flipped knob not downgradeable "
          "by --allow-cfg-change (cap still is), --crit-arm-it disarms "
          f"update (streak {seen[11]} disarmed vs {seen[7]} armed) and "
          "logs crit_armed/crit_pass, 3 pair guards + 3 scope guards")


def test_stage_break_flags():
    """vg4 schedule re-cuts, trainer side (CPU subprocess). The
    schedule-function level is test_tasks.py::test_stage_break_overrides;
    this pins the four properties the RUNS depend on:

    (a) DEFAULTS are the shipped cuts. With neither flag, the ffcur and
        --par-curriculum headers stamp [20000, 28000] / [6000, 18000]
        and the loop realizes the shipped stage at every gate — the
        flags are inert unless passed.
    (b) the override drives the TRAIN LOOP, not just the header: a run
        whose cuts fall inside a 4-step cap walks all three phases, and
        the realized sequence is the re-cut schedule's, not the
        default's (asserted different, so the test cannot pass on a
        flag the loop ignores).
    (c) --resume-full stays stage-exact ACROSS a re-cut boundary with no
        new stream state (the cut pair is config, never checkpointed),
        while a CHANGED cut pair is refused by the real CRITICAL_ARGS
        comparison and is NOT downgradeable by --allow-cfg-change; a
        checkpoint that PREDATES the flags is refused with either of
        them on and still resumes with them off (check_cfg's `k in pa`
        blind spot, closed the same way the U and PAR flags closed it).
    (d) a bad or inert cut pair dies in --parse-only: not strictly
        increasing, not positive, not inside --cap, or attached to a
        run whose schedule it cannot drive."""
    import json, subprocess, tempfile
    from p7.data_tasks import ff_stage_v1, par_stage_v1
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tempfile.mkdtemp(prefix="p8_stage_breaks_")
    env = dict(os.environ, PYTHONPATH=root, OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    base = [sys.executable, os.path.join(root, "p7", "train.py"),
            "--model", "bdh", "--mult", "4", "--nh", "4", "--n-embd", "64",
            "--n-layer-bdh", "2", "--batch", "2", "--block", "512",
            "--device", "cpu", "--no-compile", "--gate-n", "8",
            "--seed", "5", "--outdir", out]

    def run(extra, expect=None):
        r = subprocess.run(base + extra, env=env, capture_output=True,
                           text=True)
        txt = r.stdout + r.stderr
        if expect is None:
            assert r.returncode == 0, txt
        else:
            assert r.returncode != 0 and expect in txt, \
                f"missing refusal {expect!r}:\n{txt[-800:]}"
        return txt

    def rows(txt):
        rs = [json.loads(ln) for ln in txt.splitlines()
              if ln.startswith("{")]
        return rs[0], [r for r in rs if "it" in r]

    # ---- (a) defaults: the shipped cuts, stamped and realized
    ff = ["--recipe", "ffcur", "--cap", "4", "--gate-every", "1"]
    par = ["--data", "par", "--par-curriculum", "--cap", "4",
           "--gate-every", "1"]
    hdr, gates = rows(run(ff + ["--tag", "sbFFdef"]))
    assert hdr["ff_stage"] == {"table": "v1", "start": 1, "endpoint": 3,
                               "breaks": [20000, 28000]}, hdr["ff_stage"]
    ff_def = [g["ff_stage"] for g in gates]
    assert ff_def == [1, 1, 1, 1], ff_def
    hdr, gates = rows(run(par + ["--tag", "sbPARdef"]))
    assert hdr["par_stage"] == {"table": "v1", "start": [2, 5],
                                "endpoint": [0, 16],
                                "breaks": [6000, 18000]}, hdr["par_stage"]
    par_def = [g["par_stage"] for g in gates]
    assert par_def == [[2, 5]] * 4, par_def
    # ---- (b) the override drives the loop. Cuts at 1 and 3 under a
    # 4-step cap put all three phases inside a CPU test.
    hdr, gates = rows(run(ff + ["--ff-stage-breaks", "1", "3",
                                "--tag", "sbFFcut"]))
    assert hdr["ff_stage"]["breaks"] == [1, 3]
    assert hdr["ff_stage"]["endpoint"] == 3
    ff_cut = [g["ff_stage"] for g in gates]
    assert ff_cut == [ff_stage_v1(g["it"], (1, 3)) for g in gates], ff_cut
    assert ff_cut == [1, 2, 2, 3] != ff_def, ff_cut
    hdr, gates = rows(run(par + ["--par-stage-breaks", "1", "3",
                                 "--tag", "sbPARcut"]))
    assert hdr["par_stage"]["breaks"] == [1, 3]
    assert hdr["par_stage"]["endpoint"] == [0, 16]
    par_cut = [g["par_stage"] for g in gates]
    assert par_cut == [list(par_stage_v1(g["it"], 16, (1, 3)))
                       for g in gates], par_cut
    assert par_cut[0] == [2, 5] and par_cut[-1] == [0, 16] \
        and par_cut != par_def, par_cut
    # ---- (c) resume exactness across a re-cut boundary, then the guards
    cur = ["--data", "par", "--par-curriculum", "--par-stage-breaks",
           "4", "8", "--cap", "10", "--ckpt-every", "5",
           "--gate-every", "1000"]
    run(cur + ["--tag", "sbA"])
    full = os.path.join(out, "full_sbA.pt")
    run(cur + ["--tag", "sbB", "--resume-full", full])
    a = torch.load(os.path.join(out, "ckpt_sbA.pt"), map_location="cpu",
                   weights_only=False)
    b = torch.load(os.path.join(out, "ckpt_sbB.pt"), map_location="cpu",
                   weights_only=False)
    f5 = torch.load(full, map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 10 and f5["it"] == 5
    assert set(f5["stream"]) == {"rng"}, \
        "ParStreamer state is no longer rng-only (a re-cut schedule " \
        "must stay a pure function of `it` — no checkpoint-format change)"
    # the resumed segment (it 5..9) crosses the re-cut ramp exit at 8
    assert {par_stage_v1(i, 16, (4, 8)) for i in range(5, 10)} > {(0, 16)}
    dmax = max((a["model"][k].float() - b["model"][k].float())
               .abs().max().item() for k in a["model"])
    dmov = max((a["model"][k].float() - f5["model"][k].float())
               .abs().max().item() for k in a["model"])
    assert dmov > 1e-6, "vacuous: no training after the full save"
    assert dmax <= 1e-6, "re-cut resume diverged across the stage boundary"
    # a CHANGED cut pair on resume: refused, and not downgradeable
    moved = ["--data", "par", "--par-curriculum", "--par-stage-breaks",
             "4", "9", "--cap", "10", "--ckpt-every", "5",
             "--gate-every", "1000"]
    run(moved + ["--tag", "sbC", "--resume-full", full],
        expect="args.par_stage_breaks")
    run(moved + ["--tag", "sbC2", "--resume-full", full,
                 "--allow-cfg-change"], expect="NOT downgradeable")
    # dropping the flag entirely is the same change, and is caught too
    run(["--data", "par", "--par-curriculum", "--cap", "10",
         "--ckpt-every", "5", "--gate-every", "1000", "--tag", "sbC3",
         "--resume-full", full], expect="args.par_stage_breaks")
    # ...while the hatch still buys a warm extension at the same cuts
    o = run(cur + ["--tag", "sbC4", "--resume-full", full, "--cap", "12",
                   "--allow-cfg-change"])
    assert "WARNING --allow-cfg-change" in o and "args.cap" in o
    # a checkpoint that PREDATES both flags: refused with either on
    B_KEYS = ("ff_stage_breaks", "par_stage_breaks")
    assert all(k in f5["args"] for k in B_KEYS)
    old = dict(f5)
    old["args"] = {k: v for k, v in f5["args"].items() if k not in B_KEYS}
    pre = os.path.join(out, "full_sbpre.pt")
    torch.save(old, pre)
    run(cur + ["--tag", "sbD", "--resume-full", pre],
        expect="PREDATES the flag")
    run(["--data", "par", "--par-curriculum", "--cap", "10",
         "--ckpt-every", "5", "--gate-every", "1000", "--tag", "sbDok",
         "--resume-full", pre])                        # off: fine
    ffrun = ["--recipe", "ffcur", "--cap", "10", "--ckpt-every", "5",
             "--gate-every", "1000"]
    run(ffrun + ["--tag", "sbE"])
    fe = torch.load(os.path.join(out, "full_sbE.pt"), map_location="cpu",
                    weights_only=False)
    fe["args"] = {k: v for k, v in fe["args"].items() if k not in B_KEYS}
    preff = os.path.join(out, "full_sbffpre.pt")
    torch.save(fe, preff)
    run(ffrun + ["--ff-stage-breaks", "4", "8", "--tag", "sbF",
                 "--resume-full", preff], expect="PREDATES the flag")
    run(ffrun + ["--tag", "sbFok", "--resume-full", preff])
    # ---- (d) validation + scope guards, all before disk/GPU
    def refuse(extra, frag):
        r = subprocess.run(base + extra + ["--parse-only", "--tag", "sbX"],
                           env=env, capture_output=True, text=True)
        assert r.returncode != 0 and frag in (r.stderr + r.stdout), \
            f"missing refusal {frag!r}:\n{(r.stderr + r.stdout)[-400:]}"
    for bad in (["100", "100"], ["100", "50"], ["0", "100"],
                ["-4", "100"], ["100", "48000"]):
        refuse(["--recipe", "ffcur", "--ff-stage-breaks"] + bad,
               "want 0 < S1 < S2 < --cap")
    refuse(["--data", "par", "--par-curriculum", "--par-stage-breaks",
            "100", "60000"], "want 0 < S1 < S2 < --cap")
    refuse(["--ff-stage-breaks", "1", "2"], "requires --recipe ffcur")
    refuse(["--recipe", "ffmix", "--ff-stage-breaks", "1", "2"],
           "requires --recipe ffcur")
    refuse(["--data", "par", "--par-stage-breaks", "1", "2"],
           "requires --par-curriculum")
    # a one-value cut pair never reaches the guards: argparse's own
    # arity/type check kills it (it tries to read the next flag as int)
    refuse(["--recipe", "ffcur", "--ff-stage-breaks", "100"],
           "argument --ff-stage-breaks")
    print("stage-break flags OK: defaults stamp+realize the shipped cuts "
          f"({ff_def[0]} / {par_def[0]}), re-cut runs walk "
          f"{ff_cut} and {par_cut} through the LOOP, resume exact across "
          f"a re-cut boundary (diff {dmax:.1e}, moved {dmov:.1e}) with "
          "rng-only stream state, changed cuts refused and not "
          "downgradeable (cap still is), pre-flag checkpoints refused "
          "with either flag / accepted without, 9 validation+scope "
          "guards")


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
    test_erase_flags()
    test_gated_fast_vs_stateful()
    test_gated_identity()
    test_gated_chunk_invariance()
    test_gated_fp64_reference()
    test_gated_denom_ordering()
    test_gated_decay_ledger()
    test_gated_grad_ckpt()
    test_gated_compile()
    test_gated_rebase_observable()
    test_gated_flags()
    test_full_resume()
    test_par_arm_flags()
    test_u_ladder_flags()
    test_stage_break_flags()
    print("ALL HARNESS TESTS PASS")
