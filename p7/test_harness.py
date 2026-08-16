"""P7 instrument validation, run before any training (repo method:
instrument validation before interpretation)."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from p7.data import V, EOS, make_episode, eval_episodes, held_out, Streamer
from p7.modeling import BDH, BDHConfig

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
    print("full resume OK (exact continuation, cfg assert, alias warns, "
          "tag-reuse guard, finished-run refusal)")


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
    test_full_resume()
    print("ALL HARNESS TESTS PASS")
