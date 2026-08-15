"""P7 instrument validation, run before any training (repo method:
instrument validation before interpretation)."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from p7.data import V, make_episode, eval_episodes, held_out, Streamer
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

if __name__ == "__main__":
    test_data()
    test_identity("denom", True)
    test_identity("raw", True)
    test_identity("denom", False)
    test_depth_override()
    test_grad_ckpt()
    print("ALL HARNESS TESTS PASS")
