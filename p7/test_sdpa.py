"""SDPA landing parity (P8_DESIGN §A1; perf_review §3 flag 5, §5 item 2).

The ropegpt control's hand-rolled masked_fill attention was replaced by
F.scaled_dot_product_attention (one implementation phase-wide, old path
removed). The old implementation is preserved here, verbatim math, as the
reference; parity is asserted at 1e-4 fp32 (review measured 1.91e-6) on
random inputs, on real held-out episodes with a trained P7 checkpoint
(which also proves state-dict compatibility across the
Sequential->ModuleList change), and on the windowed branch.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
from p7.data import V, eval_episodes
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "review"))
from gpt_rope import RoPEGPT, RoPEGPTConfig, build_rope, apply_rope

DEV = "cuda"
CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "results/p7/ckpt_ropegpt_f3_s0.pt")


def ref_attn(attn, x, theta):
    """Pre-SDPA gpt_rope.Attn.forward, verbatim math (per-layer rope build,
    masked_fill, explicit softmax)."""
    B, T, C = x.size()
    q, k, v = attn.qkv(x).split(attn.n_embd, dim=2)
    hs = C // attn.n_head
    q = q.view(B, T, attn.n_head, hs).transpose(1, 2)
    k = k.view(B, T, attn.n_head, hs).transpose(1, 2)
    v = v.view(B, T, attn.n_head, hs).transpose(1, 2)
    cos, sin = build_rope(hs, T, theta, x.device, q.dtype)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    att = (q @ k.transpose(-2, -1)) / (hs ** 0.5)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
    if attn.window is not None:
        idx = torch.arange(T, device=x.device)
        mask = mask & ((idx.unsqueeze(1) - idx.unsqueeze(0)) <= attn.window)
    att = att.masked_fill(~mask, float('-inf'))
    y = F.softmax(att, dim=-1) @ v
    return attn.proj(y.transpose(1, 2).contiguous().view(B, T, C))


@torch.no_grad()
def ref_logits(model, idx):
    """Full model with reference attention (pre-SDPA Block/RoPEGPT forward)."""
    x = model.wte(idx)
    for blk in model.blocks:
        x = x + ref_attn(blk.attn, blk.ln1(x), model.config.theta)
        x = x + blk.mlp(blk.ln2(x))
    return model.head(model.lnf(x))


def compare(model, idx, label, tol=1e-4):
    with torch.no_grad():
        new = model(idx)[0].float()
    old = ref_logits(model, idx).float()
    d = (new - old).abs().max().item()
    rel = d / old.abs().max().item()
    print(f"{label}: max|dlogit|={d:.3e} rel={rel:.3e}")
    assert d < tol, f"SDPA parity FAILED ({label})"
    return new, old, d


def test_random(window=None, n_layer=12, n_embd=256, vocab=573, B=8, T=512):
    torch.manual_seed(0)
    cfg = RoPEGPTConfig(n_layer=n_layer, n_embd=n_embd, n_head=8,
                        block_size=T + 1, vocab_size=vocab, window=window)
    m = RoPEGPT(cfg).to(DEV).eval()
    idx = torch.randint(0, vocab, (B, T), device=DEV)
    compare(m, idx, f"random D={n_embd} L={n_layer} V={vocab} T={T} "
                    f"window={window}")


def test_real_episodes():
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = RoPEGPT(RoPEGPTConfig(**sd["cfg"]))
    m.load_state_dict(sd["model"])   # ModuleList keys == old Sequential keys
    m = m.to(DEV).eval()
    eps = eval_episodes(781, 4, 64, pool="heldout")
    seqs = [V.enc(ep["ctx"] + ep["probe"]) for ep in eps]
    golds = [V.stoi[ep["answer"]] for ep in eps]
    L = max(len(s) for s in seqs)
    x = torch.zeros((len(seqs), L), device=DEV, dtype=torch.long)
    for j, s in enumerate(seqs):
        x[j, :len(s)] = torch.tensor(s, device=DEV)
    new, old, _ = compare(m, x, "real episodes K=4 n=64 (trained ckpt, "
                                "right-padded as clean_gate)")
    flips = sum(int(new[j, len(s) - 1].argmax()) != int(old[j, len(s) - 1]
                .argmax()) for j, s in enumerate(seqs))
    em = sum(int(new[j, len(s) - 1].argmax()) == golds[j]
             for j, s in enumerate(seqs)) / len(seqs)
    print(f"argmax flips old-vs-new at answer position: {flips}/64; "
          f"EM(new)={em:.3f}")
    assert flips == 0


if __name__ == "__main__":
    test_random()                                   # P7 shape
    test_random(n_layer=10, n_embd=512, vocab=256)  # 8Z-ish shape
    test_random(window=64, T=256)                   # windowed branch
    test_real_episodes()
    print("ALL SDPA PARITY TESTS PASS")
