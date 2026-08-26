"""SDPA landing bench (P8_DESIGN §A1 item 3): compiled hand-rolled (old,
patched back in as reference) vs compiled SDPA+hoisted-RoPE (new, shipped in
review/gpt_rope.py) at the P7 shape and an 8Z-ish shape; windowed branch
timed per perf_review §5 'Do before 8Z' item 2. bf16 autocast fwd+bwd, 30
steps x 3 reps, median."""
import sys, time, statistics
import torch, torch.nn.functional as F
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention/review")
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from gpt_rope import RoPEGPT, RoPEGPTConfig, Attn, build_rope, apply_rope
import torch._dynamo as dyn
dyn.config.cache_size_limit = 64

sdpa_forward = Attn.forward


def old_forward(self, x, cos, sin):
    """Pre-SDPA Attn.forward (per-layer rope build, masked_fill, softmax);
    cos/sin ignored as the old path rebuilt them per layer."""
    B, T, C = x.size()
    q, k, v = self.qkv(x).split(self.n_embd, dim=2)
    hs = C // self.n_head
    q = q.view(B, T, self.n_head, hs).transpose(1, 2)
    k = k.view(B, T, self.n_head, hs).transpose(1, 2)
    v = v.view(B, T, self.n_head, hs).transpose(1, 2)
    c, s = build_rope(hs, T, 10000.0, x.device, q.dtype)
    q, k = apply_rope(q, c, s), apply_rope(k, c, s)
    att = (q @ k.transpose(-2, -1)) / (hs ** 0.5)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
    if self.window is not None:
        idx = torch.arange(T, device=x.device)
        mask = mask & ((idx.unsqueeze(1) - idx.unsqueeze(0)) <= self.window)
    att = att.masked_fill(~mask, float('-inf'))
    y = F.softmax(att, dim=-1) @ v
    return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


def run(model, idx, label, warm=3, steps=30, reps=3):
    torch.cuda.empty_cache()

    def step():
        model.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(idx)
            loss = logits.float().pow(2).mean()
        loss.backward()

    for _ in range(warm):
        step()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
        times.append((time.time() - t) / steps)
    dt = statistics.median(times)
    pk = torch.cuda.max_memory_allocated() / 1e9
    print(f"{label:44s} {dt*1000:8.1f} ms/step (reps "
          f"{[f'{x*1000:.1f}' for x in times]})  peak {pk:5.2f} GB",
          flush=True)
    return dt, pk


def shape(tag, n_layer, n_embd, vocab, B=16, T=512, window=None):
    torch.manual_seed(0)
    cfg = RoPEGPTConfig(n_layer=n_layer, n_embd=n_embd, n_head=8,
                        block_size=T + 1, vocab_size=vocab, window=window)
    model = RoPEGPT(cfg).cuda()
    idx = torch.randint(0, vocab, (B, T), device="cuda")
    with torch.no_grad():
        lb, _ = model(idx)
        Attn.forward = old_forward
        la, _ = model(idx)
        Attn.forward = sdpa_forward
        print(f"[{tag}] fp32 equivalence old-vs-new: max|dlogit| = "
              f"{(la - lb).abs().max().item():.3e}", flush=True)
        del la, lb
    Attn.forward = old_forward
    dyn.reset()
    r_old = run(torch.compile(model), idx,
                f"[{tag}] COMPILED hand-rolled (old)")
    Attn.forward = sdpa_forward
    dyn.reset()
    r_new = run(torch.compile(model), idx, f"[{tag}] COMPILED SDPA (new)")
    print(f"[{tag}] old/new = {r_old[0]/r_new[0]:.2f}x, peak "
          f"{r_old[1]:.2f} -> {r_new[1]:.2f} GB "
          f"({(1 - r_new[1]/r_old[1])*100:.0f}% less)\n", flush=True)


print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}",
      flush=True)
shape("P7   B=16 T=512 D=256 L=12 V=573", 12, 256, 573)
shape("8Z   B=16 T=512 D=512 L=10 V=256", 10, 512, 256)
shape("P7w64 window=64 (SDPA attn_mask)", 12, 256, 573, window=64)
