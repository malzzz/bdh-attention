"""Session D: candidate 10 — ropegpt control: eager hand-rolled vs compiled
hand-rolled vs SDPA-patched compiled (+ hoisted RoPE buffers)."""
import sys, time, statistics
import torch, torch.nn.functional as F
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention/review")
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from gpt_rope import RoPEGPT, RoPEGPTConfig, Attn, build_rope, apply_rope
import torch._dynamo as dyn
dyn.config.cache_size_limit = 64

torch.manual_seed(0)
B, T = 16, 512
cfg = RoPEGPTConfig(n_layer=10, n_embd=512, n_head=8, block_size=512,
                    vocab_size=705)
model = RoPEGPT(cfg).cuda()
idx = torch.randint(0, cfg.vocab_size, (B, T), device="cuda")
hs = cfg.n_embd // cfg.n_head
COS, SIN = build_rope(hs, cfg.block_size, cfg.theta, "cuda", torch.float32)

orig_forward = Attn.forward


def sdpa_forward(self, x):
    Bq, Tq, Cq = x.size()
    q, k, v = self.qkv(x).split(self.n_embd, dim=2)
    q = q.view(Bq, Tq, self.n_head, hs).transpose(1, 2)
    k = k.view(Bq, Tq, self.n_head, hs).transpose(1, 2)
    v = v.view(Bq, Tq, self.n_head, hs).transpose(1, 2)
    cos, sin = COS[:Tq].to(q.dtype), SIN[:Tq].to(q.dtype)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    if self.window is None:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        i = torch.arange(Tq, device=x.device)
        mask = (i.unsqueeze(1) >= i.unsqueeze(0)) & \
               ((i.unsqueeze(1) - i.unsqueeze(0)) <= self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return self.proj(y.transpose(1, 2).contiguous().view(Bq, Tq, Cq))


def run(fn_model, label, warm=3, steps=30, reps=3):
    torch.cuda.empty_cache()

    def step():
        model.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = fn_model(idx)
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
    print(f"{label:40s} {dt*1000:8.1f} ms/step (reps "
          f"{[f'{x*1000:.1f}' for x in times]})  peak {pk:5.2f} GB",
          flush=True)
    return dt, pk


# equivalence: fp32 forward, hand-rolled vs SDPA
with torch.no_grad():
    la, _ = model(idx)
    Attn.forward = sdpa_forward
    lb, _ = model(idx)
    Attn.forward = orig_forward
    print(f"hand-rolled vs SDPA: max|logits diff| fp32 = "
          f"{(la - lb).abs().max().item():.3e}", flush=True)
    del la, lb
torch.cuda.empty_cache()

r_a = run(model, "(a) eager hand-rolled")
comp_hand = torch.compile(model)
r_b = run(comp_hand, "(b) COMPILED hand-rolled")
dyn.reset()
Attn.forward = sdpa_forward
comp_sdpa = torch.compile(model)
r_c = run(comp_sdpa, "(c) SDPA + hoisted RoPE, COMPILED")
print(f"(b)/(c) = {r_b[0]/r_c[0]:.2f}x, (a)/(c) = {r_a[0]/r_c[0]:.2f}x; "
      f"peak {r_a[1]:.2f} / {r_b[1]:.2f} / {r_c[1]:.2f} GB", flush=True)
