"""Session B: candidates 2, 5, 6 — delta-level A/Bs.
- compiled baseline _level_fast (in-session re-measure)
- compiled delta C=128 original (in-session delta baseline)
- cand 5: T20 reassociation (reuse KK and kS, never form W) + fp32 equivalence
- cand 2: per-level checkpoint around the (compiled) delta level
- cand 6: chunk-body checkpointing inside the level
"""
import sys, math, time, statistics
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from p7.data import V
from p7.modeling import BDH, BDHConfig, rope_cs
import torch._dynamo as dyn
dyn.config.cache_size_limit = 64

torch.manual_seed(0)
B, T, D, nh, mult = 16, 512, 256, 8, 32
cfg = BDHConfig(n_layer=6, n_embd=D, n_head=nh,
                mlp_internal_dim_multiplier=mult, vocab_size=V.size)
m = BDH(cfg).cuda()
N = m.N
gate = torch.nn.Parameter(torch.zeros(nh, D, device="cuda").normal_(std=0.02))
idx = torch.randint(2, V.size, (B, T), device="cuda")
r = (torch.arange(0, T, device="cuda").view(1, 1, -1, 1).to(m.freqs.dtype)
     * m.freqs)
ph = (r % 1) * (2 * math.pi)
cos, sin = torch.cos(ph), torch.sin(ph)
mask = ~torch.tril(torch.ones(T, T, device="cuda", dtype=torch.bool),
                   diagonal=-1)
C = 128
NT = T // C
eye = torch.eye(C, device="cuda")


def delta_pre(x_seq):
    xs = F.relu(torch.einsum("btd,hdn->bhtn", x_seq, m.encoder))
    K = rope_cs(cos, sin, xs)
    K = K / (K.float().norm(dim=-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(torch.einsum("btd,hd->bht", x_seq, gate))
    Vv = x_seq.unsqueeze(1).expand(-1, nh, -1, -1)
    Vv = torch.cat([Vv, torch.ones_like(Vv[..., :1])], dim=-1)
    return xs, K, beta, Vv


def chunk_orig(k, v, b, S):
    A = torch.tril(torch.matmul(b.unsqueeze(-1) * k, k.transpose(-1, -2)), -1)
    Tm = torch.linalg.solve_triangular(eye + A, torch.diag_embed(b),
                                       upper=False)
    W = torch.matmul(Tm, k)
    U = torch.matmul(Tm, v)
    Ue = U - torch.matmul(W, S)
    o = torch.matmul(k, S) + torch.matmul(
        torch.tril(torch.matmul(k, k.transpose(-1, -2)), -1), Ue)
    S = S + torch.matmul(k.transpose(-1, -2), Ue)
    return o, S


def chunk_v2(k, v, b, S):
    KK = torch.matmul(k, k.transpose(-1, -2))
    A = torch.tril(b.unsqueeze(-1) * KK, -1)
    Tm = torch.linalg.solve_triangular(eye + A, torch.diag_embed(b),
                                       upper=False)
    U = torch.matmul(Tm, v)
    kS = torch.matmul(k, S)
    Ue = U - torch.matmul(Tm, kS)
    o = kS + torch.matmul(torch.tril(KK, -1), Ue)
    S = S + torch.matmul(k.transpose(-1, -2), Ue)
    return o, S


def level_delta(x_seq, body=chunk_orig, ckpt_chunk=False):
    Bq = x_seq.shape[0]
    xs, K, beta, Vv = delta_pre(x_seq)
    S = torch.zeros(Bq, nh, N, D + 1, device=x_seq.device,
                    dtype=torch.float32)
    outs = []
    for i in range(NT):
        k = K[:, :, i * C:(i + 1) * C, :].float()
        v = Vv[:, :, i * C:(i + 1) * C, :].float()
        b = beta[:, :, i * C:(i + 1) * C].float()
        if ckpt_chunk:
            o, S = checkpoint(body, k, v, b, S, use_reentrant=False)
        else:
            o, S = body(k, v, b, S)
        outs.append(o)
    o = torch.cat(outs, 2)
    out = o[..., :D] / (o[..., D:] + cfg.eps)
    yk = m.ln(out.to(x_seq.dtype))
    ys = F.relu(yk @ m.encoder_v)
    xy = xs * ys
    y = m.ln(xy.transpose(1, 2).reshape(Bq, 1, T, nh * N) @ m.decoder)
    return m.ln(x_seq + y.squeeze(1))


def run(fn, label, L=6, ckpt_level=False, warm=3, steps=30, reps=3):
    torch.cuda.empty_cache()

    def step():
        m.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = m.ln(m.embed(idx))
            for _ in range(L):
                if ckpt_level:
                    x = checkpoint(fn, x, use_reentrant=False)
                else:
                    x = fn(x)
            loss = m.lm_head(x).float().pow(2).mean()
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


# ---- equivalence: cand 5 vs orig, eager fp32, no grad ----
with torch.no_grad():
    x0 = m.ln(m.embed(idx)).float()
    a = level_delta(x0, body=chunk_orig)
    b_ = level_delta(x0, body=chunk_v2)
    print(f"cand5 equivalence: max|level_out diff| fp32 = "
          f"{(a - b_).abs().max().item():.3e}", flush=True)
    del a, b_, x0
torch.cuda.empty_cache()

base_c = torch.compile(lambda x: m._level_fast(x, cos, sin, mask))
d_orig_c = torch.compile(lambda x: level_delta(x, chunk_orig))
d_v2_c = torch.compile(lambda x: level_delta(x, chunk_v2))

t0 = time.time()
r_base = run(base_c, "COMPILED baseline _level_fast")
r_orig = run(d_orig_c, "COMPILED delta C=128 orig")
r_v2 = run(d_v2_c, "COMPILED delta C=128 T20-reassoc (cand5)")
print(f"  cand5 vs orig: {r_orig[0]/r_v2[0]:.3f}x speedup, "
      f"peak {r_orig[1]:.2f} -> {r_v2[1]:.2f} GB", flush=True)

# cand 2: per-level checkpoint around compiled delta level (orig body)
r_lvl = run(d_orig_c, "delta C=128 orig + PER-LEVEL ckpt (cand2)",
            ckpt_level=True)
print(f"  cand2 vs orig: {r_lvl[0]/r_orig[0]:.2f}x time, "
      f"peak {r_orig[1]:.2f} -> {r_lvl[1]:.2f} GB", flush=True)

# cand 6: chunk-body checkpoint, full compile; fallback eager if compile fails
try:
    d_ck_c = torch.compile(lambda x: level_delta(x, chunk_orig,
                                                 ckpt_chunk=True))
    r_ck = run(d_ck_c, "delta C=128 orig + CHUNK-BODY ckpt (cand6)")
except Exception as e:
    print(f"compiled chunk-ckpt failed ({str(e)[:120]}); eager fallback",
          flush=True)
    r_ck = run(lambda x: level_delta(x, chunk_orig, ckpt_chunk=True),
               "delta C=128 chunk-ckpt EAGER (cand6 fallback)")
print(f"  cand6 vs orig: {r_ck[0]/r_orig[0]:.2f}x time, "
      f"peak {r_orig[1]:.2f} -> {r_ck[1]:.2f} GB", flush=True)
print(f"total wall {time.time()-t0:.0f}s", flush=True)
