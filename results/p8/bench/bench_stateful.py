"""Session F: candidate 9 — battery-style episode forward (B=1, ctx~300 tok,
6 delta levels) three ways: per-token recurrence, chunked WY C=128
state-carry, compiled chunked. Plus per-token vs chunked equivalence."""
import sys, math, time, statistics
import torch, torch.nn.functional as F
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from p7.data import V
from p7.modeling import BDH, BDHConfig, rope_cs
import torch._dynamo as dyn
dyn.config.cache_size_limit = 64

torch.manual_seed(0)
B, T, D, nh = 1, 304, 256, 8
cfg = BDHConfig(n_layer=6, n_embd=D, n_head=nh,
                mlp_internal_dim_multiplier=32, vocab_size=V.size)
m = BDH(cfg).cuda().eval()
N = m.N
gate = torch.nn.Parameter(torch.zeros(nh, D, device="cuda").normal_(std=0.02))
idx = torch.randint(2, V.size, (B, T), device="cuda")
r = (torch.arange(0, T, device="cuda").view(1, 1, -1, 1).to(m.freqs.dtype)
     * m.freqs)
ph = (r % 1) * (2 * math.pi)
cos, sin = torch.cos(ph), torch.sin(ph)
C = 128


def delta_pre(x_seq):
    xs = F.relu(torch.einsum("btd,hdn->bhtn", x_seq, m.encoder))
    K = rope_cs(cos, sin, xs)
    K = K / (K.float().norm(dim=-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(torch.einsum("btd,hd->bht", x_seq, gate))
    Vv = x_seq.unsqueeze(1).expand(-1, nh, -1, -1)
    Vv = torch.cat([Vv, torch.ones_like(Vv[..., :1])], dim=-1)
    return xs, K.float(), beta.float(), Vv.float()


def post(o, x_seq, xs):
    out = o[..., :D] / (o[..., D:] + cfg.eps)
    yk = m.ln(out.to(x_seq.dtype))
    ys = F.relu(yk @ m.encoder_v)
    xy = xs * ys
    y = m.ln(xy.transpose(1, 2).reshape(B, 1, T, nh * N) @ m.decoder)
    return m.ln(x_seq + y.squeeze(1))


def level_tok(x_seq):
    """Per-token delta recurrence (the naive stateful twin)."""
    xs, K, beta, Vv = delta_pre(x_seq)
    S = torch.zeros(B, nh, N, D + 1, device="cuda", dtype=torch.float32)
    outs = []
    for t in range(T):
        k = K[:, :, t]                             # (B,nh,N)
        outs.append(torch.einsum("bhn,bhnd->bhd", k, S))
        err = Vv[:, :, t] - torch.einsum("bhn,bhnd->bhd", k, S)
        S = S + beta[:, :, t].unsqueeze(-1).unsqueeze(-1) \
            * (k.unsqueeze(-1) * err.unsqueeze(-2))
    return post(torch.stack(outs, 2), x_seq, xs)


def level_chunk(x_seq):
    """Chunked WY state-carrying kernel (attend-shaped)."""
    xs, K, beta, Vv = delta_pre(x_seq)
    S = torch.zeros(B, nh, N, D + 1, device="cuda", dtype=torch.float32)
    outs = []
    for i in range(0, T, C):
        k = K[:, :, i:i + C]
        v = Vv[:, :, i:i + C]
        b = beta[:, :, i:i + C]
        L = k.shape[2]
        eye = torch.eye(L, device="cuda")
        KK = torch.matmul(k, k.transpose(-1, -2))
        A = torch.tril(b.unsqueeze(-1) * KK, -1)
        Tm = torch.linalg.solve_triangular(eye + A, torch.diag_embed(b),
                                           upper=False)
        U = torch.matmul(Tm, v)
        kS = torch.matmul(k, S)
        Ue = U - torch.matmul(Tm, kS)
        outs.append(kS + torch.matmul(torch.tril(KK, -1), Ue))
        S = S + torch.matmul(k.transpose(-1, -2), Ue)
    return post(torch.cat(outs, 2), x_seq, xs)


@torch.no_grad()
def fwd(level_fn):
    x = m.ln(m.embed(idx))
    for _ in range(6):
        x = level_fn(x)
    return m.lm_head(x)


def run(fn, label, warm=2, iters=10, reps=3):
    with torch.no_grad():
        for _ in range(warm):
            fwd(fn)
        times = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(iters):
                fwd(fn)
            torch.cuda.synchronize()
            times.append((time.time() - t) / iters)
    dt = statistics.median(times)
    print(f"{label:40s} {dt*1000:8.1f} ms/episode-forward", flush=True)
    return dt


with torch.no_grad():
    a = fwd(level_tok)
    b_ = fwd(level_chunk)
    print(f"per-token vs chunked WY: max|logits diff| = "
          f"{(a - b_).abs().max().item():.3e}", flush=True)

d_tok = run(level_tok, "per-token recurrence (naive twin)", iters=3)
d_ch = run(level_chunk, "chunked C=128 state-carry (eager)")
lc = torch.compile(level_chunk)
d_cc = run(lc, "chunked C=128 state-carry (COMPILED)")
print(f"per-token / chunked-eager = {d_tok/d_ch:.1f}x; "
      f"per-token / chunked-compiled = {d_tok/d_cc:.1f}x", flush=True)
