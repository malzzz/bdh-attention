"""Session C: candidate 7 — B3 diagonal gated-decay fold (GLA q~/k~ rebase),
chunked C=128, fp32 logsigmoid+cumsum+rebase, bf16 factors.
Compiled A/B vs _level_fast + fp32-fold vs fp64-sequential equivalence
at gamma ~0.9 and ~0.7.
"""
import sys, math, time, statistics
import torch, torch.nn.functional as F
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
gate_u = torch.nn.Parameter(
    torch.zeros(nh, D, N, device="cuda").normal_(std=0.02))
idx = torch.randint(2, V.size, (B, T), device="cuda")
r = (torch.arange(0, T, device="cuda").view(1, 1, -1, 1).to(m.freqs.dtype)
     * m.freqs)
ph = (r % 1) * (2 * math.pi)
cos, sin = torch.cos(ph), torch.sin(ph)
mask = ~torch.tril(torch.ones(T, T, device="cuda", dtype=torch.bool),
                   diagonal=-1)
C = 128


def level_gla(x_seq, bias=2.2):
    Bq, Tq = x_seq.shape[0], x_seq.shape[1]
    xs = F.relu(torch.einsum("btd,hdn->bhtn", x_seq, m.encoder))
    QR = rope_cs(cos[:, :, :Tq], sin[:, :, :Tq], xs)
    with torch.autocast("cuda", enabled=False):
        lg = F.logsigmoid(
            torch.einsum("btd,hdn->bhtn", x_seq.float(), gate_u) + bias)
        c = lg.cumsum(2)                       # fp32 (B,nh,T,N)
    Vv = x_seq.unsqueeze(1).expand(-1, nh, -1, -1)
    Vv = torch.cat([Vv, torch.ones_like(Vv[..., :1])], dim=-1)
    S = torch.zeros(Bq, nh, N, D + 1, device=x_seq.device,
                    dtype=torch.float32)
    outs = []
    base = torch.zeros_like(c[:, :, :1])   # c of previous chunk's last token
    for i in range(0, Tq, C):
        cb = c[:, :, i:i + C]
        QRc = QR[:, :, i:i + C]
        v = Vv[:, :, i:i + C]
        qt = QRc * (cb - base).exp().to(QRc.dtype)          # q~ bf16
        kt = QRc * (base - cb).exp().to(QRc.dtype)          # k~ bf16
        scores = torch.tril(torch.matmul(qt, kt.transpose(-1, -2)), -1)
        o = torch.matmul(qt, S.to(qt.dtype)) + torch.matmul(scores, v)
        outs.append(o)
        decay_row = (cb[:, :, -1:] - base).exp().transpose(-1, -2)  # (B,nh,N,1) fp32
        S = decay_row * (S + torch.matmul(kt.transpose(-1, -2), v).float())
        base = cb[:, :, -1:]
    o = torch.cat(outs, 2)
    out = o[..., :D] / (o[..., D:] + cfg.eps)   # denom on decayed scores
    yk = m.ln(out.to(x_seq.dtype))
    ys = F.relu(yk @ m.encoder_v)
    xy = xs * ys
    y = m.ln(xy.transpose(1, 2).reshape(Bq, 1, Tq, nh * N) @ m.decoder)
    return m.ln(x_seq + y.squeeze(1))


@torch.no_grad()
def gla_seq_fp64(x_seq, bias):
    """Token-sequential fp64 reference: decay -> strict read -> write."""
    Bq, Tq = x_seq.shape[0], x_seq.shape[1]
    x64 = x_seq.double()
    xs = F.relu(torch.einsum("btd,hdn->bhtn", x64, m.encoder.double()))
    QR = rope_cs(cos[:, :, :Tq].double(), sin[:, :, :Tq].double(), xs)
    gam = torch.sigmoid(
        torch.einsum("btd,hdn->bhtn", x64, gate_u.double()) + bias)
    Vv = x64.unsqueeze(1).expand(-1, nh, -1, -1)
    Vv = torch.cat([Vv, torch.ones_like(Vv[..., :1])], dim=-1)
    S = torch.zeros(Bq, nh, N, D + 1, device=x_seq.device,
                    dtype=torch.float64)
    outs = []
    for t in range(Tq):
        S = gam[:, :, t].unsqueeze(-1) * S
        outs.append(torch.einsum("bhn,bhnd->bhd", QR[:, :, t], S))
        S = S + QR[:, :, t].unsqueeze(-1) * Vv[:, :, t].unsqueeze(-2)
    o = torch.stack(outs, 2)
    out = o[..., :D] / (o[..., D:] + cfg.eps)
    yk = m.ln(out)
    ys = F.relu(yk @ m.encoder_v.double())
    xy = xs * ys
    y = m.ln(xy.transpose(1, 2).reshape(Bq, 1, Tq, nh * N)
             @ m.decoder.double())
    return m.ln(x64 + y.squeeze(1))


def run(fn, label, L=6, warm=3, steps=30, reps=3):
    torch.cuda.empty_cache()

    def step():
        m.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = m.ln(m.embed(idx))
            for _ in range(L):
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


# equivalence first (small B, no autocast: fp32 fold vs fp64 sequential)
with torch.no_grad():
    xe = m.ln(m.embed(idx[:2])).float()
    for g, bias in [(0.9, math.log(0.9 / 0.1)), (0.7, math.log(0.7 / 0.3))]:
        a = level_gla(xe, bias=bias)          # no autocast ctx -> fp32 path
        b_ = gla_seq_fp64(xe, bias=bias)
        print(f"gamma~{g}: max|fp32-fold - fp64-seq| = "
              f"{(a - b_.float()).abs().max().item():.3e}", flush=True)
    del a, b_, xe
torch.cuda.empty_cache()

base_c = torch.compile(lambda x: m._level_fast(x, cos, sin, mask))
gla_c = torch.compile(lambda x: level_gla(x))
r_base = run(base_c, "COMPILED baseline _level_fast")
r_gla = run(gla_c, "COMPILED GLA diag-decay C=128 (cand7)")
print(f"  cand7: {r_gla[0]/r_base[0]:.2f}x baseline time, "
      f"peak {r_base[1]:.2f} -> {r_gla[1]:.2f} GB", flush=True)
