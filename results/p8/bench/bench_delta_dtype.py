"""D1: delta dtype-policy bench (perf_review §5 bench-first queue item 1).

Decides the B1 lane's planning constant (P8_DESIGN §9 as amended by §A1).
Same-session baselines, 30 steps x 3 reps, C=128, B=16 T=512 mult-32 L=6
(the bench_delta_v2.py protocol; post-upgrade anchors 46.4 / 118.7 / 92.1 ms,
results/p8/bench/rebaseline_post_upgrade.txt).

Timed variants (all compiled):
  0. baseline _level_fast                       (anchor)
  a. delta orig, all-bf16-autocast              (anchor; current planning form)
  -  delta T20 reassoc, all-bf16-autocast       (anchor)
  -  delta orig + dtype policy                  (policy attribution rung)
  b. delta T20 + dtype policy                   (predicted 55-75 ms)
  -  delta T20 all-bf16 incl. S                 (ceiling rung; S accumulator cost)
  c. delta T20 + dtype policy + per-level ckpt  (production candidate)

Dtype policy = bf16 matmuls, fp32 triangular solve, fp32 S-chunk accumulator
(S read is downcast to bf16 per chunk-matmul; the write-back accumulates fp32).
The "autocast" lanes keep bench_delta_v2's code verbatim: under autocast the
solve already runs fp32 (fp32 operand promotion) and S stays fp32 by type
promotion — the policy lanes differ by explicit bf16 elementwise/storage and
no per-matmul recast traffic.

Numerics (d): each lane vs an fp64 token-sequential reference at trained-key
statistics — ckpt_bdh32d_f3_s0x.pt codes over a packed held-out K=4 episode
stream (rev_ops O1 methodology; per-level raw ||k||^2 reported against O1's
table). Keys are L2-normalized before the WY chunk math, as in every delta
bench of this series (bench_delta.py onward); the production B1 split form
(normalized erase direction / raw write k, P8_DESIGN §1) is owned by the B1
kernel package and gets its own equivalence pass. The 1e-4 gate applies to
fp32 lanes; bf16 lanes are documented.

VRAM: peak allocated + reserved per variant; 2-process co-residency is
COMPUTED from peaks + measured context (one-GPU-process rule: not run).
"""
import subprocess
import sys, math, time, statistics
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from p7.data import V, eval_episodes
from p7.modeling import BDH, BDHConfig, rope_cs
import torch._dynamo as dyn
dyn.config.cache_size_limit = 64

CKPT = "/data/alchemical-rabbit/bdh-attention/results/p7/ckpt_bdh32d_f3_s0x.pt"
EOS = 1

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

drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                      "--format=csv,noheader"], capture_output=True,
                     text=True).stdout.strip()
print(f"platform: {torch.cuda.get_device_name(0)}, driver {drv}, "
      f"torch {torch.__version__}, matmul_precision "
      f"{torch.get_float32_matmul_precision()}, tf32 "
      f"{torch.backends.cuda.matmul.allow_tf32}", flush=True)


# ---- chunk bodies -----------------------------------------------------------
# orig / v2(T20) verbatim from bench_delta_v2.py (anchor fidelity).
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


# dtype-policy bodies: k, v, b arrive bf16; S is the fp32 accumulator.
def chunk_orig_policy(k, v, b, S):
    bf = b.float()
    A = torch.tril(
        torch.matmul(b.unsqueeze(-1) * k, k.transpose(-1, -2)).float(), -1)
    Tm = torch.linalg.solve_triangular(eye + A, torch.diag_embed(bf),
                                       upper=False)
    Tmb = Tm.to(torch.bfloat16)
    W = torch.matmul(Tmb, k)
    U = torch.matmul(Tmb, v)
    Sb = S.to(torch.bfloat16)
    Ue = U - torch.matmul(W, Sb)
    o = torch.matmul(k, Sb) + torch.matmul(
        torch.tril(torch.matmul(k, k.transpose(-1, -2)), -1), Ue)
    S = S + torch.matmul(k.transpose(-1, -2), Ue).float()
    return o, S


def chunk_v2_policy(k, v, b, S):
    KK = torch.matmul(k, k.transpose(-1, -2))
    A = torch.tril(b.float().unsqueeze(-1) * KK.float(), -1)
    Tm = torch.linalg.solve_triangular(eye + A, torch.diag_embed(b.float()),
                                       upper=False)
    Tmb = Tm.to(torch.bfloat16)
    U = torch.matmul(Tmb, v)
    kS = torch.matmul(k, S.to(torch.bfloat16))
    Ue = U - torch.matmul(Tmb, kS)
    o = kS + torch.matmul(torch.tril(KK, -1), Ue)
    S = S + torch.matmul(k.transpose(-1, -2), Ue).float()
    return o, S


def chunk_v2_allbf16(k, v, b, S):     # ceiling rung: S bf16 too (solve fp32:
    KK = torch.matmul(k, k.transpose(-1, -2))     # linalg has no bf16 kernel)
    A = torch.tril(b.float().unsqueeze(-1) * KK.float(), -1)
    Tm = torch.linalg.solve_triangular(eye + A, torch.diag_embed(b.float()),
                                       upper=False)
    Tmb = Tm.to(torch.bfloat16)
    U = torch.matmul(Tmb, v)
    kS = torch.matmul(k, S)
    Ue = U - torch.matmul(Tmb, kS)
    o = kS + torch.matmul(torch.tril(KK, -1), Ue)
    S = S + torch.matmul(k.transpose(-1, -2), Ue)
    return o, S


# ---- level functions --------------------------------------------------------
def delta_pre(x_seq):
    xs = F.relu(torch.einsum("btd,hdn->bhtn", x_seq, m.encoder))
    K = rope_cs(cos, sin, xs)
    K = K / (K.float().norm(dim=-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(torch.einsum("btd,hd->bht", x_seq, gate))
    Vv = x_seq.unsqueeze(1).expand(-1, nh, -1, -1)
    Vv = torch.cat([Vv, torch.ones_like(Vv[..., :1])], dim=-1)
    return xs, K, beta, Vv


def level_delta(x_seq, body=chunk_orig):
    """bench_delta_v2 form: chunk math under the ambient bf16 autocast."""
    Bq = x_seq.shape[0]
    xs, K, beta, Vv = delta_pre(x_seq)
    S = torch.zeros(Bq, nh, N, D + 1, device=x_seq.device,
                    dtype=torch.float32)
    outs = []
    for i in range(NT):
        k = K[:, :, i * C:(i + 1) * C, :].float()
        v = Vv[:, :, i * C:(i + 1) * C, :].float()
        b = beta[:, :, i * C:(i + 1) * C].float()
        o, S = body(k, v, b, S)
        outs.append(o)
    o = torch.cat(outs, 2)
    out = o[..., :D] / (o[..., D:] + cfg.eps)
    yk = m.ln(out.to(x_seq.dtype))
    ys = F.relu(yk @ m.encoder_v)
    xy = xs * ys
    y = m.ln(xy.transpose(1, 2).reshape(Bq, 1, T, nh * N) @ m.decoder)
    return m.ln(x_seq + y.squeeze(1))


def level_delta_x(x_seq, body=chunk_v2_policy, s_dtype=torch.float32):
    """Explicit-dtype form: pre/epilogue under ambient autocast (as every
    trained arm runs), chunk math with autocast disabled — bf16 matmuls,
    fp32 solve inside the body, S accumulator dtype = s_dtype."""
    Bq = x_seq.shape[0]
    xs, K, beta, Vv = delta_pre(x_seq)
    Kb = K.to(torch.bfloat16)
    Vb = Vv.to(torch.bfloat16)
    bb = beta.to(torch.bfloat16)
    with torch.amp.autocast("cuda", enabled=False):
        S = torch.zeros(Bq, nh, N, D + 1, device=x_seq.device, dtype=s_dtype)
        outs = []
        for i in range(NT):
            k = Kb[:, :, i * C:(i + 1) * C, :]
            v = Vb[:, :, i * C:(i + 1) * C, :]
            b = bb[:, :, i * C:(i + 1) * C]
            o, S = body(k, v, b, S)
            outs.append(o)
        o = torch.cat(outs, 2)
        out = o[..., :D] / (o[..., D:] + cfg.eps)
    yk = m.ln(out.to(x_seq.dtype))
    ys = F.relu(yk @ m.encoder_v)
    xy = xs * ys
    y = m.ln(xy.transpose(1, 2).reshape(Bq, 1, T, nh * N) @ m.decoder)
    return m.ln(x_seq + y.squeeze(1))


# ---- timing harness (bench_delta_v2 protocol + reserved-VRAM readout) -------
RES = {}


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
    pr = torch.cuda.max_memory_reserved() / 1e9
    print(f"{label:52s} {dt*1000:8.1f} ms/step (reps "
          f"{[f'{x*1000:.1f}' for x in times]})  peak {pk:5.2f} GB "
          f"(reserved {pr:5.2f})", flush=True)
    RES[label] = (dt, pk, pr)
    return dt, pk


t0 = time.time()
base_c = torch.compile(lambda x: m._level_fast(x, cos, sin, mask))
d_orig_c = torch.compile(lambda x: level_delta(x, chunk_orig))
d_v2_c = torch.compile(lambda x: level_delta(x, chunk_v2))
d_origp_c = torch.compile(lambda x: level_delta_x(x, chunk_orig_policy))
d_v2p_c = torch.compile(lambda x: level_delta_x(x, chunk_v2_policy))
d_v2b_c = torch.compile(lambda x: level_delta_x(x, chunk_v2_allbf16,
                                                s_dtype=torch.bfloat16))

r_base = run(base_c, "COMPILED baseline _level_fast")
r_orig = run(d_orig_c, "(a) delta C=128 orig bf16-autocast")
r_v2 = run(d_v2_c, "    delta C=128 T20 bf16-autocast")
r_origp = run(d_origp_c, "    delta C=128 orig + dtype-policy")
r_v2p = run(d_v2p_c, "(b) delta C=128 T20 + dtype-policy")
r_v2b = run(d_v2b_c, "    delta C=128 T20 all-bf16 incl. S (ceiling)")
r_ck = run(d_v2p_c, "(c) T20 + dtype-policy + PER-LEVEL ckpt",
           ckpt_level=True)
print(f"  (b) vs (a): {r_orig[0]/r_v2p[0]:.2f}x   (b) vs T20: "
      f"{r_v2[0]/r_v2p[0]:.2f}x   (c) vs (a): {r_orig[0]/r_ck[0]:.2f}x",
      flush=True)
print(f"  planning ratios vs baseline: (a) {r_orig[0]/r_base[0]:.2f}x  "
      f"T20 {r_v2[0]/r_base[0]:.2f}x  (b) {r_v2p[0]/r_base[0]:.2f}x  "
      f"(c) {r_ck[0]/r_base[0]:.2f}x", flush=True)

# ---- context size + computed 2-process co-residency -------------------------
torch.cuda.synchronize()
free_b, tot_b = torch.cuda.mem_get_info()
ctx = (tot_b - free_b - torch.cuda.memory_reserved()) / 1e9
print(f"\nCUDA context+driver overhead this process: {ctx:.2f} GB "
      f"(total {tot_b/1e9:.2f} GB; assumes exclusive GPU under the lock)",
      flush=True)
print("2-process co-residency (COMPUTED from peak reserved + context; "
      "not run — one-GPU-process rule):", flush=True)
for label, (dt, pk, pr) in RES.items():
    need = 2 * (pr + ctx)
    print(f"  {label:52s} 2x({pr:5.2f}+{ctx:.2f}) = {need:5.2f} GB "
          f"-> {'FITS' if need <= tot_b/1e9 else 'DOES NOT FIT'} 24 GB",
          flush=True)

# ---- (d) numerics vs fp64 sequential at trained-key statistics --------------
print("\n==== numerics: lanes vs fp64 token-sequential reference ====",
      flush=True)
del base_c, d_orig_c, d_v2_c, d_origp_c, d_v2p_c, d_v2b_c
torch.cuda.empty_cache()

sd = torch.load(CKPT, map_location="cpu", weights_only=False)
assert sd["args"]["model"] == "bdh"
cfg2 = BDHConfig(**sd["cfg"])
m2 = BDH(cfg2).cuda().eval()
m2.load_state_dict(sd["model"])
print(f"ckpt {CKPT.split('/')[-1]}: norm={cfg2.norm}, n_layer={cfg2.n_layer}",
      flush=True)

eps_ = eval_episodes(777 + 4, 4, 64, pool="heldout")   # gate seed convention
stream: list[int] = []
for ep in eps_:
    stream += V.enc(ep["ctx"] + ep["probe"] + [ep["answer"]]) + [EOS]
Bn = 8
assert len(stream) >= Bn * T
idx2 = torch.tensor(stream[:Bn * T], device="cuda").view(Bn, T)

with torch.no_grad():
    x_levels = []
    x = m2.ln(m2.embed(idx2)).float()
    for _ in range(cfg2.n_layer):
        x_levels.append(x.clone())
        x = m2._level_fast(x, cos, sin, mask)


def prep_kvb(x):
    """Trained codes, fp32: normalized keys (as all delta benches), random
    seed-0 gate (beta ~ sigma(N(0, 0.02*sqrt(D)))), +ones denom column."""
    xs = F.relu(torch.einsum("btd,hdn->bhtn", x, m2.encoder))
    Kr = rope_cs(cos, sin, xs)
    kn2 = Kr.pow(2).sum(-1)
    Kn = Kr / (Kr.norm(dim=-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(torch.einsum("btd,hd->bht", x, gate.float()))
    Vv = x.unsqueeze(1).expand(-1, nh, -1, -1)
    Vv = torch.cat([Vv, torch.ones_like(Vv[..., :1])], dim=-1)
    return Kn, beta, Vv, kn2


@torch.no_grad()
def seq_ref(Kn, beta, Vv):
    K6, b6, V6 = Kn.double(), beta.double(), Vv.double()
    S = torch.zeros(Bn, nh, N, D + 1, dtype=torch.float64, device="cuda")
    os_ = torch.empty(Bn, nh, T, D + 1, dtype=torch.float64, device="cuda")
    for t in range(T):
        kt = K6[:, :, t, :]
        ot = torch.einsum("bhn,bhnd->bhd", kt, S)
        os_[:, :, t] = ot
        u = b6[:, :, t].unsqueeze(-1) * (V6[:, :, t] - ot)
        S = S + kt.unsqueeze(-1) * u.unsqueeze(-2)
    return os_, S


@torch.no_grad()
def chunk_lane(lane, Kn, beta, Vv):
    if lane == "fp32-orig":
        body, ac, dt_in, dt_s = chunk_orig, False, torch.float32, torch.float32
    elif lane == "fp32-T20":
        body, ac, dt_in, dt_s = chunk_v2, False, torch.float32, torch.float32
    elif lane == "bf16auto-orig":     # lane (a) as timed
        body, ac, dt_in, dt_s = chunk_orig, True, torch.float32, torch.float32
    elif lane == "bf16auto-T20":
        body, ac, dt_in, dt_s = chunk_v2, True, torch.float32, torch.float32
    elif lane == "policy-orig":
        body, ac, dt_in, dt_s = (chunk_orig_policy, False, torch.bfloat16,
                                 torch.float32)
    elif lane == "policy-T20":        # lanes (b)/(c) math
        body, ac, dt_in, dt_s = (chunk_v2_policy, False, torch.bfloat16,
                                 torch.float32)
    elif lane == "allbf16-T20":
        body, ac, dt_in, dt_s = (chunk_v2_allbf16, False, torch.bfloat16,
                                 torch.bfloat16)
    K_, V_, b_ = Kn.to(dt_in), Vv.to(dt_in), beta.to(dt_in)
    S = torch.zeros(Bn, nh, N, D + 1, dtype=dt_s, device="cuda")
    outs = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
        for i in range(NT):
            k = K_[:, :, i * C:(i + 1) * C, :]
            v = V_[:, :, i * C:(i + 1) * C, :]
            b = b_[:, :, i * C:(i + 1) * C]
            o, S = body(k, v, b, S)
            outs.append(o)
    return torch.cat(outs, 2), S


LANES = ["fp32-orig", "fp32-T20", "bf16auto-orig", "bf16auto-T20",
         "policy-orig", "policy-T20", "allbf16-T20"]
worst = {ln: [0.0, 0.0] for ln in LANES}    # [rel_o, rel_S]
print("\nper-level raw ||k||^2 (pre-normalization; O1 comparison) and "
      "per-lane max rel diff (max|d|/max|ref|) on o / S_final:", flush=True)
for lv, xl in enumerate(x_levels):
    Kn, beta, Vv, kn2 = prep_kvb(xl)
    med, p90 = kn2.median().item(), kn2.flatten().kthvalue(
        int(0.9 * kn2.numel())).values.item()
    o_ref, S_ref = seq_ref(Kn, beta, Vv)
    o_sc, S_sc = o_ref.abs().max().item(), S_ref.abs().max().item()
    row = [f"L{lv}: ||k||^2 med {med:7.1f} p90 {p90:7.1f} | beta "
           f"[{beta.min().item():.3f},{beta.max().item():.3f}]"]
    for ln in LANES:
        o_, S_ = chunk_lane(ln, Kn, beta, Vv)
        ro = (o_.double() - o_ref).abs().max().item() / o_sc
        rs = (S_.double() - S_ref).abs().max().item() / S_sc
        worst[ln][0] = max(worst[ln][0], ro)
        worst[ln][1] = max(worst[ln][1], rs)
        row.append(f"{ln} {ro:.2e}/{rs:.2e}")
    print("  " + "\n      ".join(row), flush=True)
    del o_ref, S_ref, Kn, beta, Vv
    torch.cuda.empty_cache()

print("\nworst-over-levels max rel diff (o / S_final) vs fp64 sequential; "
      "gate: fp32 lanes <= 1e-4:", flush=True)
for ln in LANES:
    tagged = ""
    if ln.startswith("fp32"):
        tagged = "  [1e-4 gate: " + \
            ("PASS" if max(worst[ln]) <= 1e-4 else "FAIL") + "]"
    print(f"  {ln:14s} {worst[ln][0]:.3e} / {worst[ln][1]:.3e}{tagged}",
          flush=True)
print(f"\ntotal wall {time.time()-t0:.0f}s", flush=True)
