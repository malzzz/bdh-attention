"""P8 fleet: the per-instance ANCHOR BENCH (perf_review §5 first-pod smoke;
p8ops/README.md "Vast.ai lane" step 4; referee residual F6).

A fresh cloud instance must measure its own platform BEFORE any training row,
so that the wave's 4090-calibrated est_minutes mean something and a slow or
mislabeled host is caught in ~5 minutes instead of 40 minutes into a run.

WHY THIS FILE EXISTS (it is a copy, and that is deliberate):
  The committed bench is `results/p8/bench/bench_delta_v2.py`, whose output
  record is `results/p8/bench/rebaseline_post_upgrade.txt` — the origin of the
  46.4 / 118.7 / 92.1 ms anchors. `vast_setup.sh` rsyncs the repo to the
  instance with `--exclude 'results/'`, so that file is NEVER present on a
  pod: a spec row invoking it fails instantly. This module is the
  fleet-reachable copy of the SAME protocol, living under p8ops/ where the
  rsync does carry it.

  Protocol body copied from bench_delta_v2.py at source sha256
  a2ecffc286207972e56109c4e34810ba081abc736ed6668a91f60b699e12d419. The
  region between the two "body" markers below is byte-identical to that
  file from `torch.manual_seed(0)` onward, with ONE documented exception:
  the final `total wall` print is split into `wall = time.time() - t0` plus
  the print, because the verdict block needs `wall`. That equality (and the
  single allowed diff) is asserted on CPU by
  `p8ops/test_p8ops.py::test_anchor_bench_copy` — if either file drifts the
  test fails, because a drifted copy makes the anchor comparison no longer
  apples-to-apples.
  Outside the markers: repo root resolved from __file__ instead of the
  hardcoded /data/alchemical-rabbit/bdh-attention, an env stamp printed ahead of the
  table, and the tolerance verdict at the end. No timing-path line differs.

ANCHORS (results/p8/bench/rebaseline_post_upgrade.txt, RTX 4090, driver
580.178.04, torch 2.13.0+cu126, matmul_precision highest, tf32 off):
    compiled baseline _level_fast        46.4 ms/step   peak  5.83 GB
    compiled delta C=128 orig           118.7 ms/step   peak 11.16 GB
    compiled delta C=128 T20 (cand5)     92.1 ms/step   peak  9.74 GB
The two the README names as the contract are 46.4 and 118.7, tolerance ~10%.

EXIT CODE: 0 if both contract anchors are within tolerance, else 1. A
nonzero exit lands the row in worker.sh's FAILED-tags list (the worker keeps
going — a bad anchor invalidates the est_minutes calibration, it does not
corrupt the training rows). Exit 1 also fires when the platform is FASTER
than tolerance: that is not a bad host, it means the wave's est_minutes are
conservative and the schedule should be re-priced, and it must be seen.

Run (cwd = repo root, as worker.sh pins it):
    mkdir -p results/p8/bench
    python p8ops/anchor_bench.py >> results/p8/bench/vast_anchor_bench.$(hostname).txt 2>&1
"""
import os, sys, math, time, json, socket, statistics, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def nvsmi(q):                       # same probe bootstrap.py stamps with
    try:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={q}",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return None



import torch, torch.nn.functional as F                      # noqa: E402
from torch.utils.checkpoint import checkpoint                # noqa: E402
from p7.data import V                                        # noqa: E402
from p7.modeling import BDH, BDHConfig, rope_cs              # noqa: E402
import torch._dynamo as dyn                                  # noqa: E402
dyn.config.cache_size_limit = 64

ANCHOR_BASE, ANCHOR_DELTA, ANCHOR_T20 = 46.4, 118.7, 92.1
TOL = 0.10

print("# p8ops/anchor_bench.py — per-instance platform anchor "
      "(perf_review §5 / README Vast step 4)", flush=True)
print(json.dumps({"anchor_bench": 1,
                  "host": socket.gethostname().split(".")[0],
                  "torch": torch.__version__,
                  "cuda": torch.version.cuda,
                  "driver": nvsmi("driver_version"),
                  "gpu": nvsmi("name"),
                  "capability": (list(torch.cuda.get_device_capability(0))
                                 if torch.cuda.is_available() else []),
                  "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "anchors": {"base": ANCHOR_BASE, "delta": ANCHOR_DELTA,
                              "t20": ANCHOR_T20}, "tol": TOL}), flush=True)
if not torch.cuda.is_available():
    print("ANCHOR VERDICT: FAIL (no CUDA device)", flush=True)
    sys.exit(1)

# ---- bench_delta_v2.py body, verbatim from here ----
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
wall = time.time() - t0
print(f"total wall {wall:.0f}s", flush=True)
# ---- bench_delta_v2.py body ends here ----

ms_base, ms_delta, ms_t20 = (x[0] * 1000 for x in (r_base, r_orig, r_v2))
rows = [("baseline _level_fast", ms_base, ANCHOR_BASE, True),
        ("delta C=128 orig", ms_delta, ANCHOR_DELTA, True),
        ("delta C=128 T20 (cand5)", ms_t20, ANCHOR_T20, False)]
print("\nanchor comparison (tol +/-%.0f%%; contract rows marked *)"
      % (TOL * 100), flush=True)
bad = 0
for label, got, want, contract in rows:
    ratio = got / want
    ok = abs(ratio - 1.0) <= TOL
    bad += contract and not ok
    print(f"  {'*' if contract else ' '} {label:28s} {got:7.1f} ms vs anchor "
          f"{want:6.1f}  ratio {ratio:5.3f}  "
          f"{'ok' if ok else ('SLOW' if ratio > 1 else 'FAST')}", flush=True)
print(f"ANCHOR VERDICT: {'PASS' if not bad else 'FAIL'} "
      f"({'both contract anchors within' if not bad else 'contract anchor(s) outside'} "
      f"{TOL*100:.0f}%; total wall {wall:.0f}s — this run's wall includes "
      f"cold torch.compile on a fresh cache root, which is the "
      f"cold-vs-warm dt0 the README asks for)", flush=True)
sys.exit(1 if bad else 0)
