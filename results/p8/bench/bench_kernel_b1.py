"""K1: production B1 kernel — reproduction of the frozen planning constants
(results/p8/prereg/kernel_b1.md; P8_DESIGN §A1-A2, delta_dtype.txt §5).

Protocol: bench_delta_v2.py / bench_delta_dtype.py form — B=16 T=512 mult-32
L=6 C=128, compiled, 3 warm + 30 steps x 3 reps, median, same-session
baseline. Contract targets: plain erase level 92.1±2 ms (T20+policy anchor
91.4-92.2), + per-level ckpt ~125 ms at ~2.4 GB reserved. The production
kernel differs from the bench form by design (P8_DESIGN §1 split: raw write
k / normalized erase direction; denom z un-erased per T19 instead of the
bench's erased D+1 ones-column), so raw and denom norms are both timed.

Lanes:
  0. baseline _level_fast, level-compiled            (anchor: 46.4 ms)
  a. b1a raw,   level-compiled                       (contract: 92.1±2)
  b. b1a denom, level-compiled                       (report)
  c. b1b raw,   level-compiled                       (expect ~= a)
  d. b1a raw + per-level ckpt around compiled level  (contract: ~125 / ~2.4 GB)
  e. b1a raw, whole-model compile (trainer form)     (report)
  f. b1a raw + erase_ckpt, whole-model compile       (report; the actual
                                                      --erase-ckpt path)
"""
import math, statistics, subprocess, sys, time
import torch
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from p7.data import V
from p7.modeling import BDH, BDHConfig
import torch._dynamo as dyn
dyn.config.cache_size_limit = 64

torch.manual_seed(0)
B, T, D, nh, mult = 16, 512, 256, 8, 32
idx = torch.randint(2, V.size, (B, T), device="cuda")

drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                      "--format=csv,noheader"], capture_output=True,
                     text=True).stdout.strip()
print(f"platform: {torch.cuda.get_device_name(0)}, driver {drv}, "
      f"torch {torch.__version__}, matmul_precision "
      f"{torch.get_float32_matmul_precision()}, tf32 "
      f"{torch.backends.cuda.matmul.allow_tf32}", flush=True)


def make_model(erase, norm, erase_ckpt=False):
    torch.manual_seed(0)
    cfg = BDHConfig(n_layer=6, n_embd=D, n_head=nh,
                    mlp_internal_dim_multiplier=mult, vocab_size=V.size,
                    norm=norm, erase=erase, erase_ckpt=erase_ckpt)
    return BDH(cfg).cuda()


def run_level(m, fn, label, L=6, ckpt_level=False, warm=3, steps=30,
              reps=3):
    """bench_delta_v2 run() harness: level fn compiled, embed/lm_head
    outside, bf16 autocast, squared-logits loss."""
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
    return dt, pk, pr


def run_model(m, label, warm=3, steps=30, reps=3):
    """Whole-model compile (the train.py --require-compile form)."""
    torch.cuda.empty_cache()
    fwd = torch.compile(m, fullgraph=True)

    def step():
        m.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = fwd(idx, need_state=False)
            loss = lg.float().pow(2).mean()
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
    return dt, pk, pr


t0 = time.time()
mb = make_model("b1a", "raw")
r_e = (torch.arange(0, T, device="cuda").view(1, 1, -1, 1)
       .to(mb.freqs.dtype) * mb.freqs)
ph = (r_e % 1) * (2 * math.pi)
cos, sin = torch.cos(ph), torch.sin(ph)
mask = ~torch.tril(torch.ones(T, T, device="cuda", dtype=torch.bool),
                   diagonal=-1)

base_c = torch.compile(lambda x: mb._level_fast(x, cos, sin, mask))
r0 = run_level(mb, base_c, "(0) COMPILED baseline _level_fast [46.4]")

b1a_c = torch.compile(lambda x: mb._level_erase(x, cos, sin))
ra = run_level(mb, b1a_c, "(a) b1a raw level-compiled [92.1+-2]")

md = make_model("b1a", "denom")
b1ad_c = torch.compile(lambda x: md._level_erase(x, cos, sin))
rb = run_level(md, b1ad_c, "(b) b1a denom level-compiled")

m2 = make_model("b1b", "raw")
b1b_c = torch.compile(lambda x: m2._level_erase(x, cos, sin))
rc = run_level(m2, b1b_c, "(c) b1b raw level-compiled")

rd = run_level(mb, b1a_c, "(d) b1a raw + PER-LEVEL ckpt [~125 / ~2.4GB]",
               ckpt_level=True)

me = make_model("b1a", "raw")
re_ = run_model(me, "(e) b1a raw whole-model fullgraph (trainer form)")

mf = make_model("b1a", "raw", erase_ckpt=True)
rf = run_model(mf, "(f) b1a raw + erase_ckpt whole-model fullgraph")

print(f"\nplanning ratios vs (0): (a) {ra[0]/r0[0]:.2f}x  "
      f"(b) {rb[0]/r0[0]:.2f}x  (c) {rc[0]/r0[0]:.2f}x  "
      f"(d) {rd[0]/r0[0]:.2f}x  (e) {re_[0]/r0[0]:.2f}x  "
      f"(f) {rf[0]/r0[0]:.2f}x", flush=True)
# Contract adjudication: the D1 anchor form carried the denominator as an
# erased D+1 ones-column, so the protocol-matched lane is (b) denom (the
# production denom path does the equivalent denominator work via the
# un-erased z of T19). raw (a) does strictly less work (no denominator at
# all) and must come in at or below (b).
in_b = abs(rb[0] * 1000 - 92.1) <= 2.0
ok_a = ra[0] <= rb[0] + 5e-4
print(f"contract: (b) denom {rb[0]*1000:.1f} ms in 92.1+-2 -> "
      f"{'PASS' if in_b else 'FAIL'}; (a) raw {ra[0]*1000:.1f} <= (b) -> "
      f"{'PASS' if ok_a else 'FAIL'}; ckpt (d) {rd[0]*1000:.1f} ms / "
      f"{rd[2]:.2f} GB reserved (target ~125 / ~2.4), trainer-form (f) "
      f"{rf[0]*1000:.1f} ms / {rf[2]:.2f} GB", flush=True)
print(f"total wall {time.time()-t0:.0f}s", flush=True)
