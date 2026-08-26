"""K2: production B3 kernel — reproduction of the frozen planning constants
(results/p8/prereg/kernel_b3.md; P8_DESIGN §A1: gated fold measured 2.55x /
14.62 GB on bench_gla.py, the only admissible production form).

Protocol: bench_gla.py / bench_kernel_b1.py form — B=16 T=512 mult-32 L=6
C=128, gated_bias=2.2 (the bench regime, gamma_init ~ 0.9), compiled,
3 warm + 30 steps x 3 reps, median, same-session baseline. Contract
targets: gated denom level-compiled 2.55x baseline (bench 116.2 ms at the
45.6 ms pre-upgrade anchor -> ~118.3 ms at the 46.4 ms §A2 anchor) and
~14.62 GB peak allocated. The production kernel differs from the bench
only in code organization (gla_scan factored out; explicit work-dtype
casts inside an autocast-disabled region replacing the bench's ambient-
autocast casts; the GATE_REBASE_MAX per-chunk assert) — same recurrence,
same dtype policy. raw (no augmented ones-column, no division) is timed
as the 8B-default lane; the per-level ckpt lanes price the VRAM form.

Lanes:
  0. baseline _level_fast, level-compiled            (anchor: 46.4 ms)
  a. gated denom, level-compiled                     (contract: 2.55x / 14.62 GB)
  b. gated raw,   level-compiled                     (report; 8B default norm)
  c. gated denom + per-level ckpt around compiled lv (report; the VRAM form)
  d. gated denom, whole-model fullgraph (trainer)    (report)
  e. gated denom + gated_ckpt, whole-model fullgraph (report; the actual
                                                      --gated-ckpt path)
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


def make_model(gated, norm, gated_ckpt=False):
    torch.manual_seed(0)
    cfg = BDHConfig(n_layer=6, n_embd=D, n_head=nh,
                    mlp_internal_dim_multiplier=mult, vocab_size=V.size,
                    norm=norm, gated=gated, gated_ckpt=gated_ckpt)
    return BDH(cfg).cuda()


def run_level(m, fn, label, L=6, ckpt_level=False, warm=3, steps=30,
              reps=3):
    """bench_gla run() harness: level fn compiled, embed/lm_head outside,
    bf16 autocast, squared-logits loss."""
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
mb = make_model(False, "denom")
r_e = (torch.arange(0, T, device="cuda").view(1, 1, -1, 1)
       .to(mb.freqs.dtype) * mb.freqs)
ph = (r_e % 1) * (2 * math.pi)
cos, sin = torch.cos(ph), torch.sin(ph)
mask = ~torch.tril(torch.ones(T, T, device="cuda", dtype=torch.bool),
                   diagonal=-1)

base_c = torch.compile(lambda x: mb._level_fast(x, cos, sin, mask))
r0 = run_level(mb, base_c, "(0) COMPILED baseline _level_fast [46.4]")

ma = make_model(True, "denom")
gla_c = torch.compile(lambda x: ma._level_gated(x, cos, sin))
ra = run_level(ma, gla_c, "(a) gated denom level-compiled [2.55x/14.62GB]")

mr = make_model(True, "raw")
glar_c = torch.compile(lambda x: mr._level_gated(x, cos, sin))
rb = run_level(mr, glar_c, "(b) gated raw level-compiled")

rc = run_level(ma, gla_c, "(c) gated denom + PER-LEVEL ckpt (VRAM form)",
               ckpt_level=True)

md = make_model(True, "denom")
rd = run_model(md, "(d) gated denom whole-model fullgraph (trainer)")

me = make_model(True, "denom", gated_ckpt=True)
re_ = run_model(me, "(e) gated denom + gated_ckpt whole-model fullgraph")

print(f"\nplanning ratios vs (0): (a) {ra[0]/r0[0]:.2f}x  "
      f"(b) {rb[0]/r0[0]:.2f}x  (c) {rc[0]/r0[0]:.2f}x  "
      f"(d) {rd[0]/r0[0]:.2f}x  (e) {re_[0]/r0[0]:.2f}x", flush=True)
# Contract adjudication: bench_gla's 2.55x / 14.62 GB was the denom
# augmented-column form at bias 2.2 — lane (a) is protocol-matched.
ok_t = abs(ra[0] / r0[0] - 2.55) <= 0.13          # ~5% ratio noise band
ok_m = abs(ra[1] - 14.62) <= 0.75                 # ~5% peak-alloc band
print(f"contract: (a) {ra[0]*1000:.1f} ms = {ra[0]/r0[0]:.2f}x "
      f"(target 2.55+-0.13) -> {'PASS' if ok_t else 'FAIL'}; "
      f"peak {ra[1]:.2f} GB (target 14.62+-0.75) -> "
      f"{'PASS' if ok_m else 'FAIL'}; VRAM form (c) {rc[0]*1000:.1f} ms / "
      f"{rc[2]:.2f} GB reserved, trainer-form (e) {re_[0]*1000:.1f} ms / "
      f"{re_[2]:.2f} GB", flush=True)
print(f"total wall {time.time()-t0:.0f}s", flush=True)
