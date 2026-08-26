"""K1 referee: independent fp64 cross-check of the B1 delta-erase kernel.

Written by package K1's adversarial referee against the kernel landed by
K1's implementer (`p7/modeling.py`: erase_scan / _level_erase /
_attend_erase). CPU-only by construction — it needs no GPU lock, so it can
run while the implementer's timing bench holds the device, and it is a
genuinely independent implementation: the reference below is written from
P8_DESIGN §1 alone and shares no code with the kernel.

    S_t = (I - s_t k^_t k^_t^T) S_{t-1} + k_t h_t^T ,  k^ = k/||k||
    z_t = z_{t-1} + k_t          (UN-erased — rev_theory T19)
    o_t = k_t . S_{t-1}          (strictly causal, raw key — T20)

Sections
  A  WY-chunk (erase_scan) vs fp64 token-sequential; both norms; b1a/b1b;
     T=192 so the last chunk is ragged at C=128
  B  chunk-size invariance C in {64,128,256}
  C  what the kernel's k/(||k||+1e-6) guard costs vs the literal spec
  D  saturation stress: are s->1 (b1a) and s->2 (b1b) benign states?
     — the load-bearing question for the ERASE_DELTA contract assert
  E  trained-key statistics (ckpt_bdh32d_f3_s0x.pt): positive-cone Gram,
     WY conditioning (rev_ops O1's "second face"), fp32-vs-fp64 at C=128
  F  attribution control: the same fp32-vs-fp64 gate on erase='none'
  G  torch._dynamo.explain graph-break count + contract-assert trip
     behaviour, eager and compiled

Run: CUDA_VISIBLE_DEVICES= PYTHONPATH=/data/alchemical-rabbit/bdh-attention \
     /data/alchemical-rabbit/bdh-poc/.venv/bin/python results/p8/bench/xcheck_b1_fp64.py
"""
import math
import subprocess
import sys

import torch
import torch._dynamo as dyn

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from p7.data import V as VOC, eval_episodes                      # noqa: E402
from p7.modeling import BDH, BDHConfig, ERASE_DELTA, erase_scan, rope_cs  # noqa: E402,E501

CKPT = "/data/alchemical-rabbit/bdh-attention/results/p7/ckpt_bdh32d_f3_s0x.pt"
EPS = 1e-3          # BDHConfig.eps
KEPS = 1e-6         # the kernel's ||k|| guard
git = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                     capture_output=True, text=True,
                     cwd="/data/alchemical-rabbit/bdh-attention").stdout.strip()
print(f"torch {torch.__version__} | HEAD {git} | ERASE_DELTA {ERASE_DELTA}")
torch.manual_seed(0)


def seq_ref(K, s, Vv, use_denom, keps=KEPS, exact=False, dt=torch.float64):
    """P8_DESIGN §1, token-sequential, independent of the WY algebra.

    exact=True : k^ = k/||k||        , write uses the raw k   (spec text)
    exact=False: k^ = k/(||k||+keps) , write uses ||k||*k^    (the kernel)
    """
    K, s, Vv = K.to(dt), s.to(dt), Vv.to(dt)
    B, nh, T, N = K.shape
    D = Vv.shape[-1]
    c = K.norm(dim=-1)
    kn = K / (c if exact else c + keps).unsqueeze(-1)
    S = torch.zeros(B, nh, N, D, dtype=dt)
    z = torch.zeros(B, nh, N, dtype=dt)
    out = torch.empty(B, nh, T, D, dtype=dt)
    for t in range(T):
        kt, ct = kn[:, :, t], c[:, :, t].unsqueeze(-1)
        st = s[:, :, t].unsqueeze(-1)
        a = torch.einsum("bhn,bhnd->bhd", kt, S)      # k^^T S_{t-1}
        o = ct * a                                    # raw read k . S
        if use_denom:
            den = ct * torch.einsum("bhn,bhn->bh", kt, z).unsqueeze(-1)
            o = o / (den + EPS)
        out[:, :, t] = o
        S = S + kt.unsqueeze(-1) * (ct * Vv[:, :, t] - st * a).unsqueeze(-2)
        z = z + ct * kt
    return out, S, z


def seq_ref_b0(K, Vv, use_denom, dt=torch.float64):
    """erase='none' reference: S += k v^T, z += k, o = k.S/(k.z+eps)."""
    K, Vv = K.to(dt), Vv.to(dt)
    B, nh, T, N = K.shape
    S = torch.zeros(B, nh, N, Vv.shape[-1], dtype=dt)
    z = torch.zeros(B, nh, N, dtype=dt)
    out = torch.empty(B, nh, T, Vv.shape[-1], dtype=dt)
    dens = torch.empty(B, nh, T, dtype=dt)
    for t in range(T):
        kt = K[:, :, t]
        o = torch.einsum("bhn,bhnd->bhd", kt, S)
        d = torch.einsum("bhn,bhn->bh", kt, z)
        dens[:, :, t] = d
        out[:, :, t] = o / (d.unsqueeze(-1) + EPS) if use_denom else o
        S = S + kt.unsqueeze(-1) * Vv[:, :, t].unsqueeze(-2)
        z = z + kt
    return out, S, dens


def scan_out(K, s, Vv, use_denom, chunk, dt=torch.float32, smax=1e9):
    """erase_scan() as _level_erase calls it, plus the caller-side divide.
    smax defaults wide open: sections D/E deliberately probe s at and above
    the arm bounds, which is section G's subject, not section E's."""
    c = K.float().norm(dim=-1)
    kn = (K.float() / (c.unsqueeze(-1) + KEPS)).to(dt)
    B, nh, T, N = K.shape
    S = torch.zeros(B, nh, N, Vv.shape[-1], dtype=torch.float32)
    z = torch.zeros(B, nh, N, dtype=torch.float32) if use_denom else None
    o, den, S, z, _sr = erase_scan(kn, c, Vv.to(dt), s.float(), S, z, chunk,
                                   torch.eye(chunk, dtype=torch.float32),
                                   smax)
    if den is not None:
        o = o / (den.unsqueeze(-1) + EPS)
    return o, S, z


def rel(a, b):
    a, b = a.double(), b.double()
    return (a - b).abs().max().item() / max(b.abs().max().item(), 1e-30)


# ------------------------------------------------------------ A / B / C
B, nh, T, N, D = 2, 4, 192, 96, 32
print(f"\n=== A/B  erase_scan vs fp64 token-sequential (B{B} nh{nh} T{T} "
      f"N{N} D{D}; T=192 is ragged at C=128) ===")
raw = torch.relu(torch.randn(B, nh, T, N) - 0.7)     # sparse ReLU codes,
_ph = torch.rand(1, 1, T, N) * 2 * math.pi           # then RoPE-rotated
raw = rope_cs(torch.cos(_ph), torch.sin(_ph), raw)
Vv = torch.randn(B, nh, T, D)
kk = raw.pow(2).sum(-1)
print(f"    keys: ||k||^2 med {kk.median():.2f} max {kk.max():.2f}, "
      f"nnz {(raw != 0).float().mean():.3f}")
for arm, sm in (("b1a", 1.0), ("b1b", 2.0)):
    s = torch.sigmoid(torch.randn(B, nh, T)) * sm
    for use_denom in (True, False):
        ro, rS, _ = seq_ref(raw, s, Vv, use_denom)
        cells, base = [], None
        for C in (64, 128, 256):
            o, S, _ = scan_out(raw, s, Vv, use_denom, C)
            cells.append(f"C={C:3d} o {rel(o, ro):.2e} S {rel(S, rS):.2e}"
                         + ("" if base is None else f" dC {rel(o, base):.2e}"))
            base = base if base is not None else o
        print(f"  {arm} denom={use_denom:d} | " + " | ".join(cells))

print("\n=== C  cost of the k/(||k||+1e-6) guard vs the literal spec "
      "(fp64 both sides) ===")
s = torch.sigmoid(torch.randn(B, nh, T)) * 2.0
for lab, ud in (("denom", True), ("raw  ", False)):
    ex = seq_ref(raw, s, Vv, ud, exact=True)
    kn_ = seq_ref(raw, s, Vv, ud, exact=False)
    print(f"  {lab}: o {rel(kn_[0], ex[0]):.2e}  S {rel(kn_[1], ex[1]):.2e}"
          f"  z {rel(kn_[2], ex[2]):.2e}")
c_ = raw.norm(dim=-1)
print(f"  max shrink eps/(||k||+eps) = {(KEPS / (c_ + KEPS)).max():.2e} "
      f"here; the erase DIRECTION is exact (k^' = k'/||k'|| = k/||k||)")

# ------------------------------------------------------------------- D
print("\n=== D  saturation stress: are s->smax states benign? "
      "(fp64 sequential, 512 tokens) ===")
Ts, npool = 512, 4
pool = torch.relu(torch.randn(1, 2, npool, N) - 0.7)
rawR = pool[:, :, torch.randint(0, npool, (Ts,))]   # 4 dirs re-fired ~128x
rawX = torch.relu(torch.randn(1, 2, Ts, N) - 0.7)
V2 = torch.randn(1, 2, Ts, D)
print(f"  {'s value':26s} {'||S||_F random keys':>20s} "
      f"{'||S||_F 4-key pool':>20s}")
print(f"  {'':26s} {'':>20s} {'(T2 template-token case)':>20s}")
for lab, sv in (("0.50", 0.5), ("1.00  = b1a bound", 1.0),
                ("1.999999", 1.999999), ("2.00  = b1b bound", 2.0),
                ("2.05  OUT of spec", 2.05), ("2.50  OUT of spec", 2.5)):
    s2 = torch.full((1, 2, Ts), sv)
    _, Sx, _ = seq_ref(rawX, s2, V2, False)
    _, Sr, _ = seq_ref(rawR, s2, V2, False)
    print(f"  s = {lab:24s} {Sx.norm().item():20.4e} "
          f"{Sr.norm().item():20.4e}")

# ------------------------------------------------------------------- E/F
print("\n=== E  trained-key statistics (ckpt_bdh32d_f3_s0x.pt, held-out "
      "K=4 stream) ===")
sd = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = BDHConfig(**sd["cfg"])
m = BDH(cfg).eval()
m.load_state_dict(sd["model"])
stream = []
for ep in eval_episodes(781, 4, 40, pool="heldout"):
    stream += VOC.enc(ep["ctx"] + ep["probe"] + [ep["answer"]]) + [1]
Tt, Bt = 256, 1
idx = torch.tensor(stream[:Bt * Tt]).view(Bt, Tt)
ph = ((torch.arange(0, Tt).view(1, 1, -1, 1).float() * m.freqs) % 1) * 2 * math.pi
cos, sin = torch.cos(ph), torch.sin(ph)
with torch.no_grad():
    x = m.ln(m.embed(idx)).float()
    xs = torch.relu(torch.einsum("btd,hdn->bhtn", x, m.encoder))
    K0 = rope_cs(cos, sin, xs)
kn2 = K0.pow(2).sum(-1)
print(f"  level-0 raw ||k||^2: med {kn2.median():.1f}  p90 "
      f"{kn2.flatten().kthvalue(int(.9 * kn2.numel())).values:.1f}  max "
      f"{kn2.max():.1f}   (rev_ops O1 L0: 690.9 / 1700 / 12271)")
c0 = K0.norm(dim=-1)
knn = K0 / (c0.unsqueeze(-1) + KEPS)
G = torch.matmul(knn[:, :, :128], knn[:, :, :128].transpose(-1, -2))
offd = G.tril(-1)[G.tril(-1) != 0]
print(f"  normalized-Gram strictly-lower cosines: mean {offd.mean():.4f}  "
      f"p99 {offd.kthvalue(int(.99 * offd.numel())).values:.4f}  max "
      f"{offd.max():.4f}  frac>0 {(offd > 0).float().mean():.3f}")
eye128 = torch.eye(128)
for sv in (0.5, 1.0, 2.0):
    Ti = torch.linalg.solve_triangular(eye128 + torch.tril(sv * G, -1),
                                       eye128, upper=False)
    print(f"    s={sv:4.2f}: max|(I+A)^-1| {Ti.abs().max():.3e}  "
          f"row-sum-norm {Ti.abs().sum(-1).max():.3e}")
Vt = x.unsqueeze(1).expand(-1, cfg.n_head, -1, -1).contiguous()
print("  fp32 WY (C=128) vs fp64 sequential at trained keys "
      "[K1 spec gate: <= 1e-4]:")
g0 = torch.zeros(cfg.n_head, cfg.n_embd).normal_(
    std=0.02, generator=torch.Generator().manual_seed(0))
lanes = (("random gate (bench seed-0 form)",
          torch.sigmoid(torch.einsum("btd,hd->bht", x, g0))),
         ("s == 0.9 (b1a near-bound)", torch.full((Bt, cfg.n_head, Tt), 0.9)),
         ("s == 1.9 (b1b near-bound)", torch.full((Bt, cfg.n_head, Tt), 1.9)),
         ("s == 2.0 (b1b AT bound)", torch.full((Bt, cfg.n_head, Tt), 2.0)))
for slab, st in lanes:
    for ud in (True, False):
        ro, rS, _ = seq_ref(K0, st, Vt, ud)
        o, S, _ = scan_out(K0, st, Vt, ud, 128)
        ok = "PASS" if max(rel(o, ro), rel(S, rS)) <= 1e-4 else "**OVER**"
        print(f"    {slab:32s} denom={ud:d}  o {rel(o, ro):.2e}  "
              f"S {rel(S, rS):.2e}  {ok}")

print("\n=== F  attribution control: the same gate on erase='none' ===")
for ud in (True, False):
    m.config.norm = "denom" if ud else "raw"
    with torch.no_grad():
        a_b0 = m.attend(K0.float(), Vt.float(), 0, None)
    r_b0, _, dh = seq_ref_b0(K0, Vt, ud)
    tag = "PASS" if rel(a_b0, r_b0) <= 1e-4 else "**OVER**"
    print(f"  B0 erase='none' attend() fp32 vs fp64 seq, denom={ud:d}: "
          f"o {rel(a_b0, r_b0):.2e}  {tag}")
m.config.norm = "denom"
dd = (dh + EPS).abs()
print(f"  |den + eps| over tokens: min {dd.min():.3e}  p1 "
      f"{dd.flatten().kthvalue(max(1, int(.01 * dd.numel()))).values:.3e}  "
      f"med {dd.median():.3e}  -> the divisor bottoms out at eps={EPS:g}, "
      f"a 1/eps = {1 / EPS:.0f}x amplifier that B0 and B1 share.")

# ------------------------------------------------------------------- G
print("\n=== G  graph breaks + contract-assert trip behaviour (CPU trace; "
      "dynamo's decisions here are device-independent) ===")
Bg, Tg, Dg, nhg, mg = 2, 128, 64, 4, 8
for arm in ("b1a", "b1b"):
    cg = BDHConfig(n_layer=2, n_embd=Dg, n_head=nhg,
                   mlp_internal_dim_multiplier=mg, vocab_size=64,
                   norm="denom", chunk=64, erase=arm)
    mg_ = BDH(cg)
    ig = torch.randint(2, 64, (Bg, Tg))
    phg = ((torch.arange(Tg).view(1, 1, -1, 1).float() * mg_.freqs) % 1) \
        * 2 * math.pi
    xg = mg_.ln(mg_.embed(ig))
    e1 = dyn.explain(mg_._level_erase)(xg, torch.cos(phg), torch.sin(phg))
    dyn.reset()
    e2 = dyn.explain(lambda t: mg_(t, need_state=False)[0])(ig)
    dyn.reset()
    try:
        torch.compile(lambda t: mg_(t, need_state=False)[0],
                      fullgraph=True)(ig)
        fg = "OK"
    except Exception as ex:
        fg = f"FAILED {type(ex).__name__}"
    print(f"  [{arm}] _level_erase breaks={e1.graph_break_count} "
          f"(graphs {e1.graph_count}, ops {e1.op_count}) | full forward "
          f"breaks={e2.graph_break_count} | fullgraph compile+run: {fg}")
    dyn.reset()

Ng = 32
kg = torch.randn(1, 1, 8, Ng)
kg = kg / kg.norm(dim=-1, keepdim=True)
cg_ = torch.rand(1, 1, 8) + 1.0
vg = torch.randn(1, 1, 8, 16)
Sg = torch.zeros(1, 1, Ng, 16)
print("  erase_scan(smax=2.0) trip test. At 92cdf16 the in-kernel assert "
      "raised identically\n  at the benign bound and at real divergence. "
      "Post-fix (K-fix 1/2): no in-kernel\n  assert; the realized max s_t "
      "is returned and the HOST compares it to\n  smax + ERASE_TOL "
      "(train.py, gate cadence) — shown here per case:")
try:
    from p7.modeling import ERASE_TOL
except ImportError:            # running against a pre-fix checkout
    ERASE_TOL = None
for lab, sval in (("s=1.5  in bounds", 1.5),
                  ("s=2.0  b1b bound (benign per D)", 2.0),
                  ("s=2.5  genuinely divergent", 2.5)):
    for compiled in (False, True):
        fn = erase_scan
        if compiled:
            dyn.reset()
            fn = torch.compile(erase_scan, fullgraph=True)
        try:
            ret = fn(kg, cg_, vg, torch.full((1, 1, 8), sval), Sg.clone(),
                     None, 8, torch.eye(8), 2.0)
            if len(ret) > 4 and ERASE_TOL is not None:
                sr = float(ret[4])
                host = ("HOST FLAGS (G2' stop)"
                        if sr > 2.0 + ERASE_TOL else "host: in-spec")
                r = f"no trip; s_real={sr:.3f} -> {host}"
            else:
                r = "no trip"
        except Exception as ex:
            r = f"{type(ex).__name__}"
        print(f"    {'compiled' if compiled else 'eager   '}  {lab:34s} "
              f"-> {r}")
print("\ndone")
