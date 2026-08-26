"""Session A: candidates 1+3 — gate-eval fast lane A/B.
Old clean_gate (eager fp32, variable-len pad, per-row H2D, per-row .item())
vs new (cached device tensors, fixed pad T=512, compiled dynamic=False,
bf16 autocast, single-sync readout).
"""
import sys, time, torch
import torch.nn.functional as F
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from p7.data import V, eval_episodes
from p7.modeling import BDH, BDHConfig

DEVICE = "cuda"
RES = "/data/alchemical-rabbit/bdh-attention/results/p7"


def load(tag):
    ck = torch.load(f"{RES}/ckpt_{tag}.pt", map_location="cpu",
                    weights_only=False)
    cfg = BDHConfig(**ck["cfg"])
    m = BDH(cfg).to(DEVICE)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, cfg


# ---- old gate: verbatim logic from p7/train.py:41-67 (is_bdh branch) ----
@torch.no_grad()
def gate_old(model, K, n=64, seed=777, trunc=None, batch=64):
    eps = eval_episodes(seed + K, K, n, pool="heldout")
    seqs = [V.enc(ep["ctx"] + ep["probe"]) for ep in eps]
    if trunc is not None:
        seqs = [s[-trunc:] for s in seqs]
    golds = [V.stoi[ep["answer"]] for ep in eps]
    hits = 0
    for i in range(0, n, batch):
        chunk = seqs[i:i + batch]
        L = max(len(s) for s in chunk)
        x = torch.zeros((len(chunk), L), device=DEVICE, dtype=torch.long)
        for j, s in enumerate(chunk):
            x[j, :len(s)] = torch.tensor(s, device=DEVICE)
        logits = model(x, need_state=False)[0]
        for j, s in enumerate(chunk):
            if int(logits[j, len(s) - 1].argmax()) == golds[i + j]:
                hits += 1
    return hits / n


# ---- new gate: cached tensors + fixed pad 512 + compiled bf16 ----
_GATE = {}


def _gate_tensors(K, n, seed, trunc):
    key = (K, n, seed, trunc)
    if key not in _GATE:
        eps = eval_episodes(seed + K, K, n, pool="heldout")
        seqs = [V.enc(ep["ctx"] + ep["probe"]) for ep in eps]
        if trunc:
            seqs = [s[-trunc:] for s in seqs]
        x = torch.zeros((n, 512), dtype=torch.long)
        for j, s in enumerate(seqs):
            x[j, :len(s)] = torch.tensor(s)
        last = torch.tensor([len(s) - 1 for s in seqs])
        gold = torch.tensor([V.stoi[ep["answer"]] for ep in eps])
        _GATE[key] = (x.to(DEVICE), last.to(DEVICE), gold.to(DEVICE))
    return _GATE[key]


@torch.no_grad()
def gate_new(gate_fwd, K, n=64, seed=777, trunc=None, batch=64):
    x, last, gold = _gate_tensors(K, n, seed, trunc)
    hits = torch.zeros((), device=DEVICE)
    for i in range(0, n, batch):
        xb, lb = x[i:i + batch], last[i:i + batch]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = gate_fwd(xb)
        hits += (lg[torch.arange(xb.size(0), device=DEVICE), lb]
                 .argmax(-1) == gold[i:i + batch]).sum()
    return (hits / n).item()


def bench(tag, gb):
    print(f"=== {tag} (batch={gb}) ===", flush=True)
    m, cfg = load(tag)
    gate_fwd = torch.compile(lambda x: m(x, need_state=False)[0],
                             dynamic=False)
    # warmup old (cuda ctx) and new (compile)
    e1o = gate_old(m, 1, batch=gb); e4o = gate_old(m, 4, batch=gb)
    t = time.time(); e1n = gate_new(gate_fwd, 1, batch=gb)
    e4n = gate_new(gate_fwd, 4, batch=gb)
    torch.cuda.synchronize()
    print(f"compile+first-call time: {time.time()-t:.1f}s", flush=True)
    # timed: 10x (K=1 + K=4) each arm
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        gate_old(m, 1, batch=gb); gate_old(m, 4, batch=gb)
    torch.cuda.synchronize(); dt_old = (time.time() - t) / 10
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        gate_new(gate_fwd, 1, batch=gb); gate_new(gate_fwd, 4, batch=gb)
    torch.cuda.synchronize(); dt_new = (time.time() - t) / 10
    # 4-family event simulation (x4 loop)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(4):
        gate_new(gate_fwd, 1, batch=gb); gate_new(gate_fwd, 4, batch=gb)
    torch.cuda.synchronize(); dt4 = time.time() - t
    print(f"old (eager fp32 var-pad): {dt_old*1000:8.1f} ms per gate-pair "
          f"EM k1={e1o:.4f} k4={e4o:.4f}")
    print(f"new (compiled bf16 512):  {dt_new*1000:8.1f} ms per gate-pair "
          f"EM k1={e1n:.4f} k4={e4n:.4f}")
    print(f"speedup {dt_old/dt_new:.2f}x; 4-family-event new: {dt4*1000:.1f} ms",
          flush=True)
    return m, gate_fwd


m32, gf32 = bench("bdh32d_f3_s0x", 64)

# EM sweep over same-arch mult-32 denom+rope checkpoints (no recompile needed:
# load_state_dict updates params in place)
for tag in ["bdh32d_f3_s0", "bdh32d_f3_s1", "bdh32d_f3_s2", "bdh32d_f3_s2x",
            "bdh32d_s0"]:
    ck = torch.load(f"{RES}/ckpt_{tag}.pt", map_location="cpu",
                    weights_only=False)
    c = BDHConfig(**ck["cfg"])
    if (c.mlp_internal_dim_multiplier, c.norm, c.rope) != (32, "denom", True):
        print(f"{tag}: skipped (cfg mismatch {c.norm} rope={c.rope})")
        continue
    m32.load_state_dict(ck["model"])
    e1o, e4o = gate_old(m32, 1), gate_old(m32, 4)
    e1n, e4n = gate_new(gf32, 1), gate_new(gf32, 4)
    print(f"{tag:18s} fp32-eager k1={e1o:.4f} k4={e4o:.4f} | "
          f"bf16-compiled k1={e1n:.4f} k4={e4n:.4f} | "
          f"flips k1={abs(e1o-e1n)*64:.0f}/64 k4={abs(e4o-e4n)*64:.0f}/64",
          flush=True)

del m32, gf32
torch.cuda.empty_cache()
m128, gf128 = bench("bdh128d_f3_s0", 16)
