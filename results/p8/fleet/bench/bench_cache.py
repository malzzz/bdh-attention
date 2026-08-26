"""Session E: candidate 8 — time-to-first-step per L, cold vs warm
persistent TORCHINDUCTOR_CACHE_DIR. One process per arm (driver re-runs)."""
import sys, time, torch
import torch._dynamo as dyn
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from p7.data import V
from p7.modeling import BDH, BDHConfig

dyn.config.cache_size_limit = 16
torch.manual_seed(0)
cfg = BDHConfig(n_layer=10, n_embd=256, n_head=8,
                mlp_internal_dim_multiplier=32, vocab_size=V.size)
m = BDH(cfg).cuda()
idx = torch.randint(2, V.size, (16, 512), device="cuda")
fwd = torch.compile(m)

t00 = time.time()
for L in (4, 5, 6):
    t = time.time()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, _ = fwd(idx, need_state=False, n_layer_override=L)
        loss = logits.float().pow(2).mean()
    loss.backward()
    torch.cuda.synchronize()
    m.zero_grad()
    print(f"L={L}: time-to-first-step {time.time()-t:6.1f}s", flush=True)
print(f"total 3-graph warm-all {time.time()-t00:.1f}s", flush=True)
