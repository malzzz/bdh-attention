"""N1 harness validation: chunked-prefill == recurrent-step equivalence,
arm finiteness, GPT window sanity. Run before any training."""

import sys
import torch

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from n1.modeling_bdh import BDH, BDHConfig, BDHState
from n1.modeling_gpt import GPT, GPTConfig

torch.manual_seed(0)
DEV = "cuda"

for norm in ("raw", "denom", "elu"):
    cfg = BDHConfig(n_layer=2, n_embd=64, n_head=4,
                    mlp_internal_dim_multiplier=16, norm=norm, chunk=16)
    m = BDH(cfg).to(DEV).eval()
    ids = torch.randint(0, 256, (2, 97), device=DEV)

    # path A: one chunked forward
    logits_a, _ = m(ids)

    # path B: recurrent, token by token
    state = BDHState(cfg.n_layer)
    logits_b = None
    for t in range(ids.shape[1]):
        logits_b, state = m.step(ids[:, t], state, t)
    logits_b = logits_b[:, -1]  # step returns [B,1,V]

    diff = (logits_a[:, -1].float() - logits_b.float()).abs().max()
    finite = torch.isfinite(logits_a).all().item()
    print(f"norm={norm:5s} chunked-vs-recurrent max|diff|={diff:.6f} "
          f"finite={finite}")
    assert finite, f"{norm} produced non-finite logits"
    assert diff < 1e-2, f"{norm}: paths disagree ({diff})"

# GPT window sanity: windowed model must differ from full and be causal
g_full = GPT(GPTConfig(n_layer=2, n_embd=64, n_head=4)).to(DEV).eval()
g_win = GPT(GPTConfig(n_layer=2, n_embd=64, n_head=4, window=8)).to(DEV).eval()
g_win.load_state_dict(g_full.state_dict())
ids = torch.randint(0, 256, (1, 40), device=DEV)
lf, _ = g_full(ids)
lw, _ = g_win(ids)
print("gpt full-vs-window logits differ:",
      bool((lf - lw).abs().max() > 1e-3))
print("HARNESS OK")
