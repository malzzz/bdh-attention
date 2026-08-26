"""Capture golden B0 logits from the PRE-KERNEL modeling.py.

Was run at HEAD 2cb774e, BEFORE the K1 kernel landed in p7/modeling.py;
regenerating requires checking that revision out (the point is bitwise
identity of the post-kernel erase='none' path against the pre-kernel
code). Output golden_b0_logits.pt is repo-policy-untracked (*.pt);
identity pinned in kernel_b1.md:
sha256 fba7366c78fe36fcc083ba5b2957dadd4286139ecb4585a6bc621f7ec1b0c402.

The kernel_b1 harness test test_erase_none_golden asserts erase='none'
reproduces these bitwise (torch.equal) on the phase's pinned platform
(RTX 4090, torch 2.13.0+cu126, driver 580.178.04). Both norms, rope on,
fast + stateful paths, fp32 no-grad eval; state-dict key list pinned
alongside.
"""
import subprocess, sys
import torch
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
from p7.data import V
from p7.modeling import BDH, BDHConfig

OUT = "/data/alchemical-rabbit/bdh-attention/results/p8/bench/golden_b0_logits.pt"

git = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                     capture_output=True, text=True,
                     cwd="/data/alchemical-rabbit/bdh-attention").stdout.strip()
drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                      "--format=csv,noheader"], capture_output=True,
                     text=True).stdout.strip()
torch.manual_seed(123)
ids = torch.randint(2, V.size, (2, 200), device="cuda")
payload = {"ids": ids.cpu(), "git": git, "torch": torch.__version__,
           "driver": drv, "gpu": torch.cuda.get_device_name(0),
           "vocab": V.size, "seed": 0}
for norm in ("raw", "denom"):
    torch.manual_seed(0)
    cfg = BDHConfig(n_layer=6, n_embd=256, n_head=8,
                    mlp_internal_dim_multiplier=32, vocab_size=V.size,
                    norm=norm)
    m = BDH(cfg).cuda().eval()
    with torch.no_grad():
        fast, _ = m(ids, need_state=False)
        stf, _ = m(ids)
    payload[f"fast_{norm}"] = fast.cpu()
    payload[f"stateful_{norm}"] = stf.cpu()
    payload[f"sd_keys_{norm}"] = sorted(m.state_dict().keys())
    print(f"{norm}: fast max|logit| {fast.abs().max().item():.4f}, "
          f"stateful max {stf.abs().max().item():.4f}, "
          f"{len(payload[f'sd_keys_{norm}'])} sd keys")
torch.save(payload, OUT)
print(f"golden written: {OUT} @ {git}, {drv}")
