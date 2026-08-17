"""End-to-end smoke of the 8E.2 stages on a tiny CPU model.

Exercises disc -> norms -> o4 -> causal -> analyze with a 3-level,
N=16-per-head BDH and a 12-episode corpus, so every code path (including
the null, the harvest, the m-curve and the bootstrap) runs before any GPU
time is spent.  Not a measurement.

Run: PYTHONPATH=. P8E2_DEV=cpu CUDA_VISIBLE_DEVICES= \
     python p8e2/test_pipeline.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import types

import numpy as np
import torch

from p7.modeling import BDH, BDHConfig
from p7.data import V

import p8e2.run_8e2 as R
import p8e2.run_causal as RC
from p8e2 import corpora as CO

TMP = os.environ.get("P8E2_TMP", "/tmp/p8e2_smoke")


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP, exist_ok=True)
    R.OUT = RC.OUT = TMP
    R.N_DISC_EP = 12
    R.N_SHUF = 6
    R.TOPK = 8
    R.M_CURVE = RC.M_CURVE = [1, 4, 8]
    R.M_BAR = RC.M_BAR = 8
    R.R_RAND = RC.R_RAND = 3

    torch.manual_seed(0)
    cfg = BDHConfig(n_layer=3, n_embd=32, n_head=4, vocab_size=V.size,
                    mlp_internal_dim_multiplier=2, norm="raw", rope=True)
    model = BDH(cfg).to(R.DEV).eval()
    R.load_arm = lambda arm: (model, {"tag": "tiny"}, {"cfg": {}})

    a = argparse.Namespace(arm="t", levels=[0, 1, 2], batch=3, force=False,
                           n=4, c0=0, c1=2, nep=4, stage="causal")
    R.stage_disc(a)
    R.stage_norms(argparse.Namespace(**{**vars(a), "n": 4}))
    # fabricate an O2 profile so O4 has something to register on
    for arm in ("i1", "i2"):
        json.dump({"conditions": {"noop": {"em": 0.9},
                                  **{f"del_fact_L{l}": {"em": 0.9 - 0.05 * l}
                                     for l in range(6)}}},
                  open(f"{TMP}/surgery_m128_{arm}_k4.json", "w"))
    RC.stage_o4(a)
    lst = json.load(open(f"{TMP}/o4_level.json"))["lstar"]
    assert lst == 5, lst
    json.dump({"lstar": 2}, open(f"{TMP}/o4_level.json", "w"))
    RC.stage_causal(a)
    import p8e2.analyze as AN
    AN.OUT = TMP
    AN.M_BAR = RC.M_BAR
    AN.M_CURVE = RC.M_CURVE
    thr, real, js = AN.thresholds("t")
    mm = AN.m1_m2("t", thr)
    cs = AN.causal_stats("t")
    assert "pi_all" in thr and "z_elig" in thr, list(thr)
    assert cs["M3"]["ceiling_lstar"] is not None
    for k in ("M3", "M4", "M5", "M6", "M7", "m_curve"):
        assert k in cs, k
    print("thresholds pi_elig p95 = %.3f" % thr["pi_elig"]["global_p95"])
    print("M1 (pi_elig) units l>=1:", mm["pi_elig"]["M1_units_l_ge_1"])
    print("causal conditions:", sorted(cs["per_condition_mean"])[:8], "...")
    print("M3", {k: round(v, 3) for k, v in cs["M3"].items()
                 if isinstance(v, float)})
    print("M7", {k: round(v, 3) for k, v in cs["M7"].items()
                 if isinstance(v, float)})
    print("ALL 8E2 PIPELINE SMOKE PASS")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
