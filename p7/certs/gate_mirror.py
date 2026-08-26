"""R14 mirror equivalence gate — runs BEFORE any certificate counts.

Validates the certificate mirrors against p7/modeling.py's forward (the
architecture every 8B arm actually trains), both norms, RoPE on:

  lane A  pristine bdh-investigation BDHLevel vs p7 stateful forward
          (nh=1, raw — the only configuration the pristine mirror claims);
  lane B  MirrorBDH (p7/certs/mirror_ext.py) vs p7 stateful AND fast
          forwards, {raw, denom} × nh {1, 8}, random weights, 3 seeds,
          T=200 (crosses the C=128 chunk boundary of the stateful path);
  lane C  MirrorBDH vs p7 stateful forward on TRAINED checkpoints
          (ckpt_bdh32r_f3_s0 raw, ckpt_bdh32d_f3_s0x denom) over held-out
          K=4 episodes — max|Δlogit|, relative error, argmax flips at all
          positions and at the answer position.

The bdh-investigation README's 6e-8 is vs the official repo; the numbers
here are vs OUR trainer (fp32) and are the ones the certificates inherit.
Output committed to results/p8/certs/gate_mirror.json.

Usage:  PYTHONPATH=/data/alchemical-rabbit/bdh-attention python p7/certs/gate_mirror.py
"""

import json
import os
import sys

import torch

sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
sys.path.insert(0, "/data/alchemical-rabbit/bdh-investigation/constructions")  # READ-ONLY

from p7.modeling import BDH, BDHConfig                     # noqa: E402
from p7.certs.mirror_ext import MirrorBDH, from_p7, logits_from  # noqa: E402
from bdh_level import BDHLevel                             # noqa: E402

OUT = "/data/alchemical-rabbit/bdh-attention/results/p8/certs/gate_mirror.json"
CKPTS = {
    "raw": "/data/alchemical-rabbit/bdh-attention/results/p7/ckpt_bdh32r_f3_s0.pt",
    "denom": "/data/alchemical-rabbit/bdh-attention/results/p7/ckpt_bdh32d_f3_s0x.pt",
}
# Gate bar (stated here, frozen in certificates.md): max relative logit
# error <= 1e-4 per row, and zero argmax flips on trained checkpoints.
REL_BAR = 1e-4


def metrics(lp7: torch.Tensor, lmir: torch.Tensor) -> dict:
    lp7 = lp7.double()
    d = (lp7 - lmir).abs()
    flips = int((lp7.argmax(-1) != lmir.argmax(-1)).sum().item())
    return {"max_abs": d.max().item(),
            "max_rel": (d.max() / lp7.abs().max()).item(),
            "argmax_flips_all_pos": flips,
            "n_pos": lp7.shape[0]}


def lane_A():
    rows = []
    for seed in (0, 1, 2):
        for L in (1, 2):
            torch.manual_seed(seed)
            cfg = BDHConfig(n_layer=L, n_embd=64, n_head=1,
                            mlp_internal_dim_multiplier=32, vocab_size=61,
                            norm="raw", rope=True)
            m = BDH(cfg).eval()
            idx = torch.randint(0, cfg.vocab_size, (1, 200))
            with torch.no_grad():
                lp7, _ = m(idx)                                # stateful
            lvl = BDHLevel(m.encoder[0].detach(), m.encoder_v[0].detach(),
                           m.decoder.detach(), n_layer=L, rope=True)
            out = lvl.forward(m.embed(idx)[0].detach(), input_ln=True)
            lmir = out @ m.lm_head.weight.detach().double().t()
            r = {"seed": seed, "n_layer": L, **metrics(lp7[0], lmir)}
            rows.append(r)
            print(f"  A seed={seed} L={L}: max_abs {r['max_abs']:.3e} "
                  f"rel {r['max_rel']:.3e} flips {r['argmax_flips_all_pos']}")
    return rows


def lane_B():
    rows = []
    for seed in (0, 1, 2):
        for norm in ("raw", "denom"):
            for nh in (1, 8):
                torch.manual_seed(seed)
                cfg = BDHConfig(n_layer=6, n_embd=64, n_head=nh,
                                mlp_internal_dim_multiplier=32,
                                vocab_size=61, norm=norm, rope=True)
                m = BDH(cfg).eval()
                idx = torch.randint(0, cfg.vocab_size, (1, 200))
                with torch.no_grad():
                    lp7s, _ = m(idx)                           # stateful
                    lp7f, _ = m(idx, need_state=False)         # fast path
                mir = from_p7(m)
                out = mir.forward(m.embed(idx)[0].detach(), input_ln=True)
                lmir = logits_from(m, out)
                r = {"seed": seed, "norm": norm, "n_head": nh,
                     "vs_stateful": metrics(lp7s[0], lmir),
                     "vs_fast": metrics(lp7f[0], lmir)}
                rows.append(r)
                print(f"  B seed={seed} {norm} nh={nh}: stateful "
                      f"abs {r['vs_stateful']['max_abs']:.3e} rel "
                      f"{r['vs_stateful']['max_rel']:.3e} flips "
                      f"{r['vs_stateful']['argmax_flips_all_pos']} | fast "
                      f"rel {r['vs_fast']['max_rel']:.3e}")
    return rows


def load_cpu(path):
    """Load a p7 BDH checkpoint on CPU (battery.load pins cuda)."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    assert sd["args"]["model"] == "bdh"
    m = BDH(BDHConfig(**sd["cfg"]))
    m.load_state_dict(sd["model"])
    return m.eval()


def lane_C(n_eps=3):
    from p7.data import V, eval_episodes
    rows = []
    for norm, path in CKPTS.items():
        m = load_cpu(path)
        assert m.config.norm == norm
        mir = from_p7(m)
        eps = eval_episodes(781, 4, n_eps, pool="heldout")
        for i, ep in enumerate(eps):
            ids = V.enc(ep["ctx"] + ep["probe"])
            idx = torch.tensor(ids).view(1, -1)
            with torch.no_grad():
                lp7, _ = m(idx)
            out = mir.forward(m.embed(idx)[0].detach(), input_ln=True)
            lmir = logits_from(m, out)
            mt = metrics(lp7[0], lmir)
            ans_flip = int(lp7[0, -1].argmax().item()
                           != lmir[-1].argmax().item())
            r = {"ckpt": os.path.basename(path), "norm": norm,
                 "episode": i, "T": idx.shape[1],
                 "answer_argmax_flip": ans_flip, **mt}
            rows.append(r)
            print(f"  C {norm} ep{i} T={r['T']}: max_abs {r['max_abs']:.3e}"
                  f" rel {r['max_rel']:.3e} flips/all "
                  f"{r['argmax_flips_all_pos']}/{r['n_pos']} "
                  f"ans_flip {ans_flip}")
    return rows


def main():
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    print("lane A: pristine BDHLevel vs p7 stateful (nh=1, raw)")
    a = lane_A()
    print("lane B: MirrorBDH vs p7 stateful+fast (norm x nh grid)")
    b = lane_B()
    print("lane C: MirrorBDH vs p7 on trained checkpoints")
    c = lane_C()
    worst_rel = max(
        [r["max_rel"] for r in a]
        + [r[k]["max_rel"] for r in b for k in ("vs_stateful", "vs_fast")]
        + [r["max_rel"] for r in c])
    flips = sum(r["argmax_flips_all_pos"] + r["answer_argmax_flip"]
                for r in c)
    verdict = {"worst_max_rel": worst_rel, "rel_bar": REL_BAR,
               "trained_ckpt_argmax_flips": flips,
               "pass": bool(worst_rel <= REL_BAR and flips == 0)}
    print(f"GATE: worst max_rel {worst_rel:.3e} (bar {REL_BAR:.0e}), "
          f"trained-ckpt argmax flips {flips} -> "
          f"{'PASS' if verdict['pass'] else 'FAIL'}")
    blob = {"date": "2026-08-16",
            "platform": {"torch": torch.__version__, "device": "cpu",
                         "mirror_dtype": "float64", "p7_dtype": "float32"},
            "lane_A_pristine_vs_p7": a, "lane_B_mirrorext_vs_p7": b,
            "lane_C_trained_ckpts": c, "verdict": verdict}
    with open(OUT, "w") as f:
        json.dump(blob, f, indent=1)
    print(f"[saved {OUT}]")
    return verdict["pass"]


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
