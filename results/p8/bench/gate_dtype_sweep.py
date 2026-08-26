"""Gate dtype A/B sweep — closes the perf_review item-1 pre-registration
gaps (norope checkpoints unswept; low-EM coverage) before any P8 launch.

Lanes per checkpoint, K in {1,4}, n=256 (first 64 episodes == the P7 n=64
draw, so @64 columns reproduce the review's bench_gate.py rows):
  A  ref     : P7 production gate, eager fp32, variable pad (clean_gate_ref)
  B  bf16    : fast lane, fixed-pad-512 compiled bf16 (phase default)
  C  fp32c   : fast lane, compiled fp32 (--gate-fp32 fallback)
Reported: EM per lane @64/@256, argmax flips vs lane A (pred disagreement,
counts compensating flips that EM deltas hide), and EM-affecting flips.
Timing anchors on the two review checkpoints. Output committed next to
this script; table + dtype decision in results/p8/prereg/gate_dtype.md.
"""
import os, subprocess, sys, time
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention")
sys.path.insert(0, "/data/alchemical-rabbit/bdh-attention/review")
import torch
from p7.gates import GateRunner, clean_gate_ref
from p7.modeling import BDH, BDHConfig
from gpt_rope import RoPEGPT, RoPEGPTConfig

RES = "/data/alchemical-rabbit/bdh-attention/results/p7"
N = 256

BDH_TAGS = ["bdh32d_f3_s0", "bdh32d_f3_s0x", "bdh32d_f3_s1", "bdh32d_f3_s2",
            "bdh32d_f3_s2x", "bdh32d_s0", "bdh32r_f3_s0", "bdh32r_f3_s1",
            "bdh32r_s0", "bdh32dnorope_f3_s0", "bdh32dnorope_f3_s1",
            "bdh32dnorope_f3_s1x", "bdh128d_f3_s0"]
GPT_TAGS = ["ropegpt_f3_s0", "ropegpt_f3_s1", "ropegpt_f2_s0", "ropegpt_s0",
            "gpttrunc_s0"]


def load(tag):
    ck = torch.load(f"{RES}/ckpt_{tag}.pt", map_location="cpu",
                    weights_only=False)
    is_bdh = "mlp_internal_dim_multiplier" in ck["cfg"]
    trunc = (ck.get("args") or {}).get("trunc")
    return ck, is_bdh, trunc


def sweep(tag, model, is_bdh, runners, trunc, gb):
    rows = []
    for K in (1, 4):
        rp, rg = clean_gate_ref(model, K, n=N, trunc=trunc, batch=gb,
                                is_bdh=is_bdh, device="cuda",
                                return_preds=True)
        model.eval()
        out = {"A": rp}
        for name, r in runners.items():
            out[name] = r.preds(K, n=N, trunc=trunc, batch=gb)[0].tolist()
        line = f"{tag:22s} K={K}"
        for name in ("A", "B", "C"):
            p = out[name]
            em64 = sum(a == b for a, b in zip(p[:64], rg[:64])) / 64
            em = sum(a == b for a, b in zip(p, rg)) / N
            line += f" | {name} {em64:.4f}/{em:.4f}"
            if name != "A":
                f64 = sum(a != b for a, b in zip(p[:64], rp[:64]))
                f = sum(a != b for a, b in zip(p, rp))
                h = sum((a == g) != (b == g)
                        for a, b, g in zip(p, rp, rg))
                line += f" fl {f64}/64 {f}/{N} (em-fl {h})"
        print(line, flush=True)
        rows.append(line)
    return rows


def timing(tag, model, is_bdh, fast, trunc, gb, n, label, reps=3):
    clean_gate_ref(model, 1, n=n, trunc=trunc, batch=gb, is_bdh=is_bdh,
                   device="cuda")
    model.eval()
    fast.gate(1, n=n, trunc=trunc, batch=gb)
    fast.gate(4, n=n, trunc=trunc, batch=gb)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        clean_gate_ref(model, 1, n=n, trunc=trunc, batch=gb, is_bdh=is_bdh,
                       device="cuda")
        clean_gate_ref(model, 4, n=n, trunc=trunc, batch=gb, is_bdh=is_bdh,
                       device="cuda")
    torch.cuda.synchronize(); d_ref = (time.time() - t) / reps
    model.eval()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(reps):
        fast.gate(1, n=n, trunc=trunc, batch=gb)
        fast.gate(4, n=n, trunc=trunc, batch=gb)
    torch.cuda.synchronize(); d_f = (time.time() - t) / reps
    print(f"timing {tag} n={n}: ref {d_ref * 1000:.1f} ms/pair, {label} "
          f"{d_f * 1000:.1f} ms/pair, {d_ref / d_f:.2f}x", flush=True)


def main():
    drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                          "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    print(f"torch {torch.__version__} cuda {torch.version.cuda} "
          f"driver {drv} gpu {torch.cuda.get_device_name(0)}")
    print(f"n={N} seed 777 pool heldout; EM @64/@256; fl = argmax flips "
          f"vs lane A; em-fl = EM-affecting flips @{N}", flush=True)
    groups: dict[tuple, list] = {}
    for tag in BDH_TAGS + GPT_TAGS:
        ck, is_bdh, trunc = load(tag)
        groups.setdefault((is_bdh,) + tuple(sorted(ck["cfg"].items())),
                          []).append((tag, trunc))
    for key, tags in groups.items():
        is_bdh = key[0]
        cfg = dict(key[1:])
        if is_bdh:
            model = BDH(BDHConfig(**cfg)).cuda().eval()
            gb = 16 if cfg["mlp_internal_dim_multiplier"] >= 64 else 64
        else:
            model = RoPEGPT(RoPEGPTConfig(**cfg)).cuda().eval()
            gb = 64
        runners = {"B": GateRunner(model, is_bdh, fp32=False),
                   "C": GateRunner(model, is_bdh, fp32=True)}
        for tag, trunc in tags:
            ck, _, _ = load(tag)
            model.load_state_dict(ck["model"])
            model.eval()
            sweep(tag, model, is_bdh, runners, trunc, gb)
            if tag == "bdh32d_f3_s0x":
                timing(tag, model, is_bdh, runners["B"], trunc, gb, 64,
                       "bf16 fast")
                timing(tag, model, is_bdh, runners["B"], trunc, gb, N,
                       "bf16 fast")
                timing(tag, model, is_bdh, runners["C"], trunc, gb, N,
                       "fp32c fast")
            if tag == "bdh128d_f3_s0":
                timing(tag, model, is_bdh, runners["B"], trunc, gb, 64,
                       "bf16 fast")
        del model, runners
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
