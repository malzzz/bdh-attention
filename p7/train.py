"""P7 trainer (P7_DESIGN §2-3).

Fixes relative to n2/train.py, all pre-registered:
  - model config built from explicit args and saved as the CONSTRUCTED
    config (asdict), with a save->reload->assert round trip. No vars(args)
    lies (the seed-1 depth trap).
  - clean gate: context = facts+filler+probe; the answer token appears
    exactly once, inside the probed fact (as a recall task requires) —
    never in the probe and never teacher-forced after it; held-out
    pairings, n=64, K=1 and K=4 reported separately.
  - train-to-criterion: gate_k4 >= 0.9 twice consecutively -> +2k steps ->
    stop. Cosine schedule fixed to the cap regardless of stop step.
  - checkpoint filename encodes {model}{mult}{norm}{rope}{trunc}_{seed}.

P8 additions (P8_DESIGN):
  - seed split (8D.1/M17): --seed-init drives torch/cuda manual_seed,
    --seed-data drives the Streamer; both default to --seed (backward
    compatible: old invocations produce the identical run). Both logged
    in the run-header json line.
  - full resume (§2.7/O8): --resume-full continues a run exactly
    (model+opt+streamer RNG/buffers/stage+criterion state+elapsed);
    mutually exclusive with --resume-warm (§6d semantics: weights only,
    curriculum ramp replays from stage 0). --resume is a deprecated
    alias for --resume-warm. Full checkpoints are atomic, rolling
    last-2, on --ckpt-every cadence decoupled from the gate branch
    (O14). Any resume asserts saved cfg == current cfg (full resume
    also schedule-critical args); --allow-cfg-change downgrades the
    assert to a logged diff. dt logs cumulative elapsed across resumes.
  - per-instance jsonl (O9): {tag}.{host}.{uuid8}.jsonl, uuid fresh per
    process; header stamps host/wheel/cuda/driver/GPU (two instances can
    never interleave one file; a committed merge utility dedups). Step
    record keys unchanged. Model .pt saves are atomic with no per-save
    load-back verify (perf_review item 11; cfg integrity is enforced by
    the resume-time cfg assert instead).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
import uuid

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from p7.data import V, Streamer, eval_episodes
from p7.modeling import BDH, BDHConfig

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "review"))
from gpt_rope import RoPEGPT, RoPEGPTConfig

DEVICE = "cuda"


@torch.no_grad()
def clean_gate(model, K: int, n: int = 64, seed: int = 777,
               trunc: int | None = None, batch: int = 64,
               is_bdh: bool = False, device: str = DEVICE) -> float:
    """Held-out-pairing clean EM: argmax after the probe == value.
    Batched with right-padding — exact under strict causality (logits at
    position t depend only on tokens <= t); read at each row's own last
    real index."""
    model.eval()
    eps = eval_episodes(seed + K, K, n, pool="heldout")
    seqs = [V.enc(ep["ctx"] + ep["probe"]) for ep in eps]
    if trunc is not None:
        seqs = [s[-trunc:] for s in seqs]
    golds = [V.stoi[ep["answer"]] for ep in eps]
    hits = 0
    for i in range(0, n, batch):
        chunk = seqs[i:i + batch]
        L = max(len(s) for s in chunk)
        x = torch.zeros((len(chunk), L), device=device, dtype=torch.long)
        for j, s in enumerate(chunk):
            x[j, :len(s)] = torch.tensor(s, device=device)
        logits = model(x, need_state=False)[0] if is_bdh else model(x)[0]
        for j, s in enumerate(chunk):
            if int(logits[j, len(s) - 1].argmax()) == golds[i + j]:
                hits += 1
    model.train()
    return hits / n


def build_model(args, device: str = DEVICE):
    if args.model == "bdh":
        cfg = BDHConfig(n_layer=args.n_layer_bdh, n_embd=args.n_embd,
                        n_head=args.nh, mlp_internal_dim_multiplier=args.mult,
                        vocab_size=V.size, norm=args.norm, rope=args.rope,
                        grad_ckpt=args.grad_ckpt)
        return BDH(cfg).to(device), cfg
    cfg = RoPEGPTConfig(n_layer=args.n_layer_gpt, n_embd=args.n_embd,
                        n_head=8, block_size=args.block + 1,
                        vocab_size=V.size)
    return RoPEGPT(cfg).to(device), cfg


# schedule-critical args: a full resume with any of these changed silently
# corrupts the continued run (cosine shape, stream, mixture) — O8.
CRITICAL_ARGS = ("model", "mult", "norm", "rope", "nh", "n_layer_bdh",
                 "n_layer_gpt", "n_embd", "trunc", "cap", "batch", "accum",
                 "block", "lr", "k_hi", "recipe", "seed_data")


def check_cfg(prev: dict, cfg_d: dict, args, full: bool) -> None:
    """Assert saved cfg == current cfg on ANY resume (silent mismatched
    loads succeed today — verified live corruption hazard, rev_ops O8).
    Full resume also checks CRITICAL_ARGS. --allow-cfg-change downgrades
    to a logged diff (warm extensions legitimately change cap/lr)."""
    pc = prev.get("cfg") or {}
    diffs = [f"cfg.{k}: saved={pc.get(k)!r} current={cfg_d.get(k)!r}"
             for k in sorted(set(pc) | set(cfg_d))
             if pc.get(k) != cfg_d.get(k)]
    if full:
        pa = prev.get("args") or {}
        diffs += [f"args.{k}: saved={pa.get(k)!r} "
                  f"current={getattr(args, k, None)!r}"
                  for k in CRITICAL_ARGS
                  if k in pa and pa.get(k) != getattr(args, k, None)]
    if diffs:
        msg = "resume cfg mismatch:\n  " + "\n  ".join(diffs)
        if not args.allow_cfg_change:
            raise SystemExit(msg + "\n(pass --allow-cfg-change to load "
                             "anyway; the diff will be logged)")
        print(f"WARNING --allow-cfg-change: {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["bdh", "gptrope"], required=True)
    ap.add_argument("--mult", type=int, default=32)
    ap.add_argument("--norm", choices=["raw", "denom"], default="denom")
    ap.add_argument("--rope", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--nh", type=int, default=8)
    ap.add_argument("--n-layer-bdh", type=int, default=6)
    ap.add_argument("--n-layer-gpt", type=int, default=12)
    ap.add_argument("--n-embd", type=int, default=256)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--trunc", type=int, default=None,
                    help="data-level truncation (the honest floor arm)")
    ap.add_argument("--cap", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-init", type=int, default=None,
                    help="torch/cuda init seed (default: --seed)")
    ap.add_argument("--seed-data", type=int, default=None,
                    help="Streamer data seed (default: --seed)")
    ap.add_argument("--k-hi", type=int, default=4)
    ap.add_argument("--recipe", choices=["f1", "f2", "f3"], default="f1")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--resume-warm", default=None,
                    help="warm restart from checkpoint: weights only, "
                         "curriculum ramp replays from stage 0 "
                         "(P7_DESIGN §6d)")
    ap.add_argument("--resume", dest="resume_alias", default=None,
                    help="DEPRECATED alias for --resume-warm")
    ap.add_argument("--resume-full", default=None,
                    help="exact continuation from a full_{tag}.pt "
                         "checkpoint (P8_DESIGN §2.7/O8)")
    ap.add_argument("--allow-cfg-change", action="store_true",
                    help="downgrade resume cfg mismatch to a logged diff")
    ap.add_argument("--ckpt-every", type=int, default=1000,
                    help="full-checkpoint cadence, decoupled from gates")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gate-every", type=int, default=500)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default="results/p7")
    args = ap.parse_args()

    if args.seed_init is None:
        args.seed_init = args.seed
    if args.seed_data is None:
        args.seed_data = args.seed
    if args.resume_alias:
        print("WARNING: --resume is deprecated, use --resume-warm",
              flush=True)
        if args.resume_warm:
            ap.error("--resume and --resume-warm both given")
        args.resume_warm = args.resume_alias
    if args.resume_full and args.resume_warm:
        ap.error("--resume-full and --resume-warm are mutually exclusive")
    torch.manual_seed(args.seed_init)
    os.makedirs(args.outdir, exist_ok=True)
    device = args.device
    model, cfg = build_model(args, device)
    cfg_d = dict(cfg.__dict__ if not hasattr(model, "cfg_dict")
                 else model.cfg_dict())
    if args.resume_warm:
        prev = torch.load(args.resume_warm, map_location="cpu",
                          weights_only=False)
        check_cfg(prev, cfg_d, args, full=False)
        model.load_state_dict(prev["model"])
        print(f"warm restart from {args.resume_warm} "
              f"(step {prev.get('step')}); curriculum ramp replays from "
              f"stage 0", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(
                             os.path.abspath(__file__)))).stdout.strip()
    run_id = uuid.uuid4().hex[:8]
    host = socket.gethostname()
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=10).stdout.strip().splitlines()[0]
    except Exception:
        driver = "unknown"
    gpu = torch.cuda.get_device_name(0) \
        if device == "cuda" and torch.cuda.is_available() else "cpu"
    log_path = os.path.join(args.outdir,
                            f"{args.tag}.{host}.{run_id}.jsonl")
    header = {"header": 1, "tag": args.tag, "uuid": run_id, "host": host,
              "seed": args.seed, "seed_init": args.seed_init,
              "seed_data": args.seed_data, "params": n_params,
              "vocab": V.size, "git": git, "torch": torch.__version__,
              "cuda": torch.version.cuda, "driver": driver, "gpu": gpu,
              "args": vars(args)}
    print(json.dumps(header), flush=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(header) + "\n")

    is_bdh = args.model == "bdh"
    fwd_model = model
    if args.compile:
        try:
            fwd_model = torch.compile(model)
        except Exception as e:      # compile is an optimization, never a gate
            print(f"torch.compile failed, running eager: {e}", flush=True)

    def train_logits(xb):
        if is_bdh:
            return fwd_model(xb, need_state=False)[0]
        return fwd_model(xb)[0]

    stream = Streamer(args.seed_data + 1, k_hi=args.k_hi, trunc=args.trunc,
                      recipe=args.recipe)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.1)
    it0, consec0, stop_at0, elapsed0 = 0, 0, None, 0.0
    if args.resume_full:
        fc = torch.load(args.resume_full, map_location="cpu",
                        weights_only=False)
        check_cfg(fc, cfg_d, args, full=True)
        model.load_state_dict(fc["model"])
        opt.load_state_dict(fc["opt"])
        st = fc["stream"]
        stream.rng.setstate(st["rng"])
        stream.buf_ids = list(st["buf_ids"])
        stream.buf_mask = list(st["buf_mask"])
        stream.buf_dist = list(st["buf_dist"])
        stream.set_stage(st["gap_hi"], st["long_tail"])
        torch.set_rng_state(fc["torch_rng"])
        if device == "cuda" and fc.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(fc["cuda_rng"])
        it0, consec0 = fc["it"] + 1, fc["consec"]
        stop_at0, elapsed0 = fc["stop_at"], fc["elapsed"]
        print(f"full resume from {args.resume_full} at it={fc['it']} "
              f"(consec={consec0} stop_at={stop_at0} "
              f"elapsed={elapsed0:.1f}s)", flush=True)
    warmup = 200

    def get_lr(it):
        if it < warmup:
            return args.lr * (it + 1) / warmup
        r = (it - warmup) / max(1, args.cap - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r)))

    ckpt_path = os.path.join(args.outdir, f"ckpt_{args.tag}.pt")
    full_path = os.path.join(args.outdir, f"full_{args.tag}.pt")

    def save(step):
        # atomic, no load-back verify (perf item 11; resume asserts cfg)
        tmp = ckpt_path + ".tmp"
        torch.save({"model": model.state_dict(), "cfg": cfg_d,
                    "args": vars(args), "git": git, "step": step,
                    "n_params": n_params}, tmp)
        os.replace(tmp, ckpt_path)

    def save_full(it):
        """Atomic (tmp + os.replace), rolling last-2 (.prev)."""
        payload = {"model": model.state_dict(), "opt": opt.state_dict(),
                   "it": it, "consec": consec, "stop_at": stop_at,
                   "stream": {"rng": stream.rng.getstate(),
                              "buf_ids": list(stream.buf_ids),
                              "buf_mask": list(stream.buf_mask),
                              "buf_dist": list(stream.buf_dist),
                              "gap_hi": stream.gap_hi,
                              "long_tail": stream.long_tail},
                   "torch_rng": torch.get_rng_state(),
                   "cuda_rng": (torch.cuda.get_rng_state_all()
                                if device == "cuda" else None),
                   "elapsed": elapsed0 + time.time() - t0,
                   "cfg": cfg_d, "args": vars(args), "git": git}
        tmp = full_path + ".tmp"
        torch.save(payload, tmp)
        if os.path.exists(full_path):
            os.replace(full_path, full_path + ".prev")
        os.replace(tmp, full_path)

    t0 = time.time()
    consec = consec0
    stop_at = stop_at0
    it = it0
    while it < args.cap:
        if args.recipe == "f3":
            if it < 2000:
                stream.set_stage(0, False)
            elif it < 10000:
                stream.set_stage(round(8 * (it - 2000) / 8000), False)
            else:
                stream.set_stage(8, True)
        for g in opt.param_groups:
            g["lr"] = get_lr(it)
        opt.zero_grad()
        for _ in range(args.accum):
            xb, yb, mb = stream.batch(args.batch, args.block, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = train_logits(xb)
                ce = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                     yb.view(-1), reduction="none")
                loss = (ce * mb.view(-1)).sum() / mb.sum().clamp_min(1)
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % args.gate_every == 0 or it == args.cap - 1 \
                or (stop_at is not None and it >= stop_at):
            gb = 16 if (is_bdh and args.mult >= 64) else 64
            g1 = clean_gate(model, 1, trunc=args.trunc, is_bdh=is_bdh,
                            batch=gb, device=device)
            g4 = clean_gate(model, 4, trunc=args.trunc, is_bdh=is_bdh,
                            batch=gb, device=device)
            rec = {"it": it, "loss": float(loss.detach()), "gate_k1": g1,
                   "gate_k4": g4, "lr": get_lr(it),
                   "dt": round(elapsed0 + time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if stop_at is None:
                consec = consec + 1 if g4 >= 0.9 else 0
                if consec >= 2:
                    stop_at = it + 2000
                    print(f"criterion met at {it}; consolidating to "
                          f"{stop_at}", flush=True)
            if it % 4000 == 0:
                save(it)
        if it % args.ckpt_every == 0:
            save_full(it)
        if stop_at is not None and it >= stop_at:
            break
        it += 1

    save(it)
    print(f"done tag={args.tag} it={it} "
          f"censored={stop_at is None and it >= args.cap - 1}", flush=True)


if __name__ == "__main__":
    main()
