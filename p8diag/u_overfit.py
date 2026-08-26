"""R0 — the optimization-sanity rung that gates ALL vg3 U ladder spend.

task_designs.md §A3.7 R0: "u_diag_overfit train-EM < 0.99 => an
optimization defect in the aligned single-token lane: HALT ladder spend
and audit before any lever conclusion is drawn. No other row is read
until this rung is green."

The question is deliberately small: can the ladder's OWN control model,
optimizer and supervision lane drive 512 FIXED gate-cell episodes to
memorization? It trains on the episodes it scores, so it is not a
capability read and it carries no generalization claim of any kind —
it separates "the U task is not being learned" from "this training lane
cannot fit U-shaped rows at all".

Everything below the argparse defaults is pre-registered in
task_designs.md Amendment 3 correction §A3C.8 (the verifier's finding 8:
the rung that gates the wave had four open degrees of freedom — model
size, lr, init seed, retry policy). The defaults ARE the registered
protocol; every one of them is the ladder control row's own value:

  model        gptrope, n_layer 12, n_embd 256, n_head 8, block 512,
               V3.1 vocab  == p7/train.py --model gptrope defaults, the
               config every u_diag_* row trains
  optimizer    AdamW(lr 2e-3, betas 0.9/0.95, wd 0.1), grad-clip 1.0,
               200-step linear warmup then cosine to 0.1x over --steps
               == p7/train.py's own optimizer and get_lr shape at
               cap=--steps
  init seed    0  (--seed-init 0, the ladder's lever rows)
  data seed    100898 = the primary cell's seed lifted clear of the gate
               band (777+100+10K+R spans 898-918; straddle 948/951), so
               the fixed set is drawn under the SAME law from a disjoint
               stream, pool="train" (R6 held-out discipline intact)
  supervision  answer-only, exactly u_train_row(fixed_cell=(2,1)) — the
               same rows --u-cell 2,1 trains, one supervised token each
  geometry     B=16, 4000 steps = 125 epochs over the 512 episodes
  dtype        bf16 autocast on cuda (the trainer's), fp32 elsewhere;
               eager by default (a 4k-step run does not need compile and
               compile is a failure mode, not a measurement)
  retry        ONE re-run at IDENTICAL settings is permitted if the run
               dies mechanically (OOM / NaN loss / driver or compile
               failure), and it is logged. A completed run with
               EM < 0.99 is the HALT: no lr search, no seed search, no
               longer horizon. Searching for a passing configuration
               would convert the gate into the thing it exists to catch.

Usage (CLAUDE.md: all CUDA work goes through the lock):
  flock -w 7200 /data/alchemical-rabbit/bdh-attention/.gpu.lock -c \\
    'PYTHONPATH=. python p8diag/u_overfit.py --out results/p8/diag'
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "review"))

from p7.data_tasks import V31, u_train_row                   # noqa: E402
from p7.gates import U_GATE_K, U_GATE_R                      # noqa: E402
from gpt_rope import RoPEGPT, RoPEGPTConfig                  # noqa: E402
from p7.modeling import BDH, BDHConfig                       # noqa: E402

# --- the registered protocol (§A3C.8). Changing any of these changes
# --- what R0 means and needs its own amendment.
N_EP = 512               # fixed episodes
STEPS = 4000
BATCH = 16
BLOCK = 512
LR = 2e-3
WARMUP = 200             # p7/train.py's warmup, verbatim
SEED_INIT = 0
SEED_DATA = 100898       # primary-cell law, off the gate seed band
BAR = 0.99               # §A3.7 R0
GATE_BAND = set(range(898, 919)) | {948, 951}


def build_rows(n: int = N_EP, seed: int = SEED_DATA):
    """The fixed training set: n episodes of the GATE CELL's law
    (K=2, R=1, straddle off, force_post coin at U_EVAL_DECOR) drawn from
    pool='train' — i.e. exactly the rows `--u-cell 2,1` trains, answer
    only supervised."""
    assert seed not in GATE_BAND, \
        f"data seed {seed} collides with the frozen gate seed band"
    rng = random.Random(seed)
    return [u_train_row(rng, fixed_cell=(U_GATE_K, U_GATE_R))
            for _ in range(n)]


def to_tensors(rows, device):
    """(x, y, m) padded to BLOCK — the aligned-lane geometry of
    p7/data_tasks._aligned_batch (right pad, exact under causality)."""
    n = len(rows)
    x = torch.zeros((n, BLOCK), dtype=torch.long)
    y = torch.zeros((n, BLOCK), dtype=torch.long)
    m = torch.zeros((n, BLOCK), dtype=torch.float32)
    last = torch.zeros(n, dtype=torch.long)
    gold = torch.zeros(n, dtype=torch.long)
    for b, (ids, mask) in enumerate(rows):
        L = len(ids)
        assert L - 1 <= BLOCK, f"row too long: {L - 1} > {BLOCK}"
        x[b, :L - 1] = torch.tensor(ids[:-1])
        y[b, :L - 1] = torch.tensor(ids[1:])
        m[b, :L - 1] = torch.tensor(mask[1:], dtype=torch.float32)
        # The scored slot is DERIVED from the mask, never assumed: a U row
        # ends [..., answer, terminator], so the supervised position is
        # L-3 (predicting the answer), not L-2 (predicting the
        # terminator). Reading `last = L-2, gold = ids[-1]` scored a slot
        # the loss never touches, which made a perfectly-fit model
        # (loss 0.0) report EM 0.0 and return a false R0 HALT.
        sup_j = [j for j in range(L - 1) if mask[j + 1]]
        assert len(sup_j) == 1, \
            f"row {b}: expected exactly 1 supervised token, got {len(sup_j)}"
        last[b] = sup_j[0]
        gold[b] = ids[sup_j[0] + 1]
    return (x.to(device), y.to(device), m.to(device), last.to(device),
            gold.to(device))


def get_lr(it: int, steps: int, lr: float) -> float:
    if it < WARMUP:
        return lr * (it + 1) / WARMUP
    r = (it - WARMUP) / max(1, steps - WARMUP)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r)))


def off_protocol(args) -> list:
    """Every knob of §A3C.8's registered table that this invocation
    moved. R0 is discharged only when this list is EMPTY (and EM >=
    BAR): searching for a passing configuration converts the gate into
    the thing it exists to catch. §A3C2.7 added `compile` and `device`
    — the table registers "bf16 autocast on cuda; eager (no compile)"
    and the check did not look at either, so a compiled run could
    print registered:1. `device` is compared on its family so cuda:1
    still registers (the autocast branch keys off the same prefix)."""
    return [f"{k}={got!r} (registered {want!r})" for k, got, want in
            (("n_ep", args.n_ep, N_EP), ("steps", args.steps, STEPS),
             ("batch", args.batch, BATCH), ("lr", args.lr, LR),
             ("seed_init", args.seed_init, SEED_INIT),
             ("seed_data", args.seed_data, SEED_DATA),
             ("model", args.model, "gptrope"),
             ("n_layer_gpt", args.n_layer_gpt, 12),
             ("n_embd", args.n_embd, 256),
             ("compile", args.compile, False),
             ("device", args.device.split(":")[0], "cuda"),
             ) if got != want]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gptrope", "bdh"],
                    default="gptrope", help="the ladder's control model")
    ap.add_argument("--n-layer-gpt", type=int, default=12)
    ap.add_argument("--n-embd", type=int, default=256)
    ap.add_argument("--mult", type=int, default=32, help="bdh only")
    ap.add_argument("--n-layer-bdh", type=int, default=6, help="bdh only")
    ap.add_argument("--nh", type=int, default=8, help="bdh only")
    ap.add_argument("--n-ep", type=int, default=N_EP)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--seed-init", type=int, default=SEED_INIT)
    ap.add_argument("--seed-data", type=int, default=SEED_DATA)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile", action="store_true",
                    help="off by default: a 4k-step run does not need it "
                         "and compile is a failure mode, not a read")
    ap.add_argument("--tag", default="u_diag_overfit")
    ap.add_argument("--out", default=None,
                    help="directory for the json record")
    args = ap.parse_args()

    off = off_protocol(args)
    registered = not off

    torch.manual_seed(args.seed_init)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed_init)
    if args.model == "bdh":
        cfg = BDHConfig(mlp_internal_dim_multiplier=args.mult,
                        n_layer=args.n_layer_bdh, n_embd=args.n_embd,
                        nheads=args.nh, vocab_size=V31.size)
        model = BDH(cfg).to(args.device)
        fwd = lambda xb: model(xb, need_state=False)[0]   # noqa: E731
    else:
        cfg = RoPEGPTConfig(n_layer=args.n_layer_gpt, n_embd=args.n_embd,
                            n_head=8, block_size=BLOCK + 1,
                            vocab_size=V31.size)
        model = RoPEGPT(cfg).to(args.device)
        fwd = lambda xb: model(xb)[0]                     # noqa: E731
    if args.compile:
        fwd = torch.compile(fwd, dynamic=False)
    n_params = sum(p.numel() for p in model.parameters())

    rows = build_rows(args.n_ep, args.seed_data)
    x, y, m, last, gold = to_tensors(rows, args.device)
    sup = int(m.sum().item())
    assert sup == len(rows), \
        f"answer-only supervision broken: {sup} supervised tokens over " \
        f"{len(rows)} rows"
    # The invariant whose absence produced a false HALT: the slot the
    # scorer reads must be the slot the loss supervises. Cheap, and it
    # fails loudly rather than reporting an uninterpretable EM.
    assert bool(m[torch.arange(len(rows)), last].all()), \
        "scored position is not the supervised position"
    assert bool((y[torch.arange(len(rows)), last] == gold).all()), \
        "gold token is not the supervised target"
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.1)
    cuda = args.device.startswith("cuda")

    @torch.no_grad()
    def train_em(batch: int = 64) -> float:
        """EM at the answer position over the SAME fixed set."""
        was = model.training
        model.eval()
        hits = 0
        for i in range(0, x.size(0), batch):
            xb = x[i:i + batch]
            if cuda:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = fwd(xb)
            else:
                lg = fwd(xb)
            p = lg[torch.arange(xb.size(0), device=xb.device),
                   last[i:i + batch]].argmax(-1)
            hits += int((p == gold[i:i + batch]).sum())
        if was:
            model.train()
        return hits / x.size(0)

    hdr = {"header": 1, "tool": "u_overfit", "tag": args.tag,
           "registered": int(registered), "off_protocol": off,
           "model": args.model, "params": n_params, "n_ep": len(rows),
           "steps": args.steps, "batch": args.batch, "lr": args.lr,
           "warmup": WARMUP, "seed_init": args.seed_init,
           "seed_data": args.seed_data, "bar": BAR,
           "cell": [U_GATE_K, U_GATE_R], "vocab": V31.size,
           "device": args.device, "torch": torch.__version__,
           "gpu": (torch.cuda.get_device_name(0) if cuda else "cpu")}
    print(json.dumps(hdr), flush=True)
    if not registered:
        print("WARNING: OFF-PROTOCOL run — this does NOT discharge R0 "
              f"({', '.join(off)}); §A3C.8 registers the defaults",
              flush=True)

    rng = random.Random(args.seed_data + 1)
    order, best, t0, recs = [], 0.0, time.time(), []
    model.train()
    for it in range(args.steps):
        if len(order) < args.batch:
            perm = list(range(len(rows)))
            rng.shuffle(perm)
            order.extend(perm)
        idx = torch.tensor(order[:args.batch], device=args.device)
        del order[:args.batch]
        for g in opt.param_groups:
            g["lr"] = get_lr(it, args.steps, args.lr)
        opt.zero_grad()
        xb, yb, mb = x[idx], y[idx], m[idx]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=cuda):
            lg = fwd(xb)
            ce = F.cross_entropy(lg.view(-1, lg.size(-1)), yb.view(-1),
                                 reduction="none")
            loss = (ce * mb.view(-1)).sum() / mb.sum().clamp_min(1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = float(loss.detach())
        assert lv == lv, f"NaN loss at it={it} (mechanical failure: the " \
                         "one registered retry applies)"
        if it % args.eval_every == 0 or it == args.steps - 1:
            em = train_em()
            best = max(best, em)
            rec = {"it": it, "loss": round(lv, 5), "train_em": round(em, 4),
                   "lr": get_lr(it, args.steps, args.lr),
                   "dt": round(time.time() - t0, 1)}
            recs.append(rec)
            print(json.dumps(rec), flush=True)

    em = recs[-1]["train_em"]
    green = em >= BAR and registered
    out = {"final": 1, "tool": "u_overfit", "tag": args.tag,
           "train_em": em, "best_em": round(best, 4), "bar": BAR,
           "registered": int(registered),
           "R0": "GREEN" if green else "HALT",
           "dt": round(time.time() - t0, 1), "header": hdr, "curve": recs}
    print(json.dumps({k: out[k] for k in
                      ("final", "tag", "train_em", "best_em", "bar",
                       "registered", "R0", "dt")}), flush=True)
    print(f"R0 = {out['R0']}: train-set EM {em:.4f} vs bar {BAR} over "
          f"{len(rows)} fixed episodes ({args.steps} steps, "
          f"{args.steps * args.batch / len(rows):.0f} epochs). "
          + ("Ladder rows may be read." if green else
             "§A3.7 R0: HALT ladder spend and audit — an optimization "
             "defect in the aligned single-token lane makes every lever "
             "reading uninterpretable. No lr/seed/horizon search."),
          flush=True)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        p = os.path.join(args.out, f"u_overfit_{args.tag}.json")
        with open(p, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {p}", flush=True)
    return 0 if green else 1


if __name__ == "__main__":
    sys.exit(main())
