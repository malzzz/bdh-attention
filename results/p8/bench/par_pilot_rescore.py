"""Offline re-score of the retained `par_curr_bdh_pilot` checkpoint —
task_designs.md Amendment 6 §A6.5 hardening obligation 1.

WHY THIS EXISTS. The vg3 PAR pilot met the pre-registered criterion
(gate_par >= 0.9 twice from it=38000, early-stop, terminated 40500) on
FIVE gate reads at n=256, with a visible mid-consolidation dip (0.4492 at
it=40000, back to 0.9531 at 40500). Amendment 6 makes the resulting
CONTROL-INVERTED CALIBRATION state citable only if an offline re-score at
larger n reproduces the pass on the FROZEN cells and no bounded readout
approaches it. "A re-score that fails to reproduce supersedes the gate
reading, not the other way round."

WHAT IS AND IS NOT NEW HERE. Nothing about the eval distribution changes:
the pools are `par_eval_episodes(777 + PAR_SEED_OFF + k, k, n)` — the same
generator, the same frozen seeds, and (verified in PART A) byte-identical
to the committed n=256 pools on their first 256 episodes, because the
generator is prefix-stable in n. Larger n therefore EXTENDS each committed
cell with further draws from its own stream; it does not resample it. The
scoring path is the committed one: p7.gates.GateRunner, the same fixed-pad
512 template, the same bf16 dtype, the same batch size train.py picks.

  PART A  provenance + validity gates that must pass before any number is
          reported: checkpoint metadata, model rebuilt FROM THE
          CHECKPOINT'S OWN saved cfg/args (asserted field-by-field, plus
          parameter count), frozen-pool byte identity against
          test_tasks.PAR_POOL_SHAS, and n-prefix stability.
  PART B  the reproduction check: `gate.gate_par(16, n=256)` — the exact
          committed criterion call — against the run's own logged row.
  PART C  the re-score at large n: full committed k-curve (16 cells, not
          only the 4 criterion cells), Wilson 95% CIs per cell, and the
          pair-min statistic that IS gate_par with a bootstrap 95% CI and
          a Bonferroni-conservative lower bound.
  PART D  the COMMITTED closed-form ceiling family
          (par_curriculum_shortcuts.py, imported — not re-implemented) run
          against the SAME episode pool the model was scored on, at the
          same orientation convention, keeping the committed boundary
          rule: w = PAR_BODY = 384 covers the whole body, so it IS the
          task and is excluded from the family max. Plus a clearly-marked
          EXTENSION sweep of intermediate windows (w = 320..383) that the
          committed family does not contain, to show where the bounded
          family actually breaks.
  PART E  contrast leg: one retained gptrope control checkpoint
          (ckpt_par_curr_s0.pt, step 48000) through the identical path.
  PART F  the retained it=40000 FULL checkpoint — which is the DIP read
          itself, `save_full` last fired at 40000 while `save` fired at
          40500 — re-scored at the same large n. This is what turns "is
          the dip real or is it gate noise?" from a guess into a
          measurement; Amendment 6 did not anticipate that both sides of
          the dip were retained.

SCOPE (Amendment 6 §A6.3/§A6.4, binding). This file measures task
feasibility and criterion reachability from a single pilot seed. It does
not license the comparative capability claim, any 8B unlock, or any rate:
the arm is n=1 and the k-curriculum was selected on a BDH observation
(Amendment 2 item 3). PART E is a contrast leg, not a capability verdict.

Run (one GPU stage per flock hold, each a few minutes):
  flock -w 7200 .gpu.lock -c 'PYTHONPATH=. python \
      results/p8/bench/par_pilot_rescore.py --stage score --which pilot'
  ... --stage score --which dip
  ... --stage score --which control
  PYTHONPATH=. python results/p8/bench/par_pilot_rescore.py --stage ceiling
  PYTHONPATH=. python results/p8/bench/par_pilot_rescore.py --stage report
The GPU stages write small JSON shards (per-cell hit counts + a packed
per-episode hit bitstring); `ceiling` and `report` are CPU-only and
regenerate the whole text record from the shards without a GPU.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from p7.data_tasks import (PAR_BAND, PAR_BODY, PAR_DIAG_KS,
                           make_par_episode, par_eval_episodes)
from p7.gates import PAR_SEED_OFF, par_gate_ks
from p7.test_tasks import PAR_CELLS, PAR_POOL_SHAS, _par_pool_sha

# ------------------------------------------------------------- constants
GATE_N = 256              # the committed gate size (run header gate_n)
N_BIG = 4096              # re-score size per cell: 16x the gate
K_HI = 16                 # the binding D9 trained range
CRIT_KS = par_gate_ks(K_HI)                   # (7, 8, 15, 16)
BOOT = 20000              # bootstrap resamples for the pair-min CI
BOOT_SEED = 20260817      # PINNED
SHARD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "par_pilot_rescore")
# the three retained artefacts, with the step each one holds
ARTEFACTS = {
    "pilot":   ("results/p8/ckpt_par_curr_bdh_pilot.pt", "step"),
    "dip":     ("results/p8/full_par_curr_bdh_pilot.pt", "it"),
    "control": ("results/p8/ckpt_par_curr_s0.pt", "step"),
}
# the run rows these re-scores are checked against (from the runs' own
# jsonl, quoted here so PART B is self-contained; the file is read too)
LOGGED = {
    "pilot":   {"it": 40500, "gate_par": 0.953125, "gate_par_k7": 1.0,
                "gate_par_k8": 1.0, "gate_par_k15": 1.0,
                "gate_par_k16": 0.953125, "gate_par_k3": 1.0,
                "gate_par_k4": 1.0},
    "dip":     {"it": 40000, "gate_par": 0.44921875, "gate_par_k7": 1.0,
                "gate_par_k8": 1.0, "gate_par_k15": 0.44921875,
                "gate_par_k16": 1.0, "gate_par_k3": 1.0,
                "gate_par_k4": 0.9921875},
    "control": {"it": 47999, "gate_par": 0.0, "gate_par_k7": 0.0,
                "gate_par_k8": 1.0, "gate_par_k15": 0.0,
                "gate_par_k16": 1.0, "gate_par_k3": 0.0,
                "gate_par_k4": 1.0},
}
JSONL = {
    "pilot": "results/p8/par_curr_bdh_pilot.3bce8e177937.27943beb.jsonl",
    "dip": "results/p8/par_curr_bdh_pilot.3bce8e177937.27943beb.jsonl",
    "control": "results/p8/par_curr_s0.d1d62d0a0785.cc05387e.jsonl",
}
# EXTENSION ONLY (not the committed family): intermediate suffix windows
# between the widest committed bounded member (288) and the body (384).
EXT_WINDOWS = (320, 336, 352, 368, 376, 380, 383)
# the committed PART C pair-min column, verbatim from
# results/p8/bench/par_curriculum_shortcuts.txt (n=256). Re-running this
# file's ceiling stage at n=256 must reproduce it exactly — that is the
# validity gate for PART D the way PART B is the validity gate for the
# model scores.
COMMITTED_PART_C = {
    "constant-even": 0.0000, "constant-odd": 0.0000,
    "parity(ep_len)": 0.0000, "marker-presence": 0.0000,
    "parity(band-count)": 0.4023, "parity(last-mark-pos)": 0.4766,
    "parity(window-96)": 0.4023, "parity(window-192)": 0.5000,
    "parity(window-288)": 0.5117, "parity(window-384)": 1.0000,
    "fit:first-pos": 0.0273, "fit:last-pos": 0.4336,
    "fit:window-96-count": 0.2617, "fit:window-192-count": 0.0156,
    "fit:window-288-count": 0.0039,
}


# --------------------------------------------------- committed ceiling
def committed_shortcuts():
    """Import the COMMITTED closed-form family rather than restate it, so
    every ceiling number here is the same code that produced
    par_curriculum_shortcuts.txt (its heavy work is under a __main__
    guard; module import is side-effect free)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "par_curriculum_shortcuts.py")
    spec = importlib.util.spec_from_file_location("par_cur_short", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------ statistics
def wilson(hits: int, n: int, z: float = 1.959963984540054):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = hits / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def boot_min_ci(counts, n, reps=BOOT, seed=BOOT_SEED):
    """Bootstrap percentile CI for the min-over-cells EM that IS
    gate_par. Resampling one Bernoulli cell with replacement makes its
    hit count exactly Binomial(n, p_hat), so the nonparametric bootstrap
    is drawn directly; cells are independent pools, so they are resampled
    independently and the min is taken per resample."""
    import numpy as np
    rng = np.random.default_rng(seed)
    draws = np.stack([rng.binomial(n, h / n, size=reps) for h in counts])
    mins = np.sort(draws.min(axis=0) / n)
    return (float(mins[int(0.025 * reps)]),
            float(mins[min(reps - 1, int(0.975 * reps))]),
            float(mins.mean()))


def fmt_ci(p, lo, hi):
    return f"{p:.4f} [{lo:.4f}, {hi:.4f}]"


# ------------------------------------------------------- bit packing
def pack_bits(bits) -> str:
    b = bytearray((len(bits) + 7) // 8)
    for i, v in enumerate(bits):
        if v:
            b[i >> 3] |= 1 << (i & 7)
    return b.hex()


def unpack_bits(hexs: str, n: int):
    b = bytes.fromhex(hexs)
    return [(b[i >> 3] >> (i & 7)) & 1 for i in range(n)]


# --------------------------------------------------------------- PART A
def load_checkpoint(which: str, device: str):
    """Rebuild the model FROM THE CHECKPOINT'S OWN saved cfg/args and
    assert the rebuild matches it field-by-field. Returns (model, meta)."""
    import torch
    from p7.train import build_model
    rel, step_key = ARTEFACTS[which]
    path = os.path.join(ROOT, rel)
    d = torch.load(path, map_location="cpu", weights_only=False)
    saved_args = d["args"]
    saved_cfg = d["cfg"]
    ns = argparse.Namespace(**saved_args)
    model, cfg = build_model(ns, device)
    cfg_d = dict(cfg.__dict__ if not hasattr(model, "cfg_dict")
                 else model.cfg_dict())
    diffs = [f"{k}: rebuilt={cfg_d.get(k)!r} saved={saved_cfg.get(k)!r}"
             for k in sorted(set(cfg_d) | set(saved_cfg))
             if cfg_d.get(k) != saved_cfg.get(k)]
    assert not diffs, f"cfg rebuild mismatch for {which}: {diffs}"
    missing = model.load_state_dict(d["model"], strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    if d.get("n_params") is not None:
        assert n_params == d["n_params"], \
            f"param count {n_params} != saved {d['n_params']}"
    meta = {"which": which, "path": rel, "sha256": file_sha(path),
            "step": d.get(step_key), "step_key": step_key,
            "uuid": d.get("uuid"), "host": d.get("host"),
            "git": d.get("git"), "n_params": n_params,
            "model": saved_args["model"], "mult": saved_args["mult"],
            "norm": saved_args["norm"],
            "gate_n": saved_args["gate_n"],
            "gate_fp32": saved_args["gate_fp32"],
            "par_curriculum": saved_args["par_curriculum"],
            "par_k_hi": saved_args["par_k_hi"],
            "par_unary": saved_args["par_unary"],
            "cap": saved_args["cap"], "cfg": saved_cfg,
            "load_report": str(missing)}
    return model, meta


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def pool_checks(n_big: int):
    """Frozen-pool byte identity + n-prefix stability. Both must pass
    before any score is meaningful: the first is 'the cells are the
    committed cells', the second is 'the large-n pool EXTENDS the gate
    cell rather than replacing it'."""
    rows = []
    for k in PAR_CELLS:
        seed = 777 + PAR_SEED_OFF + k
        small = par_eval_episodes(seed, k, GATE_N)
        big = par_eval_episodes(seed, k, n_big)
        sha_small = _par_pool_sha(small)
        sha_prefix = _par_pool_sha(big[:GATE_N])
        want = PAR_POOL_SHAS[(seed, k)]
        rows.append({
            "k": k, "seed": seed, "sha256_n256": sha_small,
            "committed": want, "byte_identical": sha_small == want,
            "prefix_stable": sha_prefix == want,
            "ep_len_constant": len({e["ep_len"] for e in big}) == 1,
            "k_exact": all(e["k"] == k for e in big),
        })
    return rows


# --------------------------------------------------------------- PART B/C
def score(which: str, n_big: int, device: str = "cuda"):
    import torch
    from p7.gates import GateRunner
    os.makedirs(SHARD_DIR, exist_ok=True)
    t0 = time.time()
    model, meta = load_checkpoint(which, device)
    is_bdh = meta["model"] == "bdh"
    # the batch size train.py itself picks for this model
    gb = 16 if (is_bdh and meta["mult"] >= 64) else 64
    gate = GateRunner(model, is_bdh=is_bdh, device=device,
                      fp32=bool(meta["gate_fp32"]), compile=True)
    out = {"meta": meta, "n_big": n_big, "gate_n": GATE_N, "batch": gb,
           "device_name": (torch.cuda.get_device_name(0)
                           if device.startswith("cuda") else device),
           "torch": torch.__version__,
           "dtype": "fp32" if meta["gate_fp32"] else "bf16"}

    # PART B — the committed criterion call, verbatim
    tb = time.time()
    out["repro_n256"] = gate.gate_par(K_HI, n=GATE_N, batch=gb,
                                      unary_ref=bool(meta["par_unary"]))
    for k in PAR_DIAG_KS:
        p, gold = gate.preds_par(k, n=GATE_N, batch=gb,
                                 unary_ref=bool(meta["par_unary"]))
        out["repro_n256"][f"gate_par_k{k}"] = \
            (p == gold).float().mean().item()
    out["t_repro_s"] = round(time.time() - tb, 1)

    # PART C — the re-score, full committed curve
    cells = {}
    for k in PAR_CELLS:
        tk = time.time()
        p, gold = gate.preds_par(k, n=n_big, batch=gb,
                                 unary_ref=bool(meta["par_unary"]))
        hits = (p == gold)
        cells[str(k)] = {
            "k": k, "seed": 777 + PAR_SEED_OFF + k, "n": n_big,
            "hits": int(hits.sum().item()),
            "bits": pack_bits(hits.to(torch.uint8).tolist()),
            "t_s": round(time.time() - tk, 1)}
        print(f"  k={k:<2d} n={n_big} EM="
              f"{cells[str(k)]['hits'] / n_big:.4f} "
              f"({cells[str(k)]['t_s']}s)", flush=True)
    out["cells"] = cells
    out["t_total_s"] = round(time.time() - t0, 1)
    path = os.path.join(SHARD_DIR, f"{which}_n{n_big}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"wrote {path} ({out['t_total_s']}s)", flush=True)


def preds(which: str, n_big: int, ks, device: str = "cuda"):
    """Store the ARGMAX TOKEN (not just the hit bit) for named cells, so
    a residual-error population can be characterised as 'the other
    parity' vs 'some third token'. Same pool, same path, no new
    distribution — this only records more of what the gate already
    computes."""
    import torch
    from p7.data_tasks import V31
    from p7.gates import GateRunner
    os.makedirs(SHARD_DIR, exist_ok=True)
    model, meta = load_checkpoint(which, device)
    is_bdh = meta["model"] == "bdh"
    gb = 16 if (is_bdh and meta["mult"] >= 64) else 64
    gate = GateRunner(model, is_bdh=is_bdh, device=device,
                      fp32=bool(meta["gate_fp32"]), compile=True)
    out = {"which": which, "n": n_big, "cells": {}}
    for k in ks:
        p, gold = gate.preds_par(k, n=n_big, batch=gb,
                                 unary_ref=bool(meta["par_unary"]))
        out["cells"][str(k)] = {"pred": p.tolist(),
                                "gold": int(gold[0].item())}
        print(f"  k={k}: {sum(1 for v in p.tolist() if v != gold[0])} "
              f"misses of {n_big}", flush=True)
    out["itos"] = {str(i): t for i, t in V31.itos.items()}
    path = os.path.join(SHARD_DIR,
                        f"preds_{which}_n{n_big}.json")
    with open(path, "w") as f:
        json.dump(out, f)
    print(f"wrote {path}")


# --------------------------------------------------------------- PART D
def ceiling(n_big: int):
    """The committed closed-form family against the SAME pools, plus the
    marked extension sweep. CPU only."""
    m = committed_shortcuts()
    # the committed fit convention (PART C of par_curriculum_shortcuts):
    # fitted classifiers trained on the FINAL-LAW train distribution at
    # the pinned seed, then applied to the frozen cells
    rng = random.Random(m.STAGE_SEED)
    fit = [make_par_episode(rng, k_hi=m.K_HI) for _ in range(m.N_FIT)]
    tables = {k: defaultdict(lambda: [0, 0])
              for k in m.fit_features(fit[0])}
    for e in fit:
        for key, val in m.fit_features(e).items():
            tables[key][val][e["k"] % 2] += 1

    # ONE pass per episode for the whole family (det_readouts returns
    # every deterministic member at once, so re-walking the pool per
    # readout would be 15x the work), and one cell held in memory at a
    # time. The extension windows ride the same pass.
    hits = {r: {} for r in m.ORDER}
    ehits = {w: defaultdict(int) for w in EXT_WINDOWS}
    ecov = {w: defaultdict(int) for w in EXT_WINDOWS}
    for k in PAR_CELLS:
        acc = defaultdict(int)
        for e in par_eval_episodes(777 + PAR_SEED_OFF + k, k, n_big):
            gold = e["k"] % 2
            for r, v in m.det_readouts(e).items():
                acc[r] += (v == gold)
            for r, key in m.fit_features(e).items():
                c = tables[r].get(key)
                acc[r] += ((0 if (c is None or c[0] >= c[1])
                            else 1) == gold)
            pos = m.marks(e)
            for w in EXT_WINDOWS:
                inw = sum(1 for i in pos if i >= PAR_BODY - w)
                ehits[w][k] += (inw % 2 == gold)
                ecov[w][k] += (inw == len(pos))
        for r in m.ORDER:
            hits[r][k] = acc[r]
        print(f"  ceiling cell k={k} done", flush=True)

    rows = []
    for r in m.ORDER:
        fitted = r.startswith("fit:")
        raw = dict(hits[r])
        # deterministic rows are free to flip; the committed convention
        # shows the row at the orientation maximising ITS PAIR-MIN over
        # the criterion cells, and reports that row's cells
        ems = {k: raw[k] / n_big for k in PAR_CELLS}
        orient = "fit" if fitted else "as-is"
        if not fitted:
            flip = {k: 1 - v for k, v in ems.items()}
            if min(flip[k] for k in CRIT_KS) > min(ems[k] for k in CRIT_KS):
                ems, orient = flip, "flipped"
                raw = {k: n_big - v for k, v in raw.items()}
        rows.append({"readout": r, "orient": orient,
                     "hits": raw, "em": ems,
                     "pair_min": min(ems[k] for k in CRIT_KS),
                     "is_task": r in m.TASK_READOUTS})
    # EXTENSION (NOT the committed family): intermediate suffix windows
    ext = []
    for w in EXT_WINDOWS:
        raw = {k: ehits[w][k] for k in PAR_CELLS}
        ems = {k: raw[k] / n_big for k in PAR_CELLS}
        orient = "as-is"
        flip = {k: 1 - v for k, v in ems.items()}
        if min(flip[k] for k in CRIT_KS) > min(ems[k] for k in CRIT_KS):
            ems, orient, raw = flip, "flipped", \
                {k: n_big - v for k, v in raw.items()}
        # coverage: the fraction of episodes whose every marker is inside
        # the window — the axis the committed boundary rule is stated on
        cov = sum(ecov[w][k] for k in CRIT_KS) / (n_big * len(CRIT_KS))
        ext.append({"readout": f"parity(window-{w})", "w": w,
                    "orient": orient, "hits": raw, "em": ems,
                    "coverage_crit": cov,
                    "pair_min": min(ems[k] for k in CRIT_KS)})
    out = {"n_big": n_big, "rows": rows, "ext": ext,
           "fit_seed": m.STAGE_SEED, "n_fit": m.N_FIT,
           "task_readouts": sorted(m.TASK_READOUTS),
           "windows_committed": list(m.WINDOWS),
           "cells": list(PAR_CELLS), "crit_ks": list(CRIT_KS)}
    os.makedirs(SHARD_DIR, exist_ok=True)
    path = os.path.join(SHARD_DIR, f"ceiling_n{n_big}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"wrote {path}")


# --------------------------------------------------------------- PART G
def span_profile(shard, n_big: int, ks=CRIT_KS, qs=(0.25, 0.5, 0.75)):
    """Model EM on a cell, stratified by REQUIRED REACH — the committed
    reading convention, not a new one: p7/gates.py's gate_par_run logs
    SPAN quartiles because 'a w-token window is exact exactly when
    w >= span', so a bounded-reach reader declines monotonically across
    the quartiles while a whole-prefix counter is flat (§A5C.1).

    On the terminal D9 law the reach a reader must cover to see every
    marker is w_req = PAR_BODY - (first marker position): a suffix window
    of width w is exact on an episode iff w >= w_req. This asks the
    question the ceiling table cannot: the model clears the bar, but does
    it clear it the way a whole-body counter would, or the way a
    very-wide-but-bounded window would?"""
    out = {}
    for k in ks:
        eps = par_eval_episodes(777 + PAR_SEED_OFF + k, k, n_big)
        bits = unpack_bits(shard["cells"][str(k)]["bits"], n_big)
        req = [PAR_BODY - min(i for i, t in enumerate(e["ctx"])
                              if t == "<mark>") for e in eps]
        srt = sorted(req)
        cuts = [srt[int(q * len(srt)) - 1] for q in qs] + [None]
        rows, lo = [], None
        for i, hi in enumerate(cuts):
            idx = [j for j, v in enumerate(req)
                   if (lo is None or v > lo) and (hi is None or v <= hi)]
            h = sum(bits[j] for j in idx)
            p, wl, wh = wilson(h, max(len(idx), 1))
            rows.append({"q": f"w{i + 1}", "lo": lo, "hi": hi,
                         "n": len(idx), "hits": h, "em": p,
                         "ci": [wl, wh],
                         "req_max": max((req[j] for j in idx),
                                        default=None)})
            lo = hi
        out[str(k)] = {"quartiles": rows,
                       "req_min": srt[0], "req_max": srt[-1]}
    return out


AGREE_WINDOWS = (96, 192, 288, 320, 352, 368, 376, 380, 383, PAR_BODY)


def agreement(pred_shard, n_big: int, ks=CRIT_KS):
    """Not 'what does each readout score' (PART D) but 'does any readout
    DESCRIBE the model': per-cell agreement between the model's predicted
    parity bit and each suffix-window readout's. A readout that the model
    has adopted agrees with it ~everywhere, including where BOTH are
    wrong; EM alone cannot distinguish adoption from coincidence."""
    from p7.data_tasks import V31
    odd = V31.stoi["odd"]
    out = {}
    for k in ks:
        c = pred_shard["cells"][str(k)]
        mp = [1 if p == odd else 0 for p in c["pred"]]
        gold = k % 2
        eps = par_eval_episodes(777 + PAR_SEED_OFF + k, k, n_big)
        pos = [[i for i, t in enumerate(e["ctx"]) if t == "<mark>"]
               for e in eps]
        row = {"model_em": sum(1 for v in mp if v == gold) / n_big,
               "non_parity_tokens": sum(
                   1 for p in c["pred"]
                   if p not in (odd, V31.stoi["even"]))}
        for w in AGREE_WINDOWS:
            rp = [sum(1 for i in ps if i >= PAR_BODY - w) % 2
                  for ps in pos]
            row[f"w{w}"] = {
                "agree": sum(a == b for a, b in zip(mp, rp)) / n_big,
                "readout_em": sum(1 for v in rp if v == gold) / n_big}
        out[str(k)] = row
    return out


FIRST_BINS = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 7), (8, 15),
              (16, 31), (32, 63), (64, PAR_BODY))


def first_pos_profile(shard, n_big: int, ks=CRIT_KS):
    """PART G at full resolution on the axis its last quartile isolates:
    model EM against the FIRST marker's content position. A suffix-window
    reader of width w is exact exactly on the episodes whose first marker
    sits at position >= PAR_BODY - w, so the position at which EM
    saturates IS the reader's effective reach, read off directly instead
    of inferred."""
    out = {}
    for k in ks:
        eps = par_eval_episodes(777 + PAR_SEED_OFF + k, k, n_big)
        bits = unpack_bits(shard["cells"][str(k)]["bits"], n_big)
        first = [min(i for i, t in enumerate(e["ctx"]) if t == "<mark>")
                 for e in eps]
        rows = []
        for lo, hi in FIRST_BINS:
            idx = [j for j, v in enumerate(first) if lo <= v <= hi]
            if not idx:
                continue
            h = sum(bits[j] for j in idx)
            p, wl, wh = wilson(h, len(idx))
            rows.append({"lo": lo, "hi": hi, "n": len(idx), "hits": h,
                         "em": p, "ci": [wl, wh]})
        out[str(k)] = rows
    return out


# -------------------------------------------------------------- report
def logged_row(which: str, it: int):
    """The run's own gate row at `it`, read from its jsonl."""
    path = os.path.join(ROOT, JSONL[which])
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("it") == it:
                return r
    return None


def report(n_big: int):
    shards = {}
    for w in ARTEFACTS:
        p = os.path.join(SHARD_DIR, f"{w}_n{n_big}.json")
        if os.path.exists(p):
            with open(p) as f:
                shards[w] = json.load(f)
    cp = os.path.join(SHARD_DIR, f"ceiling_n{n_big}.json")
    cei = json.load(open(cp)) if os.path.exists(cp) else None

    print("PART A - provenance and load validity\n")
    print("    checks that must pass before any number below is "
          "meaningful (Amendment 6 §A6.5.1 / task item 5):")
    for w, s in shards.items():
        mt = s["meta"]
        print(f"      {w:<8s} {mt['path']}")
        print(f"               step {mt['step']} ({mt['step_key']}), "
              f"uuid {mt['uuid']}, host {mt['host']}, git {mt['git']}")
        print(f"               model {mt['model']} mult {mt['mult']} "
              f"norm {mt['norm']}, params {mt['n_params']:,}, "
              f"cfg rebuilt from the checkpoint's own saved cfg/args "
              f"and asserted field-by-field")
        print(f"               sha256 {mt['sha256'][:32]}...")
        print(f"               scored on {s['device_name']}, torch "
              f"{s['torch']}, {s['dtype']}, batch {s['batch']} "
              f"(train.py's own choice), gate_fp32={mt['gate_fp32']}")
    rows = pool_checks(n_big)
    ok_b = sum(r["byte_identical"] for r in rows)
    ok_p = sum(r["prefix_stable"] for r in rows)
    print(f"\n    frozen PAR eval pools: {ok_b}/{len(rows)} byte-identical "
          f"to test_tasks.PAR_POOL_SHAS at n={GATE_N}; "
          f"{ok_p}/{len(rows)} n-prefix-stable")
    print(f"    (the first {GATE_N} episodes of each n={n_big} pool hash "
          f"to the committed n={GATE_N} pool sha, so the re-score EXTENDS "
          f"the frozen cell\n     rather than resampling it — no new "
          f"distribution enters, per Amendment 6's 'frozen PAR cells')")
    bad = [r for r in rows if not (r["byte_identical"]
                                   and r["prefix_stable"]
                                   and r["ep_len_constant"]
                                   and r["k_exact"])]
    print(f"    cells failing any pool check: {len(bad)}"
          + (f" {bad}" if bad else "  <- required: 0"))

    print("\nPART B - reproduction of the committed gate at its own "
          f"n={GATE_N} (the validity gate for everything else)\n")
    print("    `GateRunner.gate_par(16, n=256, batch=64)`, the exact call "
          "train.py makes, on this box vs the run's own logged row.")
    print(f"      {'artefact':<9s} {'it':>6s}  {'key':<14s} "
          f"{'logged':>8s} {'re-scored':>10s} {'delta':>8s}")
    for w, s in shards.items():
        lg = logged_row(w, LOGGED[w]["it"]) or LOGGED[w]
        for key in ("gate_par_k7", "gate_par_k8", "gate_par_k15",
                    "gate_par_k16", "gate_par_k3", "gate_par_k4",
                    "gate_par"):
            a, b = lg.get(key), s["repro_n256"].get(key)
            if a is None or b is None:
                continue
            print(f"      {w:<9s} {LOGGED[w]['it']:>6d}  {key:<14s} "
                  f"{a:8.4f} {b:10.4f} {b - a:+8.4f}")
    print("\n    NOTE for `control`: the run's last logged gate is "
          "it=47999 and the retained ckpt is step 48000 (train.py's "
          "post-loop save),\n    so its row is compared one step apart; "
          "the pilot and dip artefacts land exactly on their logged "
          "gate steps.")

    print(f"\nPART C - the re-score at n={n_big} per cell "
          f"({n_big // GATE_N}x the gate), full committed k-curve\n")
    for w, s in shards.items():
        mt = s["meta"]
        print(f"    {w} ({mt['model']}, step {mt['step']}, "
              f"{mt['n_params']:,} params)")
        print(f"      {'k':>3s} {'seed':>5s} {'hits':>6s} {'n':>6s} "
              f"{'EM':>7s}  {'Wilson 95% CI':<20s} in-trained-range")
        for k in PAR_CELLS:
            c = s["cells"][str(k)]
            p, lo, hi = wilson(c["hits"], c["n"])
            print(f"      {k:>3d} {c['seed']:>5d} {c['hits']:>6d} "
                  f"{c['n']:>6d} {p:7.4f}  [{lo:.4f}, {hi:.4f}]      "
                  f"{'yes' if k <= K_HI else 'no (extrapolation)'}")
        counts = [s["cells"][str(k)]["hits"] for k in CRIT_KS]
        ems = [c / n_big for c in counts]
        pm = min(ems)
        blo, bhi, bmean = boot_min_ci(counts, n_big)
        # Bonferroni-conservative simultaneous lower bound on the min:
        # each cell's ONE-SIDED Wilson lower bound at 0.05/4 = 1.25%
        # (z = Phi^-1(0.9875)), so P(min p_k < min L_k) <= 0.05.
        z4 = 2.2414
        bonf = min(wilson(c, n_big, z4)[1] for c in counts)
        print(f"\n      gate_par (pair-min over {tuple(CRIT_KS)}) = "
              f"{pm:.4f}")
        print(f"        bootstrap 95% CI  [{blo:.4f}, {bhi:.4f}] "
              f"({BOOT} resamples, seed {BOOT_SEED}; mean {bmean:.4f})")
        print(f"        Bonferroni-conservative 95% lower bound "
              f"{bonf:.4f}  (per-cell Wilson at 1.25%, min over 4 cells)")
        print(f"        vs the pre-registered bar 0.9: "
              f"{'CLEARS' if blo >= 0.9 else 'DOES NOT CLEAR'} at the "
              f"bootstrap lower bound; "
              f"{'CLEARS' if bonf >= 0.9 else 'DOES NOT CLEAR'} at the "
              f"Bonferroni bound")
        print(f"        logged at the gate: "
              f"{LOGGED[w]['gate_par']:.4f} (n={GATE_N})\n")

    small = os.path.join(SHARD_DIR, f"ceiling_n{GATE_N}.json")
    if os.path.exists(small):
        with open(small) as f:
            cs = json.load(f)
        bad = [(r["readout"], r["pair_min"],
                COMMITTED_PART_C[r["readout"]]) for r in cs["rows"]
               if abs(r["pair_min"]
                      - COMMITTED_PART_C[r["readout"]]) > 5e-5]
        print(f"\n    PART D validity gate: this file's ceiling path re-run "
              f"at the committed n={GATE_N} reproduces "
              f"par_curriculum_shortcuts.txt\n    PART C's pair-min column "
              f"on {len(cs['rows']) - len(bad)}/{len(cs['rows'])} rows"
              + ("  <- required: all" if not bad else f"; MISMATCHES {bad}"))

    if cei:
        print(f"\nPART D - the COMMITTED closed-form ceiling family on the "
              f"SAME n={n_big} pool\n")
        print("    Family and orientation convention imported verbatim "
              "from results/p8/bench/par_curriculum_shortcuts.py "
              "(det_readouts,\n    fit_features, ORDER, TASK_READOUTS); "
              f"fitted rows trained on {cei['n_fit']} final-law draws at "
              f"the pinned seed {cei['fit_seed']}\n    and applied to the "
              "frozen cells, exactly as its PART C does. Deterministic "
              "rows are shown at the orientation that\n    maximises "
              "their pair-min. BOUNDARY RULE (committed, kept): "
              f"w = {PAR_BODY} spans the whole body, so parity(window-"
              f"{PAR_BODY})\n    IS the task, not a shortcut — printed "
              "for calibration, excluded from the family max.")
        print(f"      {'readout':<24s} " + " ".join(f"{'k=' + str(k):>8s}"
                                                    for k in CRIT_KS)
              + f" {'pair-min':>9s}  orient")
        best = None
        for r in cei["rows"]:
            ems = [r["em"][str(k)] for k in CRIT_KS]
            tag = "   <- IS THE TASK" if r["is_task"] else ""
            print(f"      {r['readout']:<24s} "
                  + " ".join(f"{e:8.4f}" for e in ems)
                  + f" {r['pair_min']:9.4f}  {r['orient']}{tag}")
            if not r["is_task"] and (best is None
                                     or r["pair_min"] > best["pair_min"]):
                best = r
        bh = [best["hits"][str(k)] for k in CRIT_KS]
        bp, blo2, bhi2 = wilson(min(bh), n_big)
        print(f"\n    COMMITTED FAMILY MAX at the criterion cells: "
              f"{best['pair_min']:.4f} ({best['readout']}), Wilson 95% CI "
              f"on its binding cell [{blo2:.4f}, {bhi2:.4f}]")
        model_pm = None
        if "pilot" in shards:
            model_pm = min(shards["pilot"]["cells"][str(k)]["hits"]
                           / n_big for k in CRIT_KS)
            print(f"    pilot re-scored pair-min {model_pm:.4f} vs family "
                  f"max {best['pair_min']:.4f} — gap "
                  f"{model_pm - best['pair_min']:+.4f}")
        print("\n    per-pair ceilings (same family, pair-min within one "
              "adjacent-parity pair; §A5C.3 binds the R3 branch to {7,8}):")
        for pair in (tuple(PAR_DIAG_KS), (7, 8), (15, 16)):
            bp2 = (None, -1.0)
            for r in cei["rows"]:
                if r["is_task"]:
                    continue
                ems = [r["em"][str(k)] for k in pair]
                fl = [1 - e for e in ems]
                g = (min(ems) if r["orient"] == "fit"
                     else max(min(ems), min(fl)))
                if g > bp2[1]:
                    bp2 = (r["readout"], g)
            print(f"      pair {str(pair):<8s} family max {bp2[1]:.4f}  "
                  f"({bp2[0]}) vs the 0.9 bar")
        print("\n    EXTENSION, NOT PART OF THE COMMITTED FAMILY: "
              "intermediate suffix windows between the widest committed "
              "bounded\n    member (288) and the body (384). The "
              "committed family jumps 288 -> 384, so a reader is entitled "
              "to ask whether the\n    boundary rule is carrying the "
              "verdict. `coverage` = the fraction of criterion-cell "
              "episodes whose EVERY marker\n    lies inside the window "
              "(the axis the boundary rule is stated on).")
        print(f"      {'readout':<24s} {'coverage':>9s} "
              + " ".join(f"{'k=' + str(k):>8s}" for k in CRIT_KS)
              + f" {'pair-min':>9s}  orient")
        for r in cei["ext"]:
            print(f"      {r['readout']:<24s} {r['coverage_crit']:9.4f} "
                  + " ".join(f"{r['em'][str(k)]:8.4f}" for k in CRIT_KS)
                  + f" {r['pair_min']:9.4f}  {r['orient']}")
        print()

    print("PART G - HOW the bar is cleared: model EM by REQUIRED REACH "
          "on the criterion cells\n")
    print("    Convention imported from the committed instrument, not "
          "invented here: gate_par_run logs SPAN quartiles because 'a "
          "w-token\n    window is exact exactly when w >= span', so a "
          "bounded-reach reader declines monotonically across the "
          "quartiles and a\n    whole-prefix counter is flat (§A5C.1). On "
          "the terminal D9 law the required reach is w_req = 384 - (first "
          "marker position).")
    for w, s in shards.items():
        if w == "control":
            continue     # constant readout: reach is not its axis
        prof = span_profile(s, n_big)
        print(f"    {w} (step {s['meta']['step']})")
        for k in CRIT_KS:
            pr = prof[str(k)]
            cells = " ".join(
                f"{r['em']:.4f}(n={r['n']},w_req<={r['req_max']})"
                for r in pr["quartiles"])
            print(f"      k={k:<3d} w_req {pr['req_min']}..{pr['req_max']}"
                  f"   {cells}")
        print()

    print("PART H - the same axis at full resolution: model EM by FIRST "
          "MARKER POSITION\n")
    print("    PART G's last quartile is where every residual error "
          "lives, so it is resolved here. A suffix-window reader of "
          "width w is\n    exact exactly on the episodes whose first "
          "marker sits at position >= 384 - w, so the position at which "
          "EM saturates IS\n    the reader's effective reach — read off, "
          "not inferred. EM [Wilson 95% CI] (n).")
    for w, s in shards.items():
        if w == "control":
            continue
        prof = first_pos_profile(s, n_big)
        print(f"    {w} (step {s['meta']['step']})")
        for k in CRIT_KS:
            print(f"      k={k}")
            for r in prof[str(k)]:
                lab = (f"{r['lo']}" if r["lo"] == r["hi"]
                       else f"{r['lo']}-{r['hi']}")
                print(f"        first_pos {lab:<8s} {r['em']:.4f} "
                      f"[{r['ci'][0]:.4f}, {r['ci'][1]:.4f}]  "
                      f"n={r['n']}")
        print()

    for w in shards:
        pp = os.path.join(SHARD_DIR, f"preds_{w}_n{n_big}.json")
        if not os.path.exists(pp):
            continue
        with open(pp) as f:
            ps = json.load(f)
        print(f"PART I - does any window readout DESCRIBE {w}'s function? "
              "(agreement, not score)\n")
        print("    PART D asks what each readout SCORES; a readout the "
              "model had adopted would also AGREE with it where both are "
              "wrong.\n    `agree` = fraction of episodes where the "
              "model's parity bit equals the readout's; `em` = that "
              "readout's own score.")
        hdr = " ".join(f"{'w=' + str(x):>13s}" for x in AGREE_WINDOWS)
        print(f"      {'cell':<6s} {'model EM':>9s} {hdr}")
        ag = agreement(ps, n_big)
        for k in CRIT_KS:
            r = ag[str(k)]
            print(f"      k={k:<4d} {r['model_em']:9.4f} "
                  + " ".join(f"{r[f'w{x}']['agree']:6.4f}/"
                             f"{r[f'w{x}']['readout_em']:6.4f}"
                             for x in AGREE_WINDOWS))
        nz = sum(ag[str(k)]["non_parity_tokens"] for k in CRIT_KS)
        print(f"      (cells print `agree/em`; predictions outside "
              f"{{even, odd}} across all four cells: {nz})")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=("score", "ceiling", "report", "pools",
                             "preds"))
    ap.add_argument("--which", choices=tuple(ARTEFACTS))
    ap.add_argument("--n", type=int, default=N_BIG)
    ap.add_argument("--cells", default="7,8,15,16")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.stage == "score":
        assert a.which, "--stage score needs --which"
        score(a.which, a.n, a.device)
    elif a.stage == "preds":
        assert a.which, "--stage preds needs --which"
        preds(a.which, a.n, [int(x) for x in a.cells.split(",")],
              a.device)
    elif a.stage == "ceiling":
        ceiling(a.n)
    elif a.stage == "pools":
        for r in pool_checks(a.n):
            print(r["k"], r["seed"], r["byte_identical"],
                  r["prefix_stable"])
    else:
        report(a.n)


if __name__ == "__main__":
    main()
