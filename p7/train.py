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
    assert to a logged diff, EXCEPT for POST_HOC_CRITICAL keys (the
    train-law and stopping-rule flags), which are refused either way.
    dt logs cumulative elapsed across resumes.
  - per-instance jsonl (O9): {tag}.{host}.{uuid8}.jsonl, uuid fresh per
    process; header stamps host/wheel/cuda/driver/GPU (two instances can
    never interleave one file; a committed merge utility dedups). Step
    record keys unchanged. Model .pt saves are atomic with no per-save
    load-back verify (perf_review item 11; cfg integrity is enforced by
    the resume-time cfg assert instead).
  - gate fast lane (perf_review items 1+3, §A1): clean_gate moved to
    p7/gates.py — fixed-pad-512 batched compiled forward, bf16 by default
    (--gate-fp32 = compiled-fp32 fallback), single host sync; metric
    semantics unchanged (gate_k1/gate_k4, held-out pool, seed 777). Gate
    dtype is pre-registered phase-wide: results/p8/prereg/gate_dtype.md.
    Criterion gate n=256 via --gate-n (§2.3/M16; the stopping rule text —
    two consecutive gate_k4 >= 0.9 — is unchanged). gap_hi/long_tail
    plumbed through the gate (O17) for F4's stage-graded variant;
    defaults = hardest stage = P7 behavior.
  - 8Z bytes mode (P8_DESIGN §3; results/p8/prereg/8z_configs.md +
    bytes_corpus.md): --data bytes swaps Streamer for ByteStreamer
    (vocab 256), skips recall gates and the criterion/consolidation
    logic (trains to --cap, no early stop) and instead logs, every
    --gate-every steps, val bits/byte + the pre-registered ICL score
    over the first --val-windows sequential val windows; the full val
    sweep (the C-i measurement form) is logged once at the end as a
    final_val record (no "it" key — it would collide with the last
    step record under merge_jsonl's (instance, it) dedup). Full resume
    covers the ByteStreamer PCG64 state. --data episodes (default) is
    behavior-identical to the P7 trainer.
  - T2 gate families + criterion conjunction (P8_DESIGN §2.8/O3 + §4;
    results/p8/prereg/gate_families.md): --recipe mix trains T1's
    MixedStreamer (REC .375 / U .1875 / FF .1875 / LM .25, U rows
    episode-aligned, F3 curriculum on REC only) and --data par trains
    ParStreamer (PAR .75 / LM .25, all episode-aligned; --par-k-hi /
    --par-unary); both build the model at vocab_size = V31.size (581,
    R24). Every non-bytes gate logs all families present (gate_k1/k4
    always; + gate_u_latest/retain/decor and gate_ff for mix;
    gate_par_k{k} + gate_par for par) — EXCEPT the family-pure validity
    recipes, where O3 is scoped to the families actually present:
    --recipe umix (U .75 / LM .25) logs gate_u_latest/retain/decor only
    and --recipe ffmix (FF .75 / LM .25) logs gate_ff only, no REC keys
    (task_designs.md §3/§5; these two recipes exist for the §8
    task-validity gates, p8ops/specs/validity_gates.json). The stopping
    rule is the pre-registered conjunction (gates.criterion_keys:
    f* = gate_k4 verbatim; mix = gate_k4 AND gate_u_latest AND
    gate_u_retain — SH-U1 amendment, gate_families.md; par = gate_par
    at train-k; umix = gate_u_latest AND gate_u_retain AND
    gate_u_decor; ffmix = gate_ff) >= 0.9 twice consecutively -> +2k
    consolidation, and the criterion config is stamped into the run
    header. --cap default is 48000 (§A3: 48k single cosine is the
    phase-wide protocol; --lr-horizon 0 keeps the cosine denominator =
    cap). Full resume covers every mixture stream exactly (align_queue +
    counts) and the PAR stream rng; a pre-Amendment-2 checkpoint (old
    u_queue key, different FF lane under the same --recipe name) is
    refused rather than silently resumed. --parse-only validates an
    invocation and prints its resolved contract without touching disk
    or the GPU (p8ops/spec_parse_check.py dry-runs whole specs).
  - K1 B1 kernel wiring (P8_DESIGN §1/§4; results/p8/prereg/kernel_b1.md):
    --erase {none,b1a,b1b} + --erase-ckpt select the delta-erase BDH
    (BDHConfig fields; bdh only). --require-compile (O12) compiles
    fullgraph and lets any compile/trace failure kill the run instead of
    falling back to eager (which doubles the delta footprint); it is
    FORCED ON whenever --erase != none and default off elsewhere.
    check_cfg treats checkpoints saved before the erase fields existed as
    erase='none' (CFG_COMPAT_DEFAULTS) so pre-kernel warm extensions and
    resumes keep working.
  - K2 B3 kernel wiring (P8_DESIGN §1/§4 B3; results/p8/prereg/
    kernel_b3.md): --gated + --gated-ckpt + --gated-bias select the B3
    per-address diagonal gated-decay BDH (BDHConfig fields; bdh only;
    mutually exclusive with --erase — the composition is not
    pre-registered). --require-compile is FORCED ON for --gated arms
    exactly as for --erase arms (O12: the obligations ledger names
    delta AND gated). CFG_COMPAT_DEFAULTS extended: pre-K2 checkpoints
    are gated=False models.
  - vg3 U diagnostic ladder (remedy_proposals_draft.md §1; measured
    economics + shortcut ceilings in results/p8/bench/
    u_plateau_readouts.{py,txt}): three default-OFF flags on the U
    TRAIN lane of --recipe umix, one lever per row —
    --u-curriculum v1 (staged train geometry, data_tasks.u_stage_v1:
    (0,False,120) to it<6000, linear ramp to 24000, then the FROZEN
    (8,True,300) endpoint; the stage is a pure function of `it` and is
    recomputed every iteration exactly like the F3 REC ramp, so
    --resume-full is stage-exact with no new stream state, and the
    realized (gap_hi, long_tail, target) rides every gate record and
    the run header as u_stage), --u-cell K,R (train under the eval
    cell's own draw law on the train pool), --u-multiprobe (strict-
    subset multiprobe: probe 1 == the D2 probe, K-2 of the other K-1
    keys after it, so the elimination readout is never determined).
    All three are CRITICAL_ARGS (they change the stream) AND
    POST_HOC_CRITICAL: `k in pa` is blind to a key a pre-vg3 checkpoint
    never saved, so resuming a vg1/vg2 U checkpoint WITH any of the
    three was accepted and would have continued that tag on a different
    U train law — it is refused outright now, and a flipped knob is not
    downgradeable by --allow-cfg-change either (the vg3 U verifier's
    finding 1; the PAR arms took the same fix one commit earlier). Any
    PAIR of the three refuses: one lever per row. The frozen `mix`
    recipe refuses all three (propagation is its own amendment: it
    would retire the mix golden hashes). gates.py, criterion_keys and
    every eval pool are UNTOUCHED, so gate numbers stay directly
    comparable to vg1/vg2. --crit-arm-it N (default off, any family)
    arms the unchanged stopping conjunction only at/after step N: gates
    are read on the unchanged cadence and the conjunction is evaluated
    and logged every read (crit_pass / crit_armed) but cannot stop the
    run earlier. Its pre-registered use is the U curriculum row, which
    arms at final-stage entry so an early pass is an observation and
    the row still reaches cap under the frozen endpoint law
    (task_designs.md Amendment 3 correction §A3C.5).
  - vg3 FF combined wave (remedy_proposals_draft.md §2; measured
    economics and readout ceilings in results/p8/bench/
    ff_mixture_economics.{py,txt} and ff_task_structure.{py,txt}): two
    new --recipe names on the unchanged FF gate cell, no new flags and
    no eval-pool change. --recipe ffmix90 (FF .90 / LM .10) is the
    mixture-economics lever — pure MIX_FRACS wiring, measured to move
    the SURVIVING LM gradient mass 2.78x (442 -> 159 tokens/step at
    B=16, 2-seed mean) rather than the answers/step it was proposed for
    (15.03 -> 15.65, +4%). --recipe ffcur is the task-structure lever:
    ffmix's vector verbatim plus an it-driven staged command depth
    (data_tasks.ff_stage_v1: flips_hi 1 to it<20000, 2 to it<28000,
    then the BINDING D8 law 3 for the last 20k), a pure function of
    `it` recomputed every iteration exactly like the F3 REC ramp, so
    --resume-full is stage-exact with no new stream state and no
    checkpoint-format change; the realized flips_hi rides every gate
    record and the schedule rides the run header as ff_stage. Both
    recipes log gate_ff (criterion, bar unchanged) plus the §4.2
    answer-type audit split gate_ff_value / gate_ff_unset — the S1-end
    decision instrument, because the raw gate cannot separate first-SET
    generalization (0.31641) from the constant `<unset>` floor
    (0.30859). ffcur additionally logs gate_ff_s1, the S1-SURFACE
    diagnostic cell (flips_hi=1 on its own seed band 777+900+R; one
    extra n=256 gate forward per gate read, ffcur only) — logged, never
    gating, never compared numerically to gate_ff. The explicit-erase
    (EE) surface is NOT implemented (deferred to iteration 4 by
    decision, 2026-08-17).
  - vg3 PAR head-to-head (remedy_proposals_draft.md §3; measured
    shortcut tables and economics in results/p8/bench/
    par_curriculum_shortcuts.{py,txt} and par_rp_shortcuts.{py,txt}):
    two default-OFF flags on the PAR TRAIN lane, one lever per row (the
    composition is refused). --par-curriculum runs the k-window ramp
    (data_tasks.par_stage_v1: k ~ U{2..5} to it<6000, top ramping to
    --par-k-hi by 18000, then the FROZEN D9 law U{0..k_hi} for the last
    30k of a 48k cap) — a pure function of `it` recomputed every
    iteration exactly like the F3 REC ramp, so --resume-full is
    window-exact with no new stream state; the realized window rides
    every gate record and the schedule rides the run header as
    par_stage, and the in-window diagnostic cells gate_par_k3/k4 are
    logged from the EXISTING preds_par cache (already-pre-registered
    §4.3 cells, seeds 1080/1081). --par-running-frac F routes fraction
    F of PAR draws to the running-parity law (probe at a random position
    p ~ U{112..383}, parity-fair prefix count, prefix-scaled band — the
    CRITIQUE'S repaired law), which makes the constant refuge 0.500 by
    construction; it MANDATES the gate_par_run diagnostic pool (seed
    1177, logged with p-quartile, SPAN-quartile and effective-count
    splits — 12 keys, never gating) and halves terminal-law exposure
    (12 -> 6 terminal answers/step at B=16, total unchanged) — the
    intended bet, stated as a known cost. BOTH flags are refused with
    --par-unary (its own distribution) and with each other: all four
    compositions of the three PAR train-lane knobs are un-pre-registered
    (§A5C.6 closed the curriculum x unary pair, which used to be
    accepted silently).
    The criterion, the gate cells and every eval pool are UNTOUCHED in
    both arms, so gate_par stays directly comparable to vg1/vg2. Both
    flags are CRITICAL_ARGS, and — because check_cfg's `k in pa` guard
    is BLIND to a key a pre-change checkpoint never saved (the
    k-curriculum design claimed the opposite; its critic showed the
    claim false) — POST_HOC_CRITICAL refuses outright any --resume-full
    whose saved args predate the flag while the flag is set.
  - referee fix pass (2026-08-16, results/p8/prereg/fleet_ops.md
    amendments): CRITICAL_ARGS extended with the stopping/eval
    instrument args (gate_n/gate_every/gate_fp32/val_windows/val_batch);
    --resume-full refuses a finished run (it >= stop_at) and the loop
    cannot train past stop_at; host stamped dot-free (FQDN pods would
    silently vanish from merges); tag-reuse guard (--clobber overrides)
    + run uuid/host stamped into checkpoint payloads; full-save .prev
    refresh via hardlink so full_{tag}.pt exists at every instant;
    periodic model save on its own cadence (true O14 decoupling);
    --outdir defaults to results/p8 and refuses results/p7 (frozen);
    --trunc refused in bytes mode; resume provenance logged as a
    header-path jsonl row.
  - vg4 schedule re-cuts: --ff-stage-breaks S1 S2 (--recipe ffcur only)
    and --par-stage-breaks WARM RAMP (--par-curriculum only) run a
    pre-registered re-cut of a staged train law without touching the
    module constants — task_designs.md Amendment 7 (FF, the ONE
    authorized re-cut: 20000/28000 -> 28000/36000) and §A5 R5's "double
    the warm" (PAR, 6000/18000 -> 12000/24000). The cut pair is a
    run-level CONFIG argument threaded to ff_stage_v1 / par_stage_v1 on
    every call (the par_k_hi pattern), so both schedules stay PURE
    functions of `it` and --resume-full stays stage-exact with no new
    stream state and no checkpoint-format change; the run's EFFECTIVE
    cuts ride the header (ff_stage/par_stage "breaks") and the
    --parse-only contract. Defaults absent = the shipped constants, so
    every existing stream, golden hash and header is byte-identical.
    Both are CRITICAL_ARGS + POST_HOC_CRITICAL (a pre-vg4 checkpoint
    saved no such key, so `k in pa` is blind to a re-cut resume) and
    both are validated up front: strictly increasing, positive, and
    inside --cap with a step left at the binding endpoint law.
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

from p7.data import V, Streamer
from p7.data_bytes import (DATA_DIR as BYTES_DIR, VOCAB_SIZE as BYTES_VOCAB,
                           ByteStreamer)
from p7.data_tasks import (FF_S1_END, FF_S2_END, MIX_FRACS, PAR_DIAG_KS,
                           PAR_RAMP_END, PAR_WARM_END, U_RAMP_END,
                           U_STAGE0_END, V31, MixedStreamer, ParStreamer,
                           ff_stage_v1, par_stage_v1, u_stage_v1)
from p7.gates import (FF_GATE_R, PAR_RUN_SEED, U_GATE_DECOR, U_GATE_K,
                      U_GATE_R, Criterion, GateRunner, criterion_keys,
                      par_gate_ks)
from p7.modeling import BDH, BDHConfig, ERASE_TOL, GATE_REBASE_MAX

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "review"))
from gpt_rope import RoPEGPT, RoPEGPTConfig

# optimizer detour adoption (2026-08-28, P10_NOTEBOOK entry 023):
# vendored Emerging-Optimizers + the arm constructors
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "vendor", "Emerging-Optimizers"))
from p7.optim_heads import build_optimizers

DEVICE = "cuda"


# gate families logged per run (P8_DESIGN §2.8/O3 as scoped by
# task_designs.md §5: every family PRESENT in the run's mixture is
# logged every gate — REC keys are not logged by the family-pure
# validity recipes, which do not train REC). --data par overrides with
# ("par",); bytes mode logs no gates at all.
GATE_FAMILIES = {"f1": ("rec",), "f2": ("rec",), "f3": ("rec",),
                 "mix": ("rec", "u", "ff"),
                 "umix": ("u",), "ffmix": ("ff",),
                 "ffmix90": ("ff",), "ffcur": ("ff",)}
assert set(GATE_FAMILIES) >= set(MIX_FRACS), \
    "a MIX_FRACS recipe has no GATE_FAMILIES row (it would KeyError at " \
    "run start — fail closed at import instead)"


def model_vocab(args) -> int:
    """Model vocab size per data/recipe. V3.1 (581) for every mixture
    and PAR arm — the task_designs.md §3 R24 pin, so no validity arm can
    be silently built at V3 size (PR1)."""
    if args.data == "bytes":
        return BYTES_VOCAB
    if args.data == "par" or args.recipe in MIX_FRACS:
        return V31.size
    return V.size


def build_model(args, device: str = DEVICE):
    vocab = model_vocab(args)
    if args.model == "bdh":
        cfg = BDHConfig(n_layer=args.n_layer_bdh, n_embd=args.n_embd,
                        n_head=args.nh, mlp_internal_dim_multiplier=args.mult,
                        vocab_size=vocab, norm=args.norm, rope=args.rope,
                        grad_ckpt=args.grad_ckpt, erase=args.erase,
                        erase_ckpt=args.erase_ckpt, gated=args.gated,
                        gated_ckpt=args.gated_ckpt,
                        gated_bias=args.gated_bias)
        return BDH(cfg).to(device), cfg
    cfg = RoPEGPTConfig(n_layer=args.n_layer_gpt, n_embd=args.n_embd,
                        n_head=8, block_size=args.block + 1,
                        vocab_size=vocab)
    return RoPEGPT(cfg).to(device), cfg


# schedule-critical args: a full resume with any of these changed silently
# corrupts the continued run (cosine shape, stream, mixture) or its
# stopping/eval instrument (gate cadence/size/dtype are the criterion's
# semantics — gate_dtype.md: gate numerics never change mid-phase; the
# bytes val geometry is the periodic-eval instrument) — O8.
CRITICAL_ARGS = ("model", "mult", "norm", "rope", "nh", "n_layer_bdh",
                 "n_layer_gpt", "n_embd", "trunc", "cap", "batch", "accum",
                 "block", "lr", "lr_horizon", "k_hi", "recipe", "seed_data", "data",
                 "par_k_hi", "par_unary",
                 "par_curriculum", "par_running_frac",
                 "ff_stage_breaks", "par_stage_breaks",
                 "u_cell", "u_multiprobe", "u_curriculum",
                 "gate_n", "gate_every", "gate_fp32", "crit_arm_it",
                 "val_windows", "val_batch",
                 "distill_targets", "distill_lambda", "dense_ckpt",
                 # optimizer detour adoption (entry 023): the optimizer
                 # is the train law of a run; same refusal semantics
                 "optimizer")

# CRITICAL_ARGS added AFTER checkpoints already existed, with the value
# the old checkpoints were trained under. check_cfg compares a critical
# key only `if k in pa`, so a checkpoint whose saved args predate the
# flag is INVISIBLE to that comparison — resuming it with the flag on
# would train a different distribution under the same tag, silently.
# (The vg3 PAR k-curriculum design claimed the CRITICAL_ARGS assert
# catches this; its critic showed the claim is false. This is the fix,
# on the align_queue refusal precedent: refuse, unconditionally, rather
# than downgrade to a --allow-cfg-change warning.)
#
# The U ladder's three knobs join it for the same reason and by the same
# argument (vg3 U verifier finding 1, task_designs.md Amendment 3
# correction §A3C.1): a vg1/vg2 U checkpoint has none of these keys, so
# --resume-full with any of them was accepted and would have continued
# the tag on a different U train law. `crit_arm_it` is here too — it is
# the STOPPING instrument, not the distribution, but a pre-flag
# checkpoint resumed with it would silently change the rule the run
# stops under, which is the same hazard one layer up.
#
# Membership carries a SECOND property: a mismatch on any of these keys
# is refused even when the key IS present and even under
# --allow-cfg-change (which exists for warm extensions — cap/lr — and
# never for the law a run trains or stops under). §A3.7 R7's 96k
# continuation is exactly the operation that needs the escape hatch, so
# the escape hatch must not carry these keys with it.
# The vg4 schedule re-cuts join for the same reason a third time: every
# pre-vg4 ffcur / --par-curriculum checkpoint was trained under the
# SHIPPED cuts and saved no ff_stage_breaks/par_stage_breaks key, so
# `k in pa` cannot see a re-cut resume — it would continue the tag under
# a different staged train law, which is exactly the hazard findings 1
# (U) and the PAR critic's finding closed.
POST_HOC_CRITICAL = {"par_curriculum": False, "par_running_frac": 0.0,
                     "u_cell": None, "u_multiprobe": False,
                     "u_curriculum": None, "crit_arm_it": None,
                     "ff_stage_breaks": None, "par_stage_breaks": None,
                     # optimizer detour adoption (entry 023): every
                     # pre-adoption checkpoint was trained under adamw;
                     # resuming one under a different --optimizer is
                     # refused outright (default matches, so
                     # adamw-vs-adamw resumes stay legal)
                     "optimizer": "adamw"}


# BDHConfig fields added after checkpoints already existed, with the
# defaults those checkpoints were trained under: a pre-kernel ckpt IS an
# erase='none' (K1) and gated=False (K2) model, so its saved cfg compares
# as one. Filled only for keys the CURRENT model's cfg actually has
# (a gptrope cfg gains nothing).
CFG_COMPAT_DEFAULTS = {"erase": "none", "erase_ckpt": False,
                       "gated": False, "gated_ckpt": False,
                       "gated_bias": 2.2}


def check_cfg(prev: dict, cfg_d: dict, args, full: bool) -> None:
    """Assert saved cfg == current cfg on ANY resume (silent mismatched
    loads succeed today — verified live corruption hazard, rev_ops O8).
    Full resume also checks CRITICAL_ARGS. --allow-cfg-change downgrades
    to a logged diff (warm extensions legitimately change cap/lr) —
    except for POST_HOC_CRITICAL keys, which are never downgradeable."""
    pc = prev.get("cfg") or {}
    if pc:
        pc = {**{k: v for k, v in CFG_COMPAT_DEFAULTS.items()
                 if k in cfg_d}, **pc}
    diffs = [f"cfg.{k}: saved={pc.get(k)!r} current={cfg_d.get(k)!r}"
             for k in sorted(set(pc) | set(cfg_d))
             if pc.get(k) != cfg_d.get(k)]
    hard: list[str] = []
    if full:
        pa = prev.get("args") or {}
        diffs += [f"args.{k}: saved={pa.get(k)!r} "
                  f"current={getattr(args, k, None)!r}"
                  for k in CRITICAL_ARGS
                  if k in pa and pa.get(k) != getattr(args, k, None)]
        hard = [k for k in POST_HOC_CRITICAL
                if k in pa and pa.get(k) != getattr(args, k, None)]
        # the `k in pa` guard above cannot see a key the checkpoint never
        # saved: a pre-flag checkpoint resumed WITH the flag would change
        # the training distribution silently. Not downgradeable.
        for k, dflt in POST_HOC_CRITICAL.items():
            cur = getattr(args, k, dflt)
            if k not in pa and cur != dflt:
                raise SystemExit(
                    f"--resume-full with --{k.replace('_', '-')}="
                    f"{cur!r}: this checkpoint's saved args have no "
                    f"{k!r} key, i.e. it PREDATES the flag and was "
                    "trained on the frozen law (PAR terminal / U "
                    "endpoint / the shipped stage cuts) under the "
                    "always-armed criterion. "
                    "check_cfg cannot "
                    "see the difference (it compares saved keys only), "
                    "so continuing would train a different distribution "
                    "under the same tag. Start a fresh run "
                    "(--allow-cfg-change does not cover this).")
    if diffs:
        msg = "resume cfg mismatch:\n  " + "\n  ".join(diffs)
        if hard:
            raise SystemExit(
                msg + f"\n{sorted(hard)} is a TRAIN-LAW / STOPPING-RULE "
                "flag: flipping it on --resume-full continues the same "
                "tag under a different distribution or a different "
                "stopping rule. NOT downgradeable — --allow-cfg-change "
                "buys warm extensions (cap/lr_horizon), never these. "
                "Start a fresh run.")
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
    ap.add_argument("--erase", choices=["none", "b1a", "b1b"],
                    default="none",
                    help="B1 delta-erase arm (P8_DESIGN §1/§4; frozen "
                         "kernel contract results/p8/prereg/kernel_b1.md; "
                         "bdh only). Forces --require-compile on.")
    ap.add_argument("--erase-ckpt", action="store_true",
                    help="per-level grad checkpoint on the erase fast "
                         "path (the non-exclusive form: ~2.7x at ~6 GB "
                         "whole-model — kernel_b1_bench.txt)")
    ap.add_argument("--gated", action="store_true",
                    help="B3 per-address diagonal gated-decay arm "
                         "(P8_DESIGN §1/§4 B3; frozen kernel contract "
                         "results/p8/prereg/kernel_b3.md; bdh only; "
                         "mutually exclusive with --erase). Forces "
                         "--require-compile on.")
    ap.add_argument("--gated-ckpt", action="store_true",
                    help="per-level grad checkpoint on the gated fast "
                         "path (the VRAM form — kernel_b3_bench.txt)")
    ap.add_argument("--gated-bias", type=float, default=2.2,
                    help="B3 gate logit bias b in gamma = sigma(Ux+b) "
                         "(default 2.2 -> gamma_init ~ 0.9, the "
                         "bench_gla.py regime; kernel_b3.md §1)")
    ap.add_argument("--require-compile", action="store_true",
                    help="torch.compile(fullgraph=True); compile/trace "
                         "failure is fatal instead of eager fallback "
                         "(rev_ops O12). Forced on for --erase and "
                         "--gated arms.")
    ap.add_argument("--trunc", type=int, default=None,
                    help="data-level truncation (the honest floor arm)")
    ap.add_argument("--cap", type=int, default=48000,
                    help="training-step cap (default 48000 — P8_DESIGN "
                         "§A3: 48k single cosine is the phase-wide "
                         "protocol; --lr-horizon 0 keeps the cosine "
                         "denominator equal to the cap)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-horizon", type=int, default=0, help="cosine denominator override (steps); 0 = cap. >cap truncates the cosine shape at cap (schedule-shape dissociation arms)")
    ap.add_argument("--optimizer",
                    choices=["adamw", "sgdm", "muon", "soap"],
                    default="adamw",
                    help="optimizer detour adoption (P10_NOTEBOOK entry "
                         "023): adamw = the historical recipe verbatim "
                         "(identity reference); sgdm = SGD momentum "
                         "0.9, wd 0.1 (L2); muon / soap = vendor "
                         "matrix optimizers on the weight tensors with "
                         "an AdamW sidecar on I/O params "
                         "(p7/optim_heads.py). --lr is the PRIMARY "
                         "optimizer's lr; the sidecar keeps 2e-3. "
                         "CRITICAL + POST_HOC_CRITICAL: never changes "
                         "on resume.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-init", type=int, default=None,
                    help="torch/cuda init seed (default: --seed)")
    ap.add_argument("--seed-data", type=int, default=None,
                    help="Streamer data seed (default: --seed)")
    ap.add_argument("--k-hi", type=int, default=4)
    ap.add_argument("--recipe",
                    choices=["f1", "f2", "f3", "mix", "umix", "ffmix",
                             "ffmix90", "ffcur"],
                    default="f1",
                    help="mix = P8 REC+U+FF+LM mixture (frozen draw "
                         "fractions .375/.1875/.1875/.25, P8_DESIGN §4; "
                         "U rows episode-aligned; F3 curriculum on REC "
                         "only; vocab V3.1). umix / ffmix = the "
                         "family-pure validity mixtures of "
                         "task_designs.md §3 (U .75 / LM .25 and "
                         "FF .75 / LM .25), used by the §8 "
                         "task-validity gates: family gate keys only, "
                         "family criterion conjunction, vocab V3.1. "
                         "vg3 FF wave: ffmix90 = FF .90 / LM .10 (the "
                         "mixture-economics lever, vector only); ffcur "
                         "= ffmix's vector plus the staged flips_hi "
                         "train law (ff_stage_v1: 1 / 2 / 3 at "
                         "0 / 20k / 28k, ending on the binding D8 law; "
                         "--ff-stage-breaks re-cuts it). "
                         "Both keep every FF eval pool byte-identical")
    ap.add_argument("--ff-stage-breaks", type=int, nargs=2, default=None,
                    metavar=("S1_END", "S2_END"),
                    help="vg4: re-cut the ffcur command-depth schedule "
                         "(data_tasks.ff_stage_v1) to flips_hi 1 for "
                         "it < S1_END, 2 for it < S2_END, then the "
                         "binding D8 law. Default: the shipped "
                         "20000 28000. task_designs.md Amendment 7 (the "
                         "ONE authorized re-cut) is 28000 36000. "
                         "--recipe ffcur only; CRITICAL_ARGS + "
                         "POST_HOC_CRITICAL: a resume may not change it")
    ap.add_argument("--data", choices=["episodes", "bytes", "par"],
                    default="episodes",
                    help="bytes = 8Z natural-text mode (P8_DESIGN §3; "
                         "results/p8/prereg/8z_configs.md); par = the "
                         "PAR run family (episode-aligned PAR .75 / "
                         "LM .25, vocab V3.1, gate_par curve criterion "
                         "at train-k)")
    ap.add_argument("--par-k-hi", type=int, default=16,
                    help="PAR training marker-count cap (train k <= 16, "
                         "eval sweeps to 64 elsewhere; D9)")
    ap.add_argument("--par-unary", action="store_true",
                    help="PAR unary-reference-stream variant (T22's "
                         "designed rescue arm)")
    ap.add_argument("--par-curriculum",
                    action=argparse.BooleanOptionalAction, default=False,
                    help="vg3 PAR1: staged PAR train k-window "
                         "(data_tasks.par_stage_v1 — k ~ U{2..5} to "
                         "6000, top ramping to --par-k-hi by 18000, "
                         "then the FROZEN D9 law U{0..k_hi}). Eval "
                         "pools, gate cells and the gate_par criterion "
                         "unchanged; logs the in-window diagnostic pair "
                         "gate_par_k3/k4. --data par only; "
                         "--par-stage-breaks re-cuts its schedule")
    ap.add_argument("--par-stage-breaks", type=int, nargs=2, default=None,
                    metavar=("WARM_END", "RAMP_END"),
                    help="vg4: re-cut the k-curriculum schedule "
                         "(data_tasks.par_stage_v1) to the warm window "
                         "for it < WARM_END, the ramp to it < RAMP_END, "
                         "then the frozen D9 law. Default: the shipped "
                         "6000 18000. §A5 R5's 'double the warm' lever "
                         "is 12000 24000. --par-curriculum only; "
                         "CRITICAL_ARGS + POST_HOC_CRITICAL: a resume "
                         "may not change it")
    ap.add_argument("--par-running-frac", type=float, default=0.0,
                    help="vg3 PAR2: fraction of PAR train draws carrying "
                         "the RUNNING-parity law (probe at a random "
                         "position, parity-fair prefix count, "
                         "prefix-scaled band — the constant refuge is "
                         "0.500 by construction). 0.5 is the remedy "
                         "value: PAR-terminal .375 / PAR-running .375 / "
                         "LM .25, and terminal-law exposure halves "
                         "(12 -> 6 answers/step at B=16). Mandates the "
                         "gate_par_run diagnostic. --data par only, "
                         "refused with --par-unary or --par-curriculum")
    ap.add_argument("--u-cell", default=None, metavar="K,R",
                    help="vg3 U2: train the U lane under the EVAL "
                         "cell's own draw law (K and R fixed, no "
                         "straddle, force_post coin 0.5) from the "
                         "train pool — the D6 train/eval distribution "
                         "gap as a one-lever oracle. --recipe umix "
                         "only")
    ap.add_argument("--u-multiprobe", action="store_true",
                    help="vg3 U3: strict-subset multiprobe U train "
                         "rows — probe 1 is the episode's own D2 probe "
                         "(first slot matches eval exactly), then K-2 "
                         "of the remaining K-1 keys, so one key is "
                         "always unprobed and the query-blind "
                         "elimination readout is never determined "
                         "(rev_residue R3). Eval stays single-probe. "
                         "--recipe umix only")
    ap.add_argument("--u-curriculum", choices=["v1"], default=None,
                    help="vg3 U1: staged U train geometry "
                         "(data_tasks.u_stage_v1 — (0,False,120) to "
                         "6k, linear ramp to 24k, then the frozen "
                         "(8,True,300) endpoint). Eval pools and gate "
                         "cells unchanged. --recipe umix only")
    ap.add_argument("--bytes-dir", default=BYTES_DIR,
                    help="corpus dir for --data bytes (p8ops/prep_corpus.py)")
    ap.add_argument("--val-windows", type=int, default=1024,
                    help="bytes: sequential val windows per periodic eval "
                         "(the full sweep runs once at the end regardless)")
    ap.add_argument("--val-batch", type=int, default=32)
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
    ap.add_argument("--dense-ckpt", nargs=3, type=int, default=None,
                    metavar=("FROM", "TO", "EVERY"),
                    help="P10 grok-wave: additionally write "
                         "full_<tag>_it{it:06d}.pt (non-overwriting, "
                         "model-only) at every EVERY steps for "
                         "FROM<=it<=TO, to catch a phase transition. "
                         "CRITICAL_ARGS.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gate-every", type=int, default=500)
    ap.add_argument("--gate-n", type=int, default=256,
                    help="criterion-gate episodes (P8_DESIGN §2.3/M16; "
                         "P7 used 64 — n=256 draws are a superset)")
    ap.add_argument("--gate-fp32", action="store_true",
                    help="compiled-fp32 gate fallback (default bf16; "
                         "results/p8/prereg/gate_dtype.md)")
    ap.add_argument("--crit-arm-it", type=int, default=None,
                    help="ARM the stopping criterion only at/after this "
                         "iteration: gates are read on the unchanged "
                         "cadence and the unchanged conjunction is "
                         "evaluated and logged every read (crit_pass / "
                         "crit_armed), but it cannot stop the run before "
                         "this step. Pre-registered use: the vg3 U "
                         "curriculum row arms at final-stage entry so an "
                         "early pass is an OBSERVATION and the row still "
                         "trains to cap under the frozen endpoint law "
                         "(task_designs.md Amendment 3 correction §A3C.5 "
                         "— R2b's second clause had no executable path "
                         "without this flag). CRITICAL_ARGS + "
                         "POST_HOC_CRITICAL: a resume may not change it.")
    ap.add_argument("--distill-targets", default=None,
                    help="P10 cell B (results/p10/prereg_lever_matrix.md "
                         "Amendments 2/3): path to the precomputed teacher "
                         "target store for THIS seed_data "
                         "(p10.wave_precompute). Adds candidate-set "
                         "KL(teacher||student) at the 1/16-sampled "
                         "REC/U-retain probe positions on top of the "
                         "unchanged CE loss. --recipe mix only; every "
                         "resume is refused (provenance state is not "
                         "checkpointed). CRITICAL_ARGS.")
    ap.add_argument("--distill-lambda", type=float, default=1.0,
                    help="P10 cell B: KL weight (default 1.0). "
                         "CRITICAL_ARGS.")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default="results/p8")
    ap.add_argument("--clobber", action="store_true",
                    help="overwrite an existing ckpt/full for this tag "
                         "(default: refuse — cross-wave tag-reuse guard)")
    ap.add_argument("--parse-only", action="store_true",
                    help="validate the invocation (argparse + every "
                         "mode guard) and print the resolved run "
                         "contract — vocab, criterion conjunction, "
                         "logged gate families, stream — then exit "
                         "without touching disk, the GPU or the model "
                         "(spec dry-runs: p8ops/specs/*.json)")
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
    bytes_mode = args.data == "bytes"
    par_mode = args.data == "par"
    mix_mode = args.recipe in MIX_FRACS      # any MixedStreamer recipe
    rec_mix = args.recipe == "mix"           # the only one training REC
    if bytes_mode and args.block < 512:
        ap.error("--data bytes needs --block >= 512 (ICL bins, "
                 "bytes_corpus.md §4)")
    if bytes_mode and args.trunc is not None:
        ap.error("--trunc is inert with --data bytes (ByteStreamer has no "
                 "truncation) — refusing a silently no-op arm flag")
    if bytes_mode and (args.recipe != "f1" or args.k_hi != 4):
        print("WARNING: --recipe/--k-hi are inert in bytes mode "
              "(no curriculum, no gates — 8z_configs.md §1)", flush=True)
    if mix_mode and args.data != "episodes":
        ap.error(f"--recipe {args.recipe} requires --data episodes (PAR "
                 "is its own run family: --data par; bytes has no episode "
                 "mixture)")
    if (mix_mode or par_mode) and args.trunc is not None:
        ap.error(f"--trunc is inert with --recipe {args.recipe} and "
                 "--data par (aligned rows are untruncated) — refusing a "
                 "silently no-op flag")
    if (mix_mode or par_mode) and args.block < 512:
        ap.error(f"--recipe {args.recipe} and --data par need "
                 "--block >= 512 (aligned episode rows are padded to the "
                 "full window)")
    if mix_mode and args.k_hi != 4:
        print(f"WARNING: --k-hi is inert with --recipe {args.recipe} (F3 "
              "K weights fixed inside MixedStreamer)", flush=True)
    # P10 cell B distillation guards (prereg_lever_matrix.md Amendments
    # 2/3). The flag is mix-only, and every resume is refused: the
    # provenance-carrying stream's extra state (buf_draw/buf_off/
    # _queue_prov) is NOT checkpointed, so a resumed distill row would
    # silently lose target alignment.
    if args.distill_targets:
        if args.recipe != "mix":
            ap.error("--distill-targets requires --recipe mix (targets "
                     "are keyed to the mix stream's draws)")
        if args.resume_full or args.resume_warm or args.resume_alias:
            ap.error("--distill-targets refuses every resume: provenance "
                     "state is not checkpointed (Amendment 2); rerun the "
                     "row fresh")
        if args.distill_lambda <= 0:
            ap.error("--distill-lambda must be > 0")
    if par_mode and (args.recipe != "f1" or args.k_hi != 4):
        print("WARNING: --recipe/--k-hi are inert with --data par (the "
              "REC F3 curriculum does not apply to ParStreamer; PAR's "
              "own train-lane levers are --par-curriculum and "
              "--par-running-frac)", flush=True)
    # vg3 PAR guards (remedy_proposals_draft.md §3). Both levers are PAR
    # train-lane only and are refused rather than left silently inert
    # (the --gated-bias precedent); the head-to-head is TWO arms, one
    # lever per row, so their composition is refused too.
    if (args.par_curriculum or args.par_running_frac) and not par_mode:
        ap.error("--par-curriculum/--par-running-frac require --data par "
                 "(the vg3 PAR arms are train-lane levers on "
                 "ParStreamer; they are inert everywhere else)")
    if not 0.0 <= args.par_running_frac <= 1.0:
        ap.error(f"--par-running-frac out of range: "
                 f"{args.par_running_frac} (want 0.0 <= f <= 1.0)")
    if args.par_running_frac > 0.0 and args.par_unary:
        ap.error("--par-unary with --par-running-frac > 0: the "
                 "unary-reference stream is T22's own distribution and "
                 "the running law is not defined on it — the "
                 "composition is not pre-registered")
    if args.par_curriculum and args.par_running_frac > 0.0:
        ap.error("--par-curriculum with --par-running-frac > 0: the vg3 "
                 "PAR wave is a HEAD-TO-HEAD of two arms, one lever per "
                 "row (remedy_proposals_draft.md §3) — the composition "
                 "is not pre-registered")
    # the fourth pair (§A5C.6): --par-unary is T22's own train law, and
    # the k-curriculum's warm/ramp windows were audited on the PLAIN
    # distribution only (par_curriculum_shortcuts.txt PART B). The
    # composition is un-pre-registered exactly like the other three, and
    # was the one pair that used to be accepted silently.
    if args.par_curriculum and args.par_unary:
        ap.error("--par-curriculum with --par-unary: the unary-reference "
                 "stream is T22's own distribution and the k-curriculum "
                 "stage laws are audited on the plain PAR law only "
                 "(task_designs.md §A5.4) — the composition is not "
                 "pre-registered")
    # vg4 schedule re-cuts. Both flags are scoped to the schedule they
    # cut and refused elsewhere rather than left silently inert (the
    # --gated-bias precedent), and both are validated here so a bad cut
    # dies in --parse-only instead of at the stage function's assert
    # minutes into a lane.
    if args.ff_stage_breaks is not None and args.recipe != "ffcur":
        ap.error("--ff-stage-breaks requires --recipe ffcur (it re-cuts "
                 "data_tasks.ff_stage_v1, which no other recipe drives — "
                 "refusing a silently no-op flag)")
    if args.par_stage_breaks is not None and not args.par_curriculum:
        ap.error("--par-stage-breaks requires --par-curriculum (it "
                 "re-cuts data_tasks.par_stage_v1, which nothing else "
                 "drives — refusing a silently no-op flag)")
    for fl, br in (("ff-stage-breaks", args.ff_stage_breaks),
                   ("par-stage-breaks", args.par_stage_breaks)):
        if br is None:
            continue
        b1, b2 = br
        if not 0 < b1 < b2 < args.cap:
            # b2 == cap would train the ramp to the last step and never
            # reach the binding endpoint law, which is the property both
            # schedules are pre-registered on ("the run ENDS trained on
            # the pre-registered distribution")
            ap.error(f"--{fl} {b1} {b2}: want 0 < S1 < S2 < --cap "
                     f"({args.cap}) — the cuts must be strictly "
                     "increasing, positive, and inside the cap with at "
                     "least one step left at the binding endpoint law")
    # the EFFECTIVE schedules this run trains under: the shipped module
    # constants unless a flag re-cut them. Passed to the stage functions
    # on every call (like par_k_hi), so they stay pure functions of `it`
    # and --resume-full needs no new stream state.
    ff_breaks = tuple(args.ff_stage_breaks or (FF_S1_END, FF_S2_END))
    par_breaks = tuple(args.par_stage_breaks or (PAR_WARM_END,
                                                 PAR_RAMP_END))
    # vg3 U-ladder guards (remedy_proposals_draft.md §1). The knobs
    # touch the U TRAIN lane only and are scoped to the family-pure U
    # validity recipe: on `mix` they would change the frozen §4
    # production stream (its own amendment), and everywhere else they
    # are inert — refused rather than silently no-op, the --gated-bias
    # precedent.
    u_cell = None
    u_lane = (args.u_cell, args.u_multiprobe, args.u_curriculum)
    if any(u_lane) and args.recipe != "umix":
        ap.error("--u-cell/--u-multiprobe/--u-curriculum require "
                 "--recipe umix (the vg3 U ladder is the family-pure U "
                 "instrument; the frozen `mix` recipe refuses them — "
                 "propagating a U-lane change into the production "
                 "mixture retires the mix golden hashes and is its own "
                 "task_designs amendment)")
    # one lever per row: NO pair of the three knobs is a registered row
    # (§A3.6's table has one knob per row and the reading order reads one
    # lever per row). All three pairs refuse — the vg3 U verifier's
    # finding 7 was that only the first pair did.
    for a, b in (("u_cell", "u_curriculum"), ("u_cell", "u_multiprobe"),
                 ("u_curriculum", "u_multiprobe")):
        if getattr(args, a) and getattr(args, b):
            ap.error(f"--{a.replace('_', '-')} with "
                     f"--{b.replace('_', '-')}: the vg3 ladder is one "
                     "lever per row (§A3.6's rows carry exactly one "
                     "knob each, and §A3.7 R3/R4 read one lever per "
                     "row) — the composition is not pre-registered")
    if args.u_cell:
        try:
            K, R = (int(v) for v in args.u_cell.split(","))
        except ValueError:
            ap.error(f"--u-cell wants K,R (got {args.u_cell!r})")
        if not 2 <= K <= 4 or not 1 <= R <= 4:
            # upper bound is the D6 train law's own range (F3_K_WEIGHTS
            # = {2,3,4}); it is also what keeps a --u-cell x
            # --u-multiprobe row inside the derived U_ROW_MAX bound
            ap.error(f"--u-cell K,R out of the D6 range: 2 <= K <= 4 "
                     f"and 1 <= R <= 4 (got {K},{R})")
        u_cell = (K, R)
    # criterion arming window (vg3 U R2b). Refused rather than left
    # silently inert: bytes mode has no criterion at all, and a value
    # outside (0, cap) either arms immediately (no-op) or never arms
    # (a run that cannot stop by its own rule, which is not a protocol
    # anyone pre-registered).
    if args.crit_arm_it is not None:
        if bytes_mode:
            ap.error("--crit-arm-it with --data bytes: bytes runs have no "
                     "criterion (they train to cap), so the flag would be "
                     "silently inert")
        if not 0 < args.crit_arm_it < args.cap:
            ap.error(f"--crit-arm-it out of range: want 0 < arm < --cap "
                     f"({args.cap}); got {args.crit_arm_it} "
                     "(<=0 arms immediately = no-op; >=cap can never arm "
                     "= a run with no stopping rule)")
    # K1 erase-arm guards (O12): delta arms never run eager — an eager
    # fallback doubles their footprint mid-queue, so compile failure is
    # promoted from a print to a fatal error via --require-compile
    if args.erase != "none" and args.model != "bdh":
        ap.error("--erase requires --model bdh (the B1 mutation is a BDH "
                 "state-transition change)")
    if args.erase == "none" and args.erase_ckpt:
        ap.error("--erase-ckpt without --erase (the default arm uses "
                 "--grad-ckpt)")
    # K2 gated-arm guards (kernel_b3.md; same O12 discipline as --erase)
    if args.gated and args.model != "bdh":
        ap.error("--gated requires --model bdh (the B3 mutation is a BDH "
                 "state-transition change)")
    if args.gated and args.erase != "none":
        ap.error("--gated and --erase are mutually exclusive (the B1 x "
                 "B3 composition is not pre-registered — kernel_b3.md §1)")
    if not args.gated and args.gated_ckpt:
        ap.error("--gated-ckpt without --gated (the default arm uses "
                 "--grad-ckpt)")
    if not args.gated and args.gated_bias != 2.2:
        ap.error("--gated-bias without --gated (the bias is inert "
                 "outside B3 arms — refusing a silently no-op flag)")
    if args.gated and args.block > 512:
        ap.error("--gated with --block > 512: the B3 fp64 trained-key "
                 "acceptance and the fold-validity envelope table are "
                 "T=512-bound, and the fold's fp32 global cumsum error "
                 "grows ~linearly with block*|log gamma| (kernel_b3.md "
                 "Amendment 1) — re-run the O10 acceptance at the larger "
                 "block before lifting this guard")
    if args.require_compile and not args.compile:
        ap.error("--require-compile contradicts --no-compile")
    if args.erase != "none" or args.gated:
        arm = "--erase" if args.erase != "none" else "--gated"
        if not args.compile:
            ap.error(f"{arm} arms require --compile (O12: eager doubles "
                     "the delta/gated footprint)")
        if not args.require_compile:
            print(f"NOTE: --require-compile forced on for {arm} arm "
                  "(O12)", flush=True)
            args.require_compile = True
    parts = os.path.realpath(args.outdir).split(os.sep)
    if any(a == "results" and b == "p7" for a, b in zip(parts, parts[1:])):
        ap.error("--outdir points into results/p7 (frozen)")
    # gate families this run logs (O3 scoped to the families present —
    # GATE_FAMILIES) and the pre-registered stopping conjunction
    fams = () if bytes_mode else ("par",) if par_mode \
        else GATE_FAMILIES[args.recipe]
    crit_keys = None if bytes_mode else criterion_keys(args.recipe,
                                                       args.data)
    if args.parse_only:
        # spec dry-run: the invocation is fully validated above; report
        # the resolved contract and exit before touching disk/GPU
        print(json.dumps(
            {"parse_only": 1, "tag": args.tag, "model": args.model,
             "recipe": args.recipe, "data": args.data,
             "vocab": model_vocab(args), "criterion": crit_keys,
             "gate_families": list(fams), "cap": args.cap,
             "erase": args.erase, "gated": int(args.gated),
             "require_compile": int(args.require_compile),
             "u_cell": list(u_cell) if u_cell else None,
             "u_multiprobe": int(args.u_multiprobe),
             "u_curriculum": args.u_curriculum,
             "crit_arm_it": args.crit_arm_it,
             "ff_stage_breaks": (list(ff_breaks)
                                 if args.recipe == "ffcur" else None),
             "par_curriculum": int(args.par_curriculum),
             "par_stage_breaks": (list(par_breaks)
                                  if args.par_curriculum else None),
             "par_running_frac": args.par_running_frac,
             "seed_init": args.seed_init, "seed_data": args.seed_data,
             "stream": ("ByteStreamer" if bytes_mode else "ParStreamer"
                        if par_mode else f"MixedStreamer:{args.recipe}"
                        if mix_mode else "Streamer")}), flush=True)
        return
    torch.manual_seed(args.seed_init)
    os.makedirs(args.outdir, exist_ok=True)
    ckpt_path = os.path.join(args.outdir, f"ckpt_{args.tag}.pt")
    full_path = os.path.join(args.outdir, f"full_{args.tag}.pt")
    same_full = bool(args.resume_full) and os.path.exists(full_path) and \
        os.path.realpath(args.resume_full) == os.path.realpath(full_path)
    existing = [p for p in (ckpt_path, full_path) if os.path.exists(p)]
    if existing and not same_full and not args.clobber:
        raise SystemExit(
            f"tag-reuse guard: {existing} exist(s) and this run would "
            "overwrite them (different run, same tag — the phantom-twin "
            f"hazard). Resume with --resume-full {full_path}, pick a new "
            "tag, or pass --clobber.")
    device = args.device
    dev_type = device.split(":")[0]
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
    # dot-free host: merge_jsonl parses {tag}.{host}.{uuid}.jsonl — an FQDN
    # pod hostname would silently drop the instance from every merge
    host = socket.gethostname().split(".")[0] or "host"
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=10).stdout.strip().splitlines()[0]
    except Exception:
        driver = "unknown"
    gpu = torch.cuda.get_device_name(0) \
        if dev_type == "cuda" and torch.cuda.is_available() else "cpu"
    log_path = os.path.join(args.outdir,
                            f"{args.tag}.{host}.{run_id}.jsonl")
    # stopping rule + gate-instrument config, stamped into the header
    # (package T2: the criterion is a pre-registered conjunction over the
    # families in the run's mixture — gate_families.md; bytes mode has no
    # criterion and trains to cap)
    crit = None if bytes_mode else Criterion(crit_keys)
    if bytes_mode:
        crit_cfg = None
    else:
        cells = {}
        if "rec" in fams:
            cells["rec"] = {"K": [1, 4], "gap_hi": 8, "long_tail": True}
        if "u" in fams:
            cells["u"] = {"K": U_GATE_K, "R": U_GATE_R,
                          "decor_frac": U_GATE_DECOR}
        if "ff" in fams:
            cells["ff"] = {"R": FF_GATE_R}
        if "par" in fams:
            cells["par"] = {"ks": list(par_gate_ks(args.par_k_hi)),
                            "unary": bool(args.par_unary)}
            # vg3: logged-only diagnostics, never criterion terms
            if args.par_curriculum:
                cells["par"]["diag_ks"] = list(PAR_DIAG_KS)
            if args.par_running_frac > 0.0:
                cells["par"]["run_seed"] = PAR_RUN_SEED
        crit_cfg = {**crit.config(), "cap": args.cap,
                    "gate_n": args.gate_n, "gate_every": args.gate_every,
                    "gate_dtype": "fp32" if args.gate_fp32 else "bf16",
                    "seed_base": 777, "cells": cells}
        if args.crit_arm_it is not None:
            # the stopping rule's arming window is part of the criterion
            # contract, so it is stamped where the conjunction is
            crit_cfg["arm_it"] = args.crit_arm_it
    # vg3 U1: the frozen stage table, stamped into the header from the
    # shipped schedule function itself (the run header is written before
    # --resume-full restores `it`, so the header carries the TABLE and
    # every gate record carries the realized (gap_hi, long_tail, target))
    u_stage_cfg = None if not args.u_curriculum else {
        "table": args.u_curriculum, "start": list(u_stage_v1(0)),
        "endpoint": list(u_stage_v1(U_RAMP_END)),
        "breaks": [U_STAGE0_END, U_RAMP_END]}
    # vg3 FF2: same convention for the ffcur command-depth schedule —
    # the header carries the TABLE, every gate record the realized stage
    # (vg4: `breaks` is the run's EFFECTIVE cut pair — the shipped
    # constants unless --ff-stage-breaks / --par-stage-breaks re-cut it)
    ff_stage_cfg = None if args.recipe != "ffcur" else {
        "table": "v1", "start": ff_stage_v1(0, ff_breaks),
        "endpoint": ff_stage_v1(ff_breaks[1], ff_breaks),
        "breaks": list(ff_breaks)}
    # vg3 PAR1: same convention for the k-window ramp — the header
    # carries the TABLE, every gate record the realized (k_lo, k_hi)
    par_stage_cfg = None if not args.par_curriculum else {
        "table": "v1",
        "start": list(par_stage_v1(0, args.par_k_hi, par_breaks)),
        "endpoint": list(par_stage_v1(par_breaks[1], args.par_k_hi,
                                      par_breaks)),
        "breaks": list(par_breaks)}
    header = {"header": 1, "tag": args.tag, "uuid": run_id, "host": host,
              "seed": args.seed, "seed_init": args.seed_init,
              "seed_data": args.seed_data, "params": n_params,
              "vocab": cfg_d["vocab_size"], "git": git,
              # optimizer detour adoption (entry 023)
              "optimizer": args.optimizer,
              "u_stage": u_stage_cfg, "ff_stage": ff_stage_cfg,
              "par_stage": par_stage_cfg,
              "torch": torch.__version__,
              "cuda": torch.version.cuda, "driver": driver, "gpu": gpu,
              "criterion": crit_cfg, "args": vars(args)}
    print(json.dumps(header), flush=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(header) + "\n")

    is_bdh = args.model == "bdh"
    fwd_model = model
    if args.compile:
        if args.require_compile:
            # O12: fullgraph — a graph break or backend failure raises at
            # the first training step and kills the run (no eager path)
            fwd_model = torch.compile(model, fullgraph=True)
        else:
            try:
                fwd_model = torch.compile(model)
            except Exception as e:  # compile is an optimization, not a gate
                print(f"torch.compile failed, running eager: {e}",
                      flush=True)
    gate = None if bytes_mode else \
        GateRunner(model, is_bdh, device=device, fp32=args.gate_fp32,
                   compile=args.compile)

    def train_logits(xb):
        if is_bdh:
            return fwd_model(xb, need_state=False)[0]
        return fwd_model(xb)[0]

    if bytes_mode:
        stream = ByteStreamer(args.seed_data + 1, data_dir=args.bytes_dir)
    elif par_mode:
        stream = ParStreamer(args.seed_data + 1, k_hi=args.par_k_hi,
                             unary_ref=args.par_unary,
                             running_frac=args.par_running_frac)
    elif mix_mode:
        if args.distill_targets:
            from p10.prov_stream import ProvMixedStreamer
            stream = ProvMixedStreamer(args.seed_data + 1,
                                       mixture=args.recipe,
                                       u_cell=u_cell,
                                       u_multiprobe=args.u_multiprobe)
        else:
            stream = MixedStreamer(args.seed_data + 1, mixture=args.recipe,
                                   u_cell=u_cell,
                                   u_multiprobe=args.u_multiprobe)
    else:
        stream = Streamer(args.seed_data + 1, k_hi=args.k_hi,
                          trunc=args.trunc, recipe=args.recipe)
    # P10 cell B: load the precomputed teacher targets (draw-index keyed)
    distill_targets = distill_cand = distill_tlp = None
    distill_kl = None
    if args.distill_targets:
        from p10.distill_loss import distill_kl as _dkl
        distill_kl = _dkl
        store = torch.load(args.distill_targets, map_location="cpu",
                           weights_only=False)
        meta = store["meta"]
        if meta["seed_data"] != args.seed_data:
            raise SystemExit(
                f"--distill-targets seed mismatch: store was built for "
                f"seed_data={meta['seed_data']}, this run uses "
                f"{args.seed_data}")
        if meta.get("dose_mod") != 16:
            raise SystemExit(
                f"--distill-targets dose mismatch: store dose_mod="
                f"{meta.get('dose_mod')}, registered wave dose is 1/16 "
                "(Amendment 3)")
        distill_targets = {int(k): v for k, v in store["targets"].items()}
        distill_cand = {k: torch.tensor([V31.stoi[c] for c in v["cands"]])
                        for k, v in distill_targets.items()}
        distill_tlp = {k: torch.tensor(v["lp"])
                       for k, v in distill_targets.items()}
        print(f"distill targets loaded: {len(distill_targets)} probes "
              f"(dose 1/{meta['dose_mod']}, lambda={args.distill_lambda})",
              flush=True)
    # optimizer detour adoption (entry 023): arm construction lives in
    # p7/optim_heads.py; with --optimizer adamw this returns
    # byte-identical behavior to the line it replaces (detour
    # equivalence obligations passed against the same vendored pin)
    opt, opt_report = build_optimizers(args, model)
    for line in opt_report:
        print(f"optimizer: {line}", flush=True)
    it0, consec0, stop_at0, elapsed0 = 0, 0, None, 0.0
    if args.resume_full:
        fc = torch.load(args.resume_full, map_location="cpu",
                        weights_only=False)
        if fc.get("stop_at") is not None and fc["it"] >= fc["stop_at"]:
            raise SystemExit(
                f"refusing --resume-full: {args.resume_full} is a finished "
                f"run (it={fc['it']} >= stop_at={fc['stop_at']}); training "
                "past the stopping rule is off-protocol — extract weights "
                "from the full checkpoint instead")
        check_cfg(fc, cfg_d, args, full=True)
        model.load_state_dict(fc["model"])
        opt.load_state_dict(fc["opt"])
        st = fc["stream"]
        if bytes_mode:
            stream.rng.bit_generator.state = st["np_state"]
        elif par_mode:
            stream.rng.setstate(st["rng"])
        else:
            stream.rng.setstate(st["rng"])
            stream.buf_ids = list(st["buf_ids"])
            stream.buf_mask = list(st["buf_mask"])
            stream.buf_dist = list(st["buf_dist"])
            stream.set_stage(st["gap_hi"], st["long_tail"])
            if mix_mode:   # aligned-queue exactness, every mixture
                if "align_queue" not in st:
                    raise SystemExit(
                        "--resume-full: this checkpoint predates the "
                        "aligned-FF lane change (task_designs.md "
                        "Amendment 2) — it carries the old u_queue "
                        "state and was trained on a DIFFERENT mixture "
                        "distribution under the same --recipe name, "
                        "which check_cfg cannot see. Start a fresh run.")
                stream.align_queue = [(list(i), list(m))
                                      for i, m in st["align_queue"]]
                stream.counts = dict(st["counts"])
        torch.set_rng_state(fc["torch_rng"])
        if dev_type == "cuda" and fc.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(fc["cuda_rng"])
        it0, consec0 = fc["it"] + 1, fc["consec"]
        stop_at0, elapsed0 = fc["stop_at"], fc["elapsed"]
        print(f"full resume from {args.resume_full} at it={fc['it']} "
              f"(consec={consec0} stop_at={stop_at0} "
              f"elapsed={elapsed0:.1f}s)", flush=True)
        # provenance for merged-file analysis (no "it" key: rides the
        # merge_jsonl header path, like final_val)
        rrec = {"resumed": 1, "from": args.resume_full, "from_it": fc["it"],
                "uuid": run_id}
        print(json.dumps(rrec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rrec) + "\n")
    warmup = 200
    lr_horizon = args.lr_horizon or args.cap
    assert lr_horizon >= args.cap, "--lr-horizon must be >= --cap"

    def get_lr(it):
        if it < warmup:
            return args.lr * (it + 1) / warmup
        r = (it - warmup) / max(1, lr_horizon - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r)))

    EARLY, LATE = slice(40, 104), slice(448, 512)   # bytes_corpus.md §4

    @torch.no_grad()
    def byte_val(n_win=None):
        """bits/byte + ICL (mean CE late − early, nats) over the first
        n_win sequential val windows (None = full sweep, the C-i form).
        bf16 autocast forward on cuda, fp32 CE accumulation, single host
        sync. Protocol frozen in bytes_corpus.md §3-4."""
        model.eval()
        acc = torch.zeros(3, dtype=torch.float32, device=device)
        seen = 0
        for x, y, _ in stream.val_iter(args.val_batch, args.block, device):
            if n_win is not None and seen + x.shape[0] > n_win:
                x, y = x[:n_win - seen], y[:n_win - seen]
            if dev_type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = train_logits(x)
            else:
                lg = train_logits(x)
            ce = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)),
                                 y.reshape(-1),
                                 reduction="none").view(x.shape[0], -1)
            acc += torch.stack([ce.sum(), ce[:, EARLY].sum(),
                                ce[:, LATE].sum()])
            seen += x.shape[0]
            if n_win is not None and seen >= n_win:
                break
        model.train()
        tot, early, late = acc.tolist()
        return (tot / (seen * args.block) / math.log(2),
                (late - early) / (seen * 64), seen)

    def save(step):
        # atomic, no load-back verify (perf item 11; resume asserts cfg)
        tmp = ckpt_path + ".tmp"
        torch.save({"model": model.state_dict(), "cfg": cfg_d,
                    "args": vars(args), "git": git, "step": step,
                    "uuid": run_id, "host": host,
                    "n_params": n_params}, tmp)
        os.replace(tmp, ckpt_path)

    def stream_state():
        if bytes_mode:
            return {"np_state": stream.rng.bit_generator.state}
        if par_mode:
            return {"rng": stream.rng.getstate()}
        st = {"rng": stream.rng.getstate(),
              "buf_ids": list(stream.buf_ids),
              "buf_mask": list(stream.buf_mask),
              "buf_dist": list(stream.buf_dist),
              "gap_hi": stream.gap_hi,
              "long_tail": stream.long_tail}
        if mix_mode:   # exact resume needs the aligned queue + counts
            # (mix AND the family-pure umix/ffmix configurations)
            st["align_queue"] = [(list(i), list(m))
                                 for i, m in stream.align_queue]
            st["counts"] = dict(stream.counts)
        return st

    def save_full(it):
        """Atomic rolling last-2: write .tmp, refresh .prev via a hardlink
        of the current file, then swap .tmp in — full_{tag}.pt exists at
        every instant (no window with neither current nor new on disk)."""
        payload = {"model": model.state_dict(), "opt": opt.state_dict(),
                   "it": it, "consec": crit.consec if crit else 0,
                   "stop_at": stop_at,
                   "stream": stream_state(),
                   "torch_rng": torch.get_rng_state(),
                   "cuda_rng": (torch.cuda.get_rng_state_all()
                                if dev_type == "cuda" else None),
                   "elapsed": elapsed0 + time.time() - t0,
                   "uuid": run_id, "host": host,
                   "cfg": cfg_d, "args": vars(args), "git": git}
        tmp = full_path + ".tmp"
        torch.save(payload, tmp)
        if os.path.exists(full_path):
            keep = full_path + ".prev.tmp"
            if os.path.exists(keep):
                os.remove(keep)
            os.link(full_path, keep)
            os.replace(keep, full_path + ".prev")
        os.replace(tmp, full_path)

    def dense_save(it, path):
        """P10 grok-wave: non-overwriting model-only snapshot (for FC
        scoring a phase transition); no opt/stream needed."""
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "cfg": cfg_d,
                    "args": vars(args), "git": git, "step": it,
                    "uuid": run_id, "host": host,
                    "n_params": n_params}, tmp)
        os.replace(tmp, path)

    t0 = time.time()
    if crit is not None:
        crit.consec = consec0
    stop_at = stop_at0
    it = it0
    kl_acc = 0.0    # P10 cell B: KL accumulators for the gate record
    kl_n = 0
    while it < args.cap:
        if stop_at is not None and it > stop_at:
            break    # belt-and-braces: never train past the stopping rule
        # REC-side curriculum only (D5) — umix/ffmix train no REC
        if args.recipe == "f3" or rec_mix:
            if it < 2000:
                stream.set_stage(0, False)
            elif it < 10000:
                stream.set_stage(round(8 * (it - 2000) / 8000), False)
            else:
                stream.set_stage(8, True)
        # vg3 U1: staged U train geometry, same mechanism — a pure
        # function of `it`, recomputed every iteration, so --resume-full
        # lands on the right stage with no new stream state
        if args.u_curriculum == "v1":
            stream.set_u_stage(*u_stage_v1(it))
        # vg3 FF2: staged FF command depth on --recipe ffcur, same
        # mechanism — pure function of `it`, recomputed every iteration,
        # idempotent, so --resume-full lands on the right stage with no
        # new stream state and no checkpoint-format change
        if args.recipe == "ffcur":
            stream.set_ff_stage(ff_stage_v1(it, ff_breaks))
        # vg3 PAR1: staged PAR draw window on --par-curriculum, same
        # mechanism — pure function of `it`, recomputed every iteration,
        # idempotent, so --resume-full lands on the right window with no
        # new stream state and no checkpoint-format change
        if par_mode and args.par_curriculum:
            stream.set_k_window(*par_stage_v1(it, args.par_k_hi,
                                              par_breaks))
        for g in opt.param_groups:
            g["lr"] = get_lr(it)
        opt.zero_grad()
        for _ in range(args.accum):
            if distill_targets is not None:
                (xb, yb, mb), dprov = stream.batch(args.batch, args.block,
                                                   device)
            else:
                xb, yb, mb = stream.batch(args.batch, args.block, device)
                dprov = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = train_logits(xb)
                ce = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                     yb.view(-1), reduction="none")
                loss = (ce * mb.view(-1)).sum() / mb.sum().clamp_min(1)
                if dprov is not None:
                    kl, n_kl = distill_kl(logits, mb, dprov,
                                          distill_targets, distill_cand,
                                          distill_tlp, device)
                    if kl is not None:
                        loss = loss + args.distill_lambda * kl
                        kl_acc += float(kl.detach()) * n_kl
                        kl_n += n_kl
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % args.gate_every == 0 or it == args.cap - 1 \
                or (stop_at is not None and it >= stop_at):
            if bytes_mode:   # 8Z: no recall gates, no early stop (§3)
                vb, vi, _ = byte_val(args.val_windows)
                rec = {"it": it, "loss": float(loss.detach()),
                       "val_bpb": round(vb, 5), "icl": round(vi, 5),
                       "lr": get_lr(it),
                       "dt": round(elapsed0 + time.time() - t0, 1)}
            else:
                # every family in the run's mixture is logged every gate
                # (O3); only criterion_keys drive the stopping rule
                gb = 16 if (is_bdh and args.mult >= 64) else 64
                rec = {"it": it, "loss": float(loss.detach())}
                if distill_targets is not None:   # P10 cell B
                    rec["distill_kl"] = (round(kl_acc / kl_n, 5)
                                         if kl_n else None)
                    rec["distill_n"] = kl_n
                    kl_acc = 0.0
                    kl_n = 0
                if "rec" in fams:
                    rec["gate_k1"] = gate.gate(1, n=args.gate_n,
                                               trunc=args.trunc, batch=gb)
                    rec["gate_k4"] = gate.gate(4, n=args.gate_n,
                                               trunc=args.trunc, batch=gb)
                if "u" in fams:
                    rec.update(gate.gate_u(n=args.gate_n, batch=gb))
                if "ff" in fams:
                    # gate_ff + the §4.2 answer-type audit split
                    # (gate_ff_value / gate_ff_unset): logged every gate,
                    # never gating; gate_ff itself is bit-identical to
                    # the pre-vg3 read (same pool, same predictions)
                    rec.update(gate.gate_ff_audit(n=args.gate_n, batch=gb))
                    if args.recipe == "ffcur":
                        # the curriculum's own-surface S1 cell (its own
                        # seed band and distribution): logged, never
                        # gating, never compared against gate_ff — the
                        # S1-end trajectory key at its own 1.0 ceiling
                        rec["gate_ff_s1"] = gate.gate_ff_s1(
                            n=args.gate_n, batch=gb)
                if "par" in fams:
                    rec.update(gate.gate_par(args.par_k_hi, n=args.gate_n,
                                             batch=gb,
                                             unary_ref=args.par_unary))
                    if args.par_curriculum:
                        # vg3 PAR1 in-window diagnostic pair: the
                        # earliest curriculum-working signal, readable
                        # during warm while {7,8}/{15,16} are still out
                        # of window. Logged, NEVER gating; reuses the
                        # existing preds_par cache and its frozen §4.3
                        # cells, and never calls gate.gate_par(4) (that
                        # would overwrite the criterion key gate_par).
                        for k in PAR_DIAG_KS:
                            key = f"gate_par_k{k}"
                            if key in rec:
                                continue      # already a criterion cell
                            p, gold = gate.preds_par(
                                k, n=args.gate_n, batch=gb,
                                unary_ref=args.par_unary)
                            rec[key] = (p == gold).float().mean().item()
                    if args.par_running_frac > 0.0:
                        # vg3 PAR2: MANDATORY on every running row (the
                        # arm's pre-stated reading order depends on it),
                        # logged, never a criterion term
                        rec.update(gate.gate_par_run(n=args.gate_n,
                                                     batch=gb))
                if args.u_curriculum:   # realized vg3 U1 train geometry
                    rec["u_stage"] = list(u_stage_v1(it))
                if args.recipe == "ffcur":   # realized vg3 FF2 depth
                    rec["ff_stage"] = ff_stage_v1(it, ff_breaks)
                if par_mode and args.par_curriculum:   # realized window
                    rec["par_stage"] = list(par_stage_v1(it, args.par_k_hi,
                                                         par_breaks))
                rec["lr"] = get_lr(it)
                rec["dt"] = round(elapsed0 + time.time() - t0, 1)
            # G2' host-side invariant reads (kernel_b1.md / kernel_b3.md
            # Amendment 1): the realized kernel observables are logged
            # first-class and checked HERE, where the loop already syncs
            # — never via torch._assert_async (a device-side assert
            # poisons the CUDA context and loses the message). A trip
            # raises AFTER the record is written so it is on the run's
            # own log.
            trip = None
            if is_bdh and cfg_d.get("erase", "none") != "none":
                s_real = float(model.erase_smax_real)
                rec["erase_smax_real"] = round(s_real, 6)
                smax_b = 2.0 if cfg_d["erase"] == "b1b" else 1.0
                if s_real > smax_b + ERASE_TOL:
                    trip = ("B1 erase invariant tripped: realized max "
                            f"s_t = {s_real:.6f} > smax + ERASE_TOL = "
                            f"{smax_b + ERASE_TOL:.6f} — unreachable "
                            "through the sigmoid gate, the implementation "
                            "is broken (kernel_b1.md Amendment 1; G2' "
                            "early-stop). Realized s at or below smax is "
                            "benign (saturated gate = complete erase) and "
                            "never stops a run.")
            if is_bdh and cfg_d.get("gated"):
                reb = float(model.gate_rebase_real)
                rec["gate_rebase_real"] = round(reb, 2)
                if reb >= GATE_REBASE_MAX:
                    trip = ("B3 fold-validity invariant tripped: realized "
                            f"max rebase {reb:.2f} >= GATE_REBASE_MAX = "
                            f"{GATE_REBASE_MAX:.0f} — the decay regime "
                            "left the fold's numeric envelope; steps "
                            "since the last clean gate are invalid. "
                            "Remedy: halve cfg.chunk (kernel_b3.md "
                            "§2 / Amendment 1; G2' early-stop).")
            # vg3 U R2b (task_designs.md Amendment 3 correction §A3C.5):
            # with --crit-arm-it the criterion is DISARMED below that
            # step. The unchanged conjunction is still evaluated and
            # logged on every gate read — an early pass is an
            # observation on the run's own jsonl, never a stop — so the
            # row trains to cap under the frozen endpoint law without
            # any post-hoc re-run. Logged only when the flag is set:
            # every other run's record format is untouched.
            armed = crit is not None and (args.crit_arm_it is None
                                          or it >= args.crit_arm_it)
            if crit is not None and args.crit_arm_it is not None:
                rec["crit_armed"] = int(armed)
                rec["crit_pass"] = int(all(rec.get(k, -1.0) >= crit.bar
                                           for k in crit.keys))
            print(json.dumps(rec), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if trip is not None:
                raise SystemExit(trip)
            if stop_at is None and not bytes_mode and armed:
                s = crit.update(it, rec)
                if s is not None:
                    stop_at = s
                    print(f"criterion met at {it}; consolidating to "
                          f"{stop_at}", flush=True)
        if it % 4000 == 0:     # own cadence, decoupled from gates (O14)
            save(it)
        if it % args.ckpt_every == 0:
            save_full(it)
        if args.dense_ckpt:     # P10 grok-wave dense window
            d_from, d_to, d_every = args.dense_ckpt
            if d_from <= it <= d_to and it % d_every == 0:
                dense_save(it, os.path.join(
                    args.outdir, f"full_{args.tag}_it{it:06d}.pt"))
        if stop_at is not None and it >= stop_at:
            break
        it += 1

    save(it)
    if bytes_mode:
        vb, vi, nw = byte_val(None)   # full sweep: the C-i endpoint form
        rec = {"final_val": 1, "step": it, "val_bpb": round(vb, 5),
               "icl": round(vi, 5), "n_win": nw,
               "dt": round(elapsed0 + time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"done tag={args.tag} it={it} "
          f"censored={stop_at is None and it >= args.cap - 1}", flush=True)


if __name__ == "__main__":
    main()
