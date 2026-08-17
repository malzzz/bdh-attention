"""U plateau: what the control actually learned, what the frozen gate
cell can and cannot see, and what the vg3 U-ladder levers cost.

Why this exists. vg2 closed the budget explanation for U
(results/p8/vg2_verdict.md: 96k moved no split's back-half mean) and
Amendment 2 had already closed density (the aligned lane runs at 94% of
its B=16 geometric ceiling — 15.04 of 16.0 answers/step, PART E below;
ff_severing_survival.txt's 15.2 is ~1% high, reconciled there). Neither
closure says
what the control LEARNED. That is measurable on CPU from committed
artifacts and frozen generators, and it re-ranks every remaining lever.
This file is the committed source of truth for every number the vg3 U
ladder rests on (remedy_proposals_draft.md §1); panel-round numbers have
no standing until they appear here.

  PART A  the FULL closed-form readout family on the frozen seed-898
          primary cell — uniform-over-values, emit-latest, emit-first,
          emit-2nd-latest, chain-latest, recency-weighted sampler, and
          the KEYED-LOOKBACK family w in {1,2,3} — plus the same family
          on the load-sweep cells. Program law: every readout is
          checked against the full closed-form family, and a cell whose
          shortcut ceiling crosses the bar is broken as an instrument.
  PART B  the observed plateau, recomputed from the committed vg1/vg2
          jsonls, against PART A's envelope.
  PART C  staged train geometry (the vg3 U1 curriculum) vs the REC-F3
          stages the same control provably solves.
  PART D  shortcut stage-invariance: the full family on TRAIN draws at
          every stage ("the curriculum teaches the shortcut first" as a
          measurement, not an argument).
  PART E  supervision economics per diagnostic config, measured with
          the real MixedStreamer (the ff_severing_survival.py pattern —
          the packed-U lesson: estimated supervision numbers were wrong
          by SIGN), the multiprobe row-length bound over >=100k draws,
          and the elimination-shortcut ceiling that strict-subset
          probing buys.
  PART F  eval-pool byte-identity shas (Amendment-2 procedure) and the
          loss-normalization audit, both re-derived at run time.

Run: PYTHONPATH=. python results/p8/bench/u_plateau_readouts.py  (CPU,
~4 min). Every seed and draw count is a module constant, printed with
its number (the U-lever-first critic's repair: seed-dependent stage
numbers drifted under reproduction because no script pinned them).
"""
import glob
import hashlib
import json
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from p7.data import F3_K_WEIGHTS, MAX_EP_TOKENS, make_episode
from p7.data_tasks import (GAP_HI, LONG_TAIL, U_PROBE_TOKENS_MAX,
                           U_ROW_MAX, U_STAGE0_END, U_RAMP_END, U_TARGET,
                           V31, MixedStreamer, make_u_episode,
                           u_eval_episodes, u_stage_v1, u_train_row)

# ------------------------------------------------------------- constants
GATE_N = 256                      # p7/gates.py --gate-n, phase-wide
PRIMARY = (898, 2, 1)             # seed 777+100+10K+R; the R5 cell
LOAD_SWEEP = [(899, 2, 2), (900, 2, 3), (901, 2, 4),
              (908, 3, 1), (918, 4, 1)]
STRADDLE = [(948, 2, 1), (951, 2, 4)]
N_STAGE = 20000                   # train draws per stage (PART C/D)
STAGE_SEED = 4242
N_ROWBOUND = 100000               # multiprobe row-length draws (PART E)
ROWBOUND_SEED = 909
NBATCH, B, T = 600, 16, 512       # PART E replay geometry
NBATCH_REF = 60                   # ff_severing_survival.py's step count
ECON_SEED = 7                     # ff_severing_survival.py's seed


# ---------------------------------------------------- the readout family

def _last_val_by_key(events):
    """key -> (its most recent value, index of that event)."""
    out = {}
    for i, (k, v) in enumerate(events):
        out[k] = (v, i)
    return out


def _distinct_values(events):
    """Distinct value tokens written in the episode, most-recent first."""
    seen, out = set(), []
    for i in range(len(events) - 1, -1, -1):
        v = events[i][1]
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def readout_scores(ep) -> dict:
    """Expected EM contribution of every closed-form readout on ONE
    episode. Deterministic readouts return 0.0/1.0; samplers return the
    probability they emit the gold answer (the exact expectation, so no
    sampling noise enters the table).

      uniform-value    uniform over the distinct in-episode values
      emit-latest      value of the final fact                (query-blind)
      emit-first       value of the first fact                (query-blind)
      emit-2nd-latest  value of the second-to-last fact       (query-blind)
      chain-latest     last value of the most-written key     (query-blind)
                       — the SH-U1 readout the mix conjunction was
                       amended to kill
      recency-sampler  1/rank over distinct values, ranked by recency of
                       last write                             (query-blind)
      lookback-w{1,2,3}  KEY-CONDITIONAL bounded window: probe key in the
                       last w facts -> its most recent value there, else
                       the w-th-from-last fact's value (task_designs.md
                       Amendment 3's w-fact-lookback family)
      keyed-oracle     the probed key's most recent value (== the task)
    """
    ev, ans, pk = ep["events"], ep["answer"], ep["probe_key"]
    vals = _distinct_values(ev)
    out = {"uniform-value": 1.0 / len(vals),
           "emit-latest": float(ev[-1][1] == ans),
           "emit-first": float(ev[0][1] == ans),
           "emit-2nd-latest": float(ev[-2][1] == ans),
           "recency-sampler": sum((1.0 / (r + 1)) * (v == ans)
                                  for r, v in enumerate(vals))
           / sum(1.0 / (r + 1) for r in range(len(vals)))}
    last = _last_val_by_key(ev)
    cnt = Counter(k for k, _ in ev)
    top = max(cnt, key=lambda k: (cnt[k], last[k][1]))   # ties: recency
    out["chain-latest"] = float(last[top][0] == ans)
    for w in (1, 2, 3):
        win = ev[-w:]
        hit = [v for k, v in win if k == pk]
        pred = hit[-1] if hit else ev[max(0, len(ev) - w)][1]
        out[f"lookback-w{w}"] = float(pred == ans)
    out["keyed-oracle"] = float(last[pk][0] == ans)
    return out


READOUTS = ["uniform-value", "emit-latest", "emit-first",
            "emit-2nd-latest", "chain-latest", "recency-sampler",
            "lookback-w1", "lookback-w2", "lookback-w3", "keyed-oracle"]


def split_masks(eps, pooled=False):
    """The three gate splits, on realized metadata (p7/gates.py
    _u_cell): latest / retain / decor = latest AND post_writes >= 1.
    `pooled` adds the all-episodes column (the granularity the design
    panel reported some train-draw numbers at)."""
    ms = {
        "latest": [e["probe_kind"] == "latest" for e in eps],
        "retain": [e["probe_kind"] == "retain" for e in eps],
        "decor": [e["probe_kind"] == "latest" and e["post_writes"] >= 1
                  for e in eps]}
    if pooled:
        ms["all"] = [True] * len(eps)
    return ms


def family_table(eps, pooled=False):
    """{readout: {split: EM}} + split sizes."""
    sc = [readout_scores(e) for e in eps]
    ms = split_masks(eps, pooled)
    tab = {}
    for r in READOUTS:
        tab[r] = {s: (sum(x[r] for x, keep in zip(sc, m) if keep)
                      / max(1, sum(m))) for s, m in ms.items()}
    return tab, {s: sum(m) for s, m in ms.items()}


def print_table(tab, counts, indent="    "):
    print(f"{indent}{'readout':<17s} {'latest':>7s} {'retain':>7s} "
          f"{'decor':>7s}     (n = {counts['latest']}/"
          f"{counts['retain']}/{counts['decor']})")
    for r in READOUTS:
        t = tab[r]
        flag = "  <-- >= 0.9 on ALL THREE (criterion pass)" \
            if min(t.values()) >= 0.9 else ""
        print(f"{indent}{r:<17s} {t['latest']:7.3f} {t['retain']:7.3f} "
              f"{t['decor']:7.3f}{flag}")


def part_a():
    print("PART A - the full closed-form readout family on the FROZEN "
          "eval cells\n")
    seed, K, R = PRIMARY
    eps = u_eval_episodes(seed, K, R, GATE_N)
    tab, counts = family_table(eps)
    print(f"  --- PRIMARY gate cell: seed {seed}, K={K} R={R}, "
          f"decor_frac 0.5, n={GATE_N} (the umix criterion cell)")
    print_table(tab, counts)
    print()
    print("  --- load-sweep cells (eval-only; the primary cell's "
          "degeneracy check)")
    for seed, K, R in LOAD_SWEEP:
        eps = u_eval_episodes(seed, K, R, GATE_N)
        tab_l, counts_l = family_table(eps)
        print(f"\n  seed {seed}, K={K} R={R} ({K + R} facts/episode)")
        print_table(tab_l, counts_l, indent="      ")
    print()
    print("  --- straddle cells (T5; SH-U2 amended geometry)")
    for seed, K, R in STRADDLE:
        eps = u_eval_episodes(seed, K, R, 128, straddle=True)
        tab_s, counts_s = family_table(eps)
        print(f"\n  seed {seed}, K={K} R={R}, straddle, n=128")
        print_table(tab_s, counts_s, indent="      ")
    print()


# ------------------------------------------- PART B: the observed plateau

VG_U_RUNS = [("vg1_u_gpt_s1", "vg_u_gpt_s1.*.jsonl"),
             ("vg2_u_gpt_s0", "vg2_u_gpt_s0.*.jsonl"),
             ("vg2_u_gpt_s1", "vg2_u_gpt_s1.*.jsonl"),
             ("vg2_u_bdh_pilot", "vg2_u_bdh_pilot.*.jsonl")]
U_KEYS = ("gate_u_latest", "gate_u_retain", "gate_u_decor")


def part_b():
    print("PART B - the observed plateau, recomputed from the committed "
          "jsonls,\n    against PART A's envelope (L-inf over the three "
          "splits, primary cell)\n")
    seed, K, R = PRIMARY
    tab, _c = family_table(u_eval_episodes(seed, K, R, GATE_N))
    keyed = ["lookback-w2", "lookback-w3", "keyed-oracle"]
    print(f"    {'run':<16s} {'cap':>6s} {'n':>4s} {'latest':>7s} "
          f"{'retain':>7s} {'decor':>7s} {'d:sampler':>10s} "
          f"{'d:uniform':>10s} {'d:keyed':>8s}")
    for tag, pat in VG_U_RUNS:
        hits = glob.glob(os.path.join(ROOT, "results/p8/fleet", pat))
        if not hits:
            print(f"    {tag:<16s} (no committed jsonl)")
            continue
        recs = [json.loads(l) for l in open(hits[0])]
        cap = recs[0].get("args", {}).get("cap", 48000)
        back = [r for r in recs
                if "it" in r and U_KEYS[0] in r and r["it"] >= cap // 2]
        m = [sum(r[k] for r in back) / len(back) for k in U_KEYS]
        linf = lambda ro: max(  # noqa: E731
            abs(m[i] - tab[ro][s]) for i, s in
            enumerate(("latest", "retain", "decor")))
        print(f"    {tag:<16s} {cap:6d} {len(back):4d} {m[0]:7.3f} "
              f"{m[1]:7.3f} {m[2]:7.3f} {linf('recency-sampler'):10.3f} "
              f"{linf('uniform-value'):10.3f} "
              f"{min(linf(r) for r in keyed):8.3f}")
    print("\n    d:keyed = the closest KEY-CONDITIONAL readout "
          "(lookback-w2/w3, keyed-oracle);\n    back half = it >= cap/2, "
          "so vg2's 96k rows are read over their 48k-96k half.")
    print()


# ------------------------------------------ PART C: staged train geometry

def _draw_train_ep(rng, gap_hi, long_tail, target):
    """The U TRAIN draw law (D6), in u_train_row's exact rng order —
    self-checked below against u_train_row itself, so the geometry
    tables describe the stream the trainer really trains."""
    K = rng.choice(F3_K_WEIGHTS)
    R = rng.randint(1, 4)
    straddle = rng.random() < 0.15
    return make_u_episode(rng, K, R, pool="train", gap_hi=gap_hi,
                          long_tail=long_tail, straddle=straddle,
                          target=target)


def _check_draw_law():
    a = _draw_train_ep(random.Random(0), GAP_HI, LONG_TAIL, U_TARGET)
    ids, _ = u_train_row(random.Random(0))
    assert V31.enc(a["ctx"] + a["probe"] + [a["answer"], "<eos>"]) \
        == ids, "bench draw law diverged from u_train_row"


def _pcts(xs):
    xs = sorted(xs)
    q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
    return q(0.25), q(0.5), q(0.75), sum(xs) / len(xs), xs[-1]


STAGE_ITS = [("stage-0", 0), ("stage-4", (U_STAGE0_END + U_RAMP_END) // 2),
             ("stage-8", U_RAMP_END)]


def stage_draws(it, n=N_STAGE, seed=STAGE_SEED):
    g, lt, t = u_stage_v1(it)
    rng = random.Random(seed)
    return (g, lt, t), [_draw_train_ep(rng, g, lt, t) for _ in range(n)]


def part_c():
    print("PART C - staged U train geometry vs the REC-F3 stages the "
          f"same control solves\n    (n={N_STAGE} draws/stage, "
          f"seed={STAGE_SEED}; U stages from data_tasks.u_stage_v1)\n")
    _check_draw_law()
    print(f"    {'distribution':<28s} {'p25':>5s} {'med':>5s} {'p75':>5s}"
          f" {'mean':>6s} {'len med':>8s} {'len max':>8s}")
    for label, it in STAGE_ITS:
        (g, lt, t), eps = stage_draws(it)
        d = _pcts([e["dist"] for e in eps])
        L = _pcts([e["ep_len"] for e in eps])
        print(f"    U {label} (gh{g},{'LT' if lt else 'noLT'},t{t})"
              f"{'':<{max(0, 5 - len(label))}} {d[0]:5.0f} {d[1]:5.0f} "
              f"{d[2]:5.0f} {d[3]:6.1f} {L[1]:8.0f} {L[4]:8.0f}")
    for label, (g, lt) in (("stage-0", (0, False)), ("stage-4", (4, False)),
                           ("stage-8", (8, True))):
        rng = random.Random(STAGE_SEED)
        eps = [make_episode(rng, rng.choice(F3_K_WEIGHTS), pool="train",
                            gap_hi=g, long_tail=lt)
               for _ in range(N_STAGE)]
        d = _pcts([e["dist"] for e in eps])
        L = _pcts([len(e["ctx"]) + len(e["probe"]) + 2 for e in eps])
        print(f"    REC-f3 {label} (gh{g},{'LT' if lt else 'noLT'})   "
              f"    {d[0]:5.0f} {d[1]:5.0f} {d[2]:5.0f} {d[3]:6.1f} "
              f"{L[1]:8.0f} {L[4]:8.0f}")
    seed, K, R = PRIMARY
    eps = u_eval_episodes(seed, K, R, GATE_N)
    d = _pcts([e["dist"] for e in eps])
    L = _pcts([e["ep_len"] for e in eps])
    print(f"    U eval pool (seed {seed})          {d[0]:5.0f} "
          f"{d[1]:5.0f} {d[2]:5.0f} {d[3]:6.1f} {L[1]:8.0f} {L[4]:8.0f}")
    print(f"\n    generator bound MAX_EP_TOKENS = {MAX_EP_TOKENS} "
          f"(asserted per episode); aligned-row bound in _aligned_batch "
          f"is T = {T}")
    print()


# ------------------------------------------ PART D: stage-invariance

def part_d():
    print("PART D - shortcut stage-invariance on TRAIN draws (the "
          "'curriculum teaches the shortcut first' objection, measured)\n"
          f"    (n={N_STAGE} draws/stage, seed={STAGE_SEED}; "
          "latest/retain splits of the train law)\n")
    tabs = []
    for label, it in STAGE_ITS:
        (g, lt, t), eps = stage_draws(it)
        tab, counts = family_table(eps, pooled=True)
        tabs.append((label, g, lt, t, tab, counts))
    hdr = "  ".join(f"{lab:>17s}" for lab, *_ in tabs)
    print(f"    {'readout':<16s} {hdr}")
    print(f"    {'(lat/ret/pooled)':<16s} " + "  ".join(
        f"{'gh%d,t%d' % (g, t):>17s}" for _, g, _lt, t, _tb, _c in tabs))
    for r in READOUTS:
        cells = "  ".join(
            f"{tab[r]['latest']:.3f}/{tab[r]['retain']:.3f}/"
            f"{tab[r]['all']:.3f}"
            for _lab, _g, _lt, _t, tab, _c in tabs)
        print(f"    {r:<16s} {cells}")
    spread = {r: max(abs(tabs[i][4][r][s] - tabs[j][4][r][s])
                     for i in range(len(tabs)) for j in range(len(tabs))
                     for s in ("latest", "retain"))
              for r in READOUTS}
    worst = max(spread, key=spread.get)
    print(f"\n    max across-stage spread over the whole family: "
          f"{spread[worst]:.3f} ({worst})")
    print()


# ------------------------------------ PART E: measured supervision economics

def econ(mixture="umix", nbatch=NBATCH, batch=B, seed=ECON_SEED,
         stage=None, **kw):
    """Realized supervision per optimizer step, measured by driving the
    REAL streamer through MixedStreamer.batch() — the exact call
    train.py makes (the ff_severing_survival.py PART A pattern, with
    the family tag of every queued row tracked so `mix` splits into U
    and FF). LM tokens are counted straight off the mask the trainer
    multiplies in, i.e. post-severing."""
    s = MixedStreamer(seed, mixture=mixture, **kw)
    if stage is not None:
        s.set_u_stage(*stage)
    orig, tags = s._draw_episode, []

    def wrapped():
        pre = dict(s.counts)
        out = orig()
        kind = next(k for k in s.counts if s.counts[k] != pre.get(k))
        if out is None:                 # routed to the aligned queue
            tags.append(kind)
        return out
    s._draw_episode = wrapped
    rows = Counter()
    toks = Counter()
    lm_tok = aligned = 0
    for _ in range(nbatch):
        pre = len(s.align_queue)
        _x, _y, m = s.batch(batch, T, "cpu")
        if len(s.align_queue) == pre - batch:      # aligned family batch
            aligned += 1
            for b, k in enumerate(tags[:batch]):
                rows[k] += 1
                toks[k] += int(m[b].sum())
            del tags[:batch]
        else:
            lm_tok += int(m.sum())
    n_rows, n_tok = sum(rows.values()), sum(toks.values())
    return {"aligned_batches": aligned, "aligned_share": aligned / nbatch,
            "rows/step": n_rows / nbatch, "answers/step": n_tok / nbatch,
            "lm_tokens/step": lm_tok / nbatch,
            "answers/row": n_tok / max(1, n_rows),
            "by_family": {k: (rows[k] / nbatch, toks[k] / nbatch)
                          for k in sorted(rows)}}


def part_e():
    print("PART E - measured supervision economics per diagnostic config"
          f"\n    (real MixedStreamer, {nb_note()} )\n")
    print(f"    {'config':<32s} {'algn%':>6s} {'rows/step':>10s} "
          f"{'answers/step':>13s} {'ans/row':>8s} {'LM tok/step':>12s}")
    end = u_stage_v1(U_RAMP_END)
    configs = [
        ("umix baseline (B=16)", dict()),
        ("umix --u-cell 2,1", dict(u_cell=(2, 1))),
        ("umix --u-multiprobe", dict(u_multiprobe=True)),
        ("umix --u-curriculum @stage-0", dict(stage=u_stage_v1(0))),
        ("umix --u-curriculum @stage-4",
         dict(stage=u_stage_v1(STAGE_ITS[1][1]))),
        ("umix --u-curriculum @stage-8", dict(stage=end)),
        ("mix baseline (reference)", dict(mixture="mix")),
        ("ffmix baseline (reference)", dict(mixture="ffmix")),
    ]
    for label, kw in configs:
        r = econ(**kw)
        print(f"    {label:<32s} {100 * r['aligned_share']:5.1f}% "
              f"{r['rows/step']:10.2f} {r['answers/step']:13.2f} "
              f"{r['answers/row']:8.2f} {r['lm_tokens/step']:12.1f}")
        if len(r["by_family"]) > 1:
            print("      " + "  ".join(
                f"{k}: {v[0]:.2f} rows/step, {v[1]:.2f} answers/step"
                for k, v in r["by_family"].items()))
    ref = econ(nbatch=NBATCH_REF)
    print(f"\n    reconciliation with ff_severing_survival.txt "
          f"(umix 15.2 answers/step): that file replays "
          f"Streamer._refill\n    directly and refills BEFORE checking "
          f"the aligned queue, so it counts one extra aligned batch in"
          f"\n    {NBATCH_REF} steps. This table drives "
          f"MixedStreamer.batch(), which is what train.py calls: same "
          f"geometry,\n    {NBATCH_REF} steps -> "
          f"{ref['answers/step']:.2f} answers/step; "
          f"{NBATCH} steps -> converged {econ()['answers/step']:.2f}. "
          f"The 15.2\n    headline is ~1% high; every reading it "
          f"supports (95% of the B=16 ceiling, no density\n    "
          f"headroom) is unchanged.")
    # ---- multiprobe row-length bound (derived, then measured)
    rng = random.Random(ROWBOUND_SEED)
    longest, probes, tot = 0, Counter(), 0
    for _ in range(N_ROWBOUND):
        ids, mask = u_train_row(rng, multiprobe=True)
        longest = max(longest, len(ids))
        probes[sum(mask)] += 1
        tot += sum(mask)
    print(f"\n    multiprobe row bound: DERIVED U_ROW_MAX = "
          f"MAX_EP_TOKENS {MAX_EP_TOKENS} + (Kmax-2) x "
          f"(U_PROBE_TOKENS_MAX {U_PROBE_TOKENS_MAX} + 1) = {U_ROW_MAX}"
          f"  <= 511")
    print(f"    measured max row over {N_ROWBOUND} draws "
          f"(seed {ROWBOUND_SEED}): {longest} tokens "
          f"(= {longest - 1} aligned positions, T={T})")
    print(f"    probes/row histogram: "
          + ", ".join(f"{k}x{v}" for k, v in sorted(probes.items()))
          + f"  mean {tot / N_ROWBOUND:.3f}")
    # ---- elimination ceiling: what strict-subset probing buys
    print("\n    elimination-shortcut ceiling (query-blind reader that "
          "knows the per-key latest values\n    and what it has already "
          "emitted, then guesses uniformly among the rest):")
    for label, strict in (("strict-subset (SHIPPED, K-1 probes)", True),
                          ("probe-ALL-K (the REJECTED spec)", False)):
        rng = random.Random(ROWBOUND_SEED)
        per_slot, n_slot = Counter(), Counter()
        for _ in range(20000):
            K = rng.choice(F3_K_WEIGHTS)
            R = rng.randint(1, 4)
            straddle = rng.random() < 0.15
            ep = make_u_episode(rng, K, R, pool="train",
                                straddle=straddle)
            n_probe = K - 1 if strict else K
            for j in range(n_probe):
                cand = K - j
                per_slot[j] += 1.0 / cand
                n_slot[j] += 1
        tot_s = sum(per_slot.values()) / sum(n_slot.values())
        slots = "  ".join(f"slot{j + 1} {per_slot[j] / n_slot[j]:.3f}"
                          for j in sorted(n_slot))
        print(f"      {label:<38s} {slots}   overall {tot_s:.3f}")
    print()


def nb_note():
    return (f"B={B} T={T}, {NBATCH} steps/config, seed={ECON_SEED}; "
            "'rows/step' is also the EVAL-MATCHED first-probe rate")


# --------------------------------- PART F: byte identity + loss audit

def pool_sha(eps):
    h = hashlib.sha256()
    for e in eps:
        h.update(repr([e["ctx"], e["probe"], e["answer"],
                       e["probe_kind"], e["post_writes"]]).encode())
    return h.hexdigest()


def stream_sha(s, n=40, batch=8):
    h = hashlib.sha256()
    for _ in range(n):
        x, y, m = s.batch(batch, T, "cpu")
        h.update(x.numpy().tobytes())
        h.update(y.numpy().tobytes())
        h.update(m.numpy().tobytes())
    return h.hexdigest()


def part_f():
    print("PART F - eval-pool byte identity and the loss-normalization "
          "audit\n")
    print("    U eval pools, sha256 over (ctx, probe, answer, "
          "probe_kind, post_writes) — Amendment-2 procedure")
    for seed, K, R in [PRIMARY] + LOAD_SWEEP:
        eps = u_eval_episodes(seed, K, R, GATE_N)
        c = split_masks(eps)
        print(f"      {seed} K{K}R{R} n={GATE_N}  {pool_sha(eps)}  "
              f"splits {sum(c['latest'])}/{sum(c['retain'])}/"
              f"{sum(c['decor'])}")
    for seed, K, R in STRADDLE:
        eps = u_eval_episodes(seed, K, R, 128, straddle=True)
        print(f"      {seed} K{K}R{R} n=128 straddle  {pool_sha(eps)}")
    print("\n    training streams, sha256 over 40 (B=8, T=512) batches "
          "— defaults, every U-ladder knob off")
    for mixture in ("mix", "umix", "ffmix"):
        for seed in (17, 23, 31):
            print(f"      {mixture:<5s} seed {seed}  "
                  f"{stream_sha(MixedStreamer(seed, mixture=mixture))}")
    src = open(os.path.join(ROOT, "p7", "train.py")).read().splitlines()
    hit = [(i + 1, l.strip()) for i, l in enumerate(src)
           if "mb.sum()" in l and "ce * mb" in l]
    assert len(hit) == 1, f"loss line not uniquely found: {hit}"
    ln, txt = hit[0]
    print(f"\n    loss normalization, p7/train.py:{ln}")
    print(f"      {txt}")
    print("      => the loss is the MEAN over supervised tokens, not a "
          "sum: an aligned U batch\n         carries a full-magnitude "
          "update over its B binding decisions regardless of how\n"
          "         many LM tokens the OTHER batches carry. Amendment "
          "1's 'U answers are 3.31%\n         of supervised tokens in "
          "umix' is true but is NOT the operative currency;\n"
          "         the operative numbers are PART E's answers/step and "
          "the aligned-batch share.")
    print()


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()
    part_f()
