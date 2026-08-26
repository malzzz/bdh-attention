"""The basin decomposition — DESCRIPTIVE AND DECISION-FREE.

task_designs.md Amendment 3 correction §A3C.3(c), verbatim and binding:

  "`p8diag/u_decompose.py` is descriptive and decision-free. It
   classifies each frozen-cell prediction into {latest-chain value,
   superseded, probed-distractor value, other in-episode value,
   out-of-episode nonce, non-nonce} and enters the record as an
   observation. **No branch of this reading order takes input from it**,
   in either direction; it may not be quoted for or against any lever,
   and a decomposition may not be converted into a decision rule after
   the data is seen."

So: this file has no bars, no thresholds, no verdict, and no exit code
that means anything. It cannot fire, release or close a lever. It says
what basin a checkpoint sits in; it never adjudicates. Its siblings do
adjudicate and are shaped accordingly — `u_overfit.py` (R0, returns 1 on
HALT) and `u_loadsweep.py` (R2/§A3C.2, prints L0/L1/L2).

Why it exists (results/p8/vg2_verdict.md; u_plateau_readouts.txt reading
1): all four committed U control runs sit 0.021-0.036 in L-inf from the
KEY-BLIND recency-weighted value sampler and 0.725-0.748 from the
nearest readout that reads the probe key at all, i.e. the control looks
like it never formed keyed retrieval. That is an inference over three
aggregate numbers. This tool turns it into a per-checkpoint, per-episode
measurement — and, because §A3.1's identification is a CONSISTENCY
statement and not a uniqueness one (the family is not closed under
mixtures), it reports a DECOMPOSITION with a none-of-the-above residual
rather than a nearest-member label.

What it reports, per cell:

  * the §A3C.3(c) six-way taxonomy of the emitted token, per gate split,
    with the gold category marked (on `latest` episodes the gold IS
    "latest-chain value"; on `retain` episodes it is "probed-distractor
    value" and "latest-chain value" is the chain-latest shortcut);
  * per readout of the committed family, the fraction of episodes whose
    ACTUAL emission that readout predicts (samplers contribute their
    exact probability, so no sampling noise enters), beside that
    readout's own (latest, retain, decor) triple and its L-inf distance
    to the model's — the same space PART B's plateau table used;
  * the per-episode distribution, not only its mean: the softmax
    probability of the gold answer per episode, binned, so a bimodal
    solved/floor population is visible where a mean would hide it, and
    `--dump` writes the per-episode record for any other subpopulation
    read a future reader wants.

Cells: the frozen primary cell AND the five plain load-sweep cells (899
K2R2 / 900 K2R3 / 901 K2R4 / 908 K3R1 / 918 K4R1). Never the primary
cell alone. §A3.2's instrument degeneracy is exactly the trap this tool
exists to expose: at K=2 R=1 every episode holds 3 facts, so
keyed-lookback-w3 scores 1.000/1.000/1.000 there and a decomposition on
the primary cell alone cannot separate a 3-fact-window circuit from
keyed selection.

Commensurability with the committed numbers is checked at run time, not
asserted in prose: the readout family is imported from the sibling
`u_loadsweep`, every episode's readout SCORES are re-derived from the
per-token predictions this tool uses and asserted equal to the committed
implementation, and each cell's split counts and key-blind envelope are
re-derived from the frozen generators and asserted against the committed
table in results/p8/bench/u_plateau_readouts.txt.

Usage (CLAUDE.md: all CUDA work goes through the lock):
  flock -w 7200 /data/alchemical-rabbit/bdh-attention/.gpu.lock -c \\
    'PYTHONPATH=. python p8diag/u_decompose.py \\
        --ckpt results/p8/ckpt_u_diag_base_s2.pt --out results/p8/diag'

No GPU and no checkpoint needed for the reference columns — any member
of the family can be run through the identical decomposition:
  PYTHONPATH=. python p8diag/u_decompose.py --synthetic recency-sampler
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "review"))

from p7.data_tasks import V31, u_eval_episodes                # noqa: E402
from p7.gates import (GateRunner, U_GATE_DECOR, _family_tensors,  # noqa: E402
                      U_SEED_OFF)
from p8diag.u_loadsweep import (GATE_N, LOAD_SWEEP, PRIMARY,  # noqa: E402
                                SEED_BASE, cell_envelope, load_model,
                                readout_scores)

# §A3C.3(c)'s six categories, in its order. Exhaustive and mutually
# exclusive over the whole vocabulary: an episode's value draws are
# distinct by construction (data_tasks._draw_val appends to `used`), so
# no token carries two labels.
CATS = ("latest-chain", "superseded", "probed-distractor",
        "other-in-episode", "out-of-episode-nonce", "non-nonce")
CAT_LABEL = {
    "latest-chain": "latest-chain value",
    "superseded": "superseded value",
    "probed-distractor": "probed-distractor value",
    "other-in-episode": "other in-episode value",
    "out-of-episode-nonce": "out-of-episode nonce",
    "non-nonce": "non-nonce",
}
NONCES = frozenset(V31.nonces)

# the committed family, in the committed order (u_plateau_readouts.txt
# PART A). u_loadsweep.KEY_BLIND names the query-blind subset.
READOUTS = ("uniform-value", "emit-latest", "emit-first",
            "emit-2nd-latest", "chain-latest", "recency-sampler",
            "lookback-w1", "lookback-w2", "lookback-w3", "keyed-oracle",
            # §A3C2.1's completion of the query-blind family
            "singleton-uniform", "singleton-first", "singleton-latest",
            "perkey-uniform", "chain-first")

SPLITS = ("latest", "retain", "decor")
# the gold category on each split, by construction of make_u_episode:
# a `latest` probe asks for the chain's final value, a `retain` probe
# asks for the probed distractor's. `decor` is the subset of `latest`
# with post_writes >= 1, so it inherits latest's gold category.
GOLD_CAT = {"latest": "latest-chain", "retain": "probed-distractor",
            "decor": "latest-chain"}

PG_BINS = (0.1, 0.25, 0.5, 0.75, 0.9)
PG_NAMES = ("<0.1", "0.1-0.25", "0.25-0.5", "0.5-0.75", "0.75-0.9",
            ">=0.9")


# ----------------------------------------------------- the six-way map

def episode_labels(ep) -> dict:
    """token -> §A3C.3(c) category, for every value the episode names.
    Tokens the episode does not name fall through to the two residual
    categories in categorize()."""
    lab = {v: "superseded" for v in ep["a_vals"][:-1]}
    lab[ep["a_vals"][-1]] = "latest-chain"
    for k, v in ep["d_pairs"]:
        lab[v] = ("probed-distractor" if k == ep["probe_key"]
                  else "other-in-episode")
    return lab


def categorize(ep, tok: str, lab: dict | None = None) -> str:
    """The category of ONE emitted token on ONE episode."""
    lab = episode_labels(ep) if lab is None else lab
    if tok in lab:
        return lab[tok]
    return "out-of-episode-nonce" if tok in NONCES else "non-nonce"


# -------------------------------------------- the family, per-token

def readout_preds(ep) -> dict:
    """Per readout, the distribution over tokens it EMITS on this
    episode: {token: probability}. Deterministic readouts are a point
    mass; the two samplers carry their exact distribution, so agreement
    with a model's emission is an expectation and no sampling noise
    enters any number here.

    This is the per-token form of the committed
    u_plateau_readouts.readout_scores (imported here through the sibling
    u_loadsweep), and check_scores() asserts the two agree on every
    episode: score(readout) == P(readout emits the gold answer)."""
    ev, pk = ep["events"], ep["probe_key"]
    vals, seen = [], set()
    for i in range(len(ev) - 1, -1, -1):          # distinct, recent-first
        v = ev[i][1]
        if v not in seen:
            seen.add(v)
            vals.append(v)
    out = {"uniform-value": {v: 1.0 / len(vals) for v in vals},
           "emit-latest": {ev[-1][1]: 1.0},
           "emit-first": {ev[0][1]: 1.0},
           "emit-2nd-latest": {ev[-2][1]: 1.0}}
    z = sum(1.0 / (r + 1) for r in range(len(vals)))
    out["recency-sampler"] = {v: (1.0 / (r + 1)) / z
                              for r, v in enumerate(vals)}
    last, first, cnt = {}, {}, {}
    for i, (k, v) in enumerate(ev):
        last[k] = (v, i)
        first.setdefault(k, (v, i))
        cnt[k] = cnt.get(k, 0) + 1
    top = max(cnt, key=lambda k: (cnt[k], last[k][1]))   # ties: recency
    out["chain-latest"] = {last[top][0]: 1.0}
    for w in (1, 2, 3):
        win = ev[-w:]
        hit = [v for k, v in win if k == pk]
        pred = hit[-1] if hit else ev[max(0, len(ev) - w)][1]
        out[f"lookback-w{w}"] = {pred: 1.0}
    out["keyed-oracle"] = {last[pk][0]: 1.0}
    # §A3C2.1: the min-write-count / odd-one-out sub-family — the exact
    # complement of chain-latest, and the readout the filed envelope
    # omitted. Query-blind: `pk` is never consulted.
    lo = min(cnt.values())
    S = [k for k in cnt if cnt[k] == lo]
    su: dict = {}
    for k in S:
        su[last[k][0]] = su.get(last[k][0], 0.0) + 1.0 / len(S)
    out["singleton-uniform"] = su
    out["singleton-first"] = {last[min(S, key=lambda k: first[k][1])][0]: 1.0}
    out["singleton-latest"] = {last[max(S, key=lambda k: last[k][1])][0]: 1.0}
    pu: dict = {}
    for k in cnt:
        pu[last[k][0]] = pu.get(last[k][0], 0.0) + 1.0 / len(cnt)
    out["perkey-uniform"] = pu
    out["chain-first"] = {first[top][0]: 1.0}
    assert set(out) == set(READOUTS), sorted(set(out) ^ set(READOUTS))
    return out


def check_scores(ep, pr: dict) -> dict:
    """P(emit the gold answer) per readout, asserted against the
    committed implementation. A drift in either fails here rather than
    quietly making this tool's columns incomparable with PART A."""
    sc = {k: v.get(ep["answer"], 0.0) for k, v in pr.items()}
    ref = readout_scores(ep)
    for k in READOUTS:
        assert abs(sc[k] - ref[k]) < 1e-12, \
            f"readout {k}: per-token form {sc[k]} != committed {ref[k]}"
    return sc


# ------------------------------------------------------- decomposition

def split_index(eps) -> dict:
    """The gate's own splits (p7/gates.py::_u_cell), on realized episode
    metadata. `decor` is a SUBSET of `latest`, so the three do not
    partition the cell and their counts do not sum to n."""
    idx = {s: [] for s in SPLITS}
    for i, e in enumerate(eps):
        idx[e["probe_kind"]].append(i)
        if e["probe_kind"] == "latest" and e["post_writes"] >= 1:
            idx["decor"].append(i)
    return idx


def decompose(eps, pred_tok: list, p_gold: list | None = None) -> dict:
    """The whole per-cell read, as a pure function of the episodes and
    ONE emitted token per episode. The model is only one source of those
    tokens — a closed-form readout is another (--synthetic), and that is
    what makes this testable without a GPU or a checkpoint."""
    assert len(pred_tok) == len(eps), (len(pred_tok), len(eps))
    idx = split_index(eps)
    per_ep = []
    for i, e in enumerate(eps):
        pr = readout_preds(e)
        sc = check_scores(e, pr)
        tok = pred_tok[i]
        per_ep.append({
            "i": i, "split": e["probe_kind"],
            # categories with at least one candidate token on THIS
            # episode. A category with none can only score 0.000, which
            # would read as a finding rather than as arithmetic: on a
            # `retain` episode of a K=2 cell the only distractor IS the
            # probed one, so "other in-episode value" has nothing to
            # emit, and on a `latest` episode there is no probed
            # distractor at all.
            "reach": sorted(set(episode_labels(e).values())
                            | {"out-of-episode-nonce", "non-nonce"}),
            "decor": int(e["probe_kind"] == "latest"
                         and e["post_writes"] >= 1),
            "facts": len(e["events"]), "post_writes": e["post_writes"],
            "dist": e["dist"], "answer": e["answer"], "pred": tok,
            "hit": int(tok == e["answer"]),
            "cat": categorize(e, tok),
            "agree": {k: v.get(tok, 0.0) for k, v in pr.items()},
            "score": sc,
            "p_gold": (None if p_gold is None else float(p_gold[i])),
        })

    out = {"n": len(eps), "splits": {}}
    for s in SPLITS:
        ii = idx[s]
        if not ii:
            continue
        n = len(ii)
        rec = {"n": n,
               "em": sum(per_ep[i]["hit"] for i in ii) / n,
               "cats": {c: sum(per_ep[i]["cat"] == c for i in ii) / n
                        for c in CATS},
               "reach": {c: any(c in per_ep[i]["reach"] for i in ii)
                         for c in CATS},
               "agree": {k: sum(per_ep[i]["agree"][k] for i in ii) / n
                         for k in READOUTS},
               "score": {k: sum(per_ep[i]["score"][k] for i in ii) / n
                         for k in READOUTS}}
        # the taxonomy is tied to the published gate number: the gold
        # category's share IS this split's EM, by construction.
        assert abs(rec["cats"][GOLD_CAT[s]] - rec["em"]) < 1e-12, \
            (f"split {s}: gold category {GOLD_CAT[s]} share "
             f"{rec['cats'][GOLD_CAT[s]]} != EM {rec['em']}")
        assert abs(sum(rec["cats"].values()) - 1.0) < 1e-9, \
            "the six categories do not partition the emissions"
        for c in CATS:
            assert rec["reach"][c] or rec["cats"][c] == 0.0, \
                f"split {s}: emissions in unreachable category {c}"
        if p_gold is not None:
            pg = [per_ep[i]["p_gold"] for i in ii]
            hist = [0] * len(PG_NAMES)
            for v in pg:
                b = 0
                while b < len(PG_BINS) and v >= PG_BINS[b]:
                    b += 1
                hist[b] += 1
            rec["p_gold_mean"] = sum(pg) / n
            rec["p_gold_hist"] = [h / n for h in hist]
        out["splits"][s] = rec

    missing = [s for s in SPLITS if s not in out["splits"]]
    assert not missing, \
        f"empty gate split(s) {missing} at n={len(eps)} — raise --n"

    # L-inf between the model's (latest, retain, decor) triple and each
    # readout's — PART B's statistic, per readout instead of per run.
    triple = [out["splits"][s]["em"] for s in SPLITS]
    out["model_triple"] = triple
    out["readout_triple"] = {k: [out["splits"][s]["score"][k]
                                 for s in SPLITS] for k in READOUTS}
    out["linf"] = {k: max(abs(a - b) for a, b in
                          zip(triple, out["readout_triple"][k]))
                   for k in READOUTS}
    # Ties are real, not a formality: on a K=2 R=1 cell an episode holds
    # exactly 3 facts, so lookback-w3 and keyed-oracle emit the SAME token
    # on every episode — identical triples, identical L-inf. Breaking that
    # by list order would label a perfectly keyed model "lookback-w3" on
    # evidence that does not exist. Every readout at the minimum is named.
    _lo = min(out["linf"].values())
    out["nearest"] = [k for k in READOUTS if out["linf"][k] <= _lo + 1e-12]
    out["per_episode"] = per_ep
    return out


# --------------------------------------------------------- the sources

def synthetic_tokens(eps, readout: str, seed: int) -> list:
    """Emissions of ONE closed-form readout — the reference column, and
    the CPU-testable path. Deterministic readouts emit their point mass;
    the two samplers draw from their exact distribution under `seed`, so
    a synthetic sampler column is ONE realization, not the family bar."""
    assert readout in READOUTS, readout
    rng = random.Random(seed)
    out = []
    for e in eps:
        d = readout_preds(e)[readout]
        toks = sorted(d)                          # order-independent
        if len(toks) == 1:
            out.append(toks[0])
            continue
        r, acc, pick = rng.random(), 0.0, toks[-1]
        for t in toks:
            acc += d[t]
            if r < acc:
                pick = t
                break
        out.append(pick)
    return out


@torch.no_grad()
def model_tokens(gate: GateRunner, eps, batch: int):
    """(emitted token per episode, P(gold) per episode) at each row's
    answer position, through the GateRunner's OWN forward and dtype rule
    — same fwd object, same autocast, same batching as
    GateRunner._batched_argmax, so the emissions are the gate's."""
    x, last, gold = _family_tensors(eps, gate.device)
    was = gate.model.training
    gate.model.eval()
    preds, pgs = [], []
    for i in range(0, x.size(0), batch):
        xb, lb = x[i:i + batch], last[i:i + batch]
        if gate.cuda and not gate.fp32:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = gate.fwd(xb)
        else:
            lg = gate.fwd(xb)
        row = lg[torch.arange(xb.size(0), device=xb.device), lb].float()
        preds.append(row.argmax(-1))
        pgs.append(row.softmax(-1).gather(1, gold[i:i + batch, None])[:, 0])
    if was:
        gate.model.train()
    p = torch.cat(preds).tolist()
    return ([V31.itos.get(t, f"<id:{t}>") for t in p],
            torch.cat(pgs).tolist())


# -------------------------------------------------------------- output

def _pct(x) -> str:
    return "     -" if x is None else f"{x:6.3f}"


def print_cell(K: int, R: int, seed: int, d: dict, counts, facts,
               kb_env, w3, is_primary: bool):
    n = d["n"]
    print(f"  --- seed {seed} K{K}R{R}: {facts} facts/episode, n={n} "
          f"(latest/retain/decor {counts[0]}/{counts[1]}/{counts[2]})"
          + ("   [PRIMARY — w3-degenerate, §A3.2]" if is_primary else ""))
    sp = d["splits"]
    print(f"      {'EM (== gate_u)':<24s}" +
          "".join(_pct(sp[s]["em"]) + " " for s in SPLITS))
    if "p_gold_mean" in sp["latest"]:
        print(f"      {'mean P(gold)':<24s}" +
              "".join(_pct(sp[s]["p_gold_mean"]) + " " for s in SPLITS))
    print()
    print(f"      {'§A3C.3(c) category':<24s}{'latest':>6s} {'retain':>6s} "
          f"{'decor':>6s}")
    print("        * = the gold category on that split;  - = the split "
          "has no candidate")
    print("        token for that category, so a 0 there would be "
          "arithmetic, not a finding")
    for c in CATS:
        marks = "".join(
            (f"{sp[s]['cats'][c]:6.3f}" if sp[s]["reach"][c]
             else f"{'-':>6s}") + ("*" if GOLD_CAT[s] == c else " ")
            for s in SPLITS)
        print(f"      {CAT_LABEL[c]:<24s}{marks}")
    print()
    print(f"      {'readout':<18s}{'agreement (of emissions)':>26s}   "
          f"{'own EM triple':>21s}  {'L-inf':>6s}")
    print(f"      {'':<18s}{'latest':>8s}{'retain':>8s}{'decor':>8s}   "
          f"{'lat / ret / dec':>21s}")
    for k in READOUTS:
        ag = "".join(f"{sp[s]['agree'][k]:8.3f}" for s in SPLITS)
        rt = d["readout_triple"][k]
        print(f"      {k:<18s}{ag}   "
              f"{rt[0]:6.3f}/{rt[1]:6.3f}/{rt[2]:6.3f}  "
              f"{d['linf'][k]:6.3f}"
              + ("  <- nearest" if k in d["nearest"] else "")
              + ("  (tied)" if k in d["nearest"]
                 and len(d["nearest"]) > 1 else ""))
    print(f"      key-blind envelope on retain {kb_env:.3f}; "
          f"keyed-lookback-w3 on retain {w3:.3f}  (context only — this "
          "tool applies no bar)")
    if "p_gold_hist" in sp["latest"]:
        print()
        print(f"      {'P(gold) histogram':<18s}" +
              "".join(f"{b:>9s}" for b in PG_NAMES))
        for s in SPLITS:
            print(f"      {s:<18s}" +
                  "".join(f"{v:9.3f}" for v in sp[s]["p_gold_hist"]))
    print()


BANNER = """# u_decompose — DESCRIPTIVE AND DECISION-FREE (task_designs.md §A3C.3(c)).
# It enters the record as an observation. NO branch of the vg3 U reading
# order takes input from it, in either direction: it may not be quoted for
# or against any lever, and a decomposition may not be converted into a
# decision rule after the data is seen. There is no bar, no verdict and no
# meaningful exit code below. Adjudication lives in u_loadsweep.py (R2 /
# §A3C.2) and u_overfit.py (R0)."""


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", help="retained ckpt_{tag}.pt / full_{tag}.pt")
    src.add_argument("--synthetic", choices=READOUTS,
                     help="decompose a closed-form readout instead of a "
                          "checkpoint — the reference column; needs no "
                          "GPU and no checkpoint")
    ap.add_argument("--synthetic-seed", type=int, default=0,
                    help="sampler realization (uniform-value and "
                         "recency-sampler only)")
    ap.add_argument("--cells", default=None,
                    help="comma-separated K:R list; default = the frozen "
                         "primary cell AND the five plain load-sweep "
                         "cells (never the primary cell alone — §A3.2)")
    ap.add_argument("--n", type=int, default=GATE_N,
                    help="episodes per cell (default 256 = the phase-wide "
                         "--gate-n and the n the committed PART A table "
                         "was taken at)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gate-fp32", action="store_true",
                    help="compiled-fp32 gate fallback (gate_dtype.md)")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--verify-gate", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="re-run GateRunner.gate_u and assert this tool's "
                         "EM triple equals it (the alignment guarantee "
                         "between this episode list and the gate's)")
    ap.add_argument("--out", default=None,
                    help="directory for the json record")
    ap.add_argument("--dump", default=None,
                    help="path for the per-episode jsonl (one line per "
                         "episode per cell: split, emitted token, its "
                         "category, P(gold), per-readout agreement)")
    args = ap.parse_args()

    if args.cells:
        cells = [tuple(int(v) for v in c.split(":")) for c in
                 args.cells.split(",")]
    else:
        cells = [PRIMARY] + LOAD_SWEEP

    gate, tag, step, mdl = None, None, None, None
    if args.ckpt:
        model, is_bdh, sd = load_model(args.ckpt, args.device)
        vs = sd["cfg"]["vocab_size"]
        assert vs >= 573, \
            (f"checkpoint vocab_size {vs} cannot represent the U eval "
             "cells (V3 content needs 573; V3.1 is 581) — this is not a "
             "checkpoint the U cells can be scored on")
        gate = GateRunner(model, is_bdh, device=args.device,
                          fp32=args.gate_fp32, compile=args.compile)
        tag = (sd.get("args") or {}).get("tag",
                                         os.path.basename(args.ckpt))
        step = sd.get("step", sd.get("it"))
        mdl = "bdh" if is_bdh else "gptrope"
        source = f"ckpt:{os.path.abspath(args.ckpt)}"
    else:
        tag = f"synthetic_{args.synthetic}"
        source = f"synthetic:{args.synthetic}"

    print(BANNER)
    print(f"# source {source}")
    if args.ckpt:
        print(f"#   tag={tag} step={step} model={mdl} "
              f"dtype={'fp32' if args.gate_fp32 else 'bf16'} "
              f"device={args.device}")
    else:
        print(f"#   a closed-form readout, not a trained model"
              + (f" (sampler realization, seed {args.synthetic_seed})"
                 if args.synthetic in ("uniform-value", "recency-sampler")
                 else ""))
    print(f"# n={args.n} per cell; cells = primary + the five plain "
          "load-sweep cells")
    print("# The primary cell alone cannot separate a 3-fact-window "
          "circuit from keyed")
    print("#   selection (keyed-lookback-w3 is 1.000/1.000/1.000 there) "
          "— read the load sweep.")
    print("#   Stronger than equal triples: at K=2 R=1 an episode holds "
          "exactly 3 facts, so")
    print("#   lookback-w3 and keyed-oracle emit the SAME TOKEN on every "
          "episode — no statistic")
    print("#   on that cell separates them, in this instrument or any "
          "other.")
    print("# L-inf noise floor at n=256 is ~0.025 (a literal recency "
          "sampler lands that far")
    print("#   from its own expectation), so neighbouring family members "
          "must never be ranked;")
    print("#   the key-blind vs key-conditional gap (~0.73) is orders "
          "clear of it.")
    print("# 'nearest' readout is a CONSISTENCY statement, never an "
          "identification: the")
    print("#   family is not closed under mixtures (u_plateau_readouts."
          "txt reading 1).")
    print()

    rows, dump = [], []
    for K, R in cells:
        seed = SEED_BASE + U_SEED_OFF + 10 * K + R
        eps = u_eval_episodes(seed, K, R, args.n,
                              decor_frac=U_GATE_DECOR)
        counts, env, w3, facts = cell_envelope(K, R, args.n)
        assert tuple(len(split_index(eps)[s]) for s in SPLITS) == counts, \
            f"cell K{K}R{R}: split counts differ from the committed table"

        if gate is not None:
            toks, pg = model_tokens(gate, eps, args.batch)
        else:
            toks = synthetic_tokens(eps, args.synthetic,
                                    args.synthetic_seed)
            pg = None
        d = decompose(eps, toks, pg)

        if gate is not None and args.verify_gate:
            g = gate.gate_u(n=args.n, batch=args.batch, K=K, R=R,
                            decor_frac=U_GATE_DECOR)
            got = [g[f"gate_u_{s}"] for s in SPLITS]
            assert all(abs(a - b) < 1e-9
                       for a, b in zip(got, d["model_triple"])), \
                (f"cell K{K}R{R}: this tool's EM triple "
                 f"{d['model_triple']} != GateRunner.gate_u {got} — the "
                 "episode lists or the forward have diverged")

        print_cell(K, R, seed, d, counts, facts[0] if len(facts) == 1
                   else facts, env[1], w3[1], (K, R) == PRIMARY)
        row = {k: v for k, v in d.items() if k != "per_episode"}
        row.update({"K": K, "R": R, "seed": seed, "facts": facts,
                    "counts": list(counts), "kb_retain": env[1],
                    "w3_retain": w3[1]})
        rows.append(row)
        if args.dump:
            for e in d["per_episode"]:
                dump.append(dict(e, K=K, R=R, seed=seed))

    print("  Reading notes (all descriptive):")
    print("   * On `latest` episodes the gold category IS "
          "'latest-chain value'; on `retain`")
    print("     episodes the gold is 'probed-distractor value' and "
          "'latest-chain value' is")
    print("     the chain-latest shortcut. The starred share equals that "
          "split's EM.")
    print("   * `decor` is a SUBSET of `latest` (post_writes >= 1), so "
          "the three split")
    print("     columns do not partition the cell.")
    print("   * Agreement with a SAMPLER is its exact probability of "
          "emitting what the")
    print("     model emitted, so the agreement columns carry no "
          "sampling noise; they are")
    print("     also NOT mutually exclusive — one emission can be "
          "predicted by several")
    print("     readouts, and the family does not span the emission "
          "space. The none-of-")
    print("     the-above residual lives in the taxonomy above, not in "
          "this table.")
    print("   * A mean over episodes can hide a solved subpopulation. "
          "The P(gold) histogram")
    print("     is the per-episode distribution offered; it is a "
          "CONFIDENCE statistic, and")
    print("     one greedy pass cannot by itself separate 'every episode "
          "solved w.p. p' from")
    print("     'a fraction p of episodes always solved'. --dump writes "
          "the per-episode")
    print("     record so any covariate read can be done without "
          "re-running the model.")

    rec = {"tool": "u_decompose", "decision_free": 1,
           "prereg": "task_designs.md §A3C.3(c)", "source": source,
           "tag": tag, "step": step, "model": mdl, "n": args.n,
           "gate_dtype": "fp32" if args.gate_fp32 else "bf16",
           "cells": rows}
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        p = os.path.join(args.out, f"u_decompose_{tag}.json")
        with open(p, "w") as f:
            json.dump(rec, f, indent=1)
        print(f"  wrote {p}")
    if args.dump:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump)),
                    exist_ok=True)
        with open(args.dump, "w") as f:
            for e in dump:
                f.write(json.dumps(e) + "\n")
        print(f"  wrote {args.dump} ({len(dump)} episodes)")
    print(json.dumps({"tool": "u_decompose", "tag": tag, "step": step,
                      "n": args.n, "decision_free": 1,
                      "nearest": {f"K{r['K']}R{r['R']}": r["nearest"]
                                  for r in rows}}))


if __name__ == "__main__":
    main()
