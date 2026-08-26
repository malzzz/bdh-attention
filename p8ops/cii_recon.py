"""C-ii natural-distractor binding probe: episode-pool reference generator
and feasibility reconnaissance (pre-registration
`results/p8/prereg/cii_probe.md`).

MODEL-FREE. This script reads only the TinyStoriesV2 byte corpus
(/data/corpora/tinystories, sha-pinned in bytes_corpus.md); it never loads a
checkpoint and never touches CUDA. Everything it prints is a property of the
text, so running it before the probe is scored does not read out any result
about either architecture.

Two jobs:
  1. It is the reference implementation of the episode construction frozen in
     cii_probe.md §2-§4 (NAME cell + CAL cell). `--dump DIR` writes the frozen
     pools as jsonl for the scoring harness to consume.
  2. Run with no arguments it reproduces the reconnaissance record quoted in
     cii_probe.md §5/§6 (`results/p8/prereg/cii_recon.txt`): pool yield,
     per-stratum counts, and the trivial-readout ceilings.

Usage:
    PYTHONPATH=/data/alchemical-rabbit/bdh-attention /data/alchemical-rabbit/bdh-poc/.venv/bin/python \
        p8ops/cii_recon.py [--data-dir DIR] [--dump DIR]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re

import numpy as np

DATA_DIR = "/data/corpora/tinystories"

# --- frozen construction constants (cii_probe.md §2) -----------------------
LEX_SCAN_BYTES = 300_000_000     # prefix of train.bin scanned for the lexicon
LEX_MIN_COUNT = 200              # lexicon inclusion threshold
LEX_DROP = ("Mr", "Mrs", "Miss")  # titles, not given names
MAX_SLOT = 480                   # probe slot offset cap (keeps seq <= 512 B)
MIN_GAP = 32                     # min bytes from EITHER candidate's last
                                 # mention to the slot (symmetric: an adjacent
                                 # foil would license "exclude the name just
                                 # used", a rule the REC/FRQ balance does not
                                 # kill -- see cii_probe.md §6.2)
GAP_THRESHOLDS = (8, 16, 32, 48, 64, 96, 128)   # local-exclusion readout family
POOL_SEED = 20260816             # pool RNG seed
LOAD_BINS = ((32, 96), (96, 160), (160, 256), (256, 481))   # gap_first bins
CAL_MAX_GAP = 48                 # CAL cell: answer re-mentioned within 48 B
CAL_N = 1024


def build_lexicon(data_dir: str):
    """Given-name lexicon, mined from TRAIN only (val.bin is untouched)."""
    train = np.memmap(os.path.join(data_dir, "train.bin"),
                      dtype=np.uint8, mode="r")
    text = bytes(train[:LEX_SCAN_BYTES]).decode("utf-8", "ignore")
    pat = re.compile(r"\b(?:named|called)\s+([A-Z][a-z]{1,15})\b")
    counts = collections.Counter(pat.findall(text))
    lex = {w: c for w, c in counts.items() if c >= LEX_MIN_COUNT}
    for w in LEX_DROP:
        lex.pop(w, None)
    return lex


def name_regex(lex):
    # longest-first so "Timmy" is not matched as "Tim"; ASCII-letter boundaries
    words = sorted(lex, key=lambda w: -len(w))
    return re.compile(rb"(?<![A-Za-z])("
                      + b"|".join(re.escape(w.encode()) for w in words)
                      + rb")(?![A-Za-z])")


def load_bin(gap: int):
    for i, (lo, hi) in enumerate(LOAD_BINS):
        if lo <= gap < hi:
            return i
    return None


def eligible_slots(doc: bytes, doc_i: int, npat, lex):
    """Every slot in one document that satisfies cii_probe.md §2.3-§2.5."""
    seg = doc[:MAX_SLOT + 40]
    ms = [(m.start(), m.group(1)) for m in npat.finditer(seg)
          if m.start() <= MAX_SLOT]
    if len(ms) < 3:
        return []
    out = []
    for i, (s, nm) in enumerate(ms):
        prior = ms[:i]
        if not any(p[1] == nm for p in prior):
            continue                                   # no in-context binding
        others = [o for o in set(p[1] for p in prior)
                  if o != nm and len(o) == len(nm)]
        if len(others) != 1:
            continue                                   # need exactly one
        dl = others[0]                                 # length-matched foil
        a_last = max(p[0] for p in prior if p[1] == nm)
        a_first = min(p[0] for p in prior if p[1] == nm)
        d_last = max(p[0] for p in prior if p[1] == dl)
        d_first = min(p[0] for p in prior if p[1] == dl)
        a_c = sum(1 for p in prior if p[1] == nm)
        d_c = sum(1 for p in prior if p[1] == dl)
        gap_last, gap_first = s - a_last, s - a_first
        rec = 0 if a_last > d_last else 1              # 0 = answer more recent
        frq = 0 if a_c > d_c else (1 if a_c < d_c else 2)   # 2 = tie
        recent_any = max(prior, key=lambda p: p[0])[1]
        freq_any = collections.Counter(p[1] for p in prior).most_common(1)[0][0]
        out.append(dict(
            doc=doc_i, slot=s, ans=nm.decode(), foil=dl.decode(),
            rec=rec, frq=frq,
            first=0 if a_first < d_first else 1,
            prior=0 if lex.get(nm.decode(), 0) >= lex.get(dl.decode(), 0) else 1,
            gap_last=gap_last, gap_first=gap_first, load=load_bin(gap_first),
            foil_gap_last=s - d_last,
            n_mid=sum(1 for p in prior if p[0] > a_last),
            recent_any=recent_any.decode() == nm.decode(),
            freq_any=freq_any.decode() == nm.decode(),
        ))
        out[-1]["cell"] = [out[-1]["rec"], out[-1]["frq"],
                           out[-1]["first"], out[-1]["prior"]]
    return out


def collect(docs, npat, lex):
    per_doc = []
    for i, d in enumerate(docs):
        sl = eligible_slots(d, i, npat, lex)
        if sl:
            per_doc.append(sl)
    return per_doc


def build_name_pool(per_doc, rng):
    """§4 pool construction, one episode per document.

    Two-level stratum objective:
      * PRIMARY, exact: the six (REC, FRQ) cells are filled greedily and then
        trimmed to equal n. Equal mass over these six cells makes EVERY
        deterministic rule over (recency order, frequency order) score exactly
        0.500 -- including rules that combine them, because the two strata
        sharing an observable pair-configuration carry equal mass.
      * SECONDARY: FIRST (which candidate was introduced first) and PRIOR
        (which candidate is the globally commoner name) are the greedy
        tie-breaker only. They cannot be balanced exactly by trimming without
        collapsing the pool (measured: exact 24-cell trim yields n=264), so
        they are handled two other ways instead -- the 24-cell REWEIGHTED
        estimator of §5.3 (provably 0.500 for every rule over all four
        features, at a wider CI) and the within-stratum conjunction of §7.4.
    """
    cells = [(r, f) for r in range(2) for f in range(3)]
    fill6, fill24 = collections.Counter(), collections.Counter()
    chosen = []
    for oi in rng.permutation(len(per_doc)):
        slots = [s for s in per_doc[oi]
                 if min(s["gap_last"], s["foil_gap_last"]) >= MIN_GAP
                 and s["load"] is not None]
        if not slots:
            continue
        best = min(slots, key=lambda s: (fill6[(s["rec"], s["frq"])],
                                         fill24[tuple(s["cell"])],
                                         rng.random()))
        fill6[(best["rec"], best["frq"])] += 1
        fill24[tuple(best["cell"])] += 1
        chosen.append(best)
    by_cell = collections.defaultdict(list)
    for s in chosen:
        by_cell[(s["rec"], s["frq"])].append(s)
    n_cell = min(len(by_cell[c]) for c in cells)
    pool = []
    for c in cells:
        pool += by_cell[c][:n_cell]          # seeded-permutation prefix
    return pool, fill6, n_cell


def build_cal_pool(per_doc, rng, used_docs):
    """§4.4 harness-calibration cell: everything points at the answer."""
    out = []
    for oi in rng.permutation(len(per_doc)):
        slots = [s for s in per_doc[oi]
                 if s["rec"] == 0 and s["frq"] == 0
                 and s["gap_last"] <= CAL_MAX_GAP]
        if slots:
            out.append(min(slots, key=lambda s: s["gap_last"]))
        if len(out) >= CAL_N:
            break
    return out


def cell24_weights(pool):
    """Weights giving each of the 24 (REC,FRQ,FIRST,PRIOR) cells equal mass:
    under them EVERY deterministic rule over the four features scores 0.500."""
    n_by = collections.Counter(tuple(s["cell"]) for s in pool)
    k = len(n_by)
    return {c: 1.0 / (k * n_by[c]) for c in n_by}


def marginal_weights(pool, feat):
    """Weights that equalise, inside every (REC,FRQ) cell, the two strata of
    `feat` and the six cells themselves: any rule over (REC, FRQ, feat) then
    scores exactly 0.500, with far larger effective strata than the full
    24-cell scheme."""
    n_by = collections.Counter((s["rec"], s["frq"], s[feat]) for s in pool)
    k = len(n_by)
    return {c: 1.0 / (k * n_by[c]) for c in n_by}, \
        (lambda s: (s["rec"], s["frq"], s[feat])), n_by


def readouts(pool, w=None, keyf=None):
    n = len(pool)
    if w is None:
        f = lambda g: sum(g(s) for s in pool) / n               # noqa: E731
    else:
        kf = keyf or (lambda s: tuple(s["cell"]))
        f = lambda g: sum(w[kf(s)] * g(s) for s in pool)        # noqa: E731
    top = collections.Counter(s["ans"] for s in pool).most_common(1)[0]

    def local_exclusion(thr):
        # "the storyteller does not re-use the name it just used": if exactly
        # one candidate was mentioned within thr bytes of the slot, pick the
        # OTHER one; otherwise coin. A function of gap MAGNITUDE, which the
        # (REC, FRQ) order balance does not constrain.
        def g(s):
            a, d = s["gap_last"] < thr, s["foil_gap_last"] < thr
            return 0.0 if a and not d else (1.0 if d and not a else 0.5)
        return g

    rows = [
        ("forced-choice: emit-more-recent-of-pair",
         f(lambda s: 1.0 if s["rec"] == 0 else 0.0)),
        ("forced-choice: emit-less-recent-of-pair",
         f(lambda s: 1.0 if s["rec"] == 1 else 0.0)),
        ("forced-choice: emit-more-frequent-of-pair (coin on tie)",
         f(lambda s: 1.0 if s["frq"] == 0 else (0.5 if s["frq"] == 2 else 0.0))),
        ("forced-choice: frequency-then-recency",
         f(lambda s: 1.0 if (s["frq"] == 0 or (s["frq"] == 2 and s["rec"] == 0))
           else 0.0)),
        ("forced-choice: emit-first-introduced-of-pair",
         f(lambda s: 1.0 if s["first"] == 0 else 0.0)),
        ("forced-choice: emit-corpus-prior (globally commoner name)",
         f(lambda s: 1.0 if s["prior"] == 0 else 0.0)),
        ("generative-EM: copy-nearest-name (any name)",
         f(lambda s: 1.0 if s["recent_any"] else 0.0)),
        ("generative-EM: emit-most-frequent-name-in-episode (any name)",
         f(lambda s: 1.0 if s["freq_any"] else 0.0)),
        ("generative-EM: emit-global-constant %r" % top[0],
         f(lambda s: 1.0 if s["ans"] == top[0] else 0.0)),
    ]
    rows += [("forced-choice: local-exclusion at %d bytes" % t,
              f(local_exclusion(t))) for t in GAP_THRESHOLDS]
    return rows


def describe(pool, label, out):
    n = len(pool)
    gf = np.array([s["gap_first"] for s in pool])
    gl = np.array([s["gap_last"] for s in pool])
    plen = np.array([s["slot"] + 1 for s in pool])
    out(f"[{label}] n={n}  docs={len(set(s['doc'] for s in pool))}"
        f"  distinct answers={len(set(s['ans'] for s in pool))}")
    out(f"[{label}] gap_first  med {np.median(gf):.0f} "
        f"p10 {np.percentile(gf, 10):.0f} p90 {np.percentile(gf, 90):.0f}")
    out(f"[{label}] gap_last   med {np.median(gl):.0f} "
        f"p10 {np.percentile(gl, 10):.0f} p90 {np.percentile(gl, 90):.0f}")
    out(f"[{label}] prompt bytes (0x00+prefix) med {np.median(plen):.0f} "
        f"p90 {np.percentile(plen, 90):.0f} max {plen.max()}")
    out(f"[{label}] intervening other-name mentions: med "
        f"{np.median([s['n_mid'] for s in pool]):.0f} "
        f"frac>=1 {np.mean([s['n_mid'] >= 1 for s in pool]):.3f}")
    out(f"[{label}] answer byte-length: "
        f"{sorted(collections.Counter(len(s['ans']) for s in pool).items())}")
    for name, val in readouts(pool):
        out(f"[{label}] readout {name:<58s} {val:.4f}")
    w = cell24_weights(pool)
    out(f"[{label}] --- same readouts under the 24-cell reweighting (§5.3) ---")
    for name, val in readouts(pool, w):
        out(f"[{label}] rw-readout {name:<55s} {val:.4f}")
    nb = collections.Counter(tuple(s["cell"]) for s in pool)
    se = sum((w[c] * nb[c]) ** 2 * 0.25 / nb[c] for c in nb) ** 0.5
    out(f"[{label}] 24-cell reweighted estimator: {len(nb)} cells, "
        f"min cell n={min(nb.values())}, SE at p=0.5 = {se:.4f} "
        f"(plain mean SE {0.5 / len(pool) ** 0.5:.4f})")
    for feat in ("first", "prior"):
        wm, kf, nbm = marginal_weights(pool, feat)
        sem = sum((wm[c] * nbm[c]) ** 2 * 0.25 / nbm[c] for c in nbm) ** 0.5
        out(f"[{label}] --- {feat.upper()}-adjusted reweighting "
            f"({len(nbm)} cells, min cell n={min(nbm.values())}, "
            f"SE at p=0.5 = {sem:.4f}) ---")
        for name, val in readouts(pool, wm, kf):
            if name.startswith("forced-choice"):
                out(f"[{label}] {feat}-adj {name:<52s} {val:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--dump", default=None,
                    help="write frozen pools as jsonl into this directory")
    args = ap.parse_args()

    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    lex = build_lexicon(args.data_dir)
    lex_names = sorted(lex)
    lex_sha = hashlib.sha256(
        json.dumps(lex_names).encode()).hexdigest()
    out(f"lexicon: {len(lex_names)} names, threshold count>={LEX_MIN_COUNT} "
        f"over the first {LEX_SCAN_BYTES} bytes of train.bin")
    out(f"lexicon sha256(json(sorted names)) = {lex_sha}")
    out("lexicon = " + " ".join(lex_names))

    val = np.memmap(os.path.join(args.data_dir, "val.bin"),
                    dtype=np.uint8, mode="r")
    docs = [d for d in bytes(val).split(b"\x00") if d]
    out(f"val documents: {len(docs)}")

    npat = name_regex(lex)
    per_doc = collect(docs, npat, lex)
    out(f"documents with >=1 eligible slot: {len(per_doc)}   "
        f"eligible slots: {sum(len(s) for s in per_doc)}")

    rng = np.random.default_rng(POOL_SEED)
    pool, fill, n_cell = build_name_pool(per_doc, rng)
    out("greedy (REC,FRQ) fill: "
        + " ".join(f"{k}:{v}" for k, v in sorted(fill.items())))
    out(f"equal-n trim: {n_cell} per cell -> NAME pool n={len(pool)}")
    describe(pool, "NAME", out)

    out("[NAME] load-bin x (REC,FRQ) counts (bins %s):" % (LOAD_BINS,))
    bc = collections.Counter((s["load"], (s["rec"], s["frq"])) for s in pool)
    cells = [(r, f) for r in range(2) for f in range(3)]
    for i in range(len(LOAD_BINS)):
        row = [bc[(i, c)] for c in cells]
        out(f"    bin {i} {LOAD_BINS[i]}: {row}  min {min(row)} tot {sum(row)}")

    cal = build_cal_pool(per_doc, np.random.default_rng(POOL_SEED + 1),
                         set(s["doc"] for s in pool))
    describe(cal, "CAL", out)

    if args.dump:
        os.makedirs(args.dump, exist_ok=True)
        for name, p in (("cii_name_pool.jsonl", pool),
                        ("cii_cal_pool.jsonl", cal)):
            path = os.path.join(args.dump, name)
            with open(path, "w") as f:
                for s in p:
                    f.write(json.dumps(s, sort_keys=True) + "\n")
            with open(path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            out(f"dumped {path}  sha256 {sha}")

    return lines


if __name__ == "__main__":
    main()
