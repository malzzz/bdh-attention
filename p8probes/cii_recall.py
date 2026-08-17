"""C-ii natural-distractor binding probe -- scoring harness.

Implements the instrument frozen in `results/p8/prereg/cii_probe.md`
(pre-registered 2026-08-16 at 1759081, before this file existed; §9 names
this harness as "not built yet" and requires it to be committed before the
first score).

What this file implements, section by section of that prereg:
  §2   episode reconstruction from the sha-pinned TinyStoriesV2 val.bin
  §3   the length-matched two-alternative forced-choice metric, fp32,
       no autocast, right padding only, `model(idx)[0]` for both arms
  §4.3 the pool sha256 assertion (regenerate + compare BEFORE any load)
  §5   the plain / PRIOR-adjusted / FIRST-adjusted / 24-cell estimators,
       Wilson intervals, paired-over-episodes bootstrap
  §6   the trivial-readout ceiling table, recomputed here from the pool
  §7.1 G-POOL, §7.2 G-H1..G-H5, §7.3 the 0.5555 floor, §7.4 the six-part
       bar, §7.5 s_seed with its upper 95% chi-square bound

Stages (each is a separate process so CUDA work can be chunked under
`flock -w 7200 .gpu.lock` in short locked commands, per CLAUDE.md):

  pool    CPU only. Regenerates the pools, asserts §4.3 sha256, recomputes
          the §6 ceilings, evaluates G-POOL. Writes ceilings.json.
  gates   GPU. G-H2/G-H3 for one checkpoint (64 episodes).
  score   GPU. NAME + CAL forced choice (+ EM secondary) for one
          checkpoint; writes scores_<tag>.json. G-H4 via --repeat.
  report  CPU only. Aggregates every scores_*.json into summary.json.

Ownership: this file is new; nothing under p7/ is modified. p7 and p8ops
are imported read-only.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "review"))

from p7.modeling import BDH, BDHConfig                      # noqa: E402
from gpt_rope import RoPEGPT, RoPEGPTConfig                  # noqa: E402
from p8ops import cii_recon as recon                         # noqa: E402

DATA_DIR = "/data/corpora/tinystories"
OUT_DIR = os.path.join(ROOT, "results", "p8", "cii")

# --- §4.3 frozen pool sha256 (pinned by the prereg BEFORE this harness) ---
POOL_SHA = {
    "cii_name_pool.jsonl":
        "fcaf7171905e19571c1142a751e17e39e30d27a15d96ba40be65e96f04bf7ecb",
    "cii_cal_pool.jsonl":
        "337fbcdd0f4d228d7387d532f42f0c2f3313bfd68601c44e56fb3357ac067ce2",
}

# --- §1 subjects -----------------------------------------------------------
SUBJECTS = {
    "bdh_s0": ("bdh", 0, "results/p8/ckpt_8zp_bdh_s0.pt"),
    "bdh_s1": ("bdh", 1, "results/p8/fleet/ckpt_8zf_bdh_s1.pt"),
    "bdh_s2": ("bdh", 2, "results/p8/fleet/ckpt_8zf_bdh_s2.pt"),
    "gpt_s0": ("gpt", 0, "results/p8/ckpt_8zp_gpt_s0.pt"),
    "gpt_s1": ("gpt", 1, "results/p8/fleet/ckpt_8zf_gpt_s1.pt"),
    # ckpt_8zf_gpt_s2.pt does not exist on disk or in either mirror
    # (prereg §1, §10.1) -- the control arm WAS n=2 at pilot time.
    #
    # --- §7.5 CONFIRMATORY 5v5, added 2026-08-17 -------------------------
    # The pilot read O5, which fires §7.5's UNCONDITIONAL trigger ("the
    # confirmatory runs are launched regardless of the n=3v2 direction ...
    # outcome-selected escalation is the M4 error that biased P7's
    # medians"). Rows run as p8ops/specs/cii_confirmatory.json at 8Z's
    # frozen config; gpt_s2b replaces the lost s2. Nothing else in this
    # file changes: same pools, same sha pins, same metric, same bar.
    "bdh_s3": ("bdh", 3, "results/p8/ckpt_8zf_bdh_s3.pt"),
    "bdh_s4": ("bdh", 4, "results/p8/ckpt_8zf_bdh_s4.pt"),
    "gpt_s2b": ("gpt", 2, "results/p8/ckpt_8zf_gpt_s2b.pt"),
    "gpt_s3": ("gpt", 3, "results/p8/ckpt_8zf_gpt_s3.pt"),
    "gpt_s4": ("gpt", 4, "results/p8/ckpt_8zf_gpt_s4.pt"),
}

FLOOR = 0.5555          # §7.3, = §6.1 max residual trivial readout
GPOOL_MAX_READOUT = 0.56   # §7.1
CAL_BAR = 0.85          # §7.2 G-H1
LOGIT_TOL = 1e-4        # §7.2 G-H2 / G-H3
BOOT_N = 10_000         # §5.1
BOOT_SEED = 20260816


# ==========================================================================
# pools and episodes
# ==========================================================================

def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def regenerate_pools(out_dir: str, data_dir: str = DATA_DIR):
    """§4.3: regenerate both pools with the reference generator and assert
    the pre-registered sha256. A pool that does not reproduce them is a
    different instrument and its numbers are not readable."""
    os.makedirs(out_dir, exist_ok=True)
    argv = sys.argv
    sys.argv = ["cii_recon.py", "--data-dir", data_dir, "--dump", out_dir]
    try:
        lines = recon.main()
    finally:
        sys.argv = argv
    got = {}
    for name, want in POOL_SHA.items():
        path = os.path.join(out_dir, name)
        got[name] = sha256_file(path)
        assert got[name] == want, (
            f"POOL SHA MISMATCH for {name}: got {got[name]} want {want} "
            "-- this is a different instrument (prereg §4.3); STOP.")
    return got, lines


def load_pool(out_dir: str, name: str):
    with open(os.path.join(out_dir, name)) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_docs(data_dir: str = DATA_DIR):
    """Exactly the generator's document list (cii_recon.main)."""
    val = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint8, mode="r")
    return [d for d in bytes(val).split(b"\x00") if d]


def build_episodes(pool, docs):
    """§2.1/§3.1. Returns per-episode dicts carrying the two int64 byte
    sequences. `prefix = 0x00 || doc[0:slot]`; the two scored sequences are
    `prefix || answer` and `prefix || foil`, byte-length matched (§3.2).

    G-H5 (§7.2) is asserted here for every episode: the two sequences differ
    ONLY in their final L_i bytes.
    """
    eps = []
    n_gh5 = 0
    for s in pool:
        doc = docs[s["doc"]]
        slot, ans, foil = s["slot"], s["ans"].encode(), s["foil"].encode()
        assert doc[slot:slot + len(ans)] == ans, "slot does not carry answer"
        assert len(ans) == len(foil), "candidates not byte-length matched"
        prefix = b"\x00" + doc[:slot]
        sa, sf = prefix + ans, prefix + foil
        # --- G-H5 prefix identity -------------------------------------
        L = len(ans)
        assert len(sa) == len(sf) and sa[:-L] == sf[:-L] and sa[-L:] != sf[-L:]
        assert len(sa) <= 512, f"scored sequence {len(sa)} > 512 bytes"
        n_gh5 += 1
        eps.append(dict(rec=s, L=L, plen=len(prefix),
                        sa=np.frombuffer(sa, dtype=np.uint8).astype(np.int64),
                        sf=np.frombuffer(sf, dtype=np.uint8).astype(np.int64)))
    return eps, n_gh5


# ==========================================================================
# §6 readouts / §5.3 estimators, recomputed on the loaded pool
# ==========================================================================

def ceilings(pool):
    """§6.1/§6.3 recomputed here, so the record's ceiling table is produced
    by the scoring harness itself and not merely quoted from the prereg."""
    tab = {}
    plain = dict(recon.readouts(pool))
    w24 = recon.cell24_weights(pool)
    rw = dict(recon.readouts(pool, w24))
    wf, kf, _ = recon.marginal_weights(pool, "first")
    fa = dict(recon.readouts(pool, wf, kf))
    wp, kp, _ = recon.marginal_weights(pool, "prior")
    pa = dict(recon.readouts(pool, wp, kp))
    for k in plain:
        tab[k] = dict(plain=plain[k], first_adj=fa[k], prior_adj=pa[k],
                      cell24=rw[k])
    return tab


def gpool(pool, sha_ok, tab, n_gh5):
    """§7.1 G-POOL."""
    exact = ["forced-choice: emit-more-recent-of-pair",
             "forced-choice: emit-less-recent-of-pair",
             "forced-choice: emit-more-frequent-of-pair (coin on tie)",
             "forced-choice: frequency-then-recency"]
    checks = []
    checks.append(("pool sha256 reproduce (§4.3)", sha_ok, "all match"))
    checks.append(("one episode per document",
                   len(set(s["doc"] for s in pool)) == len(pool),
                   f"{len(set(s['doc'] for s in pool))}/{len(pool)}"))
    checks.append(("every scored sequence <= 512 bytes / G-H5 prefix identity",
                   n_gh5 == len(pool), f"{n_gh5}/{len(pool)}"))
    ok_exact = all(abs(tab[k]["plain"] - 0.5) < 5e-5 for k in exact)
    checks.append(("the four construction-exact readouts == 0.5000",
                   ok_exact,
                   " ".join(f"{tab[k]['plain']:.4f}" for k in exact)))
    fc = {k: v["plain"] for k, v in tab.items() if k.startswith("forced-choice")}
    mx = max(fc.values())
    checks.append((f"no enumerated forced-choice readout > {GPOOL_MAX_READOUT}",
                   mx <= GPOOL_MAX_READOUT,
                   f"max {mx:.4f} ({max(fc, key=fc.get)})"))
    return checks, mx


def est_weights(pool, mode):
    """§5.3. Returns (weight-per-episode array summing to 1)."""
    n = len(pool)
    if mode == "plain":
        return np.full(n, 1.0 / n)
    if mode == "cell24":
        w = recon.cell24_weights(pool)
        return np.array([w[tuple(s["cell"])] for s in pool])
    feat = {"prior_adj": "prior", "first_adj": "first"}[mode]
    w, kf, _ = recon.marginal_weights(pool, feat)
    return np.array([w[kf(s)] for s in pool])


def wilson(p: float, n: int, z: float = 1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - hw), min(1.0, c + hw))


# ==========================================================================
# models
# ==========================================================================

def load_model(path: str, device="cuda", random_init=False):
    """`random_init=True` keeps the config but discards the trained weights.

    UNREGISTERED post-hoc instrument check (not in cii_probe.md): it answers
    "does the scoring path itself favour the answer span?".  It carries no
    capability claim and cannot change any reading; it is reported in the
    results file as a diagnostic only.
    """
    sd = torch.load(path, map_location="cpu", weights_only=False)
    a = sd["args"]
    if a["model"] == "bdh":
        m = BDH(BDHConfig(**sd["cfg"]))
        kind = "bdh"
    else:
        m = RoPEGPT(RoPEGPTConfig(**sd["cfg"]))
        kind = "gpt"
    if not random_init:
        m.load_state_dict(sd["model"])
    m = m.to(device).float().eval()
    return m, kind, sd


def fwd(model, kind, idx, stateful=False):
    """§3.1: both arms are called the same way, `model(idx)[0]`."""
    if kind == "bdh":
        if stateful:
            return model(idx, need_state=True)[0]
        return model(idx, need_state=False)[0]
    return model(idx)[0]


def _set_fp32():
    """§3.4 fp32, no autocast. TF32 is explicitly disabled so that "fp32"
    means fp32 (a forced choice is an argmax over two nearly-equal sums --
    the gate_dtype precedent)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def score_sequences(model, kind, seqs, lens, cand_L, device="cuda",
                    batch=8, dtype=torch.float32, stateful=False):
    """Teacher-forced sum-log-prob of the final `cand_L[i]` bytes of each
    sequence.  Right padding only (§3.4); logits are read at the true
    positions.

    Indexing note (recorded in the results file): the prereg §3.1 formula
    writes `logits[|P| + j - 1]` for the j-th candidate byte.  Under the
    standard next-token convention (`logits[t]` predicts token `t+1`) the
    distribution over candidate byte j (which sits at sequence index
    |P|+j-1) is `logits[|P|+j-2]`, i.e. the prefix's last position supplies
    the first candidate byte.  That is what is implemented; the literal
    reading would consume a logit predicting a byte past the end of the
    scored span, which does not exist.  Nothing after the candidate span is
    scored either way.
    """
    out = np.zeros(len(seqs), dtype=np.float64)
    order = range(0, len(seqs), batch)
    for b0 in order:
        chunk = seqs[b0:b0 + batch]
        ln = lens[b0:b0 + batch]
        T = max(ln)
        idx = torch.zeros(len(chunk), T, dtype=torch.long)
        for i, s in enumerate(chunk):
            idx[i, :len(s)] = torch.from_numpy(s)
        idx = idx.to(device)
        if dtype is torch.float32:
            logits = fwd(model, kind, idx, stateful=stateful)
        else:
            with torch.autocast("cuda", dtype=dtype):
                logits = fwd(model, kind, idx, stateful=stateful)
        logits = logits.float()
        lp = torch.log_softmax(logits, dim=-1)
        for i in range(len(chunk)):
            L, n = cand_L[b0 + i], ln[i]
            # candidate bytes sit at indices n-L .. n-1; their predictors
            # are logits at n-L-1 .. n-2
            tgt = idx[i, n - L:n]
            src = lp[i, n - L - 1:n - 1, :]
            out[b0 + i] = src.gather(1, tgt.view(-1, 1)).sum().item()
    return out


@torch.no_grad()
def greedy_em(model, kind, eps, device="cuda", batch=8):
    """§3.3 free-generation exact match: greedy-decode L_i bytes from the
    prefix and require byte-exact equality with the answer. Also returns
    answer-span byte accuracy under teacher forcing is NOT this -- that is
    computed separately in score_ckpt."""
    hits = np.zeros(len(eps), dtype=np.float64)
    gens = []
    for b0 in range(0, len(eps), batch):
        ch = eps[b0:b0 + batch]
        Lmax = max(e["L"] for e in ch)
        plen = [e["plen"] for e in ch]
        T = max(plen) + Lmax
        idx = torch.zeros(len(ch), T, dtype=torch.long, device=device)
        for i, e in enumerate(ch):
            idx[i, :e["plen"]] = torch.from_numpy(e["sa"][:e["plen"]]).to(device)
        cur = list(plen)
        for _ in range(Lmax):
            logits = fwd(model, kind, idx[:, :max(cur)])
            for i in range(len(ch)):
                nxt = int(logits[i, cur[i] - 1].argmax().item())
                idx[i, cur[i]] = nxt
                cur[i] += 1
        for i, e in enumerate(ch):
            g = bytes(idx[i, e["plen"]:e["plen"] + e["L"]].tolist())
            gens.append(g.decode("latin-1"))
            hits[b0 + i] = 1.0 if g == e["rec"]["ans"].encode() else 0.0
    return hits, gens


# ==========================================================================
# stages
# ==========================================================================

def stage_pool(args):
    t0 = time.time()
    sha, _ = regenerate_pools(args.out, args.data_dir)
    name = load_pool(args.out, "cii_name_pool.jsonl")
    cal = load_pool(args.out, "cii_cal_pool.jsonl")
    docs = load_docs(args.data_dir)
    eps, n_gh5 = build_episodes(name, docs)
    ceps, _ = build_episodes(cal, docs)
    tab = ceilings(name)
    checks, mx = gpool(name, all(sha[k] == v for k, v in POOL_SHA.items()),
                       tab, n_gh5)
    print(f"NAME n={len(name)}  CAL n={len(cal)}  "
          f"max scored seq {max(len(e['sa']) for e in eps)} bytes")
    print("--- §6 trivial-readout ceilings, recomputed on the frozen pool ---")
    for k, v in tab.items():
        print(f"  {k:<58s} plain {v['plain']:.4f}  FIRST-adj "
              f"{v['first_adj']:.4f}  PRIOR-adj {v['prior_adj']:.4f}  "
              f"24-cell {v['cell24']:.4f}")
    print("--- §7.1 G-POOL ---")
    for nm, ok, det in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {nm}: {det}")
    ok = all(c[1] for c in checks)
    print(f"G-POOL: {'PASS' if ok else 'FAIL'}   floor for §7.3 = {FLOOR}")
    json.dump(dict(sha=sha, n_name=len(name), n_cal=len(cal),
                   ceilings=tab, gpool=[[a, bool(b), c] for a, b, c in checks],
                   gpool_pass=bool(ok), max_fc_readout=mx,
                   max_seq_bytes=int(max(len(e["sa"]) for e in eps)),
                   max_cal_seq_bytes=int(max(len(e["sa"]) for e in ceps)),
                   elapsed_s=time.time() - t0),
              open(os.path.join(args.out, "ceilings.json"), "w"), indent=1)
    if not ok:
        sys.exit("G-POOL FAILED -- O1: no checkpoint may be scored.")


def stage_gates(args):
    """G-H2 (batched right-padded vs per-episode unpadded) and G-H3 (BDH
    fast vs stateful), 64 episodes, on one checkpoint."""
    _set_fp32()
    name = load_pool(args.out, "cii_name_pool.jsonl")
    docs = load_docs(args.data_dir)
    eps, _ = build_episodes(name, docs)
    sub = eps[:64]
    kind, seed, path = SUBJECTS[args.tag]
    model, kind, _ = load_model(os.path.join(ROOT, path))
    seqs = [e["sa"] for e in sub]
    lens = [len(s) for s in seqs]
    Ls = [e["L"] for e in sub]
    res = {}
    with torch.no_grad():
        # G-H2: per-episode unpadded (batch of 1, no padding) vs batched
        b = score_sequences(model, kind, seqs, lens, Ls, batch=args.batch)
        u = score_sequences(model, kind, seqs, lens, Ls, batch=1)
        res["GH2_max_abs_score_diff"] = float(np.abs(b - u).max())
        # logit-level too: strongest form of the check
        mx = 0.0
        for i in range(0, 64, args.batch):
            ch = seqs[i:i + args.batch]
            T = max(len(s) for s in ch)
            idx = torch.zeros(len(ch), T, dtype=torch.long)
            for j, s in enumerate(ch):
                idx[j, :len(s)] = torch.from_numpy(s)
            lb = fwd(model, kind, idx.cuda()).float()
            for j, s in enumerate(ch):
                lu = fwd(model, kind,
                         torch.from_numpy(s).view(1, -1).cuda()).float()
                mx = max(mx, float((lb[j, :len(s)] - lu[0]).abs().max()))
        res["GH2_max_abs_logit_diff"] = mx
        # G-H3: BDH fast path vs stateful path
        if kind == "bdh":
            mx3 = 0.0
            for s in seqs:
                idx = torch.from_numpy(s).view(1, -1).cuda()
                lf = fwd(model, kind, idx, stateful=False).float()
                ls = fwd(model, kind, idx, stateful=True).float()
                mx3 = max(mx3, float((lf - ls).abs().max()))
            res["GH3_max_abs_logit_diff"] = mx3
        else:
            res["GH3_max_abs_logit_diff"] = None
    res["GH2_pass"] = bool(res["GH2_max_abs_logit_diff"] < LOGIT_TOL
                           and res["GH2_max_abs_score_diff"] < LOGIT_TOL)
    res["GH3_pass"] = bool(res["GH3_max_abs_logit_diff"] is None
                           or res["GH3_max_abs_logit_diff"] < LOGIT_TOL)
    res["tag"] = args.tag
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(args.out, f"gates_{args.tag}.json"), "w"),
              indent=1)


def _score_pool(model, kind, eps, batch, dtype=torch.float32):
    seqs, lens, Ls = [], [], []
    for e in eps:
        seqs += [e["sa"], e["sf"]]
        lens += [len(e["sa"]), len(e["sf"])]
        Ls += [e["L"], e["L"]]
    v = score_sequences(model, kind, seqs, lens, Ls, batch=batch, dtype=dtype)
    return v[0::2], v[1::2]


def stage_score(args):
    _set_fp32()
    t0 = time.time()
    name = load_pool(args.out, "cii_name_pool.jsonl")
    cal = load_pool(args.out, "cii_cal_pool.jsonl")
    docs = load_docs(args.data_dir)
    eps, _ = build_episodes(name, docs)
    ceps, _ = build_episodes(cal, docs)
    arm, seed, path = SUBJECTS[args.tag]
    model, kind, sd = load_model(os.path.join(ROOT, path),
                                 random_init=args.random_init)
    torch.cuda.reset_peak_memory_stats()

    sa, sf = _score_pool(model, kind, eps, args.batch)
    correct = np.where(sa > sf, 1.0, np.where(sa < sf, 0.0, 0.5))
    ca, cf = _score_pool(model, kind, ceps, args.batch)
    cal_correct = np.where(ca > cf, 1.0, np.where(ca < cf, 0.0, 0.5))

    tag = args.tag + ("_randinit" if args.random_init else "")
    out = dict(tag=tag, arm=arm, seed=seed, ckpt=path,
               random_init=bool(args.random_init),
               n=len(eps), n_cal=len(ceps),
               score_a=sa.tolist(), score_f=sf.tolist(),
               correct=correct.tolist(),
               cal_acc=float(cal_correct.mean()),
               ties=int((sa == sf).sum()),
               cal_ties=int((ca == cf).sum()),
               bacc_plain=float(correct.mean()),
               peak_vram_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
               batch=args.batch)

    if args.em:
        hits, gens = greedy_em(model, kind, eps, batch=args.batch)
        out["em"] = float(hits.mean())
        out["em_hits"] = hits.tolist()
        out["em_gen_sample"] = gens[:20]
        # answer-span byte accuracy under teacher forcing
        out["em_byte_acc"] = float(np.mean(
            [sum(1 for x, y in zip(g, e["rec"]["ans"]) if x == y) / e["L"]
             for g, e in zip(gens, eps)]))

    if args.bf16:
        ba, bf16f = _score_pool(model, kind, eps, args.batch,
                                dtype=torch.bfloat16)
        bc = np.where(ba > bf16f, 1.0, np.where(ba < bf16f, 0.0, 0.5))
        out["bf16_bacc"] = float(bc.mean())
        out["bf16_flips"] = int((bc != correct).sum())

    if args.repeat:      # G-H4: bit-identical re-scoring
        sa2, sf2 = _score_pool(model, kind, eps, args.batch)
        out["GH4_bit_identical"] = bool(
            np.array_equal(sa.astype(np.float32).view(np.uint32),
                           sa2.astype(np.float32).view(np.uint32))
            and np.array_equal(sf.astype(np.float32).view(np.uint32),
                               sf2.astype(np.float32).view(np.uint32)))
        out["GH4_max_abs_diff"] = float(max(np.abs(sa - sa2).max(),
                                            np.abs(sf - sf2).max()))

    out["elapsed_s"] = time.time() - t0
    print(f"{tag}: BAcc {out['bacc_plain']:.4f}  CAL "
          f"{out['cal_acc']:.4f}  ties {out['ties']}  "
          f"peak {out['peak_vram_mb']:.0f} MB  "
          f"({out['elapsed_s']:.0f}s wall, NOT a timing measurement -- "
          f"co-resident process on the GPU)")
    json.dump(out, open(os.path.join(args.out, f"scores_{tag}.json"), "w"))


# ==========================================================================
# report
# ==========================================================================

def chi2_upper_sd(s: float, df: int):
    """Upper 95% chi-square bound on sigma given sample SD s with df."""
    q = {1: 0.0039321, 2: 0.1025866, 3: 0.3518463, 4: 0.7107230,
         5: 1.1454762, 6: 1.6353829, 7: 2.1673499, 8: 2.7326368}[df]
    return s * math.sqrt(df / q)


def paired_bootstrap(d: np.ndarray, n_boot=BOOT_N, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wlogit(x, y, w, iters=60):
    """Stratum-weighted logistic regression y ~ 1 + x (IRLS)."""
    X = np.column_stack([np.ones_like(x), (x - x.mean()) / x.std()])
    b = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = w * p * (1 - p) + 1e-12
        z = X @ b + (y - p) / np.maximum(p * (1 - p), 1e-9)
        A = X.T @ (W[:, None] * X)
        bb = np.linalg.solve(A + 1e-9 * np.eye(2), X.T @ (W * z))
        if np.abs(bb - b).max() < 1e-10:
            b = bb
            break
        b = bb
    return b[1] / x.std()          # slope per unit gap_first


def stage_report(args):
    name = load_pool(args.out, "cii_name_pool.jsonl")
    ceil = json.load(open(os.path.join(args.out, "ceilings.json")))
    runs = {}
    for tag in SUBJECTS:
        p = os.path.join(args.out, f"scores_{tag}.json")
        if os.path.exists(p):
            runs[tag] = json.load(open(p))
    gates = {}
    for tag in SUBJECTS:
        p = os.path.join(args.out, f"gates_{tag}.json")
        if os.path.exists(p):
            gates[tag] = json.load(open(p))

    W = {m: est_weights(name, m) for m in
         ("plain", "prior_adj", "first_adj", "cell24")}
    gap = np.array([s["gap_first"] for s in name], dtype=float)
    load_bin = np.array([s["load"] for s in name])
    first = np.array([s["first"] for s in name])
    prior = np.array([s["prior"] for s in name])

    per = {}
    for tag, r in runs.items():
        c = np.array(r["correct"])
        e = dict(arm=r["arm"], seed=r["seed"], cal=r["cal_acc"],
                 ties=r["ties"], em=r.get("em"), em_byte=r.get("em_byte_acc"),
                 bf16_flips=r.get("bf16_flips"),
                 bf16_bacc=r.get("bf16_bacc"),
                 gh4=r.get("GH4_bit_identical"),
                 peak_vram_mb=r.get("peak_vram_mb"))
        for m, w in W.items():
            e[m] = float((c * w).sum())
        e["wilson"] = wilson(e["plain"], len(c))
        for b in range(4):
            e[f"bin{b}"] = float(c[load_bin == b].mean())
            e[f"bin{b}_n"] = int((load_bin == b).sum())
        for f in (0, 1):
            e[f"first{f}"] = float(c[first == f].mean())
            e[f"prior{f}"] = float(c[prior == f].mean())
        e["slope_per_100B"] = 100 * float(wlogit(gap, c, W["cell24"]))
        e["margin_nats_med"] = float(np.median(
            np.array(r["score_a"]) - np.array(r["score_f"])))
        per[tag] = e

    arms = {"bdh": [t for t in per if per[t]["arm"] == "bdh"],
            "gpt": [t for t in per if per[t]["arm"] == "gpt"]}
    summ = dict(ceilings=ceil, per_ckpt=per, gates=gates, arms=arms)

    if len(arms["bdh"]) and len(arms["gpt"]):
        means = {a: {m: float(np.mean([per[t][m] for t in arms[a]]))
                     for m in ("plain", "prior_adj", "first_adj", "cell24")}
                 for a in arms}
        delta = {m: means["bdh"][m] - means["gpt"][m] for m in means["bdh"]}
        summ["arm_mean"] = means
        summ["delta"] = delta

        # §7.5 pooled within-arm SD, 3 df
        ss, df = 0.0, 0
        pairs = {}
        for a in arms:
            v = [per[t]["plain"] for t in arms[a]]
            if len(v) > 1:
                ss += float(np.sum((np.array(v) - np.mean(v)) ** 2))
                df += len(v) - 1
            pairs[a] = [(arms[a][i], arms[a][j],
                         per[arms[a][i]]["plain"] - per[arms[a][j]]["plain"])
                        for i in range(len(arms[a]))
                        for j in range(i + 1, len(arms[a]))]
        s_seed = math.sqrt(ss / df) if df else float("nan")
        summ["s_seed"] = s_seed
        summ["s_seed_df"] = df
        summ["s_seed_95"] = chi2_upper_sd(s_seed, df) if df else float("nan")
        summ["within_arm_pairs"] = pairs

        # §7.4 (c): all cross-arm pairings, paired-over-episodes bootstrap
        boot = {}
        for tb in arms["bdh"]:
            for tg in arms["gpt"]:
                d = np.array(runs[tb]["correct"]) - np.array(runs[tg]["correct"])
                lo, hi = paired_bootstrap(d)
                boot[f"{tb}-{tg}"] = dict(mean=float(d.mean()), lo=lo, hi=hi,
                                          excludes0=bool(lo > 0 or hi < 0),
                                          favours_bdh=bool(d.mean() > 0))
        summ["cross_pairs"] = boot

        # McNemar across arms (seed-0 vs seed-0 as the canonical pairing)
        if "bdh_s0" in runs and "gpt_s0" in runs:
            a = np.array(runs["bdh_s0"]["correct"])
            b = np.array(runs["gpt_s0"]["correct"])
            summ["mcnemar_s0"] = dict(
                both=int(((a == 1) & (b == 1)).sum()),
                bdh_only=int(((a == 1) & (b == 0)).sum()),
                gpt_only=int(((a == 0) & (b == 1)).sum()),
                neither=int(((a == 0) & (b == 0)).sum()))

        # §7.3 floor
        summ["floor"] = FLOOR
        summ["above_floor"] = {
            a: bool(wilson(means[a]["plain"], len(name))[0] > FLOOR)
            for a in arms}
        summ["arm_wilson"] = {a: wilson(means[a]["plain"], len(name))
                              for a in arms}

        # §7.4 conditions
        d = delta["plain"]
        gpt_margin = means["gpt"]["plain"] - 0.5
        near_floor = gpt_margin < 0.10
        ratio = ((means["bdh"]["plain"] - 0.5) / gpt_margin
                 if abs(gpt_margin) > 1e-12 else float("inf"))
        cond = {}
        cond["a_margin"] = bool(d >= 0.05 or
                                (near_floor and d >= 0.03 and ratio >= 1.5))
        cond["b_separation"] = bool(
            min(per[t]["plain"] for t in arms["bdh"]) >
            max(per[t]["plain"] for t in arms["gpt"]))
        cond["c_all_pairings"] = bool(
            all(v["excludes0"] and v["favours_bdh"] for v in boot.values()))
        cond["d_beats_seed_noise"] = bool(d > 3 * summ["s_seed_95"])
        cond["e_confound_proof"] = bool(
            all(delta[m] > 0 for m in delta)
            and all(np.mean([per[t][f"first{f}"] for t in arms["bdh"]])
                    > np.mean([per[t][f"first{f}"] for t in arms["gpt"]])
                    for f in (0, 1))
            and all(np.mean([per[t][f"prior{f}"] for t in arms["bdh"]])
                    > np.mean([per[t][f"prior{f}"] for t in arms["gpt"]])
                    for f in (0, 1)))
        cond["f_not_one_bin"] = bool(sum(
            np.mean([per[t][f"bin{b}"] for t in arms["bdh"]])
            > np.mean([per[t][f"bin{b}"] for t in arms["gpt"]])
            for b in range(4)) >= 3)
        summ["conditions"] = cond
        summ["near_floor_clause_active"] = bool(near_floor)
        summ["margin_ratio"] = ratio
        summ["cal_pass"] = bool(all(per[t]["cal"] >= CAL_BAR for t in per))

    json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items()
                      if k not in ("ceilings",)}, indent=1, default=str))


def stage_diag(args):
    """Post-hoc diagnostics for the record. CPU only, reads the scores.

    Everything here is DESCRIPTIVE and, except for the load-bin table which
    feeds §7.4(f), none of it enters the pre-registered bar. The load-axis
    direction block and the n_mid block are UNREGISTERED observations about
    the instrument (cii_probe.md registered the load axis but not its
    direction); they are reported as such and change no reading.
    """
    name = load_pool(args.out, "cii_name_pool.jsonl")
    tags = [t for t in SUBJECTS
            if os.path.exists(os.path.join(args.out, f"scores_{t}.json"))]
    R = {t: json.load(open(os.path.join(args.out, f"scores_{t}.json")))
         for t in tags}
    C = {t: np.array(R[t]["correct"]) for t in tags}
    bdh = [t for t in tags if R[t]["arm"] == "bdh"]
    gpt = [t for t in tags if R[t]["arm"] == "gpt"]
    lb = np.array([s["load"] for s in name])
    gf = np.array([s["gap_first"] for s in name])
    gl = np.array([s["gap_last"] for s in name])
    slot = np.array([s["slot"] for s in name])
    nmid = np.array([s["n_mid"] for s in name])
    allc = np.mean([C[t] for t in tags], axis=0)
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    def am(mask, arm):
        return float(np.mean([C[t][mask].mean() for t in arm]))

    out("=== load bins (§4.5), arm means, raw ===")
    for b in range(4):
        m = lb == b
        out(f"  bin{b} {recon.LOAD_BINS[b]} n={int(m.sum()):5d}  "
            f"BDH {am(m, bdh):.4f}  control {am(m, gpt):.4f}  "
            f"d {am(m, bdh) - am(m, gpt):+.4f}")
    out("=== FIRST / PRIOR strata (§7.4e) ===")
    for key in ("first", "prior"):
        for f in (0, 1):
            m = np.array([s[key] for s in name]) == f
            out(f"  {key}={f} n={int(m.sum()):5d}  BDH {am(m, bdh):.4f}  "
                f"control {am(m, gpt):.4f}  d {am(m, bdh) - am(m, gpt):+.4f}")
    out("=== UNREGISTERED: direction of the load axis ===")
    out(f"  corr(gap_first, slot)     = {np.corrcoef(gf, slot)[0, 1]:.3f}")
    out(f"  corr(gap_first, gap_last) = {np.corrcoef(gf, gl)[0, 1]:.3f}")
    for i, (lo, hi) in enumerate(recon.LOAD_BINS):
        m = (gf >= lo) & (gf < hi)
        out(f"  bin{i} pooled-over-{len(tags)}-ckpt acc {allc[m].mean():.4f}"
            f"  median slot {np.median(slot[m]):.0f}")
    out("  by gap_last quartile (last mention -> probe):")
    q = np.quantile(gl, [0, .25, .5, .75, 1.0])
    for i in range(4):
        m = (gl >= q[i]) & (gl <= q[i + 1] if i == 3 else gl < q[i + 1])
        out(f"    [{q[i]:.0f},{q[i + 1]:.0f}] n={int(m.sum()):4d} "
            f"acc {allc[m].mean():.4f}")
    out("  by intervening other-name mentions n_mid:")
    for k in (0, 1, 2):
        m = (nmid == k) if k < 2 else (nmid >= 2)
        out(f"    n_mid{'=' if k < 2 else '>='}{k} n={int(m.sum()):4d} "
            f"pooled {allc[m].mean():.4f}  BDH {am(m, bdh):.4f} "
            f"control {am(m, gpt):.4f}")
    out("=== agreement / answerability proxy (no oracle -- §6.4) ===")
    aw = np.all([C[t] == 0 for t in tags], axis=0)
    ar = np.all([C[t] == 1 for t in tags], axis=0)
    out(f"  all {len(tags)} checkpoints wrong: {int(aw.sum())} "
        f"({aw.mean():.4f})   all right: {int(ar.sum())} ({ar.mean():.4f})")
    out("=== McNemar, every cross-arm pairing ===")
    for tb in bdh:
        for tg in gpt:
            a, b = C[tb], C[tg]
            n10 = int(((a == 1) & (b == 0)).sum())
            n01 = int(((a == 0) & (b == 1)).sum())
            chi = (abs(n10 - n01) - 1) ** 2 / (n10 + n01) if n10 + n01 else 0.0
            p = math.erfc(math.sqrt(chi / 2))
            out(f"  {tb} vs {tg}: BDH-only {n10}  control-only {n01}  "
                f"chi2 {chi:.2f}  p {p:.2e}")
    out("=== EM secondary (§3.3; barred from the claim by §6.3/O8) ===")
    if all("em" in R[t] for t in tags):
        out(f"  BDH {np.mean([R[t]['em'] for t in bdh]):.4f}  "
            f"control {np.mean([R[t]['em'] for t in gpt]):.4f}  "
            f"d {np.mean([R[t]['em'] for t in bdh]) - np.mean([R[t]['em'] for t in gpt]):+.4f}")
    for t in ("bdh_s0_randinit", "gpt_s0_randinit"):
        p = os.path.join(args.out, f"scores_{t}.json")
        if os.path.exists(p):
            r = json.load(open(p))
            out(f"=== UNREGISTERED instrument check: {t} "
                f"BAcc {r['bacc_plain']:.4f}  CAL {r['cal_acc']:.4f} ===")
    open(os.path.join(args.out, "diagnostics.txt"), "w").write(
        "\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",
                    choices=["pool", "gates", "score", "report", "diag"])
    ap.add_argument("--tag", default=None, choices=list(SUBJECTS) + [None])
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--batch", type=int, default=8)   # §3.4 default B=8
    ap.add_argument("--em", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--repeat", action="store_true")  # G-H4
    ap.add_argument("--random-init", action="store_true",
                    help="UNREGISTERED diagnostic: same config, untrained "
                         "weights; carries no claim (see load_model)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"pool": stage_pool, "gates": stage_gates, "score": stage_score,
     "report": stage_report, "diag": stage_diag}[args.stage](args)


if __name__ == "__main__":
    main()
