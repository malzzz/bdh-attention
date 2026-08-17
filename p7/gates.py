"""P8 gate fast lane (P8_DESIGN §A1 "gate fast lane" + §2.3 n=256/M16 +
§2.8/O17 gap_hi plumbing; perf_review items 1+3; reference implementation
results/p8/bench/bench_gate.py; dtype A/B and phase-wide dtype rule
pre-registered in results/p8/prereg/gate_dtype.md).

Gate metric semantics are preserved exactly from the P7 clean_gate
(p7/train.py history): held-out-pairing clean EM, episodes from
eval_episodes(seed + K, K, n, pool="heldout") with seed 777, argmax of the
logits at each row's last real index == answer token. n=256 draws are a
superset of the n=64 draws (same rng stream), so raised-n gates remain
comparable to P7 numbers on their first 64 episodes.

Fast lane: episode tensors built once and cached on device, fixed pad
T=512 (episodes are <= 458 tokens; right-padding is exact under strict
causality — harness right-pad test), one compiled dynamic=False forward
per run, bf16 autocast (fp32=True selects the compiled-fp32 fallback,
~2-3x instead of 3.85x), device-side hit accumulation with a single host
sync per gate. Off-cuda devices run the same fixed-pad math eager fp32.

gap_hi/long_tail select the eval curriculum stage (rev_ops O17, for F4's
adaptive gate); defaults gap_hi=8/long_tail=True are the hardest stage =
the P7 behavior.

P8 task-family gates (P8_DESIGN §2.8/O3; pre_launch_obligations.md row 3;
prereg results/p8/prereg/gate_families.md): gate_u / gate_ff / gate_par on
the same fixed-pad-512 compiled template, same dtype rule (bf16 phase-wide,
--gate-fp32 fallback — gate_dtype.md pins the families to this template).
Eval pools come from the T1 generators (p7/data_tasks.py), held-out
discipline per R6. Fixed eval seeds by family, 777 + family offset
(REC keeps the P7 777+K verbatim):
  U   777 + 100 + 10K + R   (primary cell K=2 R=1 -> 898)
  FF  777 + 200 + R         (gate cell R=6 -> 983)
  PAR 777 + 300 + k         (per-k cells)
All family pools are prefix-stable in n (same rng stream), so raised or
lowered --gate-n stays episode-comparable on the shared prefix.
Gate cells (frozen): U = the R5 capacity-matched primary cell K=2, R=1,
decor_frac=0.5, split into gate_u_latest / gate_u_retain (rev_theory T4)
plus gate_u_decor = the recency-decorrelated cell (latest-probe episodes
with realized post_writes >= 1 — R2; "emit the most recent value" is wrong
on every episode of that cell). FF = R=6, the hardest trained load (D8),
logged every gate (not criterion-driving in `mix` — gate_families.md;
it IS the criterion in the family-pure FF recipes), and from vg3 also
reported split by ANSWER TYPE — gate_ff_value / gate_ff_unset, the
task_designs.md §4.2 audit key (no separate bar), computed on the same
episodes and pinned as the FF decision instrument (gate_ff_audit). The
ffcur curriculum additionally logs gate_ff_s1 — the S1-SURFACE cell
(flips_hi=1, seed band 777+900+R, own distribution, never gating and
never compared numerically to gate_ff), so "is retrieval forming?" is
read at its own 0-to-1 scale (ff_task_structure.txt PART D). PAR = the
curve at train-k: adjacent-parity-pair cells of k_hi (par_gate_ks; both
parities always present, so a parity-constant readout scores min EM = 0),
gate_par = min over them (M11's criterion restricted to the trained
range, T22).

vg3 PAR head-to-head (remedy_proposals_draft.md §3): the criterion is
UNCHANGED in both arms — same cells, same seeds, same
criterion_keys(data="par") == ("gate_par",) — and each arm adds one
logged-only instrument. The k-curriculum arm logs the in-window pair
gate_par_k3/gate_par_k4 (train.py, from the EXISTING preds_par cache and
its already-pre-registered §4.3 cells 1080/1081 — no new pool, no
gates.py cell), the earliest curriculum-working signal, readable while
{7,8}/{15,16} are still out of window. The running-parity arm logs
gate_par_run (below): a NEW pool at seed 1177 on the running train
surface, MANDATORY whenever running_frac > 0 because the arm's whole
pre-stated reading order (HIGH >= 0.9 vs LOW <= 0.6) depends on it, and
never a criterion term. Its HIGH branch is bounded by what the pool can
actually certify (§A5C.1): 12 logged keys — overall EM, 4 p-quartiles,
4 SPAN quartiles and 3 count bins — because the overall EM alone cannot
separate a whole-prefix counter from a >= 320-token trailing window.

Criterion (P8_DESIGN §2.8/O3): the stopping rule is a pre-registered
CONJUNCTION over the families present in the run's mixture — encoded in
criterion_keys() and the Criterion tracker; train.py logs the config in
every run header. All families are logged every gate regardless of which
keys drive the criterion.
"""

from __future__ import annotations

import torch

from p7.data import V, eval_episodes
from p7.data_tasks import (V31, ff_eval_episodes, par_eval_episodes,
                           par_running_eval_episodes, u_eval_episodes)

PAD_T = 512

# family eval-seed offsets over the shared base 777 (REC uses base + K)
U_SEED_OFF, FF_SEED_OFF, PAR_SEED_OFF = 100, 200, 300
# vg3 FF2: the ffcur S1-SURFACE diagnostic cell (flips_hi=1) rides its
# own seed band, deliberately far outside every committed family's range
# (REC 778-781, U 898-951, FF 980-989, PAR 1077-1141) so no pool can
# collide: 777 + 900 + R = 1683 at the R=6 gate load. Logged for ffcur
# runs, never gating, own distribution — never compared numerically
# against gate_ff.
FF_S1_SEED_OFF = 900
assert FF_S1_SEED_OFF > PAR_SEED_OFF + 64 + 12, "S1 cell seed collision"
# vg3 PAR2: the running-parity DIAGNOSTIC pool (gate_par_run). One fixed
# seed, 777 + 300 + 100 = 1177, above the PAR k-cell max (777+300+64 =
# 1141) and clear of every other committed band (REC 778-781, plain U
# <= 921, straddle 948-971, FF 980-989, FF-S1 1683). MANDATORY on every
# running_frac > 0 row (the RP critic's repair: the whole pre-stated
# reading order depends on it) and NEVER a criterion term.
PAR_RUN_SEED_OFF = 100
PAR_RUN_SEED = 777 + PAR_SEED_OFF + PAR_RUN_SEED_OFF          # 1177
_COMMITTED_SEED_BANDS = (
    (778, 781),      # REC   777 + K
    (898, 921),      # U     777 + 100 + 10K + R (plain cells)
    (948, 971),      # U     straddle cells
    (980, 989),      # FF    777 + 200 + R
    (1077, 1141),    # PAR   777 + 300 + k, k <= 64
    (1683, 1683),    # FF S1-surface diagnostic
)
assert not any(lo <= PAR_RUN_SEED <= hi
               for lo, hi in _COMMITTED_SEED_BANDS), \
    f"gate_par_run seed {PAR_RUN_SEED} collides with a committed pool"
# the running pool's split reporting (RP critic's repair: the failure
# signatures need (p, c) metadata cached with the pool)
PAR_RUN_C_BINS = ((1, 4), (5, 10), (11, 16))
# vg3 PAR verifier fix pass (§A5C.1): the SPAN quartiles. span = p -
# (first marker position) is the number of tokens a reader must integrate
# over to see every marker, and it is the axis a trailing-window shortcut
# is bounded on: a w-token window is exact exactly when w >= span. The
# running pool's own overall EM cannot separate "counts the whole prefix"
# from "counts a >= 320-token trailing window" (a w=320 counter scores
# 0.9297 on the seed-1177 pool — results/p8/bench/par_verifier_fixpass.txt
# PART B), so the span profile is logged beside it: a window reader
# declines monotonically across s1..s4, a true running counter is flat.
PAR_RUN_SPAN_QS = (0.25, 0.5, 0.75)
# frozen gate cells (gate_families.md)
U_GATE_K, U_GATE_R, U_GATE_DECOR = 2, 1, 0.5     # R5 primary cell
FF_GATE_R = 6                                    # hardest trained load (D8)


def par_gate_ks(k_hi: int) -> tuple[int, ...]:
    """Train-k curve cells for gate_par: ADJACENT-PARITY PAIRS at half
    and full trained load, {k_hi/2-1, k_hi/2, k_hi-1, k_hi} (deduped,
    floored at 0). k_hi=16 -> (7, 8, 15, 16). Both parities are always
    present (the adjacent pair at k_hi), so a parity-constant readout is
    capped at min EM = 0 and a coarse count estimate must resolve k to
    +-1 — the 120-step T2 smoke measured a constant-"even" checkpoint at
    EM 1.000 on every even cell / 0.000 on every odd cell
    (results/p8/bench/smoke_t2_mix.txt), which an all-even quartile set
    would have scored as a criterion pass (the R15/R2 shortcut class,
    caught before any PAR arm launched)."""
    return tuple(sorted({max(0, k_hi // 2 - 1), k_hi // 2,
                         max(0, k_hi - 1), k_hi}))


# ------------------------------------------------- criterion (§2.8/O3)

CRIT_BAR, CRIT_CONSEC, CRIT_CONSOLIDATE = 0.9, 2, 2000


def criterion_keys(recipe: str, data: str) -> tuple[str, ...]:
    """The pre-registered stopping conjunction per run family
    (gate_families.md as amended; task_designs.md §5). episodes/f* =
    P7 verbatim (gate_k4); mix = gate_k4 AND gate_u_latest AND
    gate_u_retain (SH-U1 fix: latest+decor are both satisfied at 1.000
    by a query-blind chain-tracking readout — "emit the last value of
    the most-repeated key" — and only the retain split kills that
    family; FF logged, not gating); par = gate_par (min over train-k
    cells); umix/ffmix = the family-pure validity conjunctions bound
    in task_designs.md §5 (trainer wiring still unlanded — argparse
    rejects them today). Unknown recipes RAISE instead of defaulting
    (PR1: a silently-wrong stopping rule is a censoring hazard). bytes
    mode has no criterion (trains to cap; train.py passes no Criterion
    there)."""
    if data == "par":
        return ("gate_par",)
    if recipe == "mix":
        return ("gate_k4", "gate_u_latest", "gate_u_retain")
    if recipe == "umix":
        return ("gate_u_latest", "gate_u_retain", "gate_u_decor")
    if recipe in ("ffmix", "ffmix90", "ffcur"):
        # vg3 FF wave (remedy_proposals_draft.md §2): ffmix90 (mixture
        # economics) and ffcur (flips_hi curriculum) are new RECIPE
        # names on the unchanged FF gate cell — same bar, same
        # criterion, same frozen pool, so their gate_ff numbers are
        # directly comparable to vg1/vg2's. The answer-type audit keys
        # (gate_ff_value / gate_ff_unset, gate_ff_audit below) are
        # logged every gate and NEVER gate: task_designs.md §4.2 makes
        # the value-vs-`<unset>` split an audit key with no separate
        # bar, and it is the S1-end decision instrument for ffcur
        # (the raw gate cannot separate first-SET generalization,
        # 0.31641, from the constant floor, 0.30859 — two episodes at
        # n=256, binomial sd ~0.029).
        return ("gate_ff",)
    if recipe in ("f1", "f2", "f3"):
        return ("gate_k4",)
    raise ValueError(f"criterion_keys: unknown recipe {recipe!r} "
                     "(fail-closed — no default stopping rule)")


class Criterion:
    """Conjunction stopping rule: every key >= bar on the same gate
    record, `need` times consecutively -> stop_at = it + consolidate.
    Single-key ("gate_k4",) reproduces the P7 rule verbatim (0.9 twice
    -> +2k consolidation). `consec` is checkpointed by train.py and
    restored across --resume-full."""

    def __init__(self, keys, bar: float = CRIT_BAR,
                 need: int = CRIT_CONSEC,
                 consolidate: int = CRIT_CONSOLIDATE, consec: int = 0):
        self.keys = tuple(keys)
        self.bar = bar
        self.need = need
        self.consolidate = consolidate
        self.consec = consec

    def update(self, it: int, rec: dict) -> int | None:
        """Feed one gate record; returns stop_at when the rule fires
        (caller latches it — later updates are then ignored by design)."""
        ok = all(rec[k] >= self.bar for k in self.keys)
        self.consec = self.consec + 1 if ok else 0
        return it + self.consolidate if self.consec >= self.need else None

    def config(self) -> dict:
        """Run-header form (logged by train.py per package T2)."""
        return {"keys": list(self.keys), "bar": self.bar,
                "consec": self.need, "consolidate": self.consolidate}


def _pad_tensors(seqs: list[list[int]], golds: list[int], device: str):
    """Fixed-pad episode tensors (x, last, gold) — the shared fast-lane
    encoding (right-padding exact under strict causality)."""
    assert max(len(s) for s in seqs) <= PAD_T, "episode exceeds gate pad"
    x = torch.zeros((len(seqs), PAD_T), dtype=torch.long)
    for j, s in enumerate(seqs):
        x[j, :len(s)] = torch.tensor(s)
    last = torch.tensor([len(s) - 1 for s in seqs])
    gold = torch.tensor(golds)
    return x.to(device), last.to(device), gold.to(device)


def _gate_tensors(K: int, n: int, seed: int, trunc: int | None,
                  gap_hi: int, long_tail: bool, device: str):
    eps = eval_episodes(seed + K, K, n, pool="heldout",
                        gap_hi=gap_hi, long_tail=long_tail)
    seqs = [V.enc(ep["ctx"] + ep["probe"]) for ep in eps]
    if trunc is not None:
        seqs = [s[-trunc:] for s in seqs]
    return _pad_tensors(seqs, [V.stoi[ep["answer"]] for ep in eps], device)


def _family_tensors(eps: list[dict], device: str):
    """Task-family episodes (T1 generators) -> fast-lane tensors. V3.1
    encoding (FF/PAR answers include P8 tokens; V3 ids are identical
    under V3.1, so U/REC content encodes as in P7)."""
    return _pad_tensors([V31.enc(ep["ctx"] + ep["probe"]) for ep in eps],
                        [V31.stoi[ep["answer"]] for ep in eps], device)


class GateRunner:
    """Per-run gate evaluator: one compiled forward + a per-(K,n,seed,
    trunc,stage) episode-tensor cache. n % batch != 0 leaves a smaller
    last chunk (one extra compile graph) — keep n a batch multiple."""

    def __init__(self, model, is_bdh: bool, device: str = "cuda",
                 fp32: bool = False, compile: bool = True):
        self.model = model
        self.device = device
        self.fp32 = fp32
        self.cuda = device.startswith("cuda")
        fn = (lambda x: model(x, need_state=False)[0]) if is_bdh \
            else (lambda x: model(x)[0])
        self.fwd = fn
        if compile and self.cuda:
            try:
                self.fwd = torch.compile(fn, dynamic=False)
            except Exception as e:   # optimization, never a gate
                print(f"gate compile failed, running eager: {e}", flush=True)
        self._cache: dict = {}

    def _batched_argmax(self, x, last, batch: int):
        """One pass over cached fixed-pad tensors: per-episode argmax at
        the answer position (device tensor, no host sync)."""
        preds = []
        for i in range(0, x.size(0), batch):
            xb, lb = x[i:i + batch], last[i:i + batch]
            if self.cuda and not self.fp32:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = self.fwd(xb)
            else:
                lg = self.fwd(xb)
            preds.append(lg[torch.arange(xb.size(0), device=self.device),
                            lb].argmax(-1))
        return torch.cat(preds)

    def _run_cached(self, key, build, batch: int):
        """Eval-mode guard + per-key tensor cache + one batched forward.
        `build()` -> (x, last, gold, *extras); returns (pred, gold,
        *extras)."""
        was_training = self.model.training
        self.model.eval()
        if key not in self._cache:
            self._cache[key] = build()
        entry = self._cache[key]
        pred = self._batched_argmax(entry[0], entry[1], batch)
        if was_training:
            self.model.train()
        return (pred,) + tuple(entry[2:])

    @torch.no_grad()
    def preds(self, K: int, n: int = 64, seed: int = 777,
              trunc: int | None = None, batch: int = 64,
              gap_hi: int = 8, long_tail: bool = True):
        """Per-episode argmax predictions at the answer position.
        Returns (pred, gold) device tensors, no host sync."""
        key = (K, n, seed, trunc, gap_hi, long_tail)
        return self._run_cached(
            key, lambda: _gate_tensors(K, n, seed, trunc, gap_hi,
                                       long_tail, self.device), batch)

    def gate(self, K: int, n: int = 64, seed: int = 777,
             trunc: int | None = None, batch: int = 64,
             gap_hi: int = 8, long_tail: bool = True) -> float:
        p, gold = self.preds(K, n, seed, trunc, batch, gap_hi, long_tail)
        return (p == gold).float().mean().item()   # the single host sync

    # ------------------------------------ P8 task-family lanes (O3)

    @torch.no_grad()
    def _u_cell(self, n: int, seed: int, batch: int, K: int, R: int,
                decor_frac: float):
        """(pred, gold, split_masks, split_counts) for the U gate cell,
        tensors cached, no host sync. Splits (T4/R2, on realized
        metadata): latest / retain / decor (latest AND post_writes>=1)."""
        def build():
            eps = u_eval_episodes(seed + U_SEED_OFF + 10 * K + R, K, R,
                                  n, decor_frac=decor_frac)
            x, last, gold = _family_tensors(eps, self.device)
            m = torch.stack([
                torch.tensor([e["probe_kind"] == "latest" for e in eps]),
                torch.tensor([e["probe_kind"] == "retain" for e in eps]),
                torch.tensor([e["probe_kind"] == "latest"
                              and e["post_writes"] >= 1 for e in eps])])
            counts = [max(int(r.sum()), 1) for r in m]
            return x, last, gold, m.to(self.device), counts
        return self._run_cached(("u", n, seed, K, R, decor_frac), build,
                                batch)

    def preds_u(self, n: int = 64, seed: int = 777, batch: int = 64,
                K: int = U_GATE_K, R: int = U_GATE_R,
                decor_frac: float = U_GATE_DECOR):
        """(pred, gold) device tensors for the U gate cell (default: the
        R5 primary cell K=2 R=1, held-out pool), no host sync."""
        return self._u_cell(n, seed, batch, K, R, decor_frac)[:2]

    def gate_u(self, n: int = 64, seed: int = 777, batch: int = 64,
               K: int = U_GATE_K, R: int = U_GATE_R,
               decor_frac: float = U_GATE_DECOR) -> dict:
        """U gate EMs: gate_u_latest / gate_u_retain (rev_theory T4)
        plus gate_u_decor = the recency-decorrelated cell (R2) as its
        own logged key. Single host sync."""
        pred, gold, masks, counts = self._u_cell(n, seed, batch, K, R,
                                                 decor_frac)
        hits = pred == gold
        sums = torch.stack([(hits & m).sum() for m in masks]).tolist()
        lat, ret, dec = (s / c for s, c in zip(sums, counts))
        return {"gate_u_latest": lat, "gate_u_retain": ret,
                "gate_u_decor": dec}

    @torch.no_grad()
    def _ff_cell(self, n: int, seed: int, batch: int, R: int):
        """(pred, gold, split_masks, split_counts) for the FF gate cell,
        tensors cached, no host sync. Splits (task_designs.md §4.2, on
        the realized answer token): value / `<unset>`. The pool, its
        draws and its rng stream are UNCHANGED — the masks are computed
        from the same episodes, so gate_ff is bit-identical to the
        pre-vg3 lane."""
        def build():
            eps = ff_eval_episodes(seed + FF_SEED_OFF + R, R, n)
            x, last, gold = _family_tensors(eps, self.device)
            m = torch.stack([
                torch.tensor([e["answer"] != "<unset>" for e in eps]),
                torch.tensor([e["answer"] == "<unset>" for e in eps])])
            counts = [max(int(r.sum()), 1) for r in m]
            return x, last, gold, m.to(self.device), counts
        return self._run_cached(("ff", n, seed, R), build, batch)

    def preds_ff(self, n: int = 64, seed: int = 777, batch: int = 64,
                 R: int = FF_GATE_R):
        """(pred, gold) for the FF gate cell (default R=6, the hardest
        trained register load — D8), no host sync."""
        return self._ff_cell(n, seed, batch, R)[:2]

    def gate_ff(self, n: int = 64, seed: int = 777, batch: int = 64,
                R: int = FF_GATE_R) -> float:
        p, gold = self.preds_ff(n, seed, batch, R)
        return (p == gold).float().mean().item()

    def gate_ff_audit(self, n: int = 64, seed: int = 777, batch: int = 64,
                      R: int = FF_GATE_R) -> dict:
        """gate_ff plus the ANSWER-TYPE AUDIT SPLIT — the pre-registered
        §4.2 audit key (value-EM vs `<unset>`-EM), logged every gate and
        never gating. This is the vg3 FF decision instrument: the raw
        gate is unreadable at the floor (a model that mastered the
        flips_hi=1 S1 law and generalizes as first-SET scores 0.31641 on
        the frozen cell against the 0.30859 constant floor — 2 episodes
        at n=256), whereas the split separates the three states the
        family can be in: constant-`<unset>` (unset-EM ~1, value-EM ~0),
        stale-blind copy circuit (value-EM high, unset-EM ~0 — retrieval
        formed, erase rule did not), and genuine competence (both high).
        gate_ff itself is unchanged (same pool, same preds, one host
        sync)."""
        pred, gold, masks, counts = self._ff_cell(n, seed, batch, R)
        hits = pred == gold
        tot = torch.stack([hits.sum()] +
                          [(hits & m).sum() for m in masks]).tolist()
        em, val, uns = (tot[0] / max(pred.numel(), 1),
                        tot[1] / counts[0], tot[2] / counts[1])
        return {"gate_ff": em, "gate_ff_value": val, "gate_ff_unset": uns}

    @torch.no_grad()
    def preds_ff_s1(self, n: int = 64, seed: int = 777, batch: int = 64,
                    R: int = FF_GATE_R):
        """(pred, gold) for the vg3 ffcur S1-SURFACE diagnostic cell —
        the same FF generator at the S1 command-depth law (flips_hi=1),
        held-out pool, on its own seed band (777 + 900 + R). Its answer
        marginal contains NO `<unset>`, so the constant readout scores
        0.000 on it and S1 mastery reads at its own 1.000 ceiling."""
        return self._run_cached(
            ("ffs1", n, seed, R),
            lambda: _family_tensors(
                ff_eval_episodes(seed + FF_S1_SEED_OFF + R, R, n,
                                 flips_hi=1), self.device), batch)

    def gate_ff_s1(self, n: int = 64, seed: int = 777, batch: int = 64,
                   R: int = FF_GATE_R) -> float:
        """LOGGED, NEVER GATING (criterion_keys never returns it): the
        ffcur curriculum's own-surface read. It is a different
        distribution from the frozen gate cell and is never compared
        numerically against gate_ff — its use is the S1-end trajectory
        key (rising vs flat), the FF-task-structure critic's repair for
        an S1-end diagnostic that the frozen cell cannot deliver."""
        p, gold = self.preds_ff_s1(n, seed, batch, R)
        return (p == gold).float().mean().item()

    @torch.no_grad()
    def preds_par(self, k: int, n: int = 64, seed: int = 777,
                  batch: int = 64, unary_ref: bool = False):
        """(pred, gold) for one PAR cell at exact marker count k."""
        return self._run_cached(
            ("par", k, n, seed, unary_ref),
            lambda: _family_tensors(
                par_eval_episodes(seed + PAR_SEED_OFF + k, k, n,
                                  unary_ref=unary_ref), self.device),
            batch)

    @torch.no_grad()
    def _par_run_cell(self, n: int, seed: int, batch: int):
        """(pred, gold, split_masks, split_counts, labels) for the vg3
        RUNNING-parity diagnostic pool. Splits come from the pool's own
        cached (p, c, span) metadata: p-QUARTILES (the
        probe-position-splitting failure signature), SPAN quartiles (the
        trailing-window signature — span = p - first marker position, the
        reach a reader must cover to see every marker) and effective-count
        BINS (the count-resolution signature). The pool encodes ctx+probe
        only — under strict causality the marker-free tail after the
        answer cannot change the logits at the answer position, so this
        reads exactly the training surface."""
        def build():
            eps = par_running_eval_episodes(seed + PAR_SEED_OFF
                                            + PAR_RUN_SEED_OFF, n)
            x, last, gold = _family_tensors(eps, self.device)
            spans = [e["p"] - e["ctx"].index("<mark>") for e in eps]
            rows, labels = [], []
            for tag, vals in (("p", [e["p"] for e in eps]),
                              ("s", spans)):
                srt = sorted(vals)
                cuts = [srt[int(q * len(srt)) - 1]
                        for q in PAR_RUN_SPAN_QS]
                lo = None
                for i, hi in enumerate(cuts + [None]):
                    rows.append(torch.tensor(
                        [(lo is None or v > lo)
                         and (hi is None or v <= hi) for v in vals]))
                    labels.append(f"{tag}{i + 1}")
                    lo = hi
            for clo, chi in PAR_RUN_C_BINS:
                rows.append(torch.tensor([clo <= e["c"] <= chi
                                          for e in eps]))
                labels.append(f"c{clo}_{chi}")
            m = torch.stack(rows)
            counts = [max(int(r.sum()), 1) for r in m]
            return x, last, gold, m.to(self.device), counts, labels
        return self._run_cached(("parrun", n, seed), build, batch)

    def preds_par_run(self, n: int = 64, seed: int = 777,
                      batch: int = 64):
        """(pred, gold) for the running-parity diagnostic pool."""
        return self._par_run_cell(n, seed, batch)[:2]

    def gate_par_run(self, n: int = 64, seed: int = 777,
                     batch: int = 64) -> dict:
        """LOGGED, NEVER GATING (criterion_keys never returns it, and a
        high gate_par_run with a low gate_par is never partial validity):
        the vg3 PAR2 running-parity surface at its own frozen seed
        (1177), with the p-quartile, SPAN-quartile and effective-count
        splits its pre-stated failure signatures need.

        What the thresholds mean, restated by the verifier fix pass
        (§A5C.1; measurements in par_verifier_fixpass.txt PART B):
        HIGH >= 0.9 certifies counting over a trailing window of ROUGHLY
        >= 320 tokens and NOTHING MORE — a w=320 window counter scores
        0.9297 on this exact pool while scoring 0.4883 pair-min at the
        frozen criterion cells, so HIGH alone is NOT evidence of a
        count-resolution ceiling and never licenses an eval-pool change
        (the k_hi 16 -> 8 redesign needs the criterion-side condition in
        §A5C.3 R3). LOW <= 0.6 = never escaped the constant saddle (the
        pool's own constant floor is 0.5273). The span profile is what
        separates the two readings: a trailing-window reader declines
        monotonically s1 -> s4, a whole-prefix counter is flat.
        Single host sync."""
        pred, gold, masks, counts, labels = self._par_run_cell(
            n, seed, batch)
        hits = pred == gold
        tot = torch.stack([hits.sum()]
                          + [(hits & m).sum() for m in masks]).tolist()
        out = {"gate_par_run": tot[0] / max(pred.numel(), 1)}
        for lab, s, c in zip(labels, tot[1:], counts):
            out[f"gate_par_run_{lab}"] = s / c
        return out

    def gate_par(self, k_hi: int, n: int = 64, seed: int = 777,
                 batch: int = 64, unary_ref: bool = False) -> dict:
        """PAR curve gate at train-k (M11/T22 restricted to the trained
        range): EM per adjacent-parity-pair cell of k_hi (par_gate_ks)
        as gate_par_k{k}, plus gate_par = min over the cells (the
        criterion quantity). Single host sync."""
        ks = par_gate_ks(k_hi)
        hitsums = []
        for k in ks:
            p, gold = self.preds_par(k, n, seed, batch, unary_ref)
            hitsums.append((p == gold).sum())
        ems = [h / n for h in torch.stack(hitsums).tolist()]
        out = {f"gate_par_k{k}": em for k, em in zip(ks, ems)}
        out["gate_par"] = min(ems)
        return out


@torch.no_grad()
def clean_gate_ref(model, K: int, n: int = 64, seed: int = 777,
                   trunc: int | None = None, batch: int = 64,
                   is_bdh: bool = False, device: str = "cuda",
                   gap_hi: int = 8, long_tail: bool = True,
                   return_preds: bool = False):
    """The P7 production gate, verbatim math (eager fp32, variable-length
    pad, per-row readout), + the O17 stage args. Reference lane for the
    equality tests and the dtype A/B — never used in training."""
    model.eval()
    eps = eval_episodes(seed + K, K, n, pool="heldout",
                        gap_hi=gap_hi, long_tail=long_tail)
    seqs = [V.enc(ep["ctx"] + ep["probe"]) for ep in eps]
    if trunc is not None:
        seqs = [s[-trunc:] for s in seqs]
    golds = [V.stoi[ep["answer"]] for ep in eps]
    preds = []
    for i in range(0, n, batch):
        chunk = seqs[i:i + batch]
        L = max(len(s) for s in chunk)
        x = torch.zeros((len(chunk), L), device=device, dtype=torch.long)
        for j, s in enumerate(chunk):
            x[j, :len(s)] = torch.tensor(s, device=device)
        logits = model(x, need_state=False)[0] if is_bdh else model(x)[0]
        for j, s in enumerate(chunk):
            preds.append(int(logits[j, len(s) - 1].argmax()))
    model.train()
    if return_preds:
        return preds, golds
    return sum(p == g for p, g in zip(preds, golds)) / n


@torch.no_grad()
def family_gate_ref(model, eps: list[dict], is_bdh: bool = False,
                    device: str = "cuda"):
    """Sequential reference lane for the P8 task families: one episode
    per forward, exact length, no padding, eager fp32 (the family
    analogue of clean_gate_ref — test_gates.py asserts the fp32 fast
    lane equals this exactly, per the gate_dtype.md lane-C precedent).
    Never used in training. Returns (preds, golds)."""
    model.eval()
    preds, golds = [], []
    for ep in eps:
        s = V31.enc(ep["ctx"] + ep["probe"])
        x = torch.tensor(s, device=device, dtype=torch.long)[None]
        logits = model(x, need_state=False)[0] if is_bdh else model(x)[0]
        preds.append(int(logits[0, len(s) - 1].argmax()))
        golds.append(V31.stoi[ep["answer"]])
    model.train()
    return preds, golds
