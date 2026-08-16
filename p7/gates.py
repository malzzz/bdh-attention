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
"""

from __future__ import annotations

import torch

from p7.data import V, eval_episodes

PAD_T = 512


def _gate_tensors(K: int, n: int, seed: int, trunc: int | None,
                  gap_hi: int, long_tail: bool, device: str):
    eps = eval_episodes(seed + K, K, n, pool="heldout",
                        gap_hi=gap_hi, long_tail=long_tail)
    seqs = [V.enc(ep["ctx"] + ep["probe"]) for ep in eps]
    if trunc is not None:
        seqs = [s[-trunc:] for s in seqs]
    assert max(len(s) for s in seqs) <= PAD_T, "episode exceeds gate pad"
    x = torch.zeros((n, PAD_T), dtype=torch.long)
    for j, s in enumerate(seqs):
        x[j, :len(s)] = torch.tensor(s)
    last = torch.tensor([len(s) - 1 for s in seqs])
    gold = torch.tensor([V.stoi[ep["answer"]] for ep in eps])
    return x.to(device), last.to(device), gold.to(device)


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

    @torch.no_grad()
    def preds(self, K: int, n: int = 64, seed: int = 777,
              trunc: int | None = None, batch: int = 64,
              gap_hi: int = 8, long_tail: bool = True):
        """Per-episode argmax predictions at the answer position.
        Returns (pred, gold) device tensors, no host sync."""
        was_training = self.model.training
        self.model.eval()
        key = (K, n, seed, trunc, gap_hi, long_tail)
        if key not in self._cache:
            self._cache[key] = _gate_tensors(K, n, seed, trunc, gap_hi,
                                             long_tail, self.device)
        x, last, gold = self._cache[key]
        preds = []
        for i in range(0, n, batch):
            xb, lb = x[i:i + batch], last[i:i + batch]
            if self.cuda and not self.fp32:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = self.fwd(xb)
            else:
                lg = self.fwd(xb)
            preds.append(lg[torch.arange(xb.size(0), device=self.device),
                            lb].argmax(-1))
        if was_training:
            self.model.train()
        return torch.cat(preds), gold

    def gate(self, K: int, n: int = 64, seed: int = 777,
             trunc: int | None = None, batch: int = 64,
             gap_hi: int = 8, long_tail: bool = True) -> float:
        p, gold = self.preds(K, n, seed, trunc, batch, gap_hi, long_tail)
        return (p == gold).float().mean().item()   # the single host sync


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
