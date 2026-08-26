"""BDH-style Hebbian memory + baselines for the KV-cache experiment.

Ported and adapted from /data/alchemical-rabbit/bdh-poc/bdh_memory/hebbian.py (see that
repo for provenance and the adversarial history). Changes here:

- reads use a cached key matrix (the stream can hold thousands of distinct
  tokens; stacking rows per read is no longer affordable);
- damping is applied lazily with per-row timestamps, so writes stay O(1).
  NOTE: uniform damping cancels exactly under row normalization — damping
  arms must run with normalize_rows=False to make recency counts;
- corruption controls (shuffled pairing, random keys) as explicit methods;
- NgramDict, the model-free "boring baseline": exact n-gram -> next-token
  table over the evicted stream (bdh-poc ADVERSARIAL2 §5: whenever the
  query is a token-level prefix of stored text, a dict like this scores
  1.000 and the Hebbian memory must be compared against it).
"""

from __future__ import annotations

import math
import pickle

import torch
import torch.nn.functional as F


class HebbianMemory:
    """Fast-weight associative state: token id -> accumulated key vector."""

    def __init__(
        self,
        hidden_size: int,
        n_neurons: int = 8192,
        damping: float = 1.0,
        seed: int = 0,
        device: torch.device | str = "cpu",
    ):
        assert 0.0 < damping <= 1.0
        self.hidden_size = hidden_size
        self.n_neurons = n_neurons
        self.damping = damping
        self.device = torch.device(device)
        g = torch.Generator().manual_seed(seed)
        self.proj = (
            torch.randn(n_neurons, hidden_size, generator=g)
            / math.sqrt(hidden_size)
        ).to(self.device)
        self.reset()

    def reset(self) -> None:
        self.syn: dict[int, torch.Tensor] = {}
        self.syn_counts: dict[int, int] = {}
        self._row_step: dict[int, int] = {}
        self._step = 0
        self._mat_cache: tuple[bool, torch.Tensor, torch.Tensor] | None = None

    # -- encoding -------------------------------------------------------------
    def encode(self, hidden: torch.Tensor) -> torch.Tensor:
        """(..., D) hidden -> (..., K) unit-normalized sparse positive keys."""
        h = hidden.to(torch.float32).to(self.device)
        h = F.relu(h @ self.proj.t())
        return F.normalize(h, dim=-1)

    # -- writes ----------------------------------------------------------------
    @torch.no_grad()
    def _damp_to_now(self, token_id: int) -> None:
        if self.damping == 1.0:
            return
        lag = self._step - self._row_step[token_id]
        if lag > 0:
            self.syn[token_id].mul_(self.damping ** lag)
            self._row_step[token_id] = self._step

    @torch.no_grad()
    def write_one(self, key: torch.Tensor, token_id: int) -> None:
        self._step += 1
        self._mat_cache = None
        if token_id in self.syn:
            self._damp_to_now(token_id)
            self.syn[token_id].add_(key)
            self.syn_counts[token_id] += 1
        else:
            self.syn[token_id] = key.clone()
            self.syn_counts[token_id] = 1
            self._row_step[token_id] = self._step

    @torch.no_grad()
    def write_batch(self, keys: torch.Tensor, token_ids: list[int]) -> None:
        for i, tid in enumerate(token_ids):
            self.write_one(keys[i], tid)

    # -- corruption controls ----------------------------------------------------
    @torch.no_grad()
    def corrupt_shuffle(self, seed: int = 0) -> None:
        """Keep keys and tokens, destroy the pairing (negative control)."""
        g = torch.Generator().manual_seed(seed)
        ids = list(self.syn.keys())
        rows = [self.syn[i] for i in ids]
        perm = torch.randperm(len(ids), generator=g).tolist()
        self.syn = {ids[j]: rows[perm[j]] for j in range(len(ids))}
        self._mat_cache = None

    @torch.no_grad()
    def corrupt_random_keys(self, seed: int = 0) -> None:
        """Replace keys with random unit vectors (negative control)."""
        g = torch.Generator().manual_seed(seed)
        for tid in list(self.syn.keys()):
            v = torch.randn(self.n_neurons, generator=g)
            self.syn[tid] = F.normalize(v, dim=-1).to(self.device)
        self._mat_cache = None

    # -- reads --------------------------------------------------------------------
    def _matrix(self, normalize_rows: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if self._mat_cache is not None and self._mat_cache[0] == normalize_rows:
            return self._mat_cache[1], self._mat_cache[2]
        ids = list(self.syn.keys())
        mat = torch.stack([self.syn[i] for i in ids])
        if not normalize_rows and self.damping != 1.0:
            lags = torch.tensor(
                [self._step - self._row_step[i] for i in ids],
                dtype=torch.float32, device=self.device)
            mat = mat * (self.damping ** lags).unsqueeze(1)
        if normalize_rows:
            mat = F.normalize(mat, dim=-1)
        ids_t = torch.tensor(ids, dtype=torch.long, device=self.device)
        self._mat_cache = (normalize_rows, ids_t, mat)
        return ids_t, mat

    @torch.no_grad()
    def read(self, hidden: torch.Tensor, normalize_rows: bool = True,
             center: bool = True):
        """(D,) query hidden -> (token_ids, scores)."""
        if not self.syn:
            return (torch.zeros(0, dtype=torch.long),
                    torch.zeros(0, dtype=torch.float32))
        ids_t, mat = self._matrix(normalize_rows)
        q = self.encode(hidden)
        scores = mat @ q
        if center:
            scores = scores - scores.mean()
        return ids_t, scores

    def size_bytes(self) -> int:
        """Rows in float32 + a crude index overhead."""
        return len(self.syn) * self.n_neurons * 4 + len(self.syn) * 16

    def n_entries(self) -> int:
        return len(self.syn)


class NgramDict:
    """Model-free n-gram -> next-token table over the evicted stream."""

    def __init__(self, max_n: int = 8):
        self.max_n = max_n
        self.table: dict[tuple[int, ...], dict[int, int]] = {}

    def build(self, stream_ids: list[int]) -> None:
        self.table = {}
        for t in range(len(stream_ids) - 1):
            nxt = stream_ids[t + 1]
            for n in range(1, self.max_n + 1):
                if t + 1 < n:
                    break
                gram = tuple(stream_ids[t + 1 - n: t + 1])
                self.table.setdefault(gram, {})
                self.table[gram][nxt] = self.table[gram].get(nxt, 0) + 1

    def read_tail(self, tail_ids: list[int]):
        """Longest matching n-gram wins; scores are normalized counts."""
        for n in range(min(self.max_n, len(tail_ids)), 0, -1):
            gram = tuple(tail_ids[-n:])
            counts = self.table.get(gram)
            if counts:
                total = sum(counts.values())
                ids = torch.tensor(list(counts.keys()), dtype=torch.long)
                scores = torch.tensor([c / total for c in counts.values()],
                                      dtype=torch.float32)
                return ids, scores
        return (torch.zeros(0, dtype=torch.long),
                torch.zeros(0, dtype=torch.float32))

    def read_window(self, ids_window: list[int], lookback: int = 24):
        """Scan the recent window for the longest stored n-gram ending at
        ANY position in it (newest end wins ties). The dict baseline gets
        this stronger read because the model's own generated tokens pollute
        the strict suffix before the dict could ever fire."""
        best = None
        lo = max(0, len(ids_window) - lookback)
        for end in range(len(ids_window), lo, -1):
            for n in range(min(self.max_n, end), 0, -1):
                gram = tuple(ids_window[end - n:end])
                counts = self.table.get(gram)
                if counts:
                    if best is None or n > best[0]:
                        best = (n, end, counts)
                    break
        if best is None:
            return (torch.zeros(0, dtype=torch.long),
                    torch.zeros(0, dtype=torch.float32))
        _, _, counts = best
        total = sum(counts.values())
        ids = torch.tensor(list(counts.keys()), dtype=torch.long)
        scores = torch.tensor([c / total for c in counts.values()],
                              dtype=torch.float32)
        return ids, scores

    def size_bytes(self) -> int:
        return len(pickle.dumps(self.table))

    def n_entries(self) -> int:
        return len(self.table)
