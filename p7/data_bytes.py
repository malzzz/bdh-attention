"""P8 byte loader for track 8Z (P8_DESIGN §3; pre-registration
results/p8/prereg/bytes_corpus.md; corpus built by p8ops/prep_corpus.py).

ByteStreamer matches p7.data.Streamer's batch contract exactly:
batch(B, T, device) -> (x, y, m); x, y int64 (B, T); m float32 (B, T);
y[b, t] = byte after x[b, t]. LM-on-everything: each window carries T+1
bytes so every target position is real and m is all-ones (train.py loss
(ce * m).sum() / m.sum() then averages plain CE — bits/byte = loss/ln 2).
Train windows: start ~ Uniform{0, ..., N-T-1}, seeded PCG64; windows may
cross 0x00 doc boundaries (the separator is visible to the model).
val_iter: sequential non-overlapping windows, window j inputs = val bytes
[jT, (j+1)T); targets tile val bytes 1..n_win*T, each scored exactly once.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

DATA_DIR = "/data/corpora/tinystories"
VOCAB_SIZE = 256


class ByteStreamer:
    def __init__(self, seed: int, data_dir: str = DATA_DIR):
        with open(os.path.join(data_dir, "meta.json")) as f:
            self.meta = json.load(f)
        assert self.meta["vocab_size"] == VOCAB_SIZE
        self.data_dir = data_dir
        self.train = np.memmap(os.path.join(data_dir, "train.bin"),
                               dtype=np.uint8, mode="r")
        assert len(self.train) == self.meta["splits"]["train"]["bytes"], \
            "train.bin size != meta (rebuild via p8ops/prep_corpus.py)"
        self.rng = np.random.default_rng(seed)
        self._val = None

    def set_stage(self, gap_hi: int, long_tail: bool) -> None:
        pass    # curriculum no-op: 8Z is no-curriculum by design (§3)

    def _starts(self, n: int, T: int, size: int) -> np.ndarray:
        # start s gives window [s, s+T+1) subset of [0, size)
        return self.rng.integers(0, size - T, size=n)

    def _windows(self, data, starts: np.ndarray, T: int, device: str):
        w = torch.from_numpy(
            data[starts[:, None] + np.arange(T + 1)].astype(np.int64))
        m = torch.ones((len(starts), T), dtype=torch.float32, device=device)
        # contiguous: train.py flattens y and m with .view(-1)
        return (w[:, :-1].contiguous().to(device),
                w[:, 1:].contiguous().to(device), m)

    def batch(self, B: int, T: int, device: str):
        return self._windows(self.train, self._starts(B, T, len(self.train)),
                             T, device)

    @property
    def val(self):
        if self._val is None:
            self._val = np.memmap(os.path.join(self.data_dir, "val.bin"),
                                  dtype=np.uint8, mode="r")
            assert len(self._val) == self.meta["splits"]["val"]["bytes"], \
                "val.bin size != meta (rebuild via p8ops/prep_corpus.py)"
        return self._val

    def val_iter(self, B: int, T: int, device: str = "cuda"):
        """Deterministic; final partial batch kept, tail fragment of
        val.bin shorter than T+1 bytes dropped."""
        n_win = (len(self.val) - 1) // T
        for i in range(0, n_win, B):
            starts = np.arange(i, min(i + B, n_win)) * T
            yield self._windows(self.val, starts, T, device)
