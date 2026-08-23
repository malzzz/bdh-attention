"""P10 — provenance-carrying replay of the frozen mix stream.

ProvMixedStreamer subclasses MixedStreamer WITHOUT changing the stream:
episode builders (p7.data.make_episode, data_tasks make_u_episode /
make_ff_episode / lm_episode) are wrapped per-draw to capture the
structured episodes (rng consumption and rendering untouched), and
position-level provenance rides the packed buffer (draw index + row
offset) alongside row-level provenance on the aligned lane.

Byte-identity guard: p10/test_prov_stream.py asserts (x, y, m) are
exactly the vanilla MixedStreamer's for matched seeds, and that every
supervised position carries a consistent provenance label (answer token
== the captured episode's answer). NOTHING downstream may trust this
streamer until that test passes.

Position semantics (packed lane): for window row b, position j, the
supervised token y[b, j] sits at buffer index b*T + j + 1; its
provenance is windows[b][0][j + 1], windows[b][1][j + 1] (draw index,
offset within the drawn row). Aligned lane: one provenance record per
row, in row order.
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import p7.data as D                                          # noqa: E402
import p7.data_tasks as DT                                  # noqa: E402
from n2.data import FILLER                                  # noqa: E402
from p7.data import V, Streamer, _tok                       # noqa: E402
from p7.data_tasks import MixedStreamer, _aligned_batch      # noqa: E402


class ProvMixedStreamer(MixedStreamer):
    """Byte-identical MixedStreamer + per-draw/per-position provenance."""

    def __init__(self, seed: int, straddle_frac: float = 0.15,
                 mixture: str = "mix", u_cell=None, u_multiprobe=False):
        super().__init__(seed, straddle_frac, mixture, u_cell, u_multiprobe)
        assert self.trunc is None, "provenance replay requires trunc=None"
        self.draws: list[dict] = []      # one record per draw
        self.buf_draw: list[int] = []    # per packed-buffer position
        self.buf_off: list[int] = []
        self._queue_prov: list[dict] = []  # parallel to align_queue

    # ------------------------------------------------------------- draw

    def _draw_episode(self):
        cap: dict = {}
        o_me, o_mu = D.make_episode, DT.make_u_episode
        o_mf, o_lm = DT.make_ff_episode, DT.lm_episode

        def w_me(rng, K, pool="train", **kw):
            ep = o_me(rng, K, pool=pool, **kw)
            cap.update(kind="rec", ep=ep)
            return ep

        def w_mu(rng, K=2, R=1, **kw):
            ep = o_mu(rng, K, R, **kw)
            cap.update(kind="u", ep=ep)
            return ep

        def w_mf(rng, R=3, **kw):
            ep = o_mf(rng, R, **kw)
            cap.update(kind="ff", ep=ep)
            return ep

        def w_lm(rng):
            # exact replica of p7.data.lm_episode's rng sequence,
            # capturing the filler sentences as a side effect
            n = rng.randint(4, 16)
            sents, toks = [], []
            for _ in range(n):
                s = rng.choice(FILLER)
                sents.append(s)
                toks.extend(_tok(s))
            toks.append("<eos>")
            ids = V.enc(toks)
            mask = [1] * (len(ids) - 1) + [0]
            cap.update(kind="lm", sents=sents)
            return ids, mask

        D.make_episode, DT.make_u_episode = w_me, w_mu
        DT.make_ff_episode, DT.lm_episode = w_mf, w_lm
        try:
            out = super()._draw_episode()
        finally:
            D.make_episode, DT.make_u_episode = o_me, o_mu
            DT.make_ff_episode, DT.lm_episode = o_mf, o_lm

        rec = dict(cap) if cap else {"kind": "?"}
        self.draws.append(rec)
        if out is None:                       # aligned lane (U / FF)
            self._queue_prov.append(rec)
        else:
            d = len(self.draws) - 1
            self.buf_draw.extend([d] * len(out[0]))
            self.buf_off.extend(range(len(out[0])))
        return out

    # ------------------------------------------------------------ batch

    def batch(self, B: int, T: int, device: str):
        """Returns ((x, y, m), prov). prov = {"lane", "rows"|"windows"}."""
        if len(self.align_queue) >= B:
            rows = self.align_queue[:B]
            prov_rows = self._queue_prov[:B]
            del self.align_queue[:B]
            del self._queue_prov[:B]
            return _aligned_batch(rows, T, device), \
                {"lane": "aligned", "rows": prov_rows}
        # packed lane: refill FIRST (the same need Streamer.batch uses —
        # idempotent, so the vanilla path's own refill then draws
        # nothing), slice provenance with the same window arithmetic,
        # then let the vanilla path build (x, y, m).
        self._refill(B * (T + 1) + 1)
        windows = []
        for b in range(B):
            s = b * T
            windows.append((self.buf_draw[s:s + T + 1],
                            self.buf_off[s:s + T + 1]))
        out = Streamer.batch(self, B, T, device)
        del self.buf_draw[:B * T]
        del self.buf_off[:B * T]
        return out, {"lane": "packed", "windows": windows}
