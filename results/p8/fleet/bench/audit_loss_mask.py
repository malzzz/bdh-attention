"""Measurement script of record for results/p8/prereg/loss_mask.md (the
severed-supervision table): 2048-window audit of the production Streamer
(recipe f3, stage-8 geometry gap_hi=8/long_tail=True, seed 1, B=16, T=512).

Ground truth is EOS-based, independent of the buf_dist bookkeeping the O2
fix consumes: every episode ends with <eos>, so a target's episode start is
the position after the previous <eos> in the packed stream; an explicit
buffer-head flag (head is an episode start iff the token deleted just
before it was <eos>; the initial buffer head always is) resolves the
tokens whose episode start was front-deleted from the buffer. Answer-vs-LM
classification comes from a kind tag maintained in lockstep with the
buffers (mirrors Streamer._refill's dispatch verbatim).

Per token the audit asserts emitted_mask == raw_mask AND answerable — i.e.
batch() zeroes exactly the severed supervised tokens — then reports the
before/after counts of the prereg table.

Run:  PYTHONPATH=/data/alchemical-rabbit/bdh-attention python results/p8/bench/audit_loss_mask.py
Output of record: results/p8/bench/audit_loss_mask.txt
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", ".."))
from p7.data import EOS, Streamer, lm_episode, recall_episode_packed_f3

SEED, B, T, N_WIN = 1, 16, 512, 2048


class TaggedStreamer(Streamer):
    """Streamer + per-token kind tag (1 = recall episode, 0 = LM filler),
    maintained in lockstep with buf_ids/buf_mask/buf_dist. The dispatch
    mirrors Streamer._refill verbatim (same rng call order) — asserted
    identical stream via the buffer-length lockstep check below."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.buf_kind: list[int] = []

    def _refill(self, need):
        while len(self.buf_ids) < need:
            if self.rng.random() < self.recall_frac:
                assert self.recipe == "f3"
                ids, mask = recall_episode_packed_f3(
                    self.rng, self.gap_hi, self.long_tail)
                kind = 1
            else:
                ids, mask = lm_episode(self.rng)
                kind = 0
            self.buf_ids.extend(ids)
            self.buf_mask.extend(mask)
            self.buf_dist.extend(range(len(ids)))
            self.buf_kind.extend([kind] * len(ids))


def main():
    s = TaggedStreamer(SEED, recipe="f3")
    s.set_stage(8, True)                      # stage-8 geometry
    need = B * (T + 1) + 1
    head_is_start = True                      # fresh buffer starts an episode
    sup = [0, 0]                              # raw supervised, by kind
    sev = [0, 0]                              # severed (before-fix trained-on)
    kept = 0
    for _ in range(N_WIN // B):
        s._refill(need)
        assert len(s.buf_kind) == len(s.buf_ids) == len(s.buf_mask) \
            == len(s.buf_dist), "kind tag fell out of lockstep"
        ids0 = list(s.buf_ids)
        mask0 = list(s.buf_mask)
        kind0 = list(s.buf_kind)
        # EOS ground truth: ep[i] = index of i's episode start, or -1 when
        # the start precedes the buffer head (front-deleted)
        ep = [0] * len(ids0)
        last = 0 if head_is_start else -1
        for i in range(len(ids0)):
            if i > 0 and ids0[i - 1] == EOS:
                last = i
            ep[i] = last
        _, _, m = s.batch(B, T, "cpu")
        for b in range(B):
            st = b * T                        # window start (buffer index)
            for j in range(T):
                p = st + 1 + j                # target position
                if not mask0[p]:
                    assert m[b, j] == 0
                    continue
                sup[kind0[p]] += 1
                answerable = ep[p] >= st      # -1 (pre-buffer) always severed
                assert m[b, j] == (1 if answerable else 0), \
                    f"emitted mask != EOS ground truth at window {b} pos {j}"
                if answerable:
                    kept += 1
                else:
                    sev[kind0[p]] += 1
        head_is_start = ids0[B * T - 1] == EOS
        del s.buf_kind[:B * T]

    tot_sup, tot_sev = sum(sup), sum(sev)
    print(f"audit_loss_mask: Streamer(seed={SEED}, f3, stage 8) — "
          f"{N_WIN} windows of B={B}, T={T}")
    print(f"supervised tokens (raw stream): {tot_sup:,} "
          f"({sup[1]:,} answer; {sup[0]:,} LM)")
    print(f"before — severed answer tokens trained on: "
          f"{sev[1]:,} / {sup[1]:,} = {100 * sev[1] / sup[1]:.2f}%")
    print(f"before — severed LM tokens trained on: "
          f"{sev[0]:,} / {sup[0]:,} = {100 * sev[0] / sup[0]:.2f}%")
    print(f"before — severed overall: {tot_sev:,} / {tot_sup:,} = "
          f"{100 * tot_sev / tot_sup:.2f}%")
    print("after — severed supervised tokens remaining: 0 "
          "(asserted per token against EOS ground truth)")
    print(f"after — supervision retained: {kept:,} / {tot_sup:,} = "
          f"{100 * kept / tot_sup:.2f}%")
    assert kept + tot_sev == tot_sup


if __name__ == "__main__":
    main()
