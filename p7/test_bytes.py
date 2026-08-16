"""8Z byte-loader validation (repo method: instrument validation before
interpretation). Contract under test: p7/data_bytes.py against the
Streamer interface train.py consumes; prereg results/p8/prereg/bytes_corpus.md.
Synthetic-fixture tests run anywhere; real-corpus tests skip if the corpus
is absent."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from p7.data_bytes import DATA_DIR, VOCAB_SIZE, ByteStreamer


def make_fixture(dirpath, n_train=10007, n_val=4003, doc_len=97):
    rng = np.random.default_rng(1234)
    splits = {}
    for name, n in (("train", n_train), ("val", n_val)):
        arr = rng.integers(1, 256, size=n).astype(np.uint8)
        arr[doc_len::doc_len] = 0
        arr.tofile(os.path.join(dirpath, f"{name}.bin"))
        splits[name] = {"bytes": n, "n_delim": int((arr == 0).sum())}
    with open(os.path.join(dirpath, "meta.json"), "w") as f:
        json.dump({"vocab_size": VOCAB_SIZE, "splits": splits}, f)
    return dirpath


def test_determinism(d):
    a, b = ByteStreamer(7, d), ByteStreamer(7, d)
    for _ in range(5):
        xa, ya, ma = a.batch(4, 64, "cpu")
        xb, yb, mb = b.batch(4, 64, "cpu")
        assert torch.equal(xa, xb) and torch.equal(ya, yb) \
            and torch.equal(ma, mb)
    x2, _, _ = a.batch(4, 64, "cpu")
    assert not torch.equal(xa, x2), "rng did not advance"
    xc, _, _ = ByteStreamer(8, d).batch(4, 64, "cpu")
    assert not torch.equal(xb, xc), "seed has no effect"
    print("determinism OK (same seed identical, rng advances, seeds differ)")


def test_bounds(d):
    s = ByteStreamer(0, d)
    N = len(s.train)
    for T in (64, 512):
        st = np.concatenate([s._starts(2000, T, N) for _ in range(5)])
        assert st.min() >= 0 and st.max() + T + 1 <= N, f"bounds T={T}"
        assert st.min() < 0.1 * (N - T), f"low starts unsampled T={T}"
        assert st.max() > 0.9 * (N - T), f"high starts unsampled T={T}"
    assert (s._starts(100, N - 1, N) == 0).all()   # single legal start
    # extreme starts index cleanly through the memmap window gather
    x, y, _ = s._windows(s.train, np.array([0, N - 65]), 64, "cpu")
    assert int(x[0, 0]) == int(s.train[0]) and int(y[1, -1]) == int(s.train[N - 1])
    print(f"bounds OK (window [s, s+T+1) subset of [0, {N}))")


def test_val_windows(d):
    s = ByteStreamer(0, d)
    B, T = 3, 64
    val = np.asarray(s.val, dtype=np.int64)
    n_win = (len(val) - 1) // T
    seen = 0
    for x, y, m in s.val_iter(B, T, "cpu"):
        for j in range(x.shape[0]):
            lo = (seen + j) * T
            assert np.array_equal(x[j].numpy(), val[lo:lo + T])
            assert np.array_equal(y[j].numpy(), val[lo + 1:lo + T + 1])
        assert m.shape == (x.shape[0], T) and bool((m == 1).all())
        seen += x.shape[0]
    assert seen == n_win, "window count mismatch"
    # disjoint inputs tiling the prefix; targets score bytes 1..n_win*T once
    xs = torch.cat([x for x, _, _ in s.val_iter(B, T, "cpu")])
    assert np.array_equal(xs.flatten().numpy(), val[:n_win * T])
    xs2 = torch.cat([x for x, _, _ in s.val_iter(B, T, "cpu")])
    assert torch.equal(xs, xs2), "val_iter not deterministic"
    print(f"val windows OK ({n_win} disjoint non-overlapping, "
          f"tail fragment {len(val) - (n_win * T + 1)}B dropped)")


def test_streamer_contract(d):
    from p7.data import Streamer
    B, T = 4, 128
    xr, yr, mr = Streamer(1).batch(B, T, "cpu")
    xb, yb, mb = ByteStreamer(1, d).batch(B, T, "cpu")
    assert xb.shape == xr.shape and yb.shape == yr.shape \
        and mb.shape == mr.shape
    assert xb.dtype == xr.dtype and yb.dtype == yr.dtype \
        and mb.dtype == mr.dtype
    assert torch.equal(yb[:, :-1], xb[:, 1:]), "y is not x shifted by one"
    assert bool((mb == 1).all()), "LM-on-everything mask must be all-ones"
    assert int(xb.max()) < VOCAB_SIZE and int(xb.min()) >= 0
    assert hasattr(ByteStreamer(1, d), "set_stage")  # train.py f3 calls it
    # train.py's masked loss == plain mean CE under the all-ones mask
    lg = torch.randn(B, T, VOCAB_SIZE)
    ce = torch.nn.functional.cross_entropy(
        lg.view(-1, VOCAB_SIZE), yb.view(-1), reduction="none")
    masked = (ce * mb.view(-1)).sum() / mb.sum().clamp_min(1)
    assert torch.allclose(masked, ce.mean(), rtol=1e-4)
    print("streamer contract OK (shapes/dtypes/shift/mask match p7.data)")


def test_real_corpus():
    if not os.path.exists(os.path.join(DATA_DIR, "meta.json")):
        print(f"SKIP real-corpus checks ({DATA_DIR} not built)")
        return
    s = ByteStreamer(0)
    meta = s.meta["splits"]
    assert int(np.count_nonzero(np.asarray(s.val) == 0)) \
        == meta["val"]["n_delim"], "val 0x00 count != meta"
    dens = meta["train"]["n_delim"] / meta["train"]["bytes"]
    xs = torch.cat([s.batch(32, 512, "cpu")[0] for _ in range(20)])
    got = float((xs == 0).float().mean())
    assert 0.5 * dens < got < 2.0 * dens, f"0x00 density {got:.2e} vs {dens:.2e}"
    n_cross = int((xs == 0).any(dim=1).sum())
    assert n_cross > 0, "no sampled window crossed a doc boundary"
    print(f"real corpus OK (0x00 density {got:.2e} ~ meta {dens:.2e}; "
          f"{n_cross}/{len(xs)} windows cross a doc boundary)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        d = make_fixture(td)
        test_determinism(d)
        test_bounds(d)
        test_val_windows(d)
        test_streamer_contract(d)
    test_real_corpus()
    print("ALL BYTES TESTS PASS")
