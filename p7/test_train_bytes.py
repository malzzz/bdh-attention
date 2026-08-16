"""8Z trainer-wiring validation (instrument validation before
interpretation). Contract under test: p7/train.py --data bytes against
results/p8/prereg/8z_configs.md + bytes_corpus.md — vocab 256, gates
skipped, val_bpb/ICL records, final_val full sweep, full-resume covering
the ByteStreamer PCG64 state, and an independent recomputation of the
logged val numbers from the saved checkpoint. CPU + fixture corpus;
episodes-mode invariance is covered by p7/test_harness.py."""
import json, math, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F

from p7.data_bytes import ByteStreamer
from p7.test_bytes import make_fixture

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, PYTHONPATH=ROOT, OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1")


def run_trainer(extra, out, expect_fail=False):
    base = [sys.executable, os.path.join(ROOT, "p7", "train.py"),
            "--data", "bytes", "--batch", "2", "--block", "512",
            "--gate-every", "3", "--val-batch", "4", "--val-windows", "8",
            "--device", "cpu", "--no-compile", "--outdir", out]
    r = subprocess.run(base + extra, env=ENV, capture_output=True, text=True)
    if expect_fail:
        assert r.returncode != 0, "expected failure:\n" + r.stdout
    else:
        assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout + r.stderr


def read_log(out, tag):
    fs = [f for f in os.listdir(out) if f.startswith(tag + ".")
          and f.endswith(".jsonl")]
    assert len(fs) == 1, fs
    rows = [json.loads(ln) for ln in open(os.path.join(out, fs[0]))]
    return rows[0], [r for r in rows[1:] if "final_val" not in r], \
        [r for r in rows[1:] if "final_val" in r]


def ref_val(model, d, is_bdh, T=512):
    """Independent eager-fp32 recomputation of bytes_corpus.md §3-4."""
    val = np.fromfile(os.path.join(d, "val.bin"),
                      dtype=np.uint8).astype(np.int64)
    n_win = (len(val) - 1) // T
    tot = e = lt = 0.0
    model.eval()
    with torch.no_grad():
        for j in range(n_win):
            x = torch.from_numpy(val[j * T:(j + 1) * T]).unsqueeze(0)
            y = torch.from_numpy(val[j * T + 1:(j + 1) * T + 1])
            lg = model(x, need_state=False)[0] if is_bdh else model(x)[0]
            ce = F.cross_entropy(lg.view(-1, lg.size(-1)), y,
                                 reduction="none")
            tot += float(ce.sum())
            e += float(ce[40:104].sum())
            lt += float(ce[448:512].sum())
    return (tot / (n_win * T) / math.log(2), (lt - e) / (n_win * 64), n_win)


def test_bytes_e2e(d, out):
    o = run_trainer(["--model", "bdh", "--mult", "4", "--nh", "4",
                     "--n-embd", "64", "--n-layer-bdh", "2", "--cap", "6",
                     "--seed", "3", "--tag", "bz", "--bytes-dir", d], out)
    hdr, recs, fin = read_log(out, "bz")
    assert hdr["vocab"] == 256 and hdr["args"]["data"] == "bytes"
    assert [r["it"] for r in recs] == [0, 3, 5]
    for r in recs:
        assert "val_bpb" in r and "icl" in r and "gate_k1" not in r
        assert math.isfinite(r["val_bpb"]) and math.isfinite(r["icl"])
    assert 5 < recs[0]["val_bpb"] < 11, "init bpb far from ~log2(256)"
    assert "criterion met" not in o and "done tag=bz it=6" in o
    assert len(fin) == 1 and "it" not in fin[0], \
        "final_val must not carry 'it' (merge_jsonl dedup key)"
    # independent recompute from the saved checkpoint
    from p7.modeling import BDH, BDHConfig
    ck = torch.load(os.path.join(out, "ckpt_bz.pt"), map_location="cpu",
                    weights_only=False)
    m = BDH(BDHConfig(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    bpb, icl, n_win = ref_val(m, d, is_bdh=True)
    assert fin[0]["n_win"] == n_win
    assert abs(fin[0]["val_bpb"] - bpb) < 1e-3, (fin[0]["val_bpb"], bpb)
    assert abs(fin[0]["icl"] - icl) < 1e-3, (fin[0]["icl"], icl)
    print(f"bytes e2e OK (bdh: init {recs[0]['val_bpb']:.2f} bpb; final_val "
          f"{fin[0]['val_bpb']:.4f}/{fin[0]['icl']:+.4f} == ref "
          f"{bpb:.4f}/{icl:+.4f} over {n_win} windows)")
    run_trainer(["--model", "gptrope", "--n-layer-gpt", "2",
                 "--n-embd", "64", "--cap", "4", "--seed", "3",
                 "--tag", "gz", "--bytes-dir", d], out)
    hdr, recs, fin = read_log(out, "gz")
    assert hdr["vocab"] == 256 and len(fin) == 1
    assert all(math.isfinite(r["val_bpb"]) for r in recs)
    print("bytes e2e OK (gptrope: vocab 256, val records, final_val)")


def test_np_state_roundtrip(d):
    a = ByteStreamer(9, d)
    a.batch(4, 64, "cpu")
    b = ByteStreamer(0, d)
    b.rng.bit_generator.state = a.rng.bit_generator.state
    for _ in range(3):
        xa, ya, _ = a.batch(4, 64, "cpu")
        xb, yb, _ = b.batch(4, 64, "cpu")
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
    print("np PCG64 state roundtrip OK (restored stream == original)")


def test_full_resume_bytes(d, out):
    common = ["--model", "bdh", "--mult", "4", "--nh", "4", "--n-embd",
              "64", "--n-layer-bdh", "2", "--cap", "10", "--ckpt-every",
              "5", "--seed", "5", "--bytes-dir", d]
    run_trainer(common + ["--tag", "rbA"], out)
    full = os.path.join(out, "full_rbA.pt")
    run_trainer(common + ["--tag", "rbB", "--resume-full", full], out)
    a = torch.load(os.path.join(out, "ckpt_rbA.pt"), map_location="cpu",
                   weights_only=False)
    b = torch.load(os.path.join(out, "ckpt_rbB.pt"), map_location="cpu",
                   weights_only=False)
    f5 = torch.load(full, map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 10 and f5["it"] == 5
    assert "np_state" in f5["stream"], "bytes full ckpt missing PCG64 state"
    dmax = max((a["model"][k].float() - b["model"][k].float())
               .abs().max().item() for k in a["model"])
    dmov = max((a["model"][k].float() - f5["model"][k].float())
               .abs().max().item() for k in a["model"])
    assert dmov > 1e-6, "vacuous: no training after the full save"
    assert dmax <= 1e-6, "bytes resume diverged from uninterrupted run"
    # episodes-mode resume of a bytes checkpoint must trip the cfg assert
    r = subprocess.run([sys.executable, os.path.join(ROOT, "p7", "train.py"),
                        "--model", "bdh", "--mult", "4", "--nh", "4",
                        "--n-embd", "64", "--n-layer-bdh", "2", "--cap",
                        "10", "--seed", "5", "--batch", "2", "--block",
                        "512", "--device", "cpu", "--no-compile", "--tag",
                        "rbC", "--outdir", out, "--resume-full", full],
                       env=ENV, capture_output=True, text=True)
    o = r.stdout + r.stderr
    assert r.returncode != 0 and "mismatch" in o and "args.data" in o, o
    print(f"bytes full resume OK (param diff {dmax:.1e} after moving "
          f"{dmov:.1e}; episodes-mode resume of bytes ckpt refused)")


def test_data_mode_assert(d, out):
    o = run_trainer(["--model", "bdh", "--mult", "4", "--tag", "blk",
                     "--cap", "2", "--bytes-dir", d, "--block", "256"],
                    out, expect_fail=True)
    assert "512" in o, "block<512 must be rejected in bytes mode"
    print("bytes --block guard OK (ICL bins need T >= 512)")
    o = run_trainer(["--model", "bdh", "--mult", "4", "--tag", "tr",
                     "--cap", "2", "--bytes-dir", d, "--trunc", "128"],
                    out, expect_fail=True)
    assert "--trunc" in o and "inert" in o, \
        "--trunc must be refused in bytes mode (silently no-op arm flag)"
    print("bytes --trunc guard OK (inert arm flag refused)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        d = make_fixture(td)
        out = tempfile.mkdtemp(prefix="p8_bytes_train_")
        test_np_state_roundtrip(d)
        test_data_mode_assert(d, out)
        test_bytes_e2e(d, out)
        test_full_resume_bytes(d, out)
    print("ALL TRAIN-BYTES TESTS PASS")
