"""p8ops validation, CPU-side (run before any pod is provisioned).
Usage: python p8ops/test_p8ops.py          # CPU tests
       python p8ops/test_p8ops.py gpu     # + bootstrap lane asserts (needs
                                          # torch+GPU: run under .gpu.lock)
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from p8ops.manifest_gen import load_spec, lpt_assign, modn_loads
from p8ops.merge_jsonl import merge

SPEC = os.path.join(HERE, "example_spec.json")


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def test_manifest():
    tmp = tempfile.mkdtemp(prefix="p8ops_")
    m1, m2 = os.path.join(tmp, "a.jsonl"), os.path.join(tmp, "b.jsonl")
    for out in (m1, m2):
        r = run([sys.executable, os.path.join(HERE, "manifest_gen.py"), SPEC,
                 "--workers", "4", "--out", out])
        assert r.returncode == 0, r.stderr
    b1, b2 = open(m1, "rb").read(), open(m2, "rb").read()
    assert b1 == b2, "manifest not deterministic"
    lines = [json.loads(l) for l in open(m1)]
    hdr, rows = lines[0], lines[1:]
    assert hdr["spec_sha256"] == hashlib.sha256(open(SPEC, "rb").read()).hexdigest()
    runs, _ = load_spec(SPEC)
    assert len(rows) == len(runs) == hdr["n_runs"]
    assert {r["tag"] for r in rows} == {r["tag"] for r in runs}
    assert all(0 <= r["worker"] < 4 for r in rows)
    assert [r["worker"] for r in rows] == sorted(r["worker"] for r in rows), \
        "rows not grouped by worker"
    _, _, loads = lpt_assign(runs, 4)
    mloads = modn_loads(runs, 4)
    total = sum(float(r["est_minutes"]) for r in runs)
    assert max(loads) <= max(mloads), "LPT worse than idx%N"
    assert max(loads) < 1.2 * total / 4, "LPT makespan far from ideal"
    assert hdr["lpt_makespan_min"] == round(max(loads), 2)
    r = run([sys.executable, os.path.join(HERE, "manifest_gen.py"), SPEC,
             "--workers", "4", "--simulate"])
    assert r.returncode == 0 and "LPT" in r.stdout and "idx%N" in r.stdout
    print(f"manifest OK: deterministic; LPT {max(loads):.0f} vs idx%N "
          f"{max(mloads):.0f} min (ideal {total / 4:.0f})")
    # mixed-lane guard
    spec2 = os.path.join(tmp, "mixed.json")
    runs2 = [dict(runs[0]), dict(runs[1])]
    runs2[1]["lane"] = "sm_120"
    json.dump(runs2, open(spec2, "w"))
    r = run([sys.executable, os.path.join(HERE, "manifest_gen.py"), spec2,
             "--workers", "2", "--out", os.path.join(tmp, "m.jsonl")])
    assert r.returncode != 0 and "mixes lanes" in r.stderr
    r = run([sys.executable, os.path.join(HERE, "manifest_gen.py"), spec2,
             "--workers", "2", "--lane", "sm_89",
             "--out", os.path.join(tmp, "m89.jsonl")])
    assert r.returncode == 0
    rows89 = [json.loads(l) for l in open(os.path.join(tmp, "m89.jsonl"))][1:]
    assert len(rows89) == 1 and rows89[0]["lane"] == "sm_89"
    print("manifest OK: mixed-lane spec refused without --lane, filtered with")
    shutil.rmtree(tmp)


def test_worker():
    tmp = tempfile.mkdtemp(prefix="p8ops_")
    mpath = os.path.join(tmp, "m.jsonl")
    r = run([sys.executable, os.path.join(HERE, "manifest_gen.py"), SPEC,
             "--workers", "3", "--out", mpath])
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in open(mpath)][1:]
    mine = [r["tag"] for r in rows if r["worker"] == 1]
    theirs = [r["tag"] for r in rows if r["worker"] != 1]
    r = run(["bash", os.path.join(HERE, "worker.sh"), mpath, "1", "--dry-run",
             "--cache-root", os.path.join(tmp, "cache")])
    assert r.returncode == 0, r.stderr
    for t in mine:
        assert f"tag={t} " in r.stdout, f"own row {t} missing from dry-run"
    for t in theirs:
        assert f"tag={t} " not in r.stdout, f"foreign row {t} in dry-run"
    order = [t for t in [l.split("tag=")[1].split()[0]
                         for l in r.stdout.splitlines() if "idx=" in l]]
    assert order == mine, "dry-run order != manifest row order"
    assert "TORCHINDUCTOR_CACHE_DIR=" in r.stdout
    assert "TRITON_CACHE_DIR=" in r.stdout
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in r.stdout
    assert "bootstrap.py --lane sm_89" in r.stdout
    print(f"worker OK: dry-run executes only its {len(mine)}/{len(rows)} rows,"
          " in order, env-wrapped")
    r = run(["bash", os.path.join(HERE, "worker.sh"), mpath, "7", "--dry-run"])
    assert r.returncode != 0, "out-of-range worker id accepted"
    # real sequential execution + failure aggregation (BDH_BOOTSTRAP test hook)
    seq = os.path.join(tmp, "seq.txt")
    runs = [{"tag": f"t{i}", "cmd": f"echo t{i} >> {seq}" +
             ("; exit 3" if i == 1 else ""), "est_minutes": 1 + i,
             "vram_mb": 0, "lane": "sm_89"} for i in range(3)]
    spec2 = os.path.join(tmp, "s2.json")
    json.dump(runs, open(spec2, "w"))
    m2 = os.path.join(tmp, "m2.jsonl")
    run([sys.executable, os.path.join(HERE, "manifest_gen.py"), spec2,
         "--workers", "1", "--out", m2])
    env = {**os.environ, "BDH_BOOTSTRAP": "true --lane-noop"}
    r = run(["bash", os.path.join(HERE, "worker.sh"), m2, "0",
             "--cache-root", os.path.join(tmp, "cache")], env=env)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert "FAILED tags: t1" in r.stderr
    got = open(seq).read().split()
    assert sorted(got) == ["t0", "t1", "t2"], got
    print(f"worker OK: real exec order {got}, rc=1 with failed tag reported")
    # --local mode: slots + declared-VRAM gate (nvidia-smi is NVML-only)
    if shutil.which("nvidia-smi"):
        runs = [{"tag": f"l{i}", "cmd": f"touch {tmp}/l{i}.done" +
                 ("; exit 5" if i == 2 else ""), "est_minutes": 1,
                 "vram_mb": 1, "lane": "sm_89"} for i in range(3)]
        spec3 = os.path.join(tmp, "s3.json")
        json.dump(runs, open(spec3, "w"))
        m3 = os.path.join(tmp, "m3.jsonl")
        run([sys.executable, os.path.join(HERE, "manifest_gen.py"), spec3,
             "--workers", "1", "--out", m3])
        r = run(["bash", os.path.join(HERE, "worker.sh"), m3, "0", "--local",
                 "--max-concurrent", "2", "--margin-mb", "0",
                 "--settle-sec", "0", "--cache-root",
                 os.path.join(tmp, "cache")], env=env, timeout=120)
        assert r.returncode == 1 and "FAILED tags: l2" in r.stderr, \
            (r.returncode, r.stdout, r.stderr)
        assert all(os.path.exists(os.path.join(tmp, f"l{i}.done"))
                   for i in range(3))
        print("worker OK: --local slots + declared-VRAM gate, bg rc collected")
    else:
        print("(worker --local test skipped: no nvidia-smi)")
    shutil.rmtree(tmp)


def test_mirror():
    tmp = tempfile.mkdtemp(prefix="p8ops_")
    src = os.path.join(tmp, "results")
    os.makedirs(os.path.join(src, "p8"))
    open(os.path.join(src, "p8", "x.jsonl"), "w").write('{"it":0}\n')
    open(os.path.join(src, "p8", "ckpt_x.pt"), "wb").write(os.urandom(4096))
    ldest = os.path.join(tmp, "mirror_local")
    r = run(["bash", os.path.join(HERE, "mirror.sh"), "local", "--src", src,
             "--local-dest", ldest])
    assert r.returncode == 0, r.stderr
    assert open(os.path.join(ldest, "p8", "x.jsonl")).read() == '{"it":0}\n'
    assert os.path.getsize(os.path.join(ldest, "p8", "ckpt_x.pt")) == 4096, \
        "checkpoint excluded — mirror must exclude nothing"
    # lacie target unreachable -> WARN + exit 0, never fatal
    r = run(["bash", os.path.join(HERE, "mirror.sh"), "lacie", "--src", src,
             "--lacie-dest", os.path.join(tmp, "no_such_parent", "bdh-mirror")])
    assert r.returncode == 0 and "WARN" in r.stderr, (r.returncode, r.stderr)
    # lacie target reachable (non-/mnt override skips the mountpoint check)
    ndest = os.path.join(tmp, "lacie", "bdh-mirror")
    os.makedirs(os.path.dirname(ndest))
    r = run(["bash", os.path.join(HERE, "mirror.sh"), "lacie", "--src", src,
             "--lacie-dest", ndest])
    assert r.returncode == 0 and os.path.exists(os.path.join(ndest, "p8", "x.jsonl"))
    # a real /mnt path that is not a mountpoint -> WARN + exit 0
    r = run(["bash", os.path.join(HERE, "mirror.sh"), "lacie", "--src", src,
             "--lacie-dest", "/mnt/definitely_not_mounted_p8ops/bdh-mirror"])
    assert r.returncode == 0 and "WARN" in r.stderr
    print("mirror OK: local copies all (ckpt included); lacie failures warn+exit 0")
    shutil.rmtree(tmp)


def test_merge():
    tmp = tempfile.mkdtemp(prefix="p8ops_")

    def w(name, rows):
        with open(os.path.join(tmp, name), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    w("t1.hostA.aaaa1111.jsonl",
      [{"env_stamp": {"gpu": "4090"}},
       {"it": 0, "loss": 6.5}, {"it": 500, "loss": 0.9},
       {"it": 1000, "loss": 0.5}, {"it": 500, "loss": 0.8}])  # interleaved dup
    w("t1.hostB.bbbb2222.jsonl",
      [{"env_stamp": {"gpu": "4090b"}}, {"it": 0, "loss": 6.4},
       {"it": 500, "loss": 1.0}])
    w("t2.hostA.cccc3333.jsonl", [{"it": 0, "loss": 1.0}])  # other tag: ignored
    out = merge(tmp, "t1")
    lines = [json.loads(l) for l in open(out)]
    hdr, rest = lines[0], lines[1:]
    assert hdr["n_dupes_dropped"] == 1 and hdr["n_rows"] == 5
    assert hdr["inputs"] == ["t1.hostA.aaaa1111.jsonl", "t1.hostB.bbbb2222.jsonl"]
    stamps = [r for r in rest if "it" not in r]
    data = [r for r in rest if "it" in r]
    assert len(stamps) == 2 and all("instance" in s for s in stamps)
    a500 = [r for r in data if r["it"] == 500 and r["instance"] == "hostA.aaaa1111"]
    assert a500 == [{"it": 500, "loss": 0.8, "instance": "hostA.aaaa1111"}], \
        "last-writer rule violated"
    assert [(r["it"], r["instance"]) for r in data] == sorted(
        (r["it"], r["instance"]) for r in data)
    assert not any("t2" in str(r) for r in rest)
    # frozen-p7 guard (any .../results/p7 path, not just the repo's)
    p7dir = os.path.join(tmp, "results", "p7")
    os.makedirs(p7dir)
    r = run([sys.executable, os.path.join(HERE, "merge_jsonl.py"),
             "--dir", p7dir, "--tag", "t1"])
    assert r.returncode != 0 and "frozen" in r.stderr
    print("merge OK: dedup(tag,instance,it) last-writer, instance stamped, "
          "sorted, p7 refused")
    shutil.rmtree(tmp)


def test_bootstrap_gpu():
    bs = os.path.join(HERE, "bootstrap.py")
    py = "/data/repos/bdh-poc/.venv/bin/python"
    r = run([py, bs, "--lane", "sm_89"])
    assert r.returncode == 0, (r.stdout, r.stderr)
    stamp = json.loads(r.stdout)["env_stamp"]
    assert stamp["cuda"] == "12.6" and stamp["wheel"].startswith("2.13.0")
    assert stamp["driver"] and stamp["gpu"] and stamp["hostname"]
    assert len(r.stdout.strip().splitlines()) == 1, "stamp must be one line"
    r = run([py, bs, "--lane", "sm_120"])
    assert r.returncode != 0, "sm_120 lane must fail on the cu126/4090 box"
    assert "sm_120" in r.stderr
    print(f"bootstrap OK: sm_89 passes locally (stamp {stamp['gpu']}, driver "
          f"{stamp['driver']}), sm_120 correctly refused")


if __name__ == "__main__":
    test_manifest()
    test_worker()
    test_mirror()
    test_merge()
    if "gpu" in sys.argv[1:]:
        test_bootstrap_gpu()
    else:
        print("(bootstrap lane test skipped: pass 'gpu', run under .gpu.lock)")
    print("ALL P8OPS TESTS PASS")
