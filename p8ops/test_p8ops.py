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
    # rows hash covers the raw row bytes; file is written once, read-only
    rest = b1.partition(b"\n")[2]
    assert hdr["rows_sha256"] == hashlib.sha256(rest).hexdigest()
    assert os.stat(m1).st_mode & 0o777 == 0o444, "manifest not chmod 0444"
    r = run([sys.executable, os.path.join(HERE, "manifest_gen.py"), SPEC,
             "--workers", "4", "--out", m1])
    assert r.returncode != 0 and "immutable" in r.stderr, \
        "regeneration onto an existing manifest path must refuse"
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
    # a post-generation row edit must be fatal (rows_sha256 check)
    mt = os.path.join(tmp, "tampered.jsonl")
    shutil.copy(mpath, mt)
    os.chmod(mt, 0o644)
    with open(mt) as f:
        lns = f.read().splitlines(keepends=True)
    with open(mt, "w") as f:
        f.writelines(lns + [lns[-1]])       # duplicate a row
    r = run(["bash", os.path.join(HERE, "worker.sh"), mt, "1", "--dry-run"])
    assert r.returncode != 0 and "rows_sha256" in r.stderr, \
        "edited manifest accepted"
    r = run(["bash", os.path.join(HERE, "worker.sh"), mpath, "1",
             "--local", "--max-concurrent", "0", "--dry-run"])
    assert r.returncode != 0 and "max-concurrent" in r.stderr, \
        "--max-concurrent 0 must be refused (hangs the slot gate)"
    print("worker OK: tampered manifest refused; --max-concurrent 0 refused")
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
    # an overwrite must preserve the previous backup copy (.overwritten/)
    open(os.path.join(src, "p8", "ckpt_x.pt"), "wb").write(os.urandom(2048))
    r = run(["bash", os.path.join(HERE, "mirror.sh"), "local", "--src", src,
             "--local-dest", ldest])
    assert r.returncode == 0, r.stderr
    assert os.path.getsize(os.path.join(ldest, "p8", "ckpt_x.pt")) == 2048
    ow = os.path.join(ldest, ".overwritten")
    saved = [os.path.join(d, "p8", "ckpt_x.pt")
             for d in (os.path.join(ow, s) for s in os.listdir(ow))
             if os.path.exists(os.path.join(d, "p8", "ckpt_x.pt"))]
    assert saved and os.path.getsize(saved[0]) == 4096, \
        "overwritten backup copy not preserved (tag-reuse would destroy it)"
    # lacie parent unreachable -> WARN + exit 0, never fatal (automount down)
    r = run(["bash", os.path.join(HERE, "mirror.sh"), "lacie", "--src", src,
             "--lacie-dest", os.path.join(tmp, "no_such_parent", "bdh-mirror")])
    assert r.returncode == 0 and "WARN" in r.stderr, (r.returncode, r.stderr)
    # lacie target reachable (non-/mnt override skips the mountpoint check)
    ndest = os.path.join(tmp, "lacie", "bdh-mirror")
    os.makedirs(os.path.dirname(ndest))
    r = run(["bash", os.path.join(HERE, "mirror.sh"), "lacie", "--src", src,
             "--lacie-dest", ndest])
    assert r.returncode == 0 and os.path.exists(os.path.join(ndest, "p8", "x.jsonl"))
    # the unmounted-automount-stub guard: an EXISTING /mnt entry that is not
    # a mountpoint must hit the refuse-to-fill-the-local-disk branch (a
    # nonexistent path only exercises the reachability WARN above)
    stubs = [e for e in (os.listdir("/mnt") if os.path.isdir("/mnt") else [])
             if os.path.isdir(os.path.join("/mnt", e))
             and not os.path.ismount(os.path.join("/mnt", e))]
    if stubs:
        dest = os.path.join("/mnt", stubs[0], "bdh_p8ops_mirror_test")
        r = run(["bash", os.path.join(HERE, "mirror.sh"), "lacie",
                 "--src", src, "--lacie-dest", dest])
        assert r.returncode == 0 and "refusing to fill the local disk" \
            in r.stderr, (r.returncode, r.stderr)
        assert not os.path.exists(dest), "guard wrote through an unmounted stub"
        print(f"mirror OK: unmounted-stub guard covered via /mnt/{stubs[0]}")
    else:
        print("(mirror unmounted-stub guard untested: no non-mountpoint /mnt entry)")
    print("mirror OK: local copies all (ckpt included); overwrites versioned; "
          "lacie failures warn+exit 0")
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
    # legacy dotted-FQDN host: must merge (host parsed from the right),
    # not silently vanish
    w("t1.pod-4.internal.runpod.dddd4444.jsonl", [{"it": 0, "loss": 6.6}])
    w("t1.stray.jsonl", [{"it": 0}])  # matches neither form: WARN, excluded
    w("t2.hostA.cccc3333.jsonl", [{"it": 0, "loss": 1.0}])  # other tag: ignored
    import contextlib, io
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        out = merge(tmp, "t1")
    assert "EXCLUDED" in err.getvalue() and "t1.stray.jsonl" in err.getvalue()
    assert "pod-4" not in err.getvalue(), "FQDN instance wrongly warned"
    lines = [json.loads(l) for l in open(out)]
    hdr, rest = lines[0], lines[1:]
    assert hdr["n_dupes_dropped"] == 1 and hdr["n_rows"] == 6
    assert hdr["inputs"] == ["t1.hostA.aaaa1111.jsonl", "t1.hostB.bbbb2222.jsonl",
                             "t1.pod-4.internal.runpod.dddd4444.jsonl"]
    stamps = [r for r in rest if "it" not in r]
    data = [r for r in rest if "it" in r]
    assert len(stamps) == 2 and all("instance" in s for s in stamps)
    assert any(r["instance"] == "pod-4.internal.runpod.dddd4444"
               for r in data), "FQDN instance rows missing from merge"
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
          "sorted, FQDN host merged, stray file warned, p7 refused")
    shutil.rmtree(tmp)


def test_anchor_bench_copy():
    """p8ops/anchor_bench.py carries a copy of the committed anchor protocol
    (results/ is rsync-excluded, so the committed file never reaches a pod).
    A drift in either file breaks the apples-to-apples anchor comparison, so
    the copied region is checked here — CPU only, no torch import."""
    root = os.path.dirname(HERE)
    src_p = os.path.join(root, "results", "p8", "bench", "bench_delta_v2.py")
    cp_p = os.path.join(HERE, "anchor_bench.py")
    src, cp = open(src_p).read(), open(cp_p).read()
    sha = hashlib.sha256(src.encode()).hexdigest()
    assert sha in cp, (f"anchor_bench.py docstring does not record the "
                       f"current bench_delta_v2.py sha256 {sha}")
    beg = "# ---- bench_delta_v2.py body, verbatim from here ----\n"
    end = "# ---- bench_delta_v2.py body ends here ----\n"
    body = cp[cp.index(beg) + len(beg):cp.index(end)]
    orig = src[src.index("torch.manual_seed(0)"):]
    # the ONE documented edit: `wall` is bound so the verdict block can use it
    allowed = orig.replace(
        'print(f"total wall {time.time()-t0:.0f}s", flush=True)',
        'wall = time.time() - t0\nprint(f"total wall {wall:.0f}s", '
        'flush=True)')
    assert body == allowed, (
        "anchor_bench.py body diverges from bench_delta_v2.py beyond the one "
        "documented `wall` binding — re-copy or update both")
    for anchor in ("46.4", "118.7", "92.1"):
        assert anchor in cp, f"anchor {anchor} missing from anchor_bench.py"
    print(f"anchor_bench OK: protocol body identical to bench_delta_v2.py "
          f"(sha {sha[:16]}..) modulo the documented `wall` binding")


def _stub(path, log):
    """A CLI stub that records each argument on its own line (so a
    whitespace-bearing single arg like rsync's -e transport stays one line)."""
    with open(path, "w") as f:
        f.write('#!/bin/bash\nfor a in "$@"; do printf "%s\\n" "$a"; done '
                f'>> {log}\nprintf -- "--END--\\n" >> {log}\nexit 0\n')
    os.chmod(path, 0o755)


def test_destroy_requires_fetch():
    """`destroy` refuses an instance with no completed fetch receipt, and
    `fetch` writes that receipt (the 8zf_gpt_s2 loss: results/ is excluded
    from the push, so an unfetched instance is the only copy of its
    checkpoints and mirror.sh never held them). No live instance is needed:
    the vastai CLI and rsync are stubbed through the VAST_BIN / VAST_RSYNC
    hooks, exactly as the dry-run tests stub the CLI."""
    tmp = tempfile.mkdtemp(prefix="p8ops_")
    vs = os.path.join(HERE, "vast_setup.sh")
    reg = os.path.join(tmp, "registry.txt")
    with open(reg, "w") as f:                    # created, then launched
        f.write("p8v-w0|4711|-\np8v-w0|4711|10.0.0.1:2222\n")
    keyf = os.path.join(tmp, "api_key")
    open(keyf, "w").write("stub-key\n")
    vlog, rlog = os.path.join(tmp, "vast.log"), os.path.join(tmp, "rsync.log")
    vstub, rstub = os.path.join(tmp, "vastai"), os.path.join(tmp, "rsync")
    _stub(vstub, vlog)
    _stub(rstub, rlog)
    env = {**os.environ, "VAST_KEY_FILE": keyf, "VAST_BIN": vstub,
           "VAST_RSYNC": rstub, "HOME": tmp}
    receipt = os.path.join(tmp, "fetched", "4711.done")
    argv = ["bash", vs, "destroy", "p8v-w0", "--registry", reg]

    r = run(argv, env=env)
    assert r.returncode != 0, "destroy accepted an unfetched instance"
    assert "REFUSING" in r.stderr and "vast_setup.sh fetch p8v-w0" in r.stderr
    assert not os.path.exists(vlog), \
        "destroy reached the API despite refusing (stub was invoked)"

    # --force is the documented override; it must still say what it discards
    r = run(argv + ["--force"], env=env)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "NO fetch receipt" in r.stderr
    assert "destroy\ninstance\n4711\n" in open(vlog).read()
    os.remove(vlog)

    # the normal path: fetch writes the receipt, then destroy proceeds
    dest = os.path.join(tmp, "results")
    r = run(["bash", vs, "fetch", "p8v-w0", "--registry", reg,
             "--dest", dest], env=env)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert os.path.exists(receipt), "fetch wrote no receipt"
    rec = json.loads(open(receipt).read())
    assert rec["instance"] == "4711" and rec["label"] == "p8v-w0"
    args = open(rlog).read().splitlines()
    # the artifacts the C-ii loss was about must all be in the filter
    for pat in ("ckpt_*.pt", "full_*.pt", "*.jsonl", "*.log"):
        assert f"--include={pat}" in args, f"fetch does not pull {pat}"
    # frozen tree: results/p7 is unwritable by a fetch, and the rule has to
    # precede the directory include or it never matches
    assert "--exclude=p7/" in args and \
        args.index("--exclude=p7/") < args.index("--include=*/"), \
        "results/p7 (frozen) is not excluded ahead of the directory include"
    assert any(a.startswith("root@10.0.0.1:") and a.endswith("results/")
               for a in args), args
    # the transport is PLAIN ssh: `ssh -n` closes the stdin rsync speaks over
    transports = [a for a in args if a.startswith("ssh ")]
    assert transports, "no -e ssh transport passed to rsync"
    for t in transports:
        assert " -n " not in f" {t} " and not t.startswith("ssh -n"), \
            f"rsync transport uses ssh -n (exec-only flag): {t}"
        assert "-p 2222" in t, t
    r = run(argv, env=env)
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert "destroy\ninstance\n4711\n" in open(vlog).read()

    # an unknown target is still refused, and a never-launched instance
    # (registry addr '-') cannot be fetched — that is the --force case
    r = run(["bash", vs, "destroy", "nosuch", "--registry", reg], env=env)
    assert r.returncode != 0 and "not in" in r.stderr
    with open(reg, "a") as f:
        f.write("p8v-w1|4712|-\n")
    r = run(["bash", vs, "fetch", "p8v-w1", "--registry", reg], env=env)
    assert r.returncode != 0 and "never reached launch" in r.stderr
    assert not os.path.exists(os.path.join(tmp, "fetched", "4712.done")), \
        "receipt written for a fetch that transferred nothing"
    print("vast_setup OK: destroy refuses unfetched (--force overrides), "
          "fetch pulls ckpt_/full_/jsonl/log over a plain-ssh transport "
          "and receipts the instance")
    shutil.rmtree(tmp)


def test_no_anchor_row_in_specs():
    """The anchor bench is a pre-worker step, not a manifest row: LPT sorts
    by -est_minutes, so the shortest row is assigned LAST (measured: with
    the anchor row present, worker 0 ran u_diag_mix_s0 for 60 min first).
    A spec row can therefore never anchor an instance before its training
    rows, which is what perf_review §5 / referee residual F6 require."""
    specs = os.path.join(HERE, "specs")
    for name in sorted(os.listdir(specs)):
        if not name.endswith(".json"):
            continue
        spec = json.load(open(os.path.join(specs, name)))
        runs = spec["runs"] if isinstance(spec, dict) else spec
        for r in runs:
            assert "anchor_bench" not in r["cmd"], (
                f"{name}: row {r['tag']} runs the anchor bench from a "
                "manifest — LPT schedules it last; use "
                "`vast_setup.sh up --anchor` or `vast_setup.sh anchor NAME`")
    # and the pre-worker path exists in the fleet adapter
    vs = open(os.path.join(HERE, "vast_setup.sh")).read()
    assert "anchor)" in vs and "do_anchor" in vs
    assert vs.index("do_anchor \"$name\"") < vs.index("nohup bash p8ops/worker.sh"), \
        "up --anchor must run the bench BEFORE the detached worker launch"
    print("specs OK: no anchor row in any spec; vast_setup.sh runs the "
          "anchor pre-worker")


def test_bootstrap_gpu():
    bs = os.path.join(HERE, "bootstrap.py")
    py = "/data/alchemical-rabbit/bdh-poc/.venv/bin/python"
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
    test_anchor_bench_copy()
    test_destroy_requires_fetch()
    test_no_anchor_row_in_specs()
    if "gpu" in sys.argv[1:]:
        test_bootstrap_gpu()
    else:
        print("(bootstrap lane test skipped: pass 'gpu', run under .gpu.lock)")
    print("ALL P8OPS TESTS PASS")
