"""P8 fleet: runs-spec JSON -> immutable manifest JSONL (perf_review item 2).

Spec: [{"tag","cmd","est_minutes","vram_mb","lane"}, ...] or {"runs":[...]},
lane in {sm_89, sm_120}. Manifest: one header line (manifest_version,
spec_sha256, rows_sha256 over the row bytes — verified by worker.sh at
startup — n_workers, assign, makespans) then one row per run; written once
(existing path refused), chmod 0444
{"idx","worker","tag","cmd","est_minutes","vram_mb","lane"}, grouped by worker
in assignment order. Deterministic: same spec bytes -> same manifest bytes (no
timestamps; git records when). Assignment is LPT (longest first to the
least-loaded worker, ties to the lowest worker id) replacing SS2.7's idx%N per
P8_DESIGN SA1. --simulate prints per-worker makespan LPT vs idx%N (the
review's acceptance test). Mixed-lane specs must be split with --lane: one
manifest = one lane = one toolchain contract (bootstrap.py).
"""
import argparse, hashlib, json, os, sys

LANES = ("sm_89", "sm_120")
REQ = ("tag", "cmd", "est_minutes", "vram_mb", "lane")


def load_spec(path):
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    spec = json.loads(raw)
    runs = spec["runs"] if isinstance(spec, dict) else spec
    if not isinstance(runs, list) or not runs:
        raise SystemExit("spec must be a non-empty list (or {'runs': [...]})")
    tags = set()
    for i, r in enumerate(runs):
        for k in REQ:
            if k not in r:
                raise SystemExit(f"run {i}: missing key '{k}'")
        if r["lane"] not in LANES:
            raise SystemExit(f"run {i} ({r['tag']}): lane must be one of {LANES}")
        if not (float(r["est_minutes"]) > 0):
            raise SystemExit(f"run {i} ({r['tag']}): est_minutes must be > 0")
        if not (int(r["vram_mb"]) >= 0):
            raise SystemExit(f"run {i} ({r['tag']}): vram_mb must be >= 0")
        if r["tag"] in tags:
            raise SystemExit(f"duplicate tag '{r['tag']}'")
        tags.add(r["tag"])
    return runs, sha


def lpt_assign(runs, n):
    """Return (worker per spec-idx, per-worker spec-idx lists in assignment
    order, loads). Deterministic: sort by (-est, idx); ties to lowest id."""
    order = sorted(range(len(runs)),
                   key=lambda i: (-float(runs[i]["est_minutes"]), i))
    loads, buckets, worker = [0.0] * n, [[] for _ in range(n)], {}
    for i in order:
        w = min(range(n), key=lambda j: (loads[j], j))
        worker[i] = w
        buckets[w].append(i)
        loads[w] += float(runs[i]["est_minutes"])
    return worker, buckets, loads


def modn_loads(runs, n):
    loads = [0.0] * n
    for i, r in enumerate(runs):
        loads[i % n] += float(r["est_minutes"])
    return loads


def fmt_loads(name, loads):
    body = " ".join(f"w{j}={l:.0f}" for j, l in enumerate(loads))
    return f"{name:7s} makespan {max(loads):8.1f} min | {body}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--lane", choices=LANES, default=None,
                    help="filter spec to this lane (required if spec is mixed)")
    ap.add_argument("--out", default=None, help="manifest path (required unless --simulate)")
    ap.add_argument("--simulate", action="store_true",
                    help="print per-worker makespan, LPT vs idx%%N; no file written")
    a = ap.parse_args()
    if a.workers < 1:
        raise SystemExit("--workers must be >= 1")
    runs, sha = load_spec(a.spec)
    lanes = sorted({r["lane"] for r in runs})
    if a.lane:
        runs = [r for r in runs if r["lane"] == a.lane]
        if not runs:
            raise SystemExit(f"no runs in lane {a.lane}")
    elif len(lanes) > 1:
        raise SystemExit(f"spec mixes lanes {lanes}: generate one manifest per "
                         "lane with --lane (one manifest = one toolchain contract)")
    lane = a.lane or lanes[0]
    worker, buckets, loads = lpt_assign(runs, a.workers)
    mloads = modn_loads(runs, a.workers)
    total = sum(float(r["est_minutes"]) for r in runs)
    if a.simulate:
        print(f"spec {a.spec} sha256={sha[:16]}.. : {len(runs)} runs, "
              f"{total:.0f} min total, lane {lane}, {a.workers} workers "
              f"(ideal makespan {total / a.workers:.1f})")
        print(fmt_loads("LPT", loads))
        print(fmt_loads("idx%N", mloads))
        print(f"LPT/idx%N makespan ratio: {max(loads) / max(mloads):.3f}")
        return
    if not a.out:
        raise SystemExit("--out required (or --simulate)")
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists: manifests are immutable — a new "
                         "wave gets a new manifest file")
    rows_out = []
    for w in range(a.workers):
        for i in buckets[w]:
            r = runs[i]
            rows_out.append(json.dumps({"idx": i, "worker": w,
                                        "tag": r["tag"], "cmd": r["cmd"],
                                        "est_minutes": float(r["est_minutes"]),
                                        "vram_mb": int(r["vram_mb"]),
                                        "lane": r["lane"]}) + "\n")
    # rows hash: worker.sh recomputes this over the row bytes at startup and
    # refuses a mismatch — immutability checked, not just conventional
    rows_sha = hashlib.sha256("".join(rows_out).encode()).hexdigest()
    hdr = {"manifest_version": 1, "spec_sha256": sha, "rows_sha256": rows_sha,
           "n_workers": a.workers,
           "n_runs": len(runs), "lane": lane, "assign": "lpt",
           "total_est_minutes": round(total, 2),
           "lpt_makespan_min": round(max(loads), 2),
           "modn_makespan_min": round(max(mloads), 2)}
    with open(a.out, "w") as f:
        f.write(json.dumps(hdr) + "\n")
        f.writelines(rows_out)
    os.chmod(a.out, 0o444)
    print(f"wrote {a.out} (mode 0444): {len(runs)} runs / {a.workers} workers, "
          f"LPT makespan {max(loads):.1f} min (idx%N would be {max(mloads):.1f})")


if __name__ == "__main__":
    main()
