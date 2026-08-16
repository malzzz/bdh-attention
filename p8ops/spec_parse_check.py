"""P8 fleet: dry-run every cmd in a runs-spec through the trainer's
argparse + mode guards (train.py --parse-only), before manifesting.

A spec row that fails argparse is a fail-closed row: manifest_gen writes
it happily, worker.sh runs it, and the run dies at launch minutes into a
lane (the umix/ffmix rows of validity_gates.json were exactly this until
the family-pure recipes landed). This checker executes each cmd with
--parse-only appended, which validates the invocation and prints the
RESOLVED run contract — model vocab, criterion conjunction, logged gate
families, stream class — without touching disk, the GPU or the model.

Run:  PYTHONPATH=. python p8ops/spec_parse_check.py p8ops/specs/*.json
Exit: 0 iff every row parses. --quiet prints only failures.
"""
import argparse, json, os, shlex, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check(path, quiet=False):
    spec = json.load(open(path))
    runs = spec["runs"] if isinstance(spec, dict) else spec
    bad = 0
    for r in runs:
        argv = shlex.split(r["cmd"].split(">>")[0].split(" 2>")[0].strip())
        if len(argv) < 2 or not argv[1].endswith("train.py"):
            print(f"[SKIP] {r['tag']}: not a train.py row")
            continue
        p = subprocess.run(
            [sys.executable, os.path.join(ROOT, argv[1])] + argv[2:]
            + ["--parse-only"], capture_output=True, text=True, cwd=ROOT,
            env=dict(os.environ, PYTHONPATH=ROOT))
        ok = p.returncode == 0
        bad += not ok
        if ok and not quiet:
            print(f"[PASS] {r['tag']:16s} {p.stdout.strip()}")
        elif not ok:
            print(f"[FAIL] {r['tag']:16s} "
                  f"{(p.stderr or p.stdout).strip().splitlines()[-1]}")
    print(f"{os.path.basename(path)}: {len(runs) - bad}/{len(runs)} rows "
          f"parse")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", nargs="+")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    sys.exit(min(sum(check(s, a.quiet) for s in a.spec), 1))
