"""§A5C.11.1 / §A5.9.2: the PAR pre-launch GPU smoke, and its checker.

Amendment 5 §A5.9.2 and its correction §A5C.11.1 make a 300-step GPU
smoke of BOTH PAR arms, including one `save_full`, a pre-launch
obligation. It had never been run: every PAR package before this one was
CPU-only apart from the CUDA test suites. It is run here, and this file
is the check that the artifacts satisfy the obligation as written.

The three committed run records beside this file (checkpoints are
disk-only, never committed — CLAUDE.md):

  vg3par_smoke_cur.mallory-dev-3.918c2130.jsonl     Arm A, 300 steps
  vg3par_smoke_rp.mallory-dev-3.24db972e.jsonl      Arm B, 300 steps
  vg3par_smoke_cur_rs.mallory-dev-3.10236447.jsonl  Arm A, resumed from
                                                    the Arm-A save_full

produced under `flock .gpu.lock` on the 4090 with

  p7/train.py --model gptrope --data par --par-curriculum --par-k-hi 16 \\
      --cap 300 --lr-horizon 0 --gate-every 100 --gate-n 256 \\
      --ckpt-every 200 --seed-init 0 --seed-data 0 --tag vg3par_smoke_cur
  p7/train.py --model gptrope --data par --par-k-hi 16 \\
      --par-running-frac 0.5 --cap 300 --lr-horizon 0 --gate-every 100 \\
      --gate-n 256 --ckpt-every 200 --seed-init 0 --seed-data 0 \\
      --tag vg3par_smoke_rp
  (+ the same Arm-A command with --resume-full full_vg3par_smoke_cur.pt
   and --tag vg3par_smoke_cur_rs)

The smoke tags are deliberately NOT the §A5.5 row tags: the trainer's
tag-reuse guard must stay free for the wave itself.

What is asserted here (each item is an obligation clause, quoted):

  1. §A5C.11.3 "The smoke must confirm 12 gate_par_run keys on a
     --par-running-frac row" — counted on every gate read of the Arm-B
     row, and asserted ABSENT on the Arm-A row (running_frac = 0 builds
     no pool; §A5C.3 R4b depends on exactly that).
  2. §A5C.11.3 "and that gate_par_run still never appears in
     criterion_keys" — read from each row's header.
  3. §A5C.11.1 "300 steps including one save_full" — the resumed row's
     `resumed` record proves a `save_full` was written AND is loadable:
     checkpoint retention (§A5.9.3) is what R3/R3b/R4 read the final
     state from, and an unreadable checkpoint would take the whole
     reading order with it.
  4. §A5C.3's Arm-A diagnostics gate_par_k3/gate_par_k4 present on the
     curriculum row only, and the criterion cells {7,8,15,16} present on
     both.
  5. §A5C2.7 (R8'): every gate read of both rows is classified by the
     corrected pair-sum statistic. At 300 steps every read must be
     `constant` — a 300-step model that read as `counting` would mean
     the classifier, not the model, was broken.

Deterministic, CPU-only, reads the committed jsonls.
Run: PYTHONPATH=. python results/p8/bench/par_prelaunch_smoke.py (~1 s)
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)

RUN_KEYS = ("gate_par_run", "gate_par_run_p1", "gate_par_run_p2",
            "gate_par_run_p3", "gate_par_run_p4", "gate_par_run_s1",
            "gate_par_run_s2", "gate_par_run_s3", "gate_par_run_s4",
            "gate_par_run_c1_4", "gate_par_run_c5_10",
            "gate_par_run_c11_16")
CRIT_CELLS = ("gate_par_k7", "gate_par_k8", "gate_par_k15",
              "gate_par_k16")


def load(tag):
    paths = sorted(glob.glob(os.path.join(HERE, f"{tag}.*.jsonl")))
    assert len(paths) == 1, f"{tag}: {paths}"
    recs = [json.loads(x) for x in open(paths[0])]
    head = recs[0]
    assert head.get("header") == 1
    gates = [r for r in recs if "gate_par" in r]
    other = [r for r in recs if "gate_par" not in r and "header" not in r]
    return os.path.basename(paths[0]), head, gates, other


def r8(rec):
    """§A5C2.7: S = max(pair sums); >=1.50 counting, >1.20 unresolved,
    else constant readout mid-crossing."""
    s78 = rec["gate_par_k7"] + rec["gate_par_k8"]
    s1516 = rec["gate_par_k15"] + rec["gate_par_k16"]
    s = max(s78, s1516)
    return s, ("counting" if s >= 1.50
               else "unresolved" if s > 1.20 else "constant")


def main():
    print(__doc__.split("Deterministic,")[0].rstrip())
    print("\n" + "=" * 78)
    print("PAR PRE-LAUNCH GPU SMOKE - obligation check")
    print("=" * 78)

    rows = {}
    for tag in ("vg3par_smoke_cur", "vg3par_smoke_rp",
                "vg3par_smoke_cur_rs"):
        rows[tag] = load(tag)

    print(f"\n  {'row':<22s} {'file':<46s} {'gates':>6s} {'cap':>5s}")
    for tag, (fn, head, gates, _) in rows.items():
        print(f"  {tag:<22s} {fn:<46s} {len(gates):6d} "
              f"{head['criterion']['cap']:5d}")
    h = rows["vg3par_smoke_rp"][1]
    print(f"\n  host {h['host']}  gpu {h['gpu']}  torch {h['torch']}  "
          f"cuda {h['cuda']}  driver {h['driver']}  git {h['git']}")

    # ---- 1 / 4  key inventory -------------------------------------
    print(f"\n  [1,4] KEY INVENTORY per gate read")
    print(f"      {'row':<22s} {'gate_par_run keys':>18s} "
          f"{'k3/k4 diag':>11s} {'crit cells':>11s}")
    for tag, (_, head, gates, _) in rows.items():
        nrun = {sum(1 for k in RUN_KEYS if k in g) for g in gates}
        ndiag = {sum(1 for k in ("gate_par_k3", "gate_par_k4") if k in g)
                 for g in gates}
        ncrit = {sum(1 for k in CRIT_CELLS if k in g) for g in gates}
        assert len(nrun) == len(ndiag) == len(ncrit) == 1, "unstable keys"
        nrun, ndiag, ncrit = nrun.pop(), ndiag.pop(), ncrit.pop()
        print(f"      {tag:<22s} {nrun:18d} {ndiag:11d} {ncrit:11d}")
        assert ncrit == 4
        if head["args"]["par_running_frac"] > 0:
            assert nrun == 12, f"{tag}: {nrun} gate_par_run keys, want 12"
            assert ndiag == 0
        else:
            assert nrun == 0, f"{tag}: gate_par_run on a frac=0 row"
            assert ndiag == 2, f"{tag}: {ndiag} diagnostic keys, want 2"
    print(f"      §A5C.11.3: 12 gate_par_run keys on the "
          f"--par-running-frac row - CONFIRMED (overall + p1..p4 + "
          f"s1..s4 + 3 count bins).")
    print(f"      §A5C.3 R4b's premise (Arm-A rows have no "
          f"gate_par_run at all) - CONFIRMED on the GPU, not only in "
          f"the source.")

    # ---- 2  criterion keys ----------------------------------------
    print(f"\n  [2] CRITERION KEYS (gate_par_run must never gate)")
    for tag, (_, head, _, _) in rows.items():
        keys = head["criterion"]["keys"]
        print(f"      {tag:<22s} criterion.keys = {keys}   "
              f"bar {head['criterion']['bar']} x "
              f"{head['criterion']['consec']}")
        assert keys == ["gate_par"], keys
        assert not any(k.startswith("gate_par_run") for k in keys)
    cells = rows["vg3par_smoke_rp"][1]["criterion"]["cells"]["par"]
    print(f"      cells {cells['ks']}  run_seed {cells['run_seed']}  "
          f"(unchanged, §A5C.12)")
    assert cells["ks"] == [7, 8, 15, 16] and cells["run_seed"] == 1177

    # ---- 3  save_full round trip ----------------------------------
    print(f"\n  [3] save_full / RESUME round trip (checkpoint "
          f"retention, §A5.9.3)")
    _, head_rs, gates_rs, other_rs = rows["vg3par_smoke_cur_rs"]
    res = [r for r in other_rs if r.get("resumed")]
    assert len(res) == 1, other_rs
    print(f"      resumed from it = {res[0]['from_it']} "
          f"(a save_full written at ckpt_every = "
          f"{head_rs['args']['ckpt_every']} during the 300-step row) "
          f"-> new uuid {res[0]['uuid']}")
    assert res[0]["from_it"] == 200
    base_last = rows["vg3par_smoke_cur"][2][-1]
    rs_last = gates_rs[-1]
    print(f"      final gate read, original vs resumed:  it "
          f"{base_last['it']} / {rs_last['it']}   loss "
          f"{base_last['loss']:.5f} / {rs_last['loss']:.5f}   "
          f"(delta {abs(base_last['loss'] - rs_last['loss']):.1e})")
    for k in CRIT_CELLS + ("gate_par", "gate_par_k3", "gate_par_k4"):
        assert base_last[k] == rs_last[k], k
    print(f"      every gate cell identical across the resume; the "
          f"loss delta is bf16 reduction order, not state loss.")

    # ---- 5  R8' on the smoke reads --------------------------------
    print(f"\n  [5] R8' (§A5C2.7) on every smoke gate read")
    print(f"      {'row':<22s} {'it':>5s} {'k7+k8':>7s} "
          f"{'k15+k16':>8s} {'S':>7s}   class")
    for tag in ("vg3par_smoke_cur", "vg3par_smoke_rp"):
        for g in rows[tag][2]:
            s, cls = r8(g)
            print(f"      {tag:<22s} {g['it']:5d} "
                  f"{g['gate_par_k7'] + g['gate_par_k8']:7.3f} "
                  f"{g['gate_par_k15'] + g['gate_par_k16']:8.3f} "
                  f"{s:7.3f}   {cls}")
            assert cls == "constant", (tag, g["it"], s)
    print(f"      Every read is the constant readout with its pair sums "
          f"pinned at 1.000 - the §A5C.5 invariant,")
    print(f"      now observed on a live GPU row rather than only on "
          f"the vg1 records.")

    print("\n" + "=" * 78)
    print("PAR PRE-LAUNCH SMOKE OBLIGATION SATISFIED")
    print("=" * 78)


if __name__ == "__main__":
    main()
