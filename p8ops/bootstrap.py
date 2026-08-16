"""Lane-contract assert + one-line env stamp (P8_DESIGN SA1 toolchain pins).

sm_89 : wheel must be cu126 (toolchain-identical to the local 4090 platform);
        device capability must be exactly (8, 9) -- a mislabeled A100/H100/
        3090 pod would run at the wrong speed against 4090-calibrated
        est_minutes and pollute cross-lane comparability; driver must be
        >= 525.60.13 (the cu126 minor-version-compat floor); bare
        `pip install torch` is banned -- PyPI's default 2.13 is a CUDA-13
        build that hard-fails on common cloud 4090 drivers.
sm_120: wheel must carry sm_120 SASS (cuda13.0 image) and driver >= 580.65.06.
Both  : CUDA must be up and the device's sm must be covered by the wheel's
        arch list (the "no kernel image" hazard, perf_review S4).
Exit 0 = contract holds. Nonzero = run NOTHING on this box.
Stamp: single JSON line on stdout (wheel, cuda, driver, gpu, hostname, lane),
consumable by the trainer jsonl header; printed even on violation.
"""
import argparse, json, socket, subprocess, sys

DRIVER_FLOOR_SM120 = (580, 65, 6)
DRIVER_FLOOR_CU126 = (525, 60, 13)


def nvsmi(q):
    try:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={q}",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return None


def parse_ver(s):
    try:
        return tuple(int(x) for x in s.split("."))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", choices=["sm_89", "sm_120"], required=True)
    ap.add_argument("--no-gpu-check", action="store_true",
                    help="skip CUDA probes (CPU-side tests only, never on a pod)")
    a = ap.parse_args()
    import torch
    driver, gpu = nvsmi("driver_version"), nvsmi("name")
    stamp = {"lane": a.lane, "wheel": torch.__version__,
             "cuda": torch.version.cuda, "driver": driver, "gpu": gpu,
             "hostname": socket.gethostname()}
    print(json.dumps({"env_stamp": stamp}), flush=True)
    errs = []
    arch = torch.cuda.get_arch_list()
    if a.lane == "sm_89":
        if torch.version.cuda != "12.6":
            errs.append(f"sm_89 lane requires a cu126 wheel, got cuda="
                        f"{torch.version.cuda} (use --index-url .../whl/cu126;"
                        " bare `pip install torch` is banned)")
    else:
        if "sm_120" not in arch:
            errs.append(f"sm_120 lane: wheel arch list {arch} lacks sm_120 "
                        "(need the cuda13.0 image)")
        dv = parse_ver(driver) if driver else None
        if dv is None:
            errs.append("sm_120 lane: driver version unreadable via nvidia-smi")
        elif dv < DRIVER_FLOOR_SM120:
            errs.append(f"sm_120 lane: driver {driver} < 580.65.06 floor")
    if not a.no_gpu_check:
        if not torch.cuda.is_available():
            errs.append("torch.cuda.is_available() is False")
        else:
            # SASS runs on same-major devices with minor >= build minor;
            # PTX <= device cc JITs. The cu126 wheel covers the 4090 (sm_89)
            # via sm_80/sm_86; nothing covers sm_120 (perf_review S4).
            cap = torch.cuda.get_device_capability(0)
            cc = cap[0] * 10 + cap[1]
            ok = False
            for x in arch:
                kind, _, num = x.partition("_")
                n = int(num.rstrip("af"))  # sm_90a-style suffixes
                if kind == "sm" and n // 10 == cap[0] and n <= cc:
                    ok = True
                if kind == "compute" and n <= cc:
                    ok = True
            if not ok:
                errs.append(f"device sm_{cc} not covered by wheel arch list "
                            f"{arch} (no-kernel-image hazard)")
            if a.lane == "sm_89":
                if cap != (8, 9):
                    errs.append(f"sm_89 lane: device is sm_{cc} ({gpu}), "
                                "not sm_89 — wrong-GPU pod (est_minutes and "
                                "velocity anchors are 4090-class)")
                dv = parse_ver(driver) if driver else None
                if dv is None:
                    errs.append("sm_89 lane: driver version unreadable "
                                "via nvidia-smi")
                elif dv < DRIVER_FLOOR_CU126:
                    errs.append(f"sm_89 lane: driver {driver} < 525.60.13 "
                                "(cu126 minor-version-compat floor)")
    if errs:
        for e in errs:
            print(f"BOOTSTRAP FAIL: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"bootstrap OK lane={a.lane}", file=sys.stderr)


if __name__ == "__main__":
    main()
