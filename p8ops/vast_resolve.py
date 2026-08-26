#!/usr/bin/env python3
"""Address drift guard for the Vast fleet.

THE FAILURE THIS EXISTS FOR, twice observed:

  2026-08-16 (RunPod): a pod's ssh port remapped mid-life
      (47.47.180.73:16645 -> 157.157.221.29:30291).
  2026-08-18 (Vast):   a host's IP remapped mid-wave
      (1.193.136.233 -> 1.193.137.175), taking three workers with it.

Both times the symptom was identical and misleading: `ssh` times out, the
operator reads "instance is dead", and a healthy instance holding
unfetched results is a `--force` away from being destroyed. On 2026-08-18
three workers had already COMPLETED their rows when their address went
stale; had they been declared dead, six more rows would have been lost.

THE STRUCTURAL POINT. `~/.config/vastai/registry.txt` stores
`NAME|INSTANCE_ID|IP:PORT` captured at launch. The instance id is stable
for the life of the instance; **the address is not**. So the registry's
authoritative key is the id, and any address must be re-derived from the
API at the moment of use. A cached address is a hint, never a fact.

USAGE
  vast_resolve.py --check          drift report; exit 1 if any drift
  vast_resolve.py --sync           rewrite registry lines to current truth
  vast_resolve.py --addr NAME      print the CURRENT ip:port for one label
  vast_resolve.py --json           machine-readable state of every instance

`--addr` is the one other scripts should call: it never reads a cached
address, so a caller cannot inherit the bug.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

REGISTRY = os.path.expanduser(
    os.environ.get("VAST_REGISTRY", "~/.config/vastai/registry.txt"))
VASTAI = os.environ.get("VASTAI_BIN", "/data/alchemical-rabbit/bdh-poc/.venv/bin/vastai")


def api_instances() -> dict:
    """label -> {id, status, addr} from the API. The only source of truth."""
    try:
        raw = subprocess.run([VASTAI, "show", "instances", "--raw"],
                             capture_output=True, text=True, timeout=90).stdout
        data = json.loads(raw)
    except Exception as e:                                   # noqa: BLE001
        print(f"vast_resolve: API query failed: {e}", file=sys.stderr)
        return {}
    out = {}
    for i in data:
        label = i.get("label") or f"id{i.get('id')}"
        ports = (i.get("ports") or {}).get("22/tcp") or [{}]
        port = ports[0].get("HostPort")
        ip = i.get("public_ipaddr")
        out[label] = {
            "id": i.get("id"),
            "status": i.get("actual_status"),
            "addr": f"{ip}:{port}" if ip and port else None,
            "proxy": (f"{i.get('ssh_host')}:{i.get('ssh_port')}"
                      if i.get("ssh_host") else None),
        }
    return out


def registry_lines() -> list:
    if not os.path.exists(REGISTRY):
        return []
    with open(REGISTRY) as fh:
        return [ln.rstrip("\n") for ln in fh if ln.strip()]


def cached_addrs() -> dict:
    """label -> last non-placeholder address written at launch."""
    out = {}
    for ln in registry_lines():
        parts = ln.split("|")
        if len(parts) >= 3 and parts[2] not in ("-", ""):
            out[parts[0]] = parts[2]
    return out


def drift(include_absent: bool = False) -> list:
    """[(label, cached, live, status)] for disagreements on LIVE instances.

    A label in the registry but absent from the API is NOT drift — it is a
    destroyed instance from an earlier wave, and every completed wave
    leaves a trail of them. Reporting those as drift is what turns a
    guard into noise, and a noisy guard is one nobody reads. They are
    available under --absent for teardown accounting.
    """
    live, cached, rows = api_instances(), cached_addrs(), []
    for label, info in live.items():
        c = cached.get(label)
        if info["addr"] and c and c != info["addr"]:
            rows.append((label, c, info["addr"], info["status"]))
        elif info["addr"] and not c:
            rows.append((label, "(none cached)", info["addr"], info["status"]))
    if include_absent:
        for label, c in cached.items():
            if label not in live:
                rows.append((label, c, "(gone from API)", "absent"))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--addr", metavar="NAME")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--absent", action="store_true",
                    help="also list registry labels no longer in the API "
                         "(destroyed instances; informational, never drift)")
    a = ap.parse_args()

    if a.addr:
        info = api_instances().get(a.addr)
        if not info or not info["addr"]:
            print(f"vast_resolve: no live address for {a.addr}",
                  file=sys.stderr)
            return 1
        print(info["addr"])
        return 0

    if a.json:
        print(json.dumps(api_instances(), indent=1))
        return 0

    rows = drift(include_absent=a.absent)
    if a.sync:
        if rows:
            with open(REGISTRY, "a") as fh:
                for label, _c, live, _s in rows:
                    if live.startswith("("):
                        continue
                    info = api_instances().get(label, {})
                    fh.write(f"{label}|{info.get('id')}|{live}\n")
            print(f"vast_resolve: appended {len(rows)} corrected line(s)")
        else:
            print("vast_resolve: no drift; registry is current")
        return 0

    if not rows:
        live = api_instances()
        print(f"vast_resolve: no drift across {len(live)} live instance(s)")
        return 0
    for label, c, live, status in rows:
        print(f"ADDRESS DRIFT {label}: cached {c} -> live {live} "
              f"(status {status}). The cached address is a hint, not a fact — "
              f"re-resolve before concluding an instance is dead.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
