#!/bin/bash
# P8 fleet worker: executes ONLY its manifest rows (perf_review items 2/6/13).
# Usage: worker.sh MANIFEST WORKER_ID [--dry-run] [--local] [--max-concurrent K]
#        [--margin-mb M] [--settle-sec S] [--cache-root DIR]
# Default (pod) mode: strictly one run at a time, foreground (one-run-per-pod).
# --local: up to K background slots, each gated on declared VRAM from the
#   manifest row (free >= vram_mb + margin, replacing p7's wait_mem constants).
# Immutability by construction (the phantom-twin lesson): the manifest is read
# exactly ONCE, below, into memory; the whole script runs from main() with a
# same-line exit, so bash never lazy-reads this file mid-run and a live edit
# cannot change a running worker. Never edit a manifest after workers start —
# regenerate a new one for a new wave.
# Per run: bootstrap.py lane assert (fatal for the whole worker on violation),
# persistent TORCHINDUCTOR_CACHE_DIR/TRITON_CACHE_DIR under --cache-root,
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
# Env hooks: BDH_PY (python for bootstrap), BDH_BOOTSTRAP (override bootstrap
# command — tests only).
set -u
main() {
  local manifest="${1:?usage: worker.sh MANIFEST WORKER_ID [opts]}"
  local wid="${2:?usage: worker.sh MANIFEST WORKER_ID [opts]}"
  shift 2
  local dry=0 local_mode=0 maxc=1 margin=1024 settle=90 cache_root=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --dry-run) dry=1 ;;
      --local) local_mode=1 ;;
      --max-concurrent) maxc="$2"; shift ;;
      --margin-mb) margin="$2"; shift ;;
      --settle-sec) settle="$2"; shift ;;
      --cache-root) cache_root="$2"; shift ;;
      *) echo "worker: unknown arg $1" >&2; return 2 ;;
    esac
    shift
  done
  local here; here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  local py="${BDH_PY:-}"
  if [ -z "$py" ]; then
    if [ -x /data/repos/bdh-poc/.venv/bin/python ]; then
      py=/data/repos/bdh-poc/.venv/bin/python
    else py=python3; fi
  fi
  local bootstrap="${BDH_BOOTSTRAP:-$py $here/bootstrap.py}"
  if [ -z "$cache_root" ]; then
    if [ -d /workspace ]; then cache_root=/workspace/torchcache
    else cache_root=/data/torchcache; fi
  fi

  # The single manifest read. ROWS holds everything this worker will ever do.
  local rowdata
  rowdata=$(python3 - "$manifest" "$wid" <<'PYEOF'
import base64, json, sys
mf, w = sys.argv[1], int(sys.argv[2])
hdr = None
for ln in open(mf):
    ln = ln.strip()
    if not ln:
        continue
    r = json.loads(ln)
    if "manifest_version" in r:
        hdr = r
        continue
    if int(r["worker"]) == w:
        print("\t".join([str(r["idx"]), r["tag"], r["lane"],
                         str(int(r["vram_mb"])),
                         base64.b64encode(r["cmd"].encode()).decode()]))
if hdr is None:
    sys.exit("worker: manifest has no header line")
if not (0 <= w < int(hdr["n_workers"])):
    sys.exit(f"worker: id {w} out of range for n_workers={hdr['n_workers']}")
print(f"worker {w}/{hdr['n_workers']} lane={hdr['lane']} "
      f"spec_sha256={hdr['spec_sha256']}", file=sys.stderr)
PYEOF
  ) || return 2
  local ROWS=()
  [ -n "$rowdata" ] && mapfile -t ROWS <<< "$rowdata"
  echo "[worker $wid] manifest=$manifest rows=${#ROWS[@]} dry=$dry local=$local_mode cache_root=$cache_root"
  [ "$dry" = 1 ] || mkdir -p "$cache_root/inductor" "$cache_root/triton"

  local -a run_env=(env
    "TORCHINDUCTOR_CACHE_DIR=$cache_root/inductor"
    "TRITON_CACHE_DIR=$cache_root/triton"
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
  local -a pids=() ptags=() failed=()
  local row idx tag lane vram b64 cmd rc free

  for row in "${ROWS[@]}"; do
    IFS=$'\t' read -r idx tag lane vram b64 <<< "$row"
    cmd=$(printf '%s' "$b64" | base64 -d)
    if [ "$dry" = 1 ]; then
      echo "[worker $wid][dry] idx=$idx tag=$tag lane=$lane vram_mb=$vram"
      echo "[worker $wid][dry]   $bootstrap --lane $lane"
      echo "[worker $wid][dry]   ${run_env[*]} bash -c '$cmd'"
      continue
    fi
    $bootstrap --lane "$lane" || {
      echo "[worker $wid] FATAL: bootstrap lane contract failed (tag=$tag)" >&2
      return 3; }
    if [ "$local_mode" = 1 ]; then
      while :; do  # slot gate
        local live=0 p
        for p in "${pids[@]:-}"; do kill -0 "$p" 2>/dev/null && live=$((live+1)); done
        [ "$live" -lt "$maxc" ] && break
        sleep 20
      done
      while :; do  # declared-VRAM gate
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
        [ "$free" -ge $((vram + margin)) ] && break
        sleep 30
      done
      echo "[worker $wid] launch tag=$tag (declared ${vram}MB, free ${free}MB)"
      "${run_env[@]}" bash -c "$cmd" &
      pids+=($!); ptags+=("$tag")
      sleep "$settle"
    else
      echo "[worker $wid] start tag=$tag ($(date -u +%FT%TZ))"
      "${run_env[@]}" bash -c "$cmd"; rc=$?
      echo "[worker $wid] end tag=$tag rc=$rc ($(date -u +%FT%TZ))"
      [ "$rc" -ne 0 ] && failed+=("$tag")
    fi
  done

  local i
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; rc=$?
    echo "[worker $wid] end tag=${ptags[$i]} rc=$rc"
    [ "$rc" -ne 0 ] && failed+=("${ptags[$i]}")
  done
  if [ "${#failed[@]}" -gt 0 ]; then
    echo "[worker $wid] FAILED tags: ${failed[*]}" >&2
    return 1
  fi
  echo "[worker $wid] complete (${#ROWS[@]} rows)"
  return 0
}
main "$@"; exit $?
