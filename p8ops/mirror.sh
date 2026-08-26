#!/bin/bash
# P8 results mirror (P8_DESIGN SS2.7 discipline; checkpoints are disk-only
# artifacts — the mirror IS their backup, so nothing is excluded).
# Usage: mirror.sh {local|lacie|all} [--src DIR] [--local-dest DIR]
#        [--lacie-dest DIR] [--dry-run]
#   local : same-host mirror on the / spindle, run after every run (cheap).
#   lacie : /mnt/lacie NFS automount, nightly or on demand. Mount failure is
#           WARN + retry-later exit 0 — never fatal, never blocks a queue.
# No --delete: a local deletion must never propagate to the backup.
# Overwrite protection: files rsync would overwrite are preserved under
# DEST/.overwritten/<UTC stamp>/ (--backup --backup-dir) — a tag reused
# across waves can no longer destroy the only backup of the earlier wave's
# checkpoint. Interrupted transfers stage in .rsync-partial (--partial-dir),
# never occupying a final filename with truncated bytes.
set -u
main() {
  local mode="${1:?usage: mirror.sh local|lacie|all [opts]}"
  shift
  local src=/data/alchemical-rabbit/bdh-attention/results
  local ldest=/home/mallory/bdh-mirror
  local ndest=/mnt/lacie/bdh-mirror
  local stamp; stamp=$(date -u +%Y%m%dT%H%M%SZ)
  local rflags=(-a --partial-dir=.rsync-partial --backup)
  while [ $# -gt 0 ]; do
    case "$1" in
      --src) src="$2"; shift ;;
      --local-dest) ldest="$2"; shift ;;
      --lacie-dest) ndest="$2"; shift ;;
      --dry-run) rflags+=(-n -v) ;;
      *) echo "mirror: unknown arg $1" >&2; return 2 ;;
    esac
    shift
  done
  [ -d "$src" ] || { echo "mirror: src $src missing" >&2; return 2; }

  do_local() {
    mkdir -p "$ldest" || return 1
    rsync "${rflags[@]}" --backup-dir="$ldest/.overwritten/$stamp" \
      "$src/" "$ldest/" || {
      echo "mirror: LOCAL FAILED ($src -> $ldest)" >&2; return 1; }
    echo "mirror: local OK -> $ldest"
  }
  do_lacie() {
    # stat triggers the automount; any failure here is retry-later, exit 0
    local parent; parent=$(dirname "$ndest")
    if ! timeout 20 stat -t "$parent" >/dev/null 2>&1; then
      echo "mirror: WARN lacie parent $parent not reachable (automount down?);"\
           "retry later" >&2
      return 0
    fi
    case "$ndest" in /mnt/*)
      local mnt; mnt=/mnt/$(echo "$ndest" | cut -d/ -f3)
      if ! mountpoint -q "$mnt"; then
        echo "mirror: WARN $mnt is not a mountpoint (automount failed);"\
             "refusing to fill the local disk; retry later" >&2
        return 0
      fi ;;
    esac
    mkdir -p "$ndest" 2>/dev/null || {
      echo "mirror: WARN cannot mkdir $ndest; retry later" >&2; return 0; }
    # NFS exports (macOS-hosted lacie) refuse chown/chgrp; content still
    # transfers but rsync exits 23 and the run reads as failed — drop
    # ownership/group preservation on this leg only.
    local nflags=("${rflags[@]}" --no-owner --no-group)
    if rsync "${nflags[@]}" --backup-dir="$ndest/.overwritten/$stamp" \
        "$src/" "$ndest/"; then
      echo "mirror: lacie OK -> $ndest"
    else
      echo "mirror: WARN lacie rsync failed; retry later" >&2
    fi
    return 0
  }

  case "$mode" in
    local) do_local ;;
    lacie) do_lacie ;;
    all) do_local; local rc=$?; do_lacie; return $rc ;;
    *) echo "mirror: mode must be local|lacie|all" >&2; return 2 ;;
  esac
}
main "$@"; exit $?
