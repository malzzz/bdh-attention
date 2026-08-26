#!/bin/bash
# Verified drain: pull EVERYTHING, prove it arrived, then tear down.
#
# Written after 2026-08-17, when six checkpoints were lost because the
# operator pulled with `--exclude='*.pt'`, audited completeness against
# his own list of "which checkpoints matter", and passed `--force` to a
# guard that had correctly refused. The three defects that produced that
# are each addressed here:
#
#   1. NEVER exclude .pt. The fallback pull is the whole directory.
#   2. Completeness is verified against the REMOTE FILE LIST, not against
#      an operator's expectations. A check derived from the judgement it
#      is meant to verify is not a check.
#   3. Addresses are re-resolved per instance (p8ops/vast_resolve.py),
#      never read from the registry cache — an IP remap has now stranded
#      workers on two different vendors.
#
# Flaky links are handled by persistence, not by giving up: rsync
# --partial --append-verify in a bounded retry loop until every remote
# file has a local counterpart of identical size.
#
# Usage: drain_fleet.sh <label> [<label> ...]
#        drain_fleet.sh --destroy <label> ...   also tears down, but ONLY
#                                               after verification passes
set -u
REPO=/data/alchemical-rabbit/bdh-attention
PY=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
DESTROY=0
[ "${1:-}" = "--destroy" ] && { DESTROY=1; shift; }
cd "$REPO" || exit 1

overall=0
for label in "$@"; do
  echo "=== $label ==="
  addr=$(PYTHONPATH=. $PY p8ops/vast_resolve.py --addr "$label" 2>/dev/null)
  if [ -z "$addr" ]; then
    echo "  $label: no live address (already destroyed, or API down). SKIP."
    continue
  fi
  ip=${addr%:*}; port=${addr#*:}
  SSH="ssh -p $port -o StrictHostKeyChecking=no -o ConnectTimeout=25 -o ServerAliveInterval=15"
  RD=/workspace/bdh-attention/results/p8

  # Remote truth: every file with its size. This list, not a human, is
  # what "complete" is measured against.
  remote=$(ssh -n -p "$port" -o StrictHostKeyChecking=no -o ConnectTimeout=25 \
    "root@$ip" "cd $RD 2>/dev/null && find . -type f -printf '%s %p\n' | sort" 2>/dev/null)
  if [ -z "$remote" ]; then
    echo "  $label: could not list $RD — NOT destroying."; overall=1; continue
  fi
  n_remote=$(echo "$remote" | wc -l)
  echo "  remote: $n_remote file(s), $(echo "$remote" | awk '{s+=$1} END {printf "%.0f MB", s/1048576}')"

  # Pull everything, with resume, until it verifies. No excludes.
  for try in $(seq 1 12); do
    timeout 900 rsync -e "$SSH" -a --partial --append-verify \
      "root@$ip:$RD/" results/p8/ >/dev/null 2>&1
    missing=0; bad=0
    while read -r sz path; do
      [ -z "$sz" ] && continue
      lp="results/p8/${path#./}"
      if [ ! -f "$lp" ]; then missing=$((missing+1))
      elif [ "$(stat -c %s "$lp")" != "$sz" ]; then bad=$((bad+1)); fi
    done <<< "$remote"
    if [ "$missing" = 0 ] && [ "$bad" = 0 ]; then
      echo "  VERIFIED after $try attempt(s): $n_remote/$n_remote files, all sizes match"
      break
    fi
    echo "  attempt $try: $missing missing, $bad size-mismatched — retrying"
    [ "$try" = 12 ] && { echo "  $label: INCOMPLETE — NOT destroying"; overall=1; }
  done
  [ "$overall" = 1 ] && continue

  # Receipt only after verification, and it records what was verified.
  mkdir -p "$HOME/.config/vastai/fetched"
  iid=$(PYTHONPATH=. $PY -c "
import json,subprocess
d=json.loads(subprocess.run(['$PY'.replace('python','vastai'),'show','instances','--raw'],capture_output=True,text=True).stdout)
print(next((i['id'] for i in d if i.get('label')=='$label'), ''))" 2>/dev/null)
  [ -n "$iid" ] && printf '{"instance":"%s","label":"%s","addr":"%s","files":%s,"verified":"size-match-vs-remote-listing"}\n' \
    "$iid" "$label" "$addr" "$n_remote" > "$HOME/.config/vastai/fetched/$iid.done"

  if [ "$DESTROY" = 1 ]; then
    p8ops/vast_setup.sh destroy "$label" 2>&1 | grep -E "destroy instance|refus" | tail -1
  fi
done
exit $overall
