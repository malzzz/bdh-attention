#!/bin/bash
# P8 fleet adapter: Vast.ai (vendor decision 2026-08-16 — future waves move
# off RunPod's ~40% lemon rate). Drop-in equivalent of the RunPod setup
# scripts from the worker's perspective: same rsync/manifest/detached
# worker.sh launch, same registry line format, and bootstrap.py's sm_89
# assert still gates every run (Vast hosts carry varied drivers — the assert
# is the contract, this script only pre-filters offers).
#
# *** LIVE since 2026-08-16 ~22:57Z (vg2 wave); see README §Vast status. ***
# Every call is key-gated on ~/.config/vastai/api_key (VAST_KEY_FILE to
# override); the CLI syntax below is validated against vastai 1.5.4 --help
# and --curl offline. First use with a real key: ONE smoke instance + the
# anchor bench (README "Vast.ai lane" checklist) before any full wave.
#
# Usage:
#   vast_setup.sh up --manifest M.jsonl --workers "0 1 2" [--name-prefix p8v]
#     [--suffix b] [--corpus] [--anchor|--anchor-advisory] [--dry-run]
#     [--registry FILE] [--query 'Q'] [--image IMG] [--disk GB] [--max-dph X]
#   vast_setup.sh anchor NAME_OR_ID [NAME_OR_ID ...] [--registry FILE]
#   vast_setup.sh fetch  NAME_OR_ID [NAME_OR_ID ...] [--registry FILE]
#     [--dest DIR]
#   vast_setup.sh destroy NAME_OR_ID [NAME_OR_ID ...] [--force]
#     [--registry FILE]
#   vast_setup.sh list [--registry FILE]
#
# up:      one Vast instance per worker id; each gets the repo (minus
#          results/), the manifest, and a detached `worker.sh MANIFEST W`.
#          With --anchor, p8ops/anchor_bench.py runs on the fresh instance
#          BEFORE the worker is launched (the anchor cannot be a manifest
#          row: LPT sorts by -est_minutes, so a 6-minute row is scheduled
#          LAST) and a failing anchor blocks that worker's launch;
#          --anchor-advisory records the anchor but never blocks.
#          --dry-run stops before `create instance` (search + selection +
#          the exact create command are printed; ssh-key registration is
#          reported, not performed).
# anchor:  run the anchor bench on an instance that is already up (the
#          README smoke-instance step 4; same code path as up --anchor).
#          The record lands in results/p8/bench/ on the instance and is
#          pulled straight back to the repo (referee residual F6).
# fetch:   rsync the run artifacts BACK from an instance — results/p8/**
#          {ckpt_,full_}*.pt, *.jsonl, *.log, *.txt, plus /workspace/
#          worker*.log — and write a fetch receipt. `results/` is excluded
#          from the push, so nothing on an instance is ever mirrored until
#          it is fetched: mirror.sh can only back up what was pulled.
# destroy: per-instance teardown (vastai destroy instance) by registry name
#          or raw numeric instance id. REFUSES unless that instance has a
#          completed fetch receipt; --force overrides (for an instance the
#          operator knows holds nothing, or one that can no longer be
#          reached). This refusal exists because 8zf_gpt_s2 completed
#          (val_bpb 0.61112), was destroyed unfetched, and cost the C-ii
#          probe its third control run — results/p8/ops_incidents.md.
# Registry lines: NAME|INSTANCE_ID|IP:PORT (RunPod format; IP:PORT is `-`
# for a created instance that never reached launch — destroy it by name).
# Fetch receipts: <registry dir>/fetched/<INSTANCE_ID>.done (keyed by
# instance id, not name — retries share names, ids are unique).
#
# Env hooks: VAST_KEY_FILE (default ~/.config/vastai/api_key; NOTE the CLI's
# own stored-key default is the different file vast_api_key — this script
# always passes --api-key explicitly and never writes the CLI's store),
# VAST_SSH_KEY (default ~/.ssh/id_ed25519), VAST_PY (python env that hosts a
# pip-installed CLI; default bdh-poc venv, else python3), VAST_BIN (override
# the CLI invocation — tests only, like worker.sh's BDH_BOOTSTRAP),
# VAST_RSYNC (override the rsync invocation — tests only).
#
# rsync transport rule: every rsync here uses PLAIN `ssh` in -e. `ssh -n`
# redirects stdin from /dev/null, which is right for a detached exec and
# fatal for rsync (the protocol runs over that stdin). -n belongs on the
# exec calls below and nowhere near a transfer.
#
# Immutability by construction (the phantom-twin lesson, as worker.sh): the
# whole script runs from main() with a same-line exit, so bash reads the
# file once and a live edit cannot change a running invocation.
set -u

IMAGE_DEFAULT="pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime"
# Offer filter (sm_89 lane): driver floor = bootstrap.py's cu126 floor;
# disk_space/direct_port_count added so `--disk 30 --ssh --direct` can be
# satisfied; the pre-registered gate remains bootstrap.py on the instance.
QUERY_DEFAULT='gpu_name=RTX_4090 num_gpus=1 verified=True rentable=True reliability>0.98 driver_version>=525.60.13 inet_down>200 disk_space>=30 direct_port_count>=2'

main() {
  local sub="${1:-}"
  case "$sub" in up|destroy|list|fetch|anchor) shift ;; *)
    echo "usage: vast_setup.sh up|anchor|fetch|destroy|list ... (see header)" >&2
    return 2 ;;
  esac
  local registry="$HOME/.config/vastai/registry.txt"
  local keyfile="${VAST_KEY_FILE:-$HOME/.config/vastai/api_key}"
  local sshkey="${VAST_SSH_KEY:-$HOME/.ssh/id_ed25519}"
  local repo; repo=$(dirname "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)")
  local manifest="" workers="" prefix="p8v" suffix="" corpus=0 dry=0
  local query="$QUERY_DEFAULT" image="$IMAGE_DEFAULT" disk=30 maxdph="0.60"
  local force=0 anchor=0 anchor_gate=1 destdir=""
  local -a targets=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --manifest) manifest="$2"; shift ;;
      --workers) workers="$2"; shift ;;
      --name-prefix) prefix="$2"; shift ;;
      --suffix) suffix="$2"; shift ;;
      --corpus) corpus=1 ;;
      --anchor) anchor=1 ;;
      --anchor-advisory) anchor=1; anchor_gate=0 ;;
      --dry-run) dry=1 ;;
      --force) force=1 ;;
      --dest) destdir="$2"; shift ;;
      --registry) registry="$2"; shift ;;
      --query) query="$2"; shift ;;
      --image) image="$2"; shift ;;
      --disk) disk="$2"; shift ;;
      --max-dph) maxdph="$2"; shift ;;
      -*) echo "vast_setup: unknown arg $1" >&2; return 2 ;;
      *) targets+=("$1") ;;
    esac
    shift
  done
  local regdir; regdir=$(dirname "$registry")
  local fetchdir="$regdir/fetched"
  local dest="${destdir:-$repo/results}"
  # tests-only override, the VAST_BIN pattern (deliberate word split)
  local -a rsync_cmd; read -r -a rsync_cmd <<< "${VAST_RSYNC:-rsync}"
  # ssh options shared by exec calls and by every rsync -e transport.
  # ServerAlive* keeps the ~6-minute anchor session and multi-GB checkpoint
  # transfers from being dropped by an idle-timeout NAT.
  local S="-o StrictHostKeyChecking=no -o ConnectTimeout=8"
  S="$S -o ServerAliveInterval=30 -o ServerAliveCountMax=10 -i $sshkey"

  if [ "$sub" = list ]; then
    echo "# registry: $registry"
    cat "$registry" 2>/dev/null || echo "(no registry yet)"
    return 0
  fi

  # ---- registry resolution / fetch / anchor helpers ----
  # resolve TARGET (registry name or raw instance id) -> "IID<TAB>IP:PORT".
  # The address is only taken from rows belonging to the resolved id: names
  # are reused across retries, and an old row's address would otherwise be
  # handed to a new instance.
  resolve_target() {
    awk -F'|' -v t="$1" '
      $1 == t || $2 == t { iid = $2; if ($3 != "-" && $3 != "") addr[iid] = $3 }
      END { if (iid == "") exit 1; print iid "\t" addr[iid] }
    ' "$registry" 2>/dev/null
  }

  # Pull run artifacts back from an instance. $1=label $2=iid $3=ip:port
  # Writes a receipt ONLY on a clean transfer — a failed fetch must keep
  # destroy refusing.
  do_fetch() {
    local t="$1" iid="$2" addr="$3"
    [ -n "$addr" ] || {
      echo "fetch: $t (instance $iid) has no ip:port in $registry —" \
           "it never reached launch, so there is nothing to pull." \
           "If you are certain: vast_setup.sh destroy $t --force" >&2
      return 1; }
    local fip=${addr%%:*} fport=${addr##*:}
    local stamp; stamp=$(date -u +%Y%m%dT%H%M%SZ)
    mkdir -p "$dest/p8" "$fetchdir" || return 1
    echo "fetch $t (instance $iid) from $fip:$fport -> $dest"
    # PLAIN ssh in -e (see the transport rule in the header): rsync speaks
    # its protocol over that stdin, and `ssh -n` would close it.
    local out rc=0
    out=$("${rsync_cmd[@]}" -rlptzv --partial-dir=.rsync-partial \
      --backup --backup-dir="$dest/.overwritten/$stamp" --prune-empty-dirs \
      -e "ssh $S -p $fport" \
      --exclude='p7/' \
      --include='*/' --include='ckpt_*.pt' --include='full_*.pt' \
      --include='*.jsonl' --include='*.log' --include='*.txt' \
      --exclude='*' \
      "root@$fip:/workspace/bdh-attention/results/" "$dest/" 2>&1) || rc=$?
    if [ "$rc" -ne 0 ]; then
      printf '%s\n' "$out" | tail -5 >&2
      echo "fetch: FAILED for $t (instance $iid, rsync rc=$rc) —" \
           "NOT writing a receipt; destroy will keep refusing" >&2
      return 1
    fi
    local n_pt n_all
    n_pt=$(printf '%s\n' "$out" | grep -cE '(^|/)(ckpt_|full_)[^/]*\.pt$')
    n_all=$(printf '%s\n' "$out" | grep -cE '^[^ ].*\.(pt|jsonl|log|txt)$')
    printf '%s\n' "$out" | grep -E '(^|/)(ckpt_|full_)[^/]*\.pt$' | \
      sed 's/^/  ckpt /'
    # the detached worker's own log lives outside the repo on the instance
    "${rsync_cmd[@]}" -rlptz -e "ssh $S -p $fport" \
      --include='worker*.log' --exclude='*' \
      "root@$fip:/workspace/" "$dest/p8/podlogs/$t/" >/dev/null 2>&1 || \
      echo "fetch: WARN no /workspace/worker*.log pulled for $t" >&2
    printf '{"instance":"%s","label":"%s","addr":"%s","utc":"%s",' \
      "$iid" "$t" "$addr" "$stamp" > "$fetchdir/$iid.done"
    printf '"dest":"%s","files":%s,"checkpoints":%s}\n' \
      "$dest" "${n_all:-0}" "${n_pt:-0}" >> "$fetchdir/$iid.done"
    [ "${n_all:-0}" -gt 0 ] || \
      echo "fetch: WARN $t transferred ZERO artifacts. A worker instance" \
           "writes at least results/p8/<tag>.log; zero means the worker" \
           "never started, or the remote repo is not at" \
           "/workspace/bdh-attention. Check before destroying." >&2
    echo "fetch OK: $t (instance $iid) — ${n_all:-0} files," \
         "${n_pt:-0} checkpoint(s); receipt $fetchdir/$iid.done"
    echo "  now: p8ops/mirror.sh all   (the mirror can only back up what" \
         "was fetched)"
    return 0
  }

  # Run the anchor bench on an instance and pull its record back.
  # $1=label $2=iid $3=ip:port ; returns the bench's own exit code.
  do_anchor() {
    local t="$1" iid="$2" addr="$3"
    [ -n "$addr" ] || {
      echo "anchor: $t (instance $iid) has no ip:port in $registry" >&2
      return 2; }
    local aip=${addr%%:*} aport=${addr##*:}
    local rec="results/p8/bench/vast_anchor_bench.$t.\$(hostname).txt"
    echo "=== anchor bench on $t (instance $iid) — ~6 min, before any" \
         "training row ==="
    local rc=0
    # shellcheck disable=SC2086
    ssh -n $S -p "$aport" "root@$aip" \
      "cd /workspace/bdh-attention && mkdir -p results/p8/bench && python p8ops/anchor_bench.py >> $rec 2>&1; rc=\$?; tail -14 $rec; exit \$rc" \
      || rc=$?
    # pull the record immediately: it is the F6 artifact and the instance
    # may not outlive the wave
    mkdir -p "$dest/p8/bench" || return 2
    # shellcheck disable=SC2086
    "${rsync_cmd[@]}" -rlptz -e "ssh $S -p $aport" \
      --include='vast_anchor_bench.*.txt' --exclude='*' \
      "root@$aip:/workspace/bdh-attention/results/p8/bench/" \
      "$dest/p8/bench/" || \
      echo "anchor: WARN could not pull the record for $t" >&2
    if [ "$rc" -eq 0 ]; then
      echo "$t: ANCHOR PASS (record -> $dest/p8/bench/)"
    else
      echo "$t: ANCHOR FAIL rc=$rc — this host's platform does not match" \
           "the 46.4 / 118.7 ms contract anchors within 10%, so the wave's" \
           "est_minutes are not calibrated for it (SLOW: lemon, destroy and" \
           "re-provision; FAST: re-price the schedule, then re-launch)." >&2
    fi
    return "$rc"
  }

  if [ "$sub" = fetch ] || [ "$sub" = anchor ]; then
    [ "${#targets[@]}" -gt 0 ] || {
      echo "vast_setup $sub: no NAME_OR_ID given" >&2; return 2; }
    local t res iid addr rc=0
    for t in "${targets[@]}"; do
      res=$(resolve_target "$t") || {
        echo "$sub: $t not in $registry" >&2; rc=1; continue; }
      IFS=$'\t' read -r iid addr <<< "$res"
      if [ "$sub" = fetch ]; then
        do_fetch "$t" "$iid" "$addr" || rc=1
      else
        do_anchor "$t" "$iid" "$addr" || rc=1
      fi
    done
    return "$rc"
  fi

  # ---- key gate (everything below talks to the API) ----
  if [ ! -f "$keyfile" ]; then
    echo "vast_setup: no API key at $keyfile" >&2
    echo "  Get one from the Vast console (Account > API Keys), then:" >&2
    echo "  mkdir -p ~/.config/vastai && (umask 077; cat > $keyfile)" >&2
    return 2
  fi
  local key; key=$(tr -d ' \n' < "$keyfile")
  [ -n "$key" ] || { echo "vast_setup: $keyfile is empty" >&2; return 2; }

  # ---- CLI resolution: PATH, then VAST_PY's env, then pip install ----
  local -a vast
  if [ -n "${VAST_BIN:-}" ]; then
    # tests-only override; deliberate word split
    read -r -a vast <<< "$VAST_BIN"
  else
    local vpy="${VAST_PY:-}"
    if [ -z "$vpy" ]; then
      if [ -x /data/alchemical-rabbit/bdh-poc/.venv/bin/python ]; then
        vpy=/data/alchemical-rabbit/bdh-poc/.venv/bin/python
      else vpy=python3; fi
    fi
    if command -v vastai >/dev/null 2>&1; then
      vast=("$(command -v vastai)")
    else
      local vdir; vdir=$(dirname "$(command -v "$vpy" || echo "$vpy")")
      if [ ! -x "$vdir/vastai" ]; then
        echo "vast_setup: installing vastai CLI into $vdir"
        "$vpy" -m pip install -q vastai || {
          echo "vast_setup: pip install vastai failed" >&2; return 2; }
      fi
      [ -x "$vdir/vastai" ] || {
        echo "vast_setup: no vastai at $vdir after install" >&2; return 2; }
      vast=("$vdir/vastai")
    fi
  fi

  if [ "$sub" = destroy ]; then
    [ "${#targets[@]}" -gt 0 ] || {
      echo "vast_setup destroy: no NAME_OR_ID given" >&2; return 2; }
    local t res iid addr rc=0
    for t in "${targets[@]}"; do
      # a name resolves to the LAST registry row (retries share names)
      res=$(resolve_target "$t") || res=""
      if [ -n "$res" ]; then
        IFS=$'\t' read -r iid addr <<< "$res"
      else
        case "$t" in
          ''|*[!0-9]*) echo "destroy: $t not in $registry" >&2; rc=1
                       continue ;;
          *) iid="$t" ;;    # raw id, never registered: still destroyable
        esac
      fi
      # ---- fetch precondition (results/ is never pushed, so an unfetched
      # instance is the ONLY copy of its checkpoints; 8zf_gpt_s2) ----
      if [ ! -f "$fetchdir/$iid.done" ]; then
        if [ "$force" != 1 ]; then
          echo "destroy: REFUSING $t (instance $iid) — no fetch receipt at" \
               "$fetchdir/$iid.done" >&2
          echo "  pull the artifacts first: vast_setup.sh fetch $t" >&2
          echo "  or, if you know the instance holds nothing:" \
               "vast_setup.sh destroy $t --force" >&2
          rc=1; continue
        fi
        echo "destroy: --force on $t (instance $iid) with NO fetch receipt" \
             "— everything on it is about to be unrecoverable" >&2
      else
        # what the receipt actually recorded, at the moment of no return
        echo "destroy: receipt $(head -1 "$fetchdir/$iid.done")"
      fi
      echo "destroy instance $iid ($t)"
      "${vast[@]}" destroy instance "$iid" -y --api-key "$key" --raw || rc=1
    done
    return "$rc"
  fi

  # ---- up ----
  [ -n "$manifest" ] && [ -f "$manifest" ] || {
    echo "vast_setup up: --manifest FILE required (got '$manifest')" >&2
    return 2; }
  [ -n "$workers" ] || {
    echo "vast_setup up: --workers \"0 1 2\" required" >&2; return 2; }
  local -a wids=()
  local w
  for w in ${workers//,/ }; do
    case "$w" in ''|*[!0-9]*)
      echo "vast_setup up: bad worker id '$w'" >&2; return 2 ;;
    esac
    wids+=("$w")
  done
  [ -f "$sshkey.pub" ] || {
    echo "vast_setup up: no ssh pubkey at $sshkey.pub" >&2; return 2; }
  local pub; pub=$(cut -d' ' -f1-2 < "$sshkey.pub")
  mkdir -p "$(dirname "$registry")"

  # ---- account ssh key: registered keys are injected at create time ----
  if "${vast[@]}" show ssh-keys --api-key "$key" --raw 2>/dev/null | \
       grep -qF "${pub#* }"; then
    echo "ssh key already registered on the account"
  elif [ "$dry" = 1 ]; then
    echo "[dry] would register ssh key: ${vast[*]} create ssh-key '<$sshkey.pub>'"
  else
    "${vast[@]}" create ssh-key "$(cat "$sshkey.pub")" -y --api-key "$key" || {
      echo "vast_setup: ssh-key registration failed" >&2; return 2; }
  fi

  # onstart: disable Vast's login auto-tmux, stage /workspace, install rsync
  # (the RunPod dockerStartCmd retry loop; sshd is injected by --ssh).
  local onstart='touch ~/.no_auto_tmux; mkdir -p /workspace; for i in 1 2 3 4 5; do apt-get update -qq && apt-get install -y -qq --no-install-recommends rsync && break; sleep 10; done'

  local mrem; mrem="/workspace/$(basename "$manifest")"
  local used_ids="" used_machines="" failed="" anchor_note=""
  if [ "$anchor" = 1 ]; then
    anchor_note=" -> anchor bench"
    [ "$anchor_gate" = 1 ] && anchor_note="$anchor_note (gates the launch)"
  fi
  local name offer ask machine dph drv geo iid addr ip port ok tail

  for w in "${wids[@]}"; do
    name="$prefix-w$w$suffix"
    echo "=== $name (worker $w) ==="

    # -- offer selection: cheapest fresh offer, one machine per worker
    # (machine diversity is the lemon-rate hedge) --
    offer=$("${vast[@]}" search offers "$query" -o 'dph' \
              --api-key "$key" --raw | \
      python3 -c '
import json, sys
used_a = set(sys.argv[1].split()); used_m = set(sys.argv[2].split())
maxdph = float(sys.argv[3])
try:
    offers = json.load(sys.stdin)
except Exception:
    sys.exit("no offers json (auth? network?)")
for o in offers:
    a, m = str(o.get("id")), str(o.get("machine_id"))
    dph = float(o.get("dph_total") or 0)
    if a in used_a or m in used_m or dph > maxdph:
        continue
    print("\t".join([a, m, f"{dph:.4f}",
                     str(o.get("driver_version")), str(o.get("geolocation")),
                     str(o.get("gpu_name")), str(o.get("reliability2"))]))
    break
' "$used_ids" "$used_machines" "$maxdph") || {
      echo "$name: offer search failed" >&2; failed="$failed $name"; continue; }
    [ -n "$offer" ] || {
      echo "$name: no offer matches query under \$$maxdph/hr" >&2
      failed="$failed $name"; continue; }
    IFS=$'\t' read -r ask machine dph drv geo _ _ <<< "$offer"
    used_ids="$used_ids $ask"; used_machines="$used_machines $machine"
    echo "$name offer=$ask machine=$machine \$$dph/hr driver=$drv geo=$geo"

    if [ "$dry" = 1 ]; then
      echo "[dry] ${vast[*]} create instance $ask --image $image --disk $disk" \
           "--ssh --direct --label $name --cancel-unavail --onstart-cmd '...'"
      echo "[dry] then: poll running -> ssh -> rsync repo$anchor_note ->" \
           "worker.sh $mrem $w"
      continue
    fi

    # -- create --
    iid=$("${vast[@]}" create instance "$ask" --image "$image" \
            --disk "$disk" --ssh --direct --label "$name" --cancel-unavail \
            --onstart-cmd "$onstart" --api-key "$key" --raw | \
      python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    d = {}
print(d.get("new_contract") or "" if d.get("success") else "")')
    [ -n "$iid" ] || {
      echo "$name: create failed on offer $ask (taken? --cancel-unavail?)" >&2
      failed="$failed $name"; continue; }
    echo "$name instance=$iid"
    echo "$name|$iid|-" >> "$registry"   # orphan-proof: recorded before ssh

    # -- poll to running + resolve direct ssh host/port --
    addr=""
    for _ in $(seq 1 40); do
      addr=$("${vast[@]}" show instance "$iid" --api-key "$key" --raw | \
        python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    d = {}
if d.get("actual_status") == "running":
    m = (d.get("ports") or {}).get("22/tcp") or []
    if d.get("public_ipaddr") and m:               # --direct mapping
        print(str(d["public_ipaddr"]) + ":" + str(m[0]["HostPort"]))
    elif d.get("ssh_host") and d.get("ssh_port"):  # proxy fallback
        print(str(d["ssh_host"]) + ":" + str(d["ssh_port"]))')
      [ -n "$addr" ] && break
      sleep 15
    done
    [ -n "$addr" ] || {
      echo "$name: never reached running (instance $iid) — investigate or:" \
           "vast_setup.sh destroy $name --force (no ssh address was ever" \
           "resolved, so there is nothing to fetch)" >&2
      failed="$failed $name"; continue; }
    ip=${addr%%:*}; port=${addr##*:}
    echo "$name ssh=$ip:$port"
    # recorded the moment it is known, not after launch: every failure path
    # below must still leave an instance that `fetch` and `destroy` can find
    echo "$name|$iid|$ip:$port" >> "$registry"

    # -- ssh up? (-n: no stdin steal in this loop) --
    ok=0
    for _ in $(seq 1 40); do
      # shellcheck disable=SC2086
      ssh -n $S -p "$port" "root@$ip" 'echo ok' >/dev/null 2>&1 && \
        { ok=1; break; }
      sleep 15
    done
    [ "$ok" -eq 1 ] || {
      echo "$name: sshd never accepted (instance $iid) — investigate or:" \
           "vast_setup.sh destroy $name --force (unreachable: nothing was" \
           "ever staged on it, so there is nothing to fetch)" >&2
      failed="$failed $name"; continue; }

    # -- rsync present? (onstart installs it async; verify, retry, then fatal)
    # shellcheck disable=SC2086
    ssh -n $S -p "$port" "root@$ip" 'for i in 1 2 3 4 5; do command -v rsync >/dev/null && exit 0; apt-get update -qq && apt-get install -y -qq --no-install-recommends rsync && exit 0; sleep 10; done; exit 1' || {
      echo "$name: rsync install failed on instance $iid" >&2
      failed="$failed $name"; continue; }

    # -- the RunPod flow, verbatim: repo minus results/, numpy, corpus,
    # manifest, detached worker (vg_retry2 ssh -n pattern) --
    rsync -rlptz -e "ssh $S -p $port" --exclude 'results/' \
      --exclude '.gpu.lock' --exclude '.git.lock' \
      "$repo/" "root@$ip:/workspace/bdh-attention/" || {
      echo "$name: rsync failed" >&2; failed="$failed $name"; continue; }
    # shellcheck disable=SC2086
    scp -q $S -P "$port" "$manifest" "root@$ip:$mrem" || {
      echo "$name: manifest scp failed" >&2; failed="$failed $name"; continue; }
    # -- anchor bench BEFORE the worker: the platform check has to precede
    # the training rows, and it cannot be a manifest row (LPT schedules the
    # shortest row LAST). The instance is already in the registry above, so
    # a failed anchor still leaves something fetchable and destroyable.
    if [ "$anchor" = 1 ]; then
      if ! do_anchor "$name" "$iid" "$ip:$port" && [ "$anchor_gate" = 1 ]; then
        echo "$name: NOT launching worker $w — anchor gate (use" \
             "--anchor-advisory to record the anchor without gating, or" \
             "re-run this worker id for a fresh host)" >&2
        failed="$failed $name"; continue
      fi
    fi
    if [ "$corpus" = 1 ]; then
      # hf CLI best-effort; prep_corpus.py falls back to urllib either way
      # shellcheck disable=SC2086
      ssh -n $S -p "$port" "root@$ip" "cd /workspace/bdh-attention && (pip -q install 'huggingface_hub[cli]' 2>&1 | tail -1; true) && python p8ops/prep_corpus.py 2>&1 | tail -2" || {
        echo "$name: corpus prep failed" >&2; failed="$failed $name"; continue; }
    fi
    # shellcheck disable=SC2086
    tail=$(ssh -n $S -p "$port" "root@$ip" "cd /workspace/bdh-attention && mkdir -p results/p8 && (python -c 'import numpy' 2>/dev/null || pip -q install numpy) && (nohup bash p8ops/worker.sh $mrem $w --cache-root /workspace/torchcache > /workspace/worker$w.log 2>&1 < /dev/null &) ; sleep 5; grep -E 'worker|bootstrap|start tag|FATAL' /workspace/worker$w.log | head -4")
    echo "$tail"
    case "$tail" in *FATAL*)
      echo "$name: bootstrap FATAL — lemon host (wrong driver/GPU)." \
           "Tear down and re-run this worker: vast_setup.sh fetch $name" \
           "(the worker log is the evidence) then destroy $name" >&2
      failed="$failed $name" ;;
    *) echo "$name launched worker $w" ;;
    esac
  done

  echo "VAST FLEET DONE registry=$registry"
  cat "$registry" 2>/dev/null
  echo "TEARDOWN ORDER: vast_setup.sh fetch <name> ... -> p8ops/mirror.sh all"
  echo "  -> vast_setup.sh destroy <name> ...  (destroy refuses unfetched)"
  [ -z "$failed" ] || { echo "FAILED:$failed" >&2; return 1; }
  return 0
}
main "$@"; exit $?
