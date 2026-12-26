#!/usr/bin/env bash
# Runs ON A WORKER host from cron (/etc/cron.d/cctv-clip-transfer), every 15 minutes:
#   */15 * * * * root /usr/local/bin/cctv_worker_clip_transfer.sh >> /var/log/cctv-clip-transfer.log 2>&1
#
# Moves the 1-minute detection-clip recordings (pipeline/clip_recorder.py) to ECHS once the day's shifts are over:
#   <SRC>/<exam>/<YYYY-MM-DD>/<shift>/...  ->  ECHS_DIR/<exam>/<YYYY-MM-DD>/<shift>/...
# Folders of earlier days move on the next run; today's move only when the day gate (ops/clip_day_gate.py) says
# every shift of today has ended and nothing was written in the last few minutes. rsync deletes each local file
# only after it reached ECHS, so an interrupted run just continues next time. Main's /detection-clip/{uid} then
# finds the chunks on ECHS.
#
# Settings in /etc/default/cctv-clip-transfer (chmod 600, it holds the ECHS password):
#   CLIP_TRANSFER_ENABLED=1
#   ECHS_SSH_PASSWORD='...'
#   CLIP_RECORD_HOST_DIR=/data/cctv_local_images/clip_recordings   # host path of the container's CLIP_RECORD_ROOT
#   GATE_CMD="docker exec cctv_script_server_worker_1 python /app/ops/clip_day_gate.py"
#   optional: ECHS_HOST ECHS_PORT ECHS_USER ECHS_DIR CLIP_TRANSFER_BWLIMIT_KB
# Needs rsync and sshpass on the host.
set -uo pipefail
[ -f /etc/default/cctv-clip-transfer ] && . /etc/default/cctv-clip-transfer
[ "${CLIP_TRANSFER_ENABLED:-0}" = 1 ] || exit 0

SRC="${CLIP_RECORD_HOST_DIR:-/data/cctv_local_images/clip_recordings}"
ECHS_HOST="${ECHS_HOST:-172.31.102.10}"
ECHS_PORT="${ECHS_PORT:-2227}"
ECHS_USER="${ECHS_USER:-root}"
ECHS_DIR="${ECHS_DIR:-/data/cctv_recordings}"
GATE_CMD="${GATE_CMD:-docker exec ${SCRIPT_CONTAINER:-cctv_script_server_worker_1} python /app/ops/clip_day_gate.py}"

exec 9>/run/cctv-clip-transfer.lock
flock -n 9 || exit 0                                   # previous run still copying
[ -d "$SRC" ] || exit 0
[ -n "${ECHS_SSH_PASSWORD:-}" ] || { echo "$(date -Is) ECHS_SSH_PASSWORD not set, skipped"; exit 1; }
command -v sshpass >/dev/null && command -v rsync >/dev/null || { echo "$(date -Is) sshpass/rsync missing, skipped"; exit 1; }
export SSHPASS="$ECHS_SSH_PASSWORD"
SSH="ssh -p $ECHS_PORT -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30"

today=$(date +%F)
day_over=""                                            # asked once, only if a folder of today is waiting
moved=0; failed=0; started=$(date +%s)
cd "$SRC" || exit 1
for d in */*/*/; do                                    # <exam>/<date>/<shift>/
  [ -d "$d" ] || continue
  d=${d%/}
  date=$(cut -d/ -f2 <<<"$d")
  [[ $date =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || continue
  [[ "$date" > "$today" ]] && continue
  if [ "$date" = "$today" ]; then
    if [ -z "$day_over" ]; then
      if $GATE_CMD >/dev/null 2>&1; then day_over=1; else day_over=0; fi
    fi
    [ "$day_over" = 1 ] || continue
    [ -n "$(find "$d" -name '*.ts' -mmin -3 -print -quit)" ] && continue   # still being written
  fi
  [ -n "$(find "$d" -type f -print -quit)" ] || { find "$d" -depth -type d -empty -delete; continue; }
  if ! sshpass -e $SSH "$ECHS_USER@$ECHS_HOST" "mkdir -p '$ECHS_DIR/$d'"; then
    echo "$(date -Is) $d: cannot reach ECHS"; failed=$((failed + 1)); break
  fi
  rsync -rW --no-owner --no-group --remove-source-files --partial-dir=.rsync-partial --timeout=300 \
        --bwlimit="${CLIP_TRANSFER_BWLIMIT_KB:-0}" -e "sshpass -e $SSH" \
        "./$d/" "$ECHS_USER@$ECHS_HOST:$ECHS_DIR/$d/"
  rc=$?
  if [ "$rc" -eq 0 ]; then
    find "$d" -depth -type d -empty -delete
    moved=$((moved + 1))
  else
    echo "$(date -Is) $d: rsync rc=$rc, will retry next run"; failed=$((failed + 1))
  fi
done
find . -mindepth 1 -maxdepth 2 -type d -empty -not -name '.*' -delete 2>/dev/null   # empty <exam>/<date> folders
echo "$(date -Is) clip transfer: moved=$moved failed=$failed today_gate=${day_over:-not-asked} took=$(( $(date +%s) - started ))s"
