#!/usr/bin/env bash
# Runs ON MAIN from cron (every 5 min). Pulls the B300 workers' 15-minute slot frames (CCE, written by
# pipeline/frame_archive.py into the shared results folder there) into main's shift_frames/ ONLY in the gap
# between shifts (same gate as the worker timers, evaluated on main's DB). One rsync per <exam>/<date>/<shift>
# folder, gate re-checked before each; low rate limit; never deletes. FRAME_SYNC_ENABLED=0 in
# /etc/default/cctv-frame-archive-sync turns it off.
set -uo pipefail
[ -f /etc/default/cctv-frame-archive-sync ] && . /etc/default/cctv-frame-archive-sync
[ "${FRAME_SYNC_ENABLED:-1}" = 1 ] || exit 0
REMOTE=b300:/localstorage/data/cctv_fleet/results/shared/shift_frames
DEST=/data/nfs/cctv_images/shift_frames
UP=/data/cctv_dev/cctv/camera-uptime-service
exec 9>/run/cctv-b300-frame-pull.lock; flock -n 9 || exit 0
gap() { (cd "$UP" && venv/bin/python frame_archive_gate.py) >/dev/null 2>&1; }
gap || exit 0
SSHO="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=20"
dirs=$($SSHO b300 "cd /localstorage/data/cctv_fleet/results/shared/shift_frames 2>/dev/null && find . -mindepth 3 -maxdepth 3 -type d -printf '%P\n'" 2>/dev/null) || exit 0
n=0; ok=1; start=$(date +%s)
for d in $dirs; do
  gap || { echo "$(date -Is) b300 frames: shift/job started, stopped after $n folders"; ok=0; break; }
  mkdir -p "$DEST/$d"
  timeout 600 rsync -rlW --size-only --no-owner --no-group --bwlimit="${FRAME_SYNC_BWLIMIT_KB:-3000}" --exclude '.*.tmp' --exclude '*.tmp' \
        -e "$SSHO" "$REMOTE/$d/" "$DEST/$d/" 2>>/var/log/cctv-b300-frame-pull.err || ok=0
  n=$((n + 1))
done
echo "$(date -Is) b300 frames: folders=$n complete=$ok took=$(( $(date +%s) - start ))s"
