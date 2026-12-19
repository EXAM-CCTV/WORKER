#!/usr/bin/env bash
# Runs ON A WORKER host from cron (/etc/cron.d/cctv-frame-archive-sync), every 5 minutes.
# Copies the 15-minute slot frames (shift_frames/, written by the uptime service with FRAME_ARCHIVE=1)
# into main's shared tree ONLY in the gap between shifts: before every centre folder it asks the gate
# (camera-uptime-service/frame_archive_gate.py) whether any shift / classification / scheduled job is
# running (+-margin) and stops at once if so. Low rate limit, never deletes anything.
# FRAME_SYNC_ENABLED=0 in /etc/default/cctv-frame-archive-sync = off.
set -uo pipefail
[ -f /etc/default/cctv-frame-archive-sync ] && . /etc/default/cctv-frame-archive-sync
[ "${FRAME_SYNC_ENABLED:-1}" = 1 ] || exit 0
SRC="${LOCAL_IMAGES_DIR:-/data/cctv_local_images}/shift_frames"
DEST="${NFS_IMAGES_DIR:-/mnt/nfs/cctv_images}/shift_frames"
STATE=/var/lib/cctv-image-sync; mkdir -p "$STATE"
MARK="$STATE/frames.last"
exec 9>/run/cctv-frame-archive-sync.lock
flock -n 9 || exit 0
[ -d "$SRC" ] || exit 0
mountpoint -q "${NFS_IMAGES_DIR:-/mnt/nfs/cctv_images}" || { echo "$(date -Is) frames: NFS not mounted, skipped"; exit 1; }
# GATE_CMD: exit 0 = gap. Default = the uptime container's gate; hosts without one set GATE_CMD in the defaults file.
GATE_CMD="${GATE_CMD:-docker exec ${UPTIME_CONTAINER:-cctv_camera_uptime} python /svc/frame_archive_gate.py}"
gap() { $GATE_CMD >/dev/null 2>&1; }
gap || exit 0                                       # busy (or cannot tell): nothing moves
started=$(date +%s); [ -s "$MARK" ] || echo 0 > "$MARK"; last=$(cat "$MARK")
copied=0; ok=1
cd "$SRC" || exit 0
# centre folders (<exam>/<date>/<shift>/<tc>) holding a frame newer than the last complete pass
while IFS= read -r d; do
  gap || { echo "$(date -Is) frames: shift/job started, stopped after $copied folders"; ok=0; break; }
  rsync -rlW --size-only --no-owner --no-group --relative --bwlimit="${FRAME_SYNC_BWLIMIT_KB:-3000}" \
        --exclude '.*.tmp' --timeout=120 "./$d/" "$DEST/" 2>>"$STATE/frames-errors.log" || { rc=$?; [ "$rc" -eq 24 ] || ok=0; }
  copied=$((copied + 1))
done < <(find . -type f -name '*.jpg' -newermt "@$last" -printf '%P\n' 2>/dev/null | awk -F/ 'NF>=6{print $1"/"$2"/"$3"/"$4}' | sort -u)
[ "$ok" = 1 ] && echo "$started" > "$MARK"
echo "$(date -Is) frames: folders=$copied complete=$ok took=$(( $(date +%s) - started ))s"
