#!/usr/bin/env bash
# Runs ON A WORKER host from cron (/etc/cron.d/cctv-image-sync), two parts:
#
#   cctv_worker_image_sync.sh detections   CONTINUOUS: every 2 s, copies the alert / classification images
#                                          finished since the last pass (each file ~1-3 s after it is saved).
#                                          Cron starts it every minute; flock keeps exactly one copy running,
#                                          and each run loops ~58 s, so the copying never stops.
#   cctv_worker_image_sync.sh uptime       once a minute: uptime frames (many, less urgent) with rsync.
#
# Images are saved on this host (LOCAL images mode: RESULTS_HOST_DIR / UPTIME_IMAGES_HOST_DIR =
# /data/cctv_local_images) and copied into main's shared tree through the NFS mount. Main's Detections
# watcher finds files by modification time, so copies get the CURRENT time. Until a file is copied,
# main fetches it from this worker's /serve-rtsp-detection-images route (LOCAL_IMAGES_FALLBACK).
# Never deletes anything.
set -uo pipefail
PART="${1:-detections}"
SRC="${LOCAL_IMAGES_DIR:-/data/cctv_local_images}"
DEST="${NFS_IMAGES_DIR:-/mnt/nfs/cctv_images}"
STATE=/var/lib/cctv-image-sync; mkdir -p "$STATE"
exec 9>"/run/cctv-image-sync-${PART}.lock"
flock -n 9 || exit 0                              # already running
mountpoint -q "$DEST" || { echo "$(date -Is) $PART: NFS not mounted at $DEST, skipped"; exit 1; }

if [ "$PART" = uptime ]; then
  start=$(date +%s)
  out=$(rsync -rlW --size-only --no-owner --no-group --bwlimit="${IMAGE_SYNC_BWLIMIT_KB:-6000}" \
        --exclude '*.fetch-*' --include '/uptime_frames/***' --include '/classification_frames/' \
        --include '/classification_frames/uptime/***' --exclude '*' --stats "$SRC/" "$DEST/" 2>&1)
  rc=$?
  echo "$(date -Is) uptime rc=$rc files=$(echo "$out" | sed -n 's/^Number of regular files transferred: //p') took=$(( $(date +%s) - start ))s"
  exit 0
fi

# detections: continuous incremental copy
MARK="$STATE/detections.last"                     # epoch (s) up to which files are already copied
[ -s "$MARK" ] || date -d '-10 min' +%s > "$MARK"
end=$(( $(date +%s) + 58 ))
copied=0
while [ "$(date +%s)" -lt "$end" ]; do
  last=$(cat "$MARK"); upto=$(( $(date +%s) - 1 ))      # files untouched for >= 1 s are complete
  if [ "$upto" -gt "$last" ]; then
    list=$(cd "$SRC" && find . \( -path ./clip_recordings -o -path ./clip_cache \) -prune -o \
             -type f -newermt "@$last" ! -newermt "@$upto" \
             ! -path './uptime_frames/*' ! -path './classification_frames/uptime/*' ! -name '*.fetch-*' \
             ! -path './monitor_tamper_homes/*' ! -path './monitor_tamper_frames/*' ! -path './monitor_tamper_alerts/*' ! -path './shift_frames/*' \
             ! -path './*_state/*' ! -path './proximity_repeat/*' ! -path './tablet_detection/registry/*' \
             -print 2>/dev/null)
    # (worker-side state - tamper home spots, tracker state, tablet desk registry - is read only on the worker;
    #  clip_recordings = 1-minute video chunks, kept on the worker (pruned: never scanned, never sent to main))
    if [ -n "$list" ]; then
      n=$(printf '%s\n' "$list" | wc -l)
      printf '%s\n' "$list" | rsync -rlW --no-owner --no-group --files-from=- "$SRC/" "$DEST/" 2>>"$STATE/errors.log"
      rc=$?
      # 24 = a file vanished meanwhile (fine). Any other failure: keep the mark, retry the same files next pass.
      if [ "$rc" -ne 0 ] && [ "$rc" -ne 24 ]; then sleep 2; continue; fi
      copied=$((copied + n))
    fi
    echo "$upto" > "$MARK"
  fi
  sleep 2
done
echo "$(date -Is) detections copied=$copied (continuous, 2 s passes)"
