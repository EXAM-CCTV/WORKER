"""Frame archive for HLS (CCE) cameras: one frame per camera per 15-minute clock slot.

Called from master_pipeline._hls_unified_capture for every decoded frame; after a cheap slot check the frame
is handed to ONE background thread that resizes, encodes and writes it, so capturing is never slowed down.
Layout (same as the uptime service's SSC frames):
    results/shift_frames/<exam>/<date>/<shift>/<tc_code>/hls_<ch_code>/<HHMM>.jpg
The first good frame of a slot wins; a black one is kept only until a good one arrives. Clock slots line up with
the shift-start slots because every shift starts on a quarter hour.
Rollback / off: FRAME_ARCHIVE=0 in the environment, or create the file results/shift_frames/.off (checked every 30 s).
Frames sit on the worker's disk; a gap-only timer copies them to main (script-server/ops).
"""
from __future__ import annotations

import logging
import os
import queue
import re
import threading
import time
from datetime import datetime

log = logging.getLogger("frame_archive")

_ENV_ON = os.getenv("FRAME_ARCHIVE", "1").strip().lower() not in ("0", "false", "no", "off")
INTERVAL = max(60, int(os.getenv("FRAME_ARCHIVE_INTERVAL_S", "900") or 900))
WIDTH = max(320, int(os.getenv("FRAME_ARCHIVE_WIDTH", "960") or 960))
QUALITY = int(os.getenv("FRAME_ARCHIVE_JPEG_QUALITY", "80") or 80)
ROOT = os.getenv("FRAME_ARCHIVE_ROOT") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "shift_frames")
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")

_q: "queue.Queue" = queue.Queue(maxsize=48)
_state: dict = {}            # (exam, shift, ch, slot) -> 1 black frame queued/saved, 2 good frame queued/saved
_lock = threading.Lock()
_started = False
_off_checked = 0.0
_off = False


def _slug(v, max_len, fallback):
    return _SAFE.sub("_", str(v or ""))[:max_len].strip("_") or fallback


def rel_path(exam, date, shift, tc_code, ch_code, hhmm) -> str:
    return f"{exam}/{date}/{shift}/{_slug(tc_code, 40, 'no_tc')}/hls_{_slug(ch_code, 70, 'camera')}/{hhmm}.jpg"


def slot_of(ts: float, interval: int = INTERVAL):
    """(slot number, 'HHMM', 'YYYY-MM-DD') of the clock slot containing ts (local time)."""
    n = int(ts // interval)
    d = datetime.fromtimestamp(n * interval)
    return n, d.strftime("%H%M"), d.strftime("%Y-%m-%d")


def _is_off() -> bool:
    global _off_checked, _off
    now = time.time()
    if now - _off_checked > 30:
        _off_checked = now
        _off = (not _ENV_ON) or os.path.exists(os.path.join(ROOT, ".off"))
    return _off


def _black(frame) -> bool:
    try:
        small = frame[::24, ::24]
        return float(small.mean()) < 10 and float(small.std()) < 12
    except Exception:
        return False


def _writer():
    import cv2

    while True:
        key, path, frame = _q.get()
        try:
            h, w = frame.shape[:2]
            if w > WIDTH:
                frame = cv2.resize(frame, (WIDTH, max(1, int(h * WIDTH / w))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), QUALITY])
            if not ok:
                raise ValueError("encode failed")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(buf.tobytes())
            os.replace(tmp, path)
        except Exception as exc:                      # never let archiving disturb detection
            log.warning("frame archive write failed (%s): %s", path, exc)
            with _lock:
                _state.pop(key, None)                 # let the next visit of this slot try again
        finally:
            _q.task_done()


def archive_frame(cfg: dict, frame) -> None:
    """Cheap when the slot is already stored (a dict lookup)."""
    global _started
    try:
        if frame is None or _is_off():
            return
        ch = cfg.get("ch_no") or cfg.get("camera_no") or cfg.get("camera_id")
        exam = cfg.get("exam_id", "0")
        shift = cfg.get("shift_id") or os.environ.get("SHIFT_ID", "0")
        if not ch:
            return
        slot, hhmm, date = slot_of(time.time())
        key = (exam, shift, ch, slot)
        black = _black(frame)
        with _lock:
            prev = _state.get(key, 0)
            if prev == 2 or (prev == 1 and black):
                return
            if len(_state) > 300000:
                _state.clear()
            _state[key] = 1 if black else 2
        if not _started:
            with _lock:
                if not _started:
                    threading.Thread(target=_writer, daemon=True, name="frame-archive").start()
                    _started = True
        path = os.path.join(ROOT, rel_path(exam, date, shift, cfg.get("tc_code") or cfg.get("TC_CODE"), ch, hhmm))
        try:
            _q.put_nowait((key, path, frame))
        except queue.Full:                            # busy writer: try again on a later visit
            with _lock:
                if prev:
                    _state[key] = prev
                else:
                    _state.pop(key, None)
    except Exception as exc:
        log.debug("frame archive skipped: %s", exc)
