"""Continuous 1-minute recording of this job's HLS cameras, for detection video clips.

Started by master_pipeline.main() next to the HLS capture: one ffmpeg per camera, stream copy (no decode, almost
no CPU), cut into clock-aligned 1-minute .ts chunks under app/clip_store.ROOT:
    <exam>/<YYYY-MM-DD>/<shift>/<tc_code>/hls_<ch_code>/<HH-MM-SS>.ts
A clip for an accepted detection is cut from these on request (app/main.py /detection-clip/{uid});
ops/worker_clip_transfer.sh moves them to ECHS once the day's shifts are over.

This opens a SECOND connection per camera to the HLS origin, beside the detection capture.

Off by default. CLIP_RECORD=1, or the file <ROOT>/.on, turns it on for jobs that start afterwards; the file
<ROOT>/.off stops it within ~30 s (and it resumes when the file goes). CLIP_RECORD_MAX_CAMERAS caps the cameras
recorded per job (0 = all). Recording pauses while the disk holding ROOT has less than CLIP_RECORD_MIN_FREE_GB free.

21 Dec 2026:
- HLS jobs only, and only the cameras of the scripts in CLIP_RECORD_SCRIPTS (default "intruder,invigilator";
  "*" = all), so a job without those scripts records nothing;
- optionally only cameras whose uploaded camera_category is in CLIP_RECORD_CATEGORIES (default "*" = all);
- for the whole job (CLIP_RECORD_WINDOW=job, default; intruder runs before the shift), or only inside the exam
  shift (CLIP_RECORD_WINDOW=shift: exam_shifts start..end + CLIP_AFTER_S + 60 s);
- one recorder per camera per host: a lock file per camera, so two jobs of the same shift never record the
  same camera twice (the second waits and takes over when the first ends);
- a camera that leaves the job's list (moved to another worker, FLEET_ASSIGNED=1) stops recording.
"""
from __future__ import annotations

import ctypes
import fcntl
import logging
import random
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta

_SCRIPT_SERVER = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _SCRIPT_SERVER not in sys.path:
    sys.path.insert(0, _SCRIPT_SERVER)

from app import clip_store  # noqa: E402

log = logging.getLogger("clip_recorder")

ENV_ENABLED = os.getenv("CLIP_RECORD", "0").strip().lower() in ("1", "true", "yes", "on")
# 21 Dec 2026 (ops): record only the cameras of these scripts (camera config "script_code"); "*" = every script
SCRIPTS = [c.strip().lower() for c in os.getenv("CLIP_RECORD_SCRIPTS", "intruder,invigilator").split(",") if c.strip()]
ALL_SCRIPTS = any(c in ("*", "all") for c in SCRIPTS)
CATEGORIES = [c.strip().lower() for c in os.getenv("CLIP_RECORD_CATEGORIES", "*").split(",") if c.strip()]
ALL_CATEGORIES = any(c in ("*", "all") for c in CATEGORIES)
WINDOW_MODE = os.getenv("CLIP_RECORD_WINDOW", "job").strip().lower()          # job | shift
PRE_S = float(os.getenv("CLIP_RECORD_PRE_S", "0") or 0)
POST_S = float(os.getenv("CLIP_RECORD_POST_S", str(clip_store.CLIP_AFTER_S + 60)) or 0)
MAX_CAMERAS = int(os.getenv("CLIP_RECORD_MAX_CAMERAS", "0") or 0)
MIN_FREE_GB = float(os.getenv("CLIP_RECORD_MIN_FREE_GB", "20") or 20)
SEGMENT_S = 60
RETRY_S = float(os.getenv("CLIP_RECORD_RETRY_S", "10") or 10)
REFRESH_S = float(os.getenv("CLIP_RECORD_REFRESH_S", "60") or 60)
FFMPEG_RW_TIMEOUT_US = 15_000_000
DROP_AFTER = int(os.getenv("CLIP_RECORD_DROP_AFTER", "2") or 2)
# 21 Dec 2026: each ffmpeg (re)start resolves the camera's HLS URL on the TCS portal (g01.tcsion.com). 53 cameras
# resolving at once, retried every 10 s, made the portal refuse this host (SSL EOF) - the detection's own lookups
# too. So: one lookup at a time per HOST (file lock, all jobs together), RESOLVE_GAP_S between lookups, and a
# camera whose lookup or stream fails backs off 30 s, 60 s, ... up to FAIL_BACKOFF_MAX_S.
RESOLVE_GAP_S = float(os.getenv("CLIP_RECORD_RESOLVE_GAP_S", "2") or 2)
FAIL_BACKOFF_S = float(os.getenv("CLIP_RECORD_FAIL_BACKOFF_S", "30") or 30)
FAIL_BACKOFF_MAX_S = float(os.getenv("CLIP_RECORD_FAIL_BACKOFF_MAX_S", "300") or 300)
MIN_RUN_OK_S = 90                                   # an ffmpeg run shorter than this counts as a failure

_PR_SET_PDEATHSIG = 1


def _die_with_parent():
    """ffmpeg gets SIGTERM if the thread that started it dies, so a killed pipeline never leaves
    recorders running on its own."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass


_pause_cache = {"t": 0.0, "why": None}
_pause_lock = threading.Lock()


def _paused() -> str | None:
    """Reason recording should not run now, or None. Checked at most every 30 s for all cameras together."""
    with _pause_lock:
        now = time.time()
        if now - _pause_cache["t"] >= 30:
            _pause_cache["why"] = _pause_reason()
            _pause_cache["t"] = now
            if _pause_cache["why"]:
                log.warning("[clip] recording paused: %s", _pause_cache["why"])
        return _pause_cache["why"]


def _pause_reason() -> str | None:
    if os.path.exists(os.path.join(clip_store.ROOT, ".off")):
        return "off file"
    try:
        os.makedirs(clip_store.ROOT, exist_ok=True)
        free_gb = shutil.disk_usage(clip_store.ROOT).free / 1e9
    except OSError as e:
        return f"cannot use {clip_store.ROOT}: {e}"
    if free_gb < MIN_FREE_GB:
        return f"low disk ({free_gb:.1f} GB free < {MIN_FREE_GB:g})"
    return None


def _cam_key(c) -> str:
    return str(c.get("ch_no") or c.get("camera_no") or c.get("camera_id"))


def _resolve_throttled(resolve, url, stop_check, gap_s=None):
    """resolve(url) under a host-wide lock, at most one lookup per RESOLVE_GAP_S on this host."""
    path = os.path.join(clip_store.ROOT, ".resolve.lock")
    os.makedirs(clip_store.ROOT, exist_ok=True)
    with open(path, "a") as f:
        while True:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if stop_check():
                    return None
                time.sleep(0.2)
        try:
            return resolve(url)
        finally:
            time.sleep(RESOLVE_GAP_S if gap_s is None else gap_s)   # still holding the lock: spaces lookups out
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def enabled() -> bool:
    return ENV_ENABLED or os.path.exists(os.path.join(clip_store.ROOT, ".on"))


def _db():
    from utils.db_client import _get_connection
    return _get_connection()


def _lookup_categories(pks):
    """{camera_links_hls.id: camera_category lower-case} for these ids (one query)."""
    pks = sorted({int(p) for p in pks if str(p).strip().isdigit()})
    if not pks:
        return {}
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id, camera_category FROM camera_links_hls WHERE id IN (%s)" % ",".join(["%s"] * len(pks)),
                        pks)
            rows = cur.fetchall()
    finally:
        conn.close()
    out = {}
    for r in rows:
        rid, cat = (r["id"], r["camera_category"]) if isinstance(r, dict) else (r[0], r[1])
        out[int(rid)] = str(cat or "").strip().lower()
    return out


def _lookup_shift(shift_id):
    """(start 'HH:MM:SS', end 'HH:MM:SS') of exam_shifts.id, or None."""
    if not str(shift_id or "").strip().isdigit():
        return None
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT start_time, end_time FROM exam_shifts WHERE id = %s", (int(shift_id),))
            r = cur.fetchone()
    finally:
        conn.close()
    if not r:
        return None
    st, en = (r["start_time"], r["end_time"]) if isinstance(r, dict) else (r[0], r[1])
    return (str(st), str(en)) if st is not None and en is not None else None


def _to_today(hms: str, now: datetime) -> datetime:
    h, m, sec = (int(float(x)) for x in (str(hms).split(":") + ["0", "0"])[:3])
    return now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(hours=h, minutes=m, seconds=sec)


def in_window(bounds, now: datetime) -> bool:
    """True when now is inside [start - PRE_S, end + POST_S] of the shift (bounds = ('HH:MM:SS', 'HH:MM:SS'))."""
    if not bounds:
        return True
    start, end = _to_today(bounds[0], now), _to_today(bounds[1], now)
    if end <= start:                                    # overnight shift
        if now < start - timedelta(seconds=PRE_S) and now <= end + timedelta(seconds=POST_S):
            start -= timedelta(days=1)
        else:
            end += timedelta(days=1)
    return start - timedelta(seconds=PRE_S) <= now <= end + timedelta(seconds=POST_S)


class ClipRecorder:
    def __init__(self, exam_id, shift_id, reload_fn=None):
        self.exam_id = str(exam_id or os.environ.get("EXAM_ID", "0"))
        self.shift_id = str(shift_id or os.environ.get("SHIFT_ID", "0"))
        self.reload_fn = reload_fn
        self.stop_event = threading.Event()
        self.threads: dict[str, threading.Thread] = {}
        self.cam_stop: dict[str, threading.Event] = {}
        self.procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self._cat_cache: dict[int, str] = {}
        self._bounds = None
        self._bounds_ok = False
        self._window_cache = {"t": 0.0, "ok": True}
        self._missing: dict[str, int] = {}

    # ── which cameras, when ──────────────────────────────────────────────────
    def _wanted(self, cameras):
        """The cameras to record: with a URL, deduped by camera key, of a recorded category."""
        out = {}
        for c in cameras or []:
            if not (c.get("cctv_url") or c.get("stream_url") or c.get("url")):
                continue
            if str(c.get("link_type") or "HLS").upper() != "HLS":
                continue
            if not ALL_SCRIPTS and str(c.get("script_code") or "").strip().lower() not in SCRIPTS:
                continue
            out.setdefault(_cam_key(c), c)
        if ALL_CATEGORIES or not out:
            return out
        need = [c.get("camera_id_pk") for c in out.values()
                if str(c.get("camera_id_pk") or "").isdigit() and int(c["camera_id_pk"]) not in self._cat_cache]
        if need:
            try:
                self._cat_cache.update(_lookup_categories(need))
            except Exception as e:
                log.warning("[clip] camera category lookup failed (%s); recording none this round", e)
                return {}
        keep = {}
        for k, c in out.items():
            pk = str(c.get("camera_id_pk") or "")
            cat = self._cat_cache.get(int(pk)) if pk.isdigit() else str(c.get("camera_category") or "").lower()
            if cat in CATEGORIES:
                keep[k] = c
        return keep

    def _in_window(self) -> bool:
        if WINDOW_MODE == "job":
            return True
        now = time.time()
        if now - self._window_cache["t"] < 20:
            return self._window_cache["ok"]
        if not self._bounds_ok:
            try:
                self._bounds = _lookup_shift(self.shift_id)
                self._bounds_ok = True
            except Exception as e:
                log.warning("[clip] shift window lookup failed (%s); recording for the whole job", e)
                self._bounds, self._bounds_ok = None, True
        ok = in_window(self._bounds, datetime.now())
        self._window_cache = {"t": now, "ok": ok}
        return ok

    # ── supervisor ───────────────────────────────────────────────────────────
    def start(self, cameras):
        wanted = self._wanted(cameras)
        self._add(wanted)
        t = threading.Thread(target=self._refresh_loop, name="ClipRecorder-refresh", daemon=True)
        t.start()
        log.info("[clip] recording %d of %d HLS camera(s) (scripts=%s, categories=%s, window=%s %s) in %ds chunks under %s",
                 len(self.threads), len(cameras or []), "*" if ALL_SCRIPTS else ",".join(SCRIPTS),
                 "*" if ALL_CATEGORIES else ",".join(CATEGORIES),
                 WINDOW_MODE, self._bounds if self._bounds_ok else "?", SEGMENT_S, clip_store.ROOT)

    def _add(self, wanted: dict):
        for k, c in wanted.items():
            if k in self.threads:
                continue
            if MAX_CAMERAS > 0 and len(self.threads) >= MAX_CAMERAS:
                log.info("[clip] CLIP_RECORD_MAX_CAMERAS=%d reached; camera %s not recorded", MAX_CAMERAS, k)
                continue
            ev = threading.Event()
            t = threading.Thread(target=self._record_camera, args=(dict(c), ev), name=f"Clip-{k}", daemon=True)
            self.threads[k] = t
            self.cam_stop[k] = ev
            t.start()
            time.sleep(0.05)                      # stagger the opens

    def _drop(self, keys):
        for k in keys:
            ev = self.cam_stop.pop(k, None)
            self.threads.pop(k, None)
            if ev is not None:
                ev.set()
            with self._lock:
                p = self.procs.get(k)
            if p is not None:
                self._end(p)

    def refresh(self, cameras):
        """Re-apply a fresh camera list: start new cameras, stop the ones no longer in it."""
        wanted = self._wanted(cameras)
        missing = [k for k in list(self.threads) if k not in wanted]
        for k in list(self._missing):
            if k not in missing:
                self._missing.pop(k, None)
        gone = []
        for k in missing:                       # 2 refreshes in a row: a short outage does not stop it
            self._missing[k] = self._missing.get(k, 0) + 1
            if self._missing[k] >= DROP_AFTER:
                gone.append(k)
                self._missing.pop(k, None)
        if gone:
            self._drop(gone)
            log.info("[clip] %d camera(s) left this job -> stopped", len(gone))
        before = len(self.threads)
        self._add(wanted)
        if len(self.threads) > before:
            log.info("[clip] %d new camera(s) -> recording %d", len(self.threads) - before, len(self.threads))

    def _refresh_loop(self):
        while not self.stop_event.wait(REFRESH_S):
            if self.reload_fn is None:
                continue
            try:
                cams = self.reload_fn()
            except Exception as e:
                log.warning("[clip] camera re-read failed: %s", e)
                continue
            if cams is None:
                continue
            try:
                self.refresh(cams)
            except Exception as e:
                log.warning("[clip] refresh failed: %s", e)

    def stop(self, timeout=10):
        self.stop_event.set()
        with self._lock:
            procs = list(self.procs.values())
        for p in procs:
            self._end(p)
        deadline = time.time() + timeout
        for p in procs:
            try:
                p.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                p.kill()
        log.info("[clip] stopped (%d recorder(s))", len(procs))

    @staticmethod
    def _end(p):
        if p.poll() is None:
            try:
                p.send_signal(signal.SIGINT)      # ffmpeg closes the current chunk cleanly
            except Exception:
                pass

    # ── one camera ───────────────────────────────────────────────────────────
    def _wait(self, cam_ev, s) -> bool:
        """Sleep s seconds; True when this camera or the whole recorder was stopped."""
        end = time.time() + s
        while time.time() < end:
            if self.stop_event.is_set() or cam_ev.is_set():
                return True
            time.sleep(min(1.0, max(0.05, end - time.time())))
        return self.stop_event.is_set() or cam_ev.is_set()

    def _record_camera(self, cfg, cam_ev=None):
        cam_ev = cam_ev or threading.Event()
        k = _cam_key(cfg)
        exam_id = str(cfg.get("exam_id") or self.exam_id)
        lock_dir = os.path.join(clip_store.ROOT, ".locks")
        lock_path = os.path.join(lock_dir, f"{clip_store.slug(exam_id, 20, 'x')}_{clip_store.camera_folder(k)}.lock")
        lock_f = None
        fails = 0
        try:
            while not (self.stop_event.is_set() or cam_ev.is_set()):
                if _paused() or not self._in_window():
                    if self._wait(cam_ev, 30):
                        break
                    continue
                if lock_f is None:                       # one recorder per camera on this host
                    try:
                        os.makedirs(lock_dir, exist_ok=True)
                        f = open(lock_path, "a")
                        try:
                            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                            lock_f = f
                        except OSError:
                            f.close()
                            if self._wait(cam_ev, 5):    # another job records it; take over when it ends
                                break
                            continue
                    except OSError as e:
                        log.debug("[clip] %s: lock failed: %s", k, e)
                        if self._wait(cam_ev, RETRY_S):
                            break
                        continue
                ok = self._record_once(cfg, k, exam_id, cam_ev)
                fails = 0 if ok else fails + 1
                wait_s = RETRY_S if ok else min(FAIL_BACKOFF_MAX_S, FAIL_BACKOFF_S * (2 ** (fails - 1)))
                if self._wait(cam_ev, wait_s * (1 + random.random() * 0.2)):
                    break
        finally:
            if lock_f is not None:
                try:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
                    lock_f.close()
                except OSError:
                    pass

    def _record_once(self, cfg, k, exam_id, cam_ev):
        """One ffmpeg run for this camera, until it exits, the day changes, recording pauses or it is stopped."""
        from tcs_hls_utils import extract_hls_streaming_url

        initial = cfg.get("cctv_url") or cfg.get("stream_url") or cfg.get("url")
        tc_code = cfg.get("tc_code") or cfg.get("TC_CODE") or ""
        log_dir = os.path.join(clip_store.ROOT, ".logs")
        try:
            hls = _resolve_throttled(extract_hls_streaming_url, initial,
                                     lambda: self.stop_event.is_set() or cam_ev.is_set())
        except Exception as e:
            log.debug("[clip] %s: resolve failed: %s", k, e)
            hls = None
        if not hls:
            return False
        if self.stop_event.is_set() or cam_ev.is_set():
            return True

        date = datetime.now().strftime("%Y-%m-%d")
        out_dir = os.path.join(clip_store.ROOT, clip_store.camera_rel(exam_id, date, self.shift_id, tc_code, k))
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
               "-rw_timeout", str(FFMPEG_RW_TIMEOUT_US), "-i", hls,
               "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
               "-f", "segment", "-segment_time", str(SEGMENT_S), "-segment_atclocktime", "1",
               "-reset_timestamps", "1", "-strftime", "1",
               os.path.join(out_dir, "%H-%M-%S.ts")]
        started = time.time()
        with open(os.path.join(log_dir, f"{clip_store.slug(exam_id, 20, 'x')}_{self.shift_id}_{clip_store.camera_folder(k)}.log"), "wb") as errf:
            try:
                p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errf,
                                     preexec_fn=_die_with_parent)
            except Exception as e:
                log.warning("[clip] %s: ffmpeg did not start: %s", k, e)
                return False
            with self._lock:
                self.procs[k] = p
            try:
                while p.poll() is None:
                    if self._wait(cam_ev, 2):
                        break
                    if datetime.now().strftime("%Y-%m-%d") != date or _paused() or not self._in_window():
                        break                 # new day -> new folder; paused; shift over
                self._end(p)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            finally:
                with self._lock:
                    self.procs.pop(k, None)
        ran = time.time() - started
        if not (self.stop_event.is_set() or cam_ev.is_set()):
            log.debug("[clip] %s: ffmpeg exited rc=%s after %.0fs", k, p.returncode, ran)
        return ran >= MIN_RUN_OK_S or self.stop_event.is_set() or cam_ev.is_set()


# ── segment flow (21 Dec 2026, default) ──────────────────────────────────────
# CLIP_RECORD_MODE=segment: no second connection. A recorded camera (HLS, one of CLIP_RECORD_SCRIPTS) is held open
# on workers/hls_segment_reader.py by the detection capture itself, and every .ts segment it downloads is appended
# to the camera's 1-minute file here (raw MPEG-TS concatenates cleanly). CLIP_RECORD_MODE=ffmpeg = ClipRecorder above.
MODE = os.getenv("CLIP_RECORD_MODE", "segment").strip().lower()
SEG_RESOLVE_GAP_S = float(os.getenv("CLIP_RECORD_SEG_RESOLVE_GAP_S", "0.5") or 0.5)
SEG_QUEUE_MAX = int(os.getenv("CLIP_RECORD_SEG_QUEUE", "3000") or 3000)


def records_camera(cfg) -> bool:
    """True when this HLS camera config is recorded in segment mode (its scripts include a recorded one)."""
    if MODE != "segment" or not enabled():
        return False
    if str(cfg.get("link_type") or "HLS").upper() != "HLS":
        return False
    scripts = {str(x).strip().lower() for x in (cfg.get("enabled_scripts") or [cfg.get("script_code")]) if x}
    return ALL_SCRIPTS or bool(scripts & set(SCRIPTS))


def throttled_resolver(resolve, url, gap_s=None):
    """resolve(url) through the host-wide portal lock (see _resolve_throttled), gap SEG_RESOLVE_GAP_S."""
    gap = SEG_RESOLVE_GAP_S if gap_s is None else gap_s

    def _r():
        try:
            return _resolve_throttled(resolve, url, lambda: False, gap_s=gap)
        except Exception as e:
            log.debug("[clip] resolve failed: %s", e)
            return None
    return _r


import queue as _queue  # noqa: E402

_seg_q: "_queue.Queue" = _queue.Queue(maxsize=SEG_QUEUE_MAX)
_seg_writer_started = False
_seg_writer_lock = threading.Lock()
_seg_stats = {"written": 0, "dropped": 0, "files": 0}


def _seg_writer_loop():
    while True:
        sink, seq, wall_start, dur, data = _seg_q.get()
        try:
            sink._write(seq, wall_start, dur, data)
            _seg_stats["written"] += 1
        except Exception as e:
            log.debug("[clip] segment write failed: %s", e)


def _ensure_writer():
    global _seg_writer_started
    with _seg_writer_lock:
        if not _seg_writer_started:
            threading.Thread(target=_seg_writer_loop, name="ClipSegWriter", daemon=True).start()
            _seg_writer_started = True


class SegmentSink:
    """One camera's recording from the segment reader's downloads: append each segment to <HH-MM-SS>.ts of the
    clock minute it starts in (file named by its first segment's start). A new file at a new minute, after a
    lost segment / stream restart, or a new day. Writes happen on one background thread per process; a full
    queue drops the segment (the capture never waits on disk). One writer per camera per host (lock file)."""

    def __init__(self, exam_id, shift_id, tc_code, ch_no):
        self.exam_id = str(exam_id or os.environ.get("EXAM_ID", "0"))
        self.shift_id = str(shift_id or os.environ.get("SHIFT_ID", "0"))
        self.tc_code = str(tc_code or "")
        self.key = str(ch_no)
        self.f = None
        self.cur = None             # (date, minute) of the open file
        self.last_seq = None
        self.lock_f = None
        self.lock_retry_at = 0.0
        self.closed = False
        _ensure_writer()

    def on_segment(self, seq, wall_start, dur, data):
        if self.closed or not data:
            return
        try:
            _seg_q.put_nowait((self, seq, wall_start, dur, data))
        except _queue.Full:
            _seg_stats["dropped"] += 1

    def _own(self) -> bool:
        if self.lock_f is not None:
            return True
        if time.time() < self.lock_retry_at:
            return False
        lock_dir = os.path.join(clip_store.ROOT, ".locks")
        os.makedirs(lock_dir, exist_ok=True)
        f = open(os.path.join(lock_dir, f"{clip_store.slug(self.exam_id, 20, 'x')}_{clip_store.camera_folder(self.key)}.lock"), "a")
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.lock_f = f
            return True
        except OSError:
            f.close()
            self.lock_retry_at = time.time() + 30          # another job on this host records it
            return False

    def _write(self, seq, wall_start, dur, data):
        if self.closed:
            return
        if _paused():
            self._close_file()
            return
        if not self._own():
            return
        t = datetime.fromtimestamp(wall_start)
        cur = (t.strftime("%Y-%m-%d"), t.strftime("%H-%M"))
        contiguous = self.last_seq is not None and seq == self.last_seq + 1
        if self.f is None or cur != self.cur or not contiguous:
            self._close_file()
            out_dir = os.path.join(clip_store.ROOT, clip_store.camera_rel(self.exam_id, cur[0], self.shift_id,
                                                                          self.tc_code, self.key))
            os.makedirs(out_dir, exist_ok=True)
            self.f = open(os.path.join(out_dir, t.strftime("%H-%M-%S") + ".ts"), "ab")
            self.cur = cur
            _seg_stats["files"] += 1
        self.f.write(data)
        self.f.flush()
        self.last_seq = seq

    def _close_file(self):
        if self.f is not None:
            try:
                self.f.close()
            except OSError:
                pass
        self.f, self.cur = None, None

    def close(self):
        """Called by the capture when the camera stops; the queued segments are still written first."""
        def _fin():
            self.closed = True
            self._close_file()
            if self.lock_f is not None:
                try:
                    fcntl.flock(self.lock_f.fileno(), fcntl.LOCK_UN)
                    self.lock_f.close()
                except OSError:
                    pass
                self.lock_f = None
        try:
            _seg_q.put((_Closer(_fin), 0, 0.0, 0, b"x"), timeout=5)
        except _queue.Full:
            _fin()


class _Closer:
    def __init__(self, fn):
        self.fn = fn

    def _write(self, *a):
        self.fn()


def start_recorder(cameras, exam_id, shift_id, reload_fn=None):
    """ffmpeg mode only (CLIP_RECORD_MODE=ffmpeg): start the per-camera ffmpeg recorder; returns it or None.
    In segment mode (default) the capture records through SegmentSink and this does nothing."""
    if MODE != "ffmpeg":
        return None
    if not enabled():
        return None
    if not shutil.which("ffmpeg"):
        log.warning("[clip] CLIP_RECORD=1 but ffmpeg is not installed; not recording")
        return None
    rec = ClipRecorder(exam_id, shift_id, reload_fn)
    if not rec._wanted(cameras):
        log.info("[clip] no camera of scripts %s in this job; not recording", "*" if ALL_SCRIPTS else ",".join(SCRIPTS))
        return None
    rec.start(cameras)
    return rec
