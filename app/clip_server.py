"""Standalone server for ONLY the detection-clip routes (same code as app/main.py), so the clip feature can go
live on main without restarting cctv-backend-fastapi (which would kill main's running pipelines).
Run: venv/bin/uvicorn app.clip_server:app --host 127.0.0.1 --port 8099  (pm2 name: cctv-clip-server)
Apache sends /cctv_dev/detection-clip/ here. Remove the Apache line + pm2 app once main fastapi has the route."""
import fcntl, os, re, heapq, logging, tempfile, threading, time, zlib
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Optional
import requests
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
from fastapi import FastAPI, Header
from fastapi.responses import FileResponse
from app.errors import register_error_handlers, AppHTTPException
from scripts.detection.utils.db_client import _get_connection
logger = logging.getLogger("clip_server")
app = FastAPI()
register_error_handlers(app)

# ── Detection video clips (accepted HLS detections; length per detection type: clip_store.lengths_for) ─────────────────
# Workers record 1-minute chunks of their HLS cameras (pipeline/clip_recorder.py, CLIP_RECORD=1). A clip is
# cut on request from, in order: this server's own recordings, the recordings on the worker that made the
# detection (its /recordings/clip route, found by gpu_id in CLIP_WORKERS / LOCAL_IMAGES_WORKERS), or ECHS
# once ops/worker_clip_transfer.sh has moved the day there. Built clips are cached by uid.
from app import clip_store  # noqa: E402
from starlette.background import BackgroundTask  # noqa: E402

_IST = timezone(timedelta(hours=5, minutes=30))
CLIP_CACHE_DIR = os.getenv("CLIP_CACHE_DIR") or os.path.join(os.path.dirname(clip_store.ROOT), "clip_cache")
# Wait after the clip's end before it is cut. 23 Dec 2026: 90 -> 20 s. The recorder writes every ~10 s piece as it
# arrives; on 22 Dec 98.2-98.8% of the pieces on the 4 CCE workers were on disk within 20 s. The rest: _build.
CLIP_READY_DELAY_S = int(os.getenv("CLIP_READY_DELAY_S", "20") or 20)
CLIP_SETTLE_S = int(os.getenv("CLIP_SETTLE_S", "120") or 120)      # after this no piece is still on its way
CLIP_SHORT_S = 3                                                   # shorter than expected by more = incomplete
CLIP_PREPARE = os.getenv("CLIP_PREPARE", "1").strip().lower() not in ("0", "false", "no", "off")
CLIP_PREPARE_MAX = 500
_CLIP_WORKERS = {}
for _pair in (os.getenv("CLIP_WORKERS") or os.getenv("LOCAL_IMAGES_WORKERS", "")).split(","):
    if "=" in _pair:
        _k, _v = _pair.split("=", 1)
        if _k.strip() and _v.strip():
            _CLIP_WORKERS[_k.strip()] = _v.strip()
# Recordings of finished exam days are moved off the detection workers into one archive worker (22 Dec 2026:
# worker-5, gpu 5), into the same clip_recordings tree its own /recordings/clip route reads. A clip the owning
# worker no longer has is fetched from there. Empty = no archive fallback.
CLIP_ARCHIVE_HOST = (os.getenv("CLIP_ARCHIVE_HOST", "192.168.19.46:8000") or "").strip()
_CLIP_UID_RE = re.compile(r"^[A-Za-z0-9-]{4,64}$")
_CLIP_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@contextmanager
def _file_lock(name: str):
    """Exclusive lock shared by the threads of every uvicorn worker of this server."""
    d = os.path.join(CLIP_CACHE_DIR, ".locks")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield


def _clip_lock(uid: str):
    return _file_lock(f"clip-{zlib.crc32(uid.encode()) % 256}")


def _clip_detection_row(uid: str):
    """(source, row) for this detection uid, or (None, None)."""
    conn = _get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT exam_id, shift_id, tc_code, ch_code, date_time, gpu_id, accepted_by_client, detection_type "
                        "FROM camera_report_hls WHERE unique_id = %s ORDER BY id DESC LIMIT 1", (uid,))
            row = cur.fetchone()
            if row:
                return "hls", row
            cur.execute("SELECT accepted_by_client FROM camera_report_rtsp WHERE unique_id = %s LIMIT 1", (uid,))
            row = cur.fetchone()
            return ("rtsp", row) if row else (None, None)
    finally:
        conn.close()


def _clip_from_worker(host: str, params: dict, out_path: str) -> bool:
    tmp = f"{out_path}.worker-{os.getpid()}-{threading.get_ident()}"
    try:
        with requests.get(f"http://{host}/recordings/clip", params=params, stream=True, timeout=(5, 240)) as r:
            if r.status_code != 200:
                return False
            with open(tmp, "wb") as f:
                for block in r.iter_content(1 << 16):
                    f.write(block)
        if os.path.getsize(tmp) == 0:
            return False
        os.replace(tmp, out_path)
        return True
    except Exception as e:
        logger.warning(f"[clip] worker {host} clip fetch failed: {e}")
        return False
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


@app.get("/recordings/clip")
def recordings_clip(exam: str, date: str, shift: str, ch: str, start: str, end: str):
    """Worker side: cut [start, end) of camera ch from THIS host's recordings. 404 when it has none."""
    if not _CLIP_DATE_RE.match(date):
        raise AppHTTPException("REQUEST_INVALID")
    try:
        t0, t1 = datetime.fromisoformat(start), datetime.fromisoformat(end)
    except ValueError:
        raise AppHTTPException("REQUEST_INVALID")
    if not (timedelta(0) < t1 - t0 <= timedelta(minutes=15)):
        raise AppHTTPException("REQUEST_INVALID")
    fd, out = tempfile.mkstemp(suffix=".mp4", prefix="clip-")
    os.close(fd)
    if not clip_store.clip_from_local(clip_store.ROOT, exam, date, shift, ch, t0, t1, out):
        os.remove(out)
        raise AppHTTPException("CLIP_NOT_FOUND")
    return FileResponse(out, media_type="video/mp4", background=BackgroundTask(os.remove, out))


class _Clip:
    """One accepted detection's video: where it is recorded, its window, its cache file."""

    def __init__(self, uid: str):
        if not _CLIP_UID_RE.match(uid):
            raise AppHTTPException("REQUEST_INVALID")
        source, row = _clip_detection_row(uid)
        if row is None:
            raise AppHTTPException("NOT_FOUND")
        if int(row.get("accepted_by_client") or 0) != 1:
            raise AppHTTPException("CLIP_NOT_ACCEPTED")
        if source != "hls":
            raise AppHTTPException("CLIP_SOURCE_UNSUPPORTED")
        try:
            center = datetime.strptime(str(row["date_time"]).strip(), "%d/%m/%Y %H:%M:%S")
        except ValueError:
            raise AppHTTPException("CLIP_NOT_FOUND")
        self.uid, self.row = uid, row
        self.date = center.strftime("%Y-%m-%d")
        self.start, self.end = clip_store.window_for(row.get("detection_type"), center)
        self.ready_at = self.end + timedelta(seconds=CLIP_READY_DELAY_S)
        self.settled_at = self.end + timedelta(seconds=CLIP_SETTLE_S)
        self.out = os.path.join(CLIP_CACHE_DIR, clip_store.cache_name(uid, row.get("detection_type")))


def _now() -> datetime:
    return datetime.now(_IST).replace(tzinfo=None)


def _build(clip: _Clip):
    """Cut the clip, under _clip_lock. Returns (path, keep): keep=True when it is the cache file. A clip cut within
    CLIP_SETTLE_S of its end that came out short may only be missing a piece that is still on its way: it is returned
    as a temporary file (keep=False), so a later request cuts it again. Raises CLIP_NOT_FOUND."""
    os.makedirs(CLIP_CACHE_DIR, exist_ok=True)
    row, start, end, out = clip.row, clip.start, clip.end, clip.out
    exam, shift, ch = row["exam_id"], row["shift_id"], row["ch_code"]
    gpu = str(row.get("gpu_id") if row.get("gpu_id") is not None else "")
    host = _CLIP_WORKERS.get(gpu) if gpu not in ("", "0") else None
    params = {"exam": exam, "date": clip.date, "shift": shift, "ch": ch,
              "start": start.isoformat(), "end": end.isoformat()}
    early = _now() < clip.settled_at
    tmp = f"{out}.new-{os.getpid()}-{threading.get_ident()}.mp4"
    ok = (clip_store.clip_from_local(clip_store.ROOT, exam, clip.date, shift, ch, start, end, tmp)
          or (host is not None and _clip_from_worker(host, params, tmp))
          or (CLIP_ARCHIVE_HOST and CLIP_ARCHIVE_HOST != host
              and _clip_from_worker(CLIP_ARCHIVE_HOST, params, tmp))
          or clip_store.clip_from_echs(exam, clip.date, shift, ch, start, end, tmp))
    if not ok:
        logger.info(f"[clip] {clip.uid}: no recording (exam={exam} shift={shift} ch={ch} {start}..{end} gpu={gpu})")
        raise AppHTTPException("CLIP_NOT_FOUND")
    if early:
        got = clip_store.duration_s(tmp)
        if got is None or got < (end - start).total_seconds() - CLIP_SHORT_S:
            return tmp, False
    os.replace(tmp, out)
    return out, True


@app.get("/detection-clip/{uid}")
def detection_clip(uid: str, authorization: Optional[str] = Header(None)):
    """Main side: the MP4 around an accepted detection (clip_store.lengths_for: invigilator 5 min before .. 10 s after,
    other types 90 s .. 90 s). Needs a signed-in user (the Node login JWT, same check as /fleet)."""
    from app.fleet_api import verify_login
    verify_login(authorization)
    clip = _Clip(uid)
    left = (clip.ready_at - _now()).total_seconds()
    if left > 0:
        raise AppHTTPException("CLIP_NOT_READY", headers={"Retry-After": str(int(left) + 1)},
                               message=f"The video for this detection will be ready after {clip.ready_at:%H:%M:%S}.")
    with _clip_lock(uid):
        path, keep = (clip.out, True) if os.path.exists(clip.out) else _build(clip)
    if keep:
        return FileResponse(path, media_type="video/mp4")
    return FileResponse(path, media_type="video/mp4", background=BackgroundTask(os.remove, path))


# ── cut at Accept ────────────────────────────────────────────────────────────
# The client page calls /prepare right after a successful Accept, so the video is usually cut before Play is pressed.
# One background thread per uvicorn worker, one cut at a time over all of them. Nothing depends on it: after a restart
# (the queue is in memory) or a failure, Play cuts the clip as before. CLIP_PREPARE=0 switches it off.
_prep_heap: list = []                    # (run at, uid)
_prep_uids: set = set()
_prep_cv = threading.Condition()
_prep_started = False


def _prepare_once(uid: str):
    """Cut this clip into the cache. Returns the time to try again, or None when done."""
    clip = _Clip(uid)
    if os.path.exists(clip.out):
        return None
    if _now() < clip.ready_at:
        return clip.ready_at
    with _file_lock("prepare"), _clip_lock(uid):
        if os.path.exists(clip.out):
            return None
        path, keep = _build(clip)
        if keep:
            return None
        os.remove(path)
        return clip.settled_at


def _prepare_loop():
    while True:
        with _prep_cv:
            while not _prep_heap or _prep_heap[0][0] > _now():
                _prep_cv.wait(1.0 if _prep_heap else None)
            _, uid = heapq.heappop(_prep_heap)
        again = None
        t0 = time.time()
        try:
            again = _prepare_once(uid)
            if again is None:
                logger.warning(f"[clip] {uid}: prepared in {time.time() - t0:.1f}s")
        except AppHTTPException as e:
            logger.warning(f"[clip] {uid}: not prepared ({e.code})")
        except Exception as e:
            logger.warning(f"[clip] {uid}: prepare failed: {e}")
        with _prep_cv:
            if again is not None:
                heapq.heappush(_prep_heap, (again + timedelta(seconds=1), uid))
            else:
                _prep_uids.discard(uid)


@app.post("/detection-clip/{uid}/prepare", status_code=202)
def prepare_clip(uid: str, authorization: Optional[str] = Header(None)):
    """Ask for this accepted detection's video to be cut in the background. Answers at once."""
    global _prep_started
    from app.fleet_api import verify_login
    verify_login(authorization)
    if not CLIP_PREPARE:
        return {"success": True, "queued": False}
    clip = _Clip(uid)
    with _prep_cv:
        if uid in _prep_uids or os.path.exists(clip.out):
            return {"success": True, "queued": uid in _prep_uids}
        if len(_prep_uids) >= CLIP_PREPARE_MAX:
            return {"success": True, "queued": False}
        if not _prep_started:
            threading.Thread(target=_prepare_loop, name="clip-prepare", daemon=True).start()
            _prep_started = True
        _prep_uids.add(uid)
        heapq.heappush(_prep_heap, (max(clip.ready_at, _now()), uid))
        _prep_cv.notify()
    return {"success": True, "queued": True}
