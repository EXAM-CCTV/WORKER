#main.py
import asyncio
import re
import os
import time
import threading
import heapq
import shutil
import tempfile
import openpyxl
from openpyxl.styles import Font
from pydantic import BaseModel
from datetime import datetime, timedelta, timezone, time as dt_time
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote
from typing import Optional, List
import socketio
import requests
import json
from fastapi import FastAPI, HTTPException, Request, Response, Header
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import httpx

from app.config import HTTP_PORT, MAIN_BACKEND_URL, POLL_INTERVAL_MS, SCRIPTS_DIR, WORKER_ID, WORKER_NAME
from app.logger import logger
from app.errors import register_error_handlers, AppHTTPException
from app.log_manager import log_manager
from app.poller import poller_service, is_main_worker
from app.gpu_monitor import get_local_gpu_stats_data
from scripts.detection.utils.db_client import get_hls_camera_by_ch_code, get_rtsp_camera_by_id, get_hls_cameras, get_rtsp_cameras, get_rtsp_camera_by_device_and_ch, _get_connection

# Import legacy pipeline functionality from the old backend
from scripts.detection.backend.schemas import (
    StartRequest, StopRequest, StatusResponse as AnalyticsStatusResponse, MessageResponse
)
from scripts.detection.backend.pipeline_manager import (
    start_analytics, stop_analytics, status_analytics,
    cleanup_old_pipelines, processes, ALL_ANALYTICS
)

# How often the watch loop wakes. Each wake does a cheap INCREMENTAL scan
# (only files newer than the last scan, via directory-mtime pruning), so this
# can be short without re-walking the whole ~200k-file history every time.
DETECTION_SCAN_INTERVAL_SECONDS = 3
# Periodically fall back to a FULL rescan so deletions / anything the
# incremental pass missed are reconciled into the snapshot + date index.
# 16 Dec 2026: this ran every 300 s INSIDE the watch loop; with ~1.8M files and main's RAM full it took
# ~5 min, during which no live alert was sent and the list did not update. Now once a night, in its own task.
DETECTION_FULL_RESCAN_HOUR = int(os.getenv("DETECTION_FULL_RESCAN_HOUR", "3"))
# Look-back overlap (s) applied to the incremental mtime cutoff so we never miss
# a file because of clock skew or NFS attribute-cache lag. The snapshot diff
# (new = recent − known) prevents the overlap from re-emitting anything.
DETECTION_SCAN_MTIME_OVERLAP = 30
# These folders hold 300-500k files in one directory (2-20 s to read): each gets its own watch loop.
DETECTION_BIG_TYPES = ("entry_exit", "crowd_five")
known_detection_files = {}
# Secondary index: type_key → date_str → Set[tagged_path]
# Allows O(k) date-filtered lookups instead of O(N) full scans.
known_detection_by_date: dict = {}

# ==========================================
# GPU Monitoring Configuration
# ==========================================
# Load GPU workers from environment or use defaults
def _load_gpu_workers():
    """Load GPU worker configuration from environment variables or defaults."""
    import json
    
    # Try to load from JSON environment variable first
    gpu_workers_json = os.getenv("GPU_WORKERS_JSON")
    if gpu_workers_json:
        try:
            return json.loads(gpu_workers_json)
        except json.JSONDecodeError:
            logger.warning("Failed to parse GPU_WORKERS_JSON, using defaults")
    
    # Build from individual environment variables
    workers = []
    
    # Master/Main worker (always localhost) - uses main HTTP_PORT, not separate port
    workers.append({
        "id": WORKER_ID,
        "name": WORKER_NAME,
        "ip": "localhost",
        "port": HTTP_PORT  # Use main server port
    })
    
    # Additional workers from environment
    total_workers = int(os.getenv("TOTAL_WORKERS", 4))
    for i in range(1, total_workers):
        worker_ip = os.getenv(f"WORKER_{i}_IP")
        if worker_ip:
            workers.append({
                "id": f"worker-{i}",
                "name": os.getenv(f"WORKER_{i}_NAME", f"Worker {i}"),
                "ip": worker_ip,
                "port": int(os.getenv(f"WORKER_{i}_PORT", HTTP_PORT))  # Default to HTTP_PORT
            })
    
    # If no additional workers configured, use hardcoded defaults for backward compatibility
    if len(workers) == 1:
        workers.extend([
            {"id": "worker-1", "name": "Worker 1", "ip": "192.168.19.43", "port": HTTP_PORT},
            {"id": "worker-2", "name": "Worker 2", "ip": "192.168.19.42", "port": HTTP_PORT},
            {"id": "worker-3", "name": "Worker 3", "ip": "192.168.19.41", "port": HTTP_PORT},
        ])
    
    return workers

GPU_WORKERS = _load_gpu_workers()

# Per-worker state for flap suppression: track consecutive failures and last good data
_worker_fail_count: dict[str, int] = {}
_worker_last_good: dict[str, dict] = {}
_WORKER_OFFLINE_THRESHOLD = 2  # mark offline only after this many consecutive failures


def _epoch_ms(value) -> Optional[int]:
    if not value:
        return None
    if hasattr(value, "timestamp"):
        return int(value.timestamp() * 1000)
    try:
        numeric = float(value)
        return int(numeric * 1000) if numeric < 10_000_000_000 else int(numeric)
    except Exception:
        try:
            return int(datetime.fromisoformat(str(value)).timestamp() * 1000)
        except Exception:
            return None


# In-memory camera index — loaded at startup by _init_camera_index() and reloaded every
# CAMERA_INDEX_REFRESH_S by _camera_index_refresher(), so manual re-labels show up.
# Keys: (exam_id, device_id, camera_no) and (device_id, camera_no) for RTSP; ch_no str for HLS.
# The same camera exists once per exam (19, 42, 43 ...) with different labels, so a
# lookup must use the detection's exam; (device_id, camera_no) is only a fallback.
# This replaces per-request DB queries (50 queries × 27 ms = 1.4 s → 50 × 0 ms = ~0 ms).
_rtsp_cam_index: dict = {}
_hls_cam_index: dict = {}
CAMERA_INDEX_REFRESH_S = int(os.environ.get("CAMERA_INDEX_REFRESH_S", "300"))


def _init_camera_index():
    """Bulk-load all active cameras into memory in a single query per table.
    Builds new dicts and swaps them in, so readers never see a half-built index."""
    global _rtsp_cam_index, _hls_cam_index
    try:
        rtsp_idx, hls_idx = {}, {}
        conn = _get_connection()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT exam_id, device_id, camera_no, camera_name, centre_name, city, state, "
                "tc_code, cctv_url, classification FROM camera_links_rtsp WHERE is_active=1 "
                "ORDER BY exam_id, id"
            )
            rtsp_rows = cur.fetchall()
            for row in rtsp_rows:
                dev = str(row.get("device_id") or "")
                cam = str(row.get("camera_no") or "")
                exam = str(row.get("exam_id") or "")
                if dev and cam:
                    rtsp_idx[(exam, dev, cam)] = row
                    rtsp_idx[(dev, cam)] = row
                if cam:
                    rtsp_idx.setdefault(("", cam), row)

            cur.execute(
                "SELECT exam_id, shift_id, ch_code, camera_name, centre_name, city, state, "
                "tc_code, cctv_url, camera_category FROM camera_links_hls WHERE is_active=1"
            )
            for row in cur.fetchall():
                ch = str(row.get("ch_code") or "")
                if ch:
                    hls_idx[ch] = row
        conn.close()
        _rtsp_cam_index, _hls_cam_index = rtsp_idx, hls_idx
        logger.info(f"Camera index: {len(rtsp_rows)} RTSP rows → {len(rtsp_idx)} keys")
    except Exception as e:
        logger.error(f"Camera index init failed: {e}")


async def _camera_index_refresher():
    while True:
        await asyncio.sleep(CAMERA_INDEX_REFRESH_S)
        await asyncio.to_thread(_init_camera_index)


def _camera_meta_for_ch(ch_no: str, exam_date_iso: str = "") -> dict:
    if not ch_no:
        return {}
    hit = _hls_cam_index.get(ch_no)
    if hit is not None:
        return hit
    # Fallback to DB if index empty (e.g. init failed)
    return get_hls_camera_by_ch_code(ch_no, exam_date_iso) or {}


@lru_cache(maxsize=4096)
def _camera_meta_for_rtsp_pk(camera_id_pk: int) -> dict:
    if not camera_id_pk:
        return {}
    return get_rtsp_camera_by_id(camera_id_pk) or {}


def _camera_meta_for_rtsp_device_ch(device_id: str, camera_no: str, exam_id=None) -> dict:
    if not camera_no:
        return {}
    if device_id and exam_id:
        hit = _rtsp_cam_index.get((str(exam_id), device_id, camera_no))
        if hit is not None:
            return hit
    if device_id:
        hit = _rtsp_cam_index.get((device_id, camera_no))
        if hit is not None:
            return hit
    # Try camera_no-only key (covers the fallback path)
    hit = _rtsp_cam_index.get(("", camera_no))
    if hit is not None:
        return hit
    # Last resort: DB (handles cameras added after startup)
    if device_id:
        result = get_rtsp_camera_by_device_and_ch(device_id, camera_no)
        if result:
            return result
    try:
        conn = _get_connection()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM camera_links_rtsp WHERE camera_no = %s AND is_active=1 LIMIT 1",
                (camera_no,)
            )
            row = cur.fetchone()
        conn.close()
        return row or {}
    except Exception as e:
        logger.error(f"RTSP camera lookup by camera_no failed: {e}")
        return {}


def _shift_names_for_ids(shift_ids) -> dict:
    ids = []
    for shift_id in shift_ids:
        if shift_id in (None, ""):
            continue
        try:
            ids.append(int(shift_id))
        except (TypeError, ValueError):
            continue

    ids = sorted(set(ids))
    if not ids:
        return {}

    conn = None
    try:
        conn = _get_connection()
        with conn.cursor() as cur:
            fmt = ",".join(["%s"] * len(ids))
            cur.execute(
                f"SELECT id, shift_name FROM exam_shifts WHERE id IN ({fmt})",
                tuple(ids),
            )
            return {row.get("id"): row.get("shift_name") for row in cur.fetchall()}
    except Exception as e:
        logger.error(f"Shift name lookup failed: {e}")
        return {}
    finally:
        if conn:
            conn.close()


def _user_names_for_ids(user_ids) -> dict:
    """Resolve a set of user ids to display names in one query.

    Returns {id: full_name or username}. Used to show "Pushed by" on client
    detections without a per-row DB lookup."""
    ids = []
    for user_id in user_ids:
        if user_id in (None, ""):
            continue
        try:
            ids.append(int(user_id))
        except (TypeError, ValueError):
            continue

    ids = sorted(set(ids))
    if not ids:
        return {}

    conn = None
    try:
        conn = _get_connection()
        with conn.cursor() as cur:
            fmt = ",".join(["%s"] * len(ids))
            cur.execute(
                f"SELECT id, full_name, username FROM users WHERE id IN ({fmt})",
                tuple(ids),
            )
            return {
                row.get("id"): (row.get("full_name") or row.get("username"))
                for row in cur.fetchall()
            }
    except Exception as e:
        logger.error(f"User name lookup failed: {e}")
        return {}
    finally:
        if conn:
            conn.close()


def _to_hm(value):
    """Normalise an exam_shifts time column to zero-padded 'HH:MM'.

    MySQL TIME comes back from PyMySQL as a datetime.timedelta, whose str() is
    NOT zero-padded ('8:30:00' for 08:30). Slicing that to 5 chars yielded
    '8:30:', which compares lexicographically ABOVE every real 'HH:MM' stamp, so
    a morning shift's window rejected all of its own detections."""
    if value is None:
        return None
    if isinstance(value, timedelta):
        total = int(value.total_seconds()) % 86400
        return f"{total // 3600:02d}:{(total % 3600) // 60:02d}"
    if isinstance(value, (dt_time, datetime)):
        return f"{value.hour:02d}:{value.minute:02d}"
    text = str(value).strip()
    match = re.match(r'^(\d{1,2}):(\d{2})', text)
    if not match:
        return None
    return f"{int(match.group(1)):02d}:{match.group(2)}"


_SHIFT_WINDOW_CACHE: dict = {}
_SHIFT_WINDOW_TTL_S = 300
_SHIFT_PRE_WINDOW_MAX_MIN = 6 * 60   # never reach further back than this before the shift start


def _resolve_shift_window(shift_id):
    """Return (start_hm, end_hm) as 'HH:MM' for a shift, or (None,None).

    Detections are filtered by shift via this TIME WINDOW rather than a stored
    shift tag — every detection has a timestamp, but historical rows often lack a
    reliable shift_id (NULL / per-execution value), so time is the robust key.

    4 Dec 2026: the window is widened to the shift's own scheduled detection jobs
    (pre-shift crowd entry/exit, monitor tamper, intruder... run before the exam
    starts), so a shift filter shows everything detected for that shift. Scene
    classification is ignored (it makes no detections). Capped at 6 h before."""
    if not shift_id:
        return (None, None)
    key = int(shift_id)
    hit = _SHIFT_WINDOW_CACHE.get(key)
    if hit and time.time() - hit[0] < _SHIFT_WINDOW_TTL_S:
        return hit[1]
    conn = None
    try:
        conn = _get_connection()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT start_time, end_time FROM exam_shifts WHERE id = %s LIMIT 1",
                (key,),
            )
            row = cur.fetchone()
            jobs = None
            if row:
                cur.execute(
                    """SELECT MIN(a.custom_start_time) AS s, MAX(a.custom_end_time) AS e
                         FROM shift_script_assignments a JOIN scripts sc ON sc.id = a.script_id
                        WHERE a.shift_id = %s AND a.is_active = 1
                          AND sc.script_id NOT IN ('vision', 'vision_classification')
                          AND a.custom_start_time IS NOT NULL AND a.custom_end_time IS NOT NULL
                          AND a.custom_start_time <= a.custom_end_time""",
                    (key,),
                )
                jobs = cur.fetchone()
        if not row:
            return (None, None)

        sw_start, sw_end = _to_hm(row.get("start_time")), _to_hm(row.get("end_time"))
        if jobs and sw_start and sw_end and sw_start <= sw_end:
            j_start, j_end = _to_hm(jobs.get("s")), _to_hm(jobs.get("e"))
            if j_start and j_start < sw_start:
                sh, sm = map(int, sw_start.split(":"))
                floor_min = max(sh * 60 + sm - _SHIFT_PRE_WINDOW_MAX_MIN, 0)
                floor_hm = f"{floor_min // 60:02d}:{floor_min % 60:02d}"
                sw_start = max(j_start, floor_hm)
            if j_end and j_end > sw_end:
                sw_end = j_end
        out = (sw_start, sw_end)
        _SHIFT_WINDOW_CACHE[key] = (time.time(), out)
        return out
    except Exception as e:
        logger.error(f"Shift window lookup failed for shift_id={shift_id}: {e}")
        return (None, None)
    finally:
        if conn:
            conn.close()


def _apply_shift_window(shift_id, start_time, end_time):
    """Fold a shift's time window into existing start/end time bounds (intersection)."""
    if not shift_id:
        return start_time, end_time
    sw_start, sw_end = _resolve_shift_window(shift_id)
    if sw_start:
        start_time = max(start_time, sw_start) if start_time else sw_start
    if sw_end:
        end_time = min(end_time, sw_end) if end_time else sw_end
    return start_time, end_time


def _attach_shift_names(items) -> None:
    """In-place: ensure every item carrying a shift_id also has a human-readable
    shiftName. Resolves exam_shifts in ONE query for the whole page, so detection
    cards (grid + list) reliably show the shift even when the camera_report row's
    shift_id was NULL but the filename embedded it."""
    needing = [it.get("shift_id") for it in items if it.get("shift_id") and not it.get("shiftName")]
    if not needing:
        return
    name_map = _shift_names_for_ids(needing)
    if not name_map:
        return
    for it in items:
        sid = it.get("shift_id")
        if not sid or it.get("shiftName"):
            continue
        try:
            nm = name_map.get(int(sid))
        except (TypeError, ValueError):
            nm = None
        if nm:
            it["shiftName"] = nm
            it["shift_name"] = nm


def _enrich_detection_item_from_report(item: dict, conn=None) -> dict:
    uid = item.get("uid")
    if not uid:
        return item

    source = item.get("source")
    if source == "rtsp":
        tables = ["camera_report_rtsp"]
    elif source == "hls":
        tables = ["camera_report_hls"]
    else:
        tables = ["camera_report_hls", "camera_report_rtsp"]

    # Reuse a caller-provided connection (the watch loop opens ONE per cycle and
    # passes it for every new file) instead of opening+closing one per detection.
    own_conn = conn is None
    try:
        if own_conn:
            conn = _get_connection()
        with conn.cursor() as cur:
            for table in tables:
                cur.execute(
                    f"""
                    SELECT cr.shift_id, cr.tc_code, cr.gpu_id, cr.pushed_to_client,
                           cr.pushed_by, cr.violation_count, es.shift_name
                    FROM {table} AS cr
                    LEFT JOIN exam_shifts AS es ON es.id = cr.shift_id
                    WHERE cr.unique_id = %s
                    LIMIT 1
                    """,
                    (uid,),
                )
                row = cur.fetchone()
                if not row:
                    continue

                if row.get("tc_code"):
                    item["tcCode"] = row.get("tc_code")
                    item["tc_code"] = row.get("tc_code")
                if row.get("shift_id") is not None:
                    item["shift_id"] = row.get("shift_id")
                if row.get("shift_name"):
                    item["shiftName"] = row.get("shift_name")
                    item["shift_name"] = row.get("shift_name")
                # Filename gpu_id is primary; only fall back to DB value when the
                # filename had none (older files saved before gpu_id was embedded).
                if row.get("gpu_id") is not None and item.get("gpu_id") is None:
                    item["gpu_id"] = row.get("gpu_id")
                if row.get("pushed_to_client") is not None:
                    item["pushed_to_client"] = row.get("pushed_to_client")
                if row.get("pushed_by") is not None:
                    item["pushedBy"] = row.get("pushed_by")
                    item["pushed_by"] = row.get("pushed_by")
                if row.get("violation_count") is not None:
                    item["violation_count"] = row.get("violation_count")
                break
    except Exception as e:
        logger.error(f"Detection report metadata lookup failed: {e}")
    finally:
        if own_conn and conn:
            conn.close()

    return item


# RTSP filenames follow: {script}_{camera_id_pk}_{camera_no}_{date}_{time}_{extra}.jpg
# The prefix (script name like server, phone, crowd, etc.) comes before the pk.
_RTSP_SCRIPT_PREFIXES = {
    "server", "crowd", "intruder", "entry", "phone", "proximity",
    "invigilator", "tamper", "inversion", "blind", "zero", "five",
    "tampering", "violation", "entry_exit", "server_room", "blind_spot",
    "zero_person", "detection", "crowd_zero", "crowd_five", "blindspot",
    "crowd_biometric", "strongroom", "qp_box", "improper_furniture",
    "monitor_tamper", "crowd_five_invigilator", "tablet", "chair_seat",
    "missing_candidate", "podium", "hhmd",
}


def _split_rtsp_stem(stem: str):
    """Return (prefix, device_id, camera_no) for RTSP filenames, or None.

    RTSP files are named: {prefix}_{device_id}_{camera_no}_{date}_{time}_{extra}.jpg
    The prefix may contain underscores (qp_box, crowd_biometric, entry_exit),
    so we find the first all-digit segment instead of assuming a fixed word count.
    """
    parts = stem.split("_")
    for i in range(1, len(parts) - 1):
        # 16 Oct 2026: a device id shared by two camview servers is saved server-tagged
        # ("1000103d16"); the real device id is its leading digits.
        dev_m = re.match(r"^(\d+)(?:[a-z][a-z0-9]*)?$", parts[i])
        if dev_m and parts[i + 1].isdigit():
            prefix = "_".join(parts[:i]).lower()
            if prefix in _RTSP_SCRIPT_PREFIXES:
                return prefix, dev_m.group(1), parts[i + 1]
            return None
    return None


def _is_rtsp_filename(stem: str) -> bool:
    return _split_rtsp_stem(stem) is not None


def _extract_rtsp_pk(stem: str) -> int:
    """Extract the camera_id_pk (second segment) from an RTSP filename."""
    parts = stem.split("_")
    if len(parts) >= 2 and parts[1].isdigit():
        return int(parts[1])
    return 0


def _extract_ch_no(camera_id: str) -> str:
    if not camera_id:
        return ""
    # Supports invigilator ids like 11365_54703_* where second segment is ch code.
    m = re.search(r"^\d+_(\d+)", camera_id)
    if m:
        return m.group(1)

    # Prefer pattern like phone_ch11365_54703 -> use 54703 as channel code.
    m = re.search(r"ch\d+_(\d+)", camera_id, flags=re.IGNORECASE)
    if m:
        return m.group(1)

    # Supports ids like blind_ch22760, ch22760, 22760
    m = re.search(r"ch(\d+)", camera_id, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    m = re.search(r"(\d+)", camera_id)
    return m.group(1) if m else ""


_META_DT_RE = re.compile(r'(\d{8})_(\d{6})')
_META_EXAM_RE = re.compile(r'_exam(\d+)', re.IGNORECASE)
_META_SHIFT_RE = re.compile(r'_shift(\d+)', re.IGNORECASE)


# Unbounded: one entry per detection file (~400k, ~150 MB). The old 65,536 cap was
# far below the file count, so an all-dates listing evicted and re-parsed nearly
# every filename on every request (~5 s). Filenames never change, so caching is safe.
@lru_cache(maxsize=None)
def _basic_detection_meta(filename: str) -> dict:
    """Extract cheap filter fields from filename without DB metadata lookups."""
    stem = os.path.splitext(filename.rsplit("/", 1)[-1])[0]
    dt_match = _META_DT_RE.search(stem)
    date_iso = ""
    time_str = ""
    if dt_match:
        date_str = dt_match.group(1)
        time_str = dt_match.group(2)
        date_iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"

    exam_id = None
    exam_match = _META_EXAM_RE.search(stem)
    if exam_match:
        exam_id = int(exam_match.group(1))

    shift_id = None
    shift_match = _META_SHIFT_RE.search(stem)
    if shift_match:
        _sid = int(shift_match.group(1))
        shift_id = _sid if _sid > 0 else None

    uid = stem.split("_")[-1]
    return {"date": date_iso, "time": time_str, "exam_id": exam_id, "shift_id": shift_id,
            # listing fields: newest-first sort key, uid (skip check), numeric tie-break
            "sort_key": date_iso + time_str, "uid": uid, "fid": _uid_feed_id(uid)}


def _basic_detection_matches(
    relative_path: str,
    date: Optional[str] = None,
    exam_id: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> bool:
    basic = _basic_detection_meta(relative_path)

    if date and not basic["date"].startswith(date):
        return False

    if exam_id and str(basic.get("exam_id")) != str(exam_id):
        return False

    if start_time or end_time:
        time_str = basic.get("time")
        if time_str and len(time_str) >= 4:
            h_m = f"{time_str[:2]}:{time_str[2:4]}"
            if start_time and h_m < start_time:
                return False
            if end_time and h_m > end_time:
                return False

    return True


_inv_issue_db = {"map": {}, "at": 0.0}
_INV_ISSUE_TTL_S = 30


def _invigilator_issue_db_map() -> dict:
    """unique_id -> 'static_person' | 'no_targets' from camera_report_rtsp/hls.issue_type (refreshed every 30 s).
    The file name carries the event only for alerts saved after 13 Oct 2026; older ones were back-filled in the DB."""
    now = time.time()
    if now - _inv_issue_db["at"] < _INV_ISSUE_TTL_S:
        return _inv_issue_db["map"]
    _inv_issue_db["at"] = now            # a failing DB is retried in 30 s, not on every request
    try:
        conn = _get_connection()
        try:
            m = {}
            with conn.cursor() as cur:
                for table in ("camera_report_rtsp", "camera_report_hls"):
                    cur.execute(f"SELECT unique_id, issue_type FROM {table} "
                                f"WHERE issue_type IS NOT NULL AND detection_type='invigilator_detection'")
                    for row in cur.fetchall():
                        uid, it = (row[0], row[1]) if not isinstance(row, dict) else (row.get("unique_id"), row.get("issue_type"))
                        if uid and it:
                            m[str(uid).lower()] = it
            _inv_issue_db["map"] = m
        finally:
            conn.close()
    except Exception as e:
        logger.warning(f"[detections] invigilator issue map not refreshed: {e}")
    return _inv_issue_db["map"]


def _invigilator_issue_from_name(name: str) -> str:
    """'static_person' (invigilator not moving), 'no_targets' (no invigilator) or '' (unknown / older file)."""
    n = str(name).lower()
    if "static_person" in n:
        return "static_person"
    if "no_targets" in n:
        return "no_targets"
    # No event in the name (alert saved before it was added): use the database column.
    uid = os.path.splitext(str(name).rsplit("/", 1)[-1])[0].split("_")[-1].lower()
    return _invigilator_issue_db_map().get(uid, "")


def _iter_detection_files(type_key: str, folder: Path):
    """Yield image files for one detection type.

    Uses recursive discovery so nested folders (for example invigilator camera
    subfolders) are included in API listing and live Socket.IO notifications.
    """
    if not folder.exists():
        return

    for f in folder.rglob("*"):
        if not f.is_file() or f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue

        # Invigilator keeps periodic snapshots in /annotated; show event images only.
        if type_key == "invigilator" and "annotated" in {p.lower() for p in f.parts}:
            continue

        # Tablet Monitoring keeps its desk registry (registered snapshots + json) in /registry; those are
        # state, not alerts (Dec 2026) - show only the TABLET_MISSING alert images.
        if type_key == "tablet" and "registry" in {p.lower() for p in f.parts}:
            continue

        yield f


def list_detection_files() -> dict:
    """Scan both HLS (tcs_detections/) and RTSP (results/) directories."""
    snapshot = {}
    for type_key, folder_name in DETECTION_FOLDERS.items():
        files = set()

        # HLS directory
        hls_folder = RESULTS_DIR / folder_name
        if hls_folder.exists():
            for f in _iter_detection_files(type_key, hls_folder):
                # prefix with hls: so we know the origin
                files.add("hls:" + str(f.relative_to(hls_folder).as_posix()))

        # RTSP directory
        rtsp_folder = RTSP_RESULTS_DIR / folder_name
        if rtsp_folder.exists():
            for f in _iter_detection_files(type_key, rtsp_folder):
                files.add("rtsp:" + str(f.relative_to(rtsp_folder).as_posix()))

        snapshot[type_key] = files
    return snapshot


def _iter_recent_detection_files(type_key: str, folder: Path, since_ts: float, known=frozenset(), tag: str = ""):
    """Yield image files under `folder` modified at/after `since_ts`.

    Incremental analog of _iter_detection_files. We still descend every
    subdirectory (a write deep in the tree only bumps its immediate parent's
    mtime, not its ancestors'), but we only stat the FILES inside a directory
    whose OWN mtime is >= since_ts. Unchanged history is therefore skipped
    instead of re-statting all ~200k files every few seconds — the per-cycle
    cost becomes O(directories + new files) rather than O(all files).
    """
    if not folder.exists():
        return
    stack = [str(folder)]
    root_len = len(str(folder)) + 1
    while stack:
        d = stack.pop()
        try:
            dir_recent = os.stat(d).st_mtime >= since_ts
        except OSError:
            dir_recent = True  # can't tell → don't skip its files
        try:
            with os.scandir(d) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            # Tablet desk registry is state, not alerts (see _iter_detection_files).
                            if type_key == "tablet" and entry.name.lower() == "registry":
                                continue
                            stack.append(entry.path)
                            continue
                        if not dir_recent:
                            continue
                        name = entry.name.lower()
                        if not name.endswith((".jpg", ".jpeg", ".png")):
                            continue
                        # Invigilator: skip periodic /annotated snapshots (event images only).
                        if type_key == "invigilator" and "annotated" in entry.path.lower().split(os.sep):
                            continue
                        # Already listed: skip the stat. Alert folders are flat and hold up to ~500k files, so
                        # statting all of them on every pass was most of the scan's cost.
                        if known and (tag + entry.path[root_len:]) in known:
                            continue
                        if entry.stat().st_mtime >= since_ts:
                            yield Path(entry.path)
                    except OSError:
                        continue
        except OSError:
            continue


def scan_recent_detection_files(since_ts: float, known: Optional[dict] = None, type_keys=None) -> dict:
    """Incremental scan: like list_detection_files but only files newer than
    since_ts (per type, both HLS + RTSP roots). Returns the same tagged-path
    shape so the watch loop can diff it against the running snapshot."""
    snapshot = {}
    for type_key, folder_name in DETECTION_FOLDERS.items():
        if type_keys is not None and type_key not in type_keys:
            continue
        files = set()
        have = (known or {}).get(type_key, frozenset())
        hls_folder = RESULTS_DIR / folder_name
        if hls_folder.exists():
            for f in _iter_recent_detection_files(type_key, hls_folder, since_ts, have, "hls:"):
                files.add("hls:" + str(f.relative_to(hls_folder).as_posix()))
        rtsp_folder = RTSP_RESULTS_DIR / folder_name
        if rtsp_folder.exists():
            for f in _iter_recent_detection_files(type_key, rtsp_folder, since_ts, have, "rtsp:"):
                files.add("rtsp:" + str(f.relative_to(rtsp_folder).as_posix()))
        snapshot[type_key] = files
    return snapshot


def _build_date_index(snapshot: dict) -> dict:
    """Build a type_key → date_str → set[tagged_path] index from a snapshot."""
    by_date: dict = {}
    for type_key, tagged_paths in snapshot.items():
        date_map: dict = {}
        for tagged_path in tagged_paths:
            try:
                _, relative_path = tagged_path.split(":", 1)
            except ValueError:
                continue
            d = _basic_detection_meta(relative_path).get("date")
            if d:
                date_map.setdefault(d, set()).add(tagged_path)
        by_date[type_key] = date_map
    return by_date


def _tagged_detection_matches(tagged_path: str, date: Optional[str] = None) -> bool:
    """Return whether a tagged detection path matches a cheap date filter."""
    try:
        _, relative_path = tagged_path.split(":", 1)
    except ValueError:
        relative_path = tagged_path
    return _basic_detection_matches(relative_path, date=date)


async def detection_watch_loop(type_keys=None, since: Optional[float] = None):
    global known_detection_files, known_detection_by_date

    # Wall-clock START of the last scan; at first, of the startup listing (it takes a minute or more, and
    # files landing meanwhile must not be missed).
    last_scan_wall = since or time.time()

    while True:
        await asyncio.sleep(DETECTION_SCAN_INTERVAL_SECONDS)
        try:
            # Build FRESH dict/set objects (copy-on-write) and rebind the globals at once, so the REST
            # handlers - which take a stable reference and iterate - never see a set mutate under them.
            if True:
                scan_started = time.time()
                # Incremental: only files modified since the last scan (minus an
                # overlap), pruned by directory mtime. O(dirs + new files).
                cutoff = last_scan_wall - DETECTION_SCAN_MTIME_OVERLAP
                recent = await asyncio.to_thread(scan_recent_detection_files, cutoff, known_detection_files, type_keys)
                per_type_new = {tk: files - known_detection_files.get(tk, set()) for tk, files in recent.items()}

            # From the START of the scan: files landing while it ran are picked up by the next one.
            last_scan_wall = scan_started

            # Publish first, so the list shows new files even while a big batch is still being emitted.
            # Only this loop's types, added to the CURRENT lists: other loops / the nightly rescan may
            # have published since this scan began (no await here, so nothing slips in between).
            files_now, dates_now = dict(known_detection_files), dict(known_detection_by_date)
            for tk, fresh in per_type_new.items():
                if not fresh:
                    continue
                files_now[tk] = files_now.get(tk, set()) | fresh
                by_day, day_map = {}, dict(dates_now.get(tk, {}))
                for tagged_path in fresh:
                    d = _basic_detection_meta(tagged_path.split(":", 1)[-1]).get("date")
                    if d:
                        by_day.setdefault(d, set()).add(tagged_path)
                for d, paths in by_day.items():
                    day_map[d] = day_map.get(d, set()) | paths
                dates_now[tk] = day_map
            known_detection_files, known_detection_by_date = files_now, dates_now

            # ── Emit new files. One shared DB connection per cycle for enrichment
            # (was one open+close PER file — the per-cycle latency killer).
            total_new = sum(len(v) for v in per_type_new.values())
            conn = None
            if total_new:
                try:
                    conn = await asyncio.to_thread(_get_connection)
                except Exception as exc:      # still emit, without the DB extras
                    logger.warning(f"Live detections: no DB connection for enrichment: {exc}")
            try:
                for type_key, new_files in per_type_new.items():
                    if not new_files:
                        continue

                    def _new_file_mtime(tagged_path: str, _tk=type_key) -> float:
                        try:
                            origin, relative_path = tagged_path.split(":", 1)
                            base_dir = RTSP_RESULTS_DIR if origin == "rtsp" else RESULTS_DIR
                            return (base_dir / DETECTION_FOLDERS[_tk] / relative_path).stat().st_mtime
                        except Exception:
                            return 0

                    sorted_new = await asyncio.to_thread(
                        lambda paths: sorted(paths, key=_new_file_mtime),
                        new_files,
                    )

                    emitted = 0
                    for tagged_path in sorted_new:
                        try:
                            origin, relative_path = tagged_path.split(":", 1)
                            base_dir = RTSP_RESULTS_DIR if origin == "rtsp" else RESULTS_DIR
                            file_path = base_dir / DETECTION_FOLDERS[type_key] / relative_path
                            payload = await asyncio.to_thread(
                                parse_detection_filename,
                                relative_path, type_key, file_path,
                                True, origin,
                            )
                            payload = await asyncio.to_thread(
                                _enrich_detection_item_from_report, payload, conn,
                            )
                            # Role-based routing: 'all' room = admin/client (everything);
                            # gpu:{id} room = operators assigned to that gpu. Disjoint rooms,
                            # so no double-delivery. Missing gpu_id (old files) → admin/client only.
                            await sio.emit("detection:new", payload, room="all")
                            gid = payload.get("gpu_id")
                            if gid is not None:
                                await sio.emit("detection:new", payload, room=f"gpu:{gid}")
                            emitted += 1
                        except Exception as exc:
                            logger.error(f"Failed to emit live detection {type_key} {tagged_path}: {exc}")

                    logger.info(f"Live detections emitted: {type_key} count={emitted} new_files={len(new_files)}")
            finally:
                if conn is not None:
                    try:
                        await asyncio.to_thread(conn.close)
                    except Exception:
                        pass

            # Today count via date index (O(today), not O(N)). Skipped detections
            # are counted too, matching /detections, which lists every detection.
            today_iso = datetime.now().date().isoformat()
            counts = {
                k: len(known_detection_by_date.get(k, {}).get(today_iso, set()))
                for k in DETECTION_FOLDERS
            }
            await sio.emit("detection:counts", counts)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(f"Detection watch loop failed: {exc}")


def _seconds_to_full_rescan() -> float:
    now = datetime.now()
    nxt = now.replace(hour=DETECTION_FULL_RESCAN_HOUR % 24, minute=0, second=0, microsecond=0)
    if nxt <= now:
        nxt += timedelta(days=1)
    return (nxt - now).total_seconds()


async def detection_reconcile_loop():
    """Once a night: re-walk every alert folder, drop deleted files from the list and add any the
    incremental scan missed. Separate from the watch loop, so live alerts never wait for it."""
    global known_detection_files, known_detection_by_date
    while True:
        await asyncio.sleep(_seconds_to_full_rescan())
        try:
            t0 = time.time()
            before = known_detection_files
            disk = await asyncio.to_thread(list_detection_files)
            gone = {k: before.get(k, set()) - v for k, v in disk.items()}
            base = known_detection_files
            merged = await asyncio.to_thread(
                lambda: {k: (base.get(k, set()) | v) - gone[k] for k, v in disk.items()})
            index = await asyncio.to_thread(_build_date_index, merged)
            # Files the watch loop listed while we merged (no await from here on, so nothing can slip in;
            # an unchanged type keeps the same set object).
            for k, cur in known_detection_files.items():
                if cur is base.get(k):
                    continue
                for tagged in cur - base.get(k, set()):
                    merged.setdefault(k, set()).add(tagged)
                    d = _basic_detection_meta(tagged.split(":", 1)[-1]).get("date")
                    if d:
                        index.setdefault(k, {}).setdefault(d, set()).add(tagged)
            known_detection_files, known_detection_by_date = merged, index
            logger.info(f"[detections] nightly full rescan: {sum(map(len, merged.values()))} files, "
                        f"{sum(map(len, gone.values()))} removed, {time.time() - t0:.0f}s")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(f"Nightly detection rescan failed: {exc}")


sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # cleanup_old_pipelines() pkills every running master_pipeline.py on the host.
    # That is destructive when a sibling FastAPI worker is mid-flight: it kills
    # the freshly-spawned detection pipelines instead of just orphans. Gate it
    # behind an opt-in env var so a true clean restart can still call it.
    # Why: pipeline_manager.cleanup_old_pipelines sends SIGTERM, SIGTERM, SIGKILL
    # to every match — which is exactly what was killing scripts ~1 s after they
    # started on the main server (multiple uvicorn instances each running it).
    if os.getenv("CLEANUP_OLD_PIPELINES_ON_STARTUP", "0") == "1":
        cleanup_old_pipelines()

    # Startup logic
    logger.info("Starting CCTV Script Execution Server (FastAPI)...")
    logger.info(f"Main backend URL: {MAIN_BACKEND_URL}")
    logger.info(f"Poll interval: {POLL_INTERVAL_MS}ms")
    logger.info(f"Scripts directory: {SCRIPTS_DIR}")
    logger.info(f"HTTP server port: {HTTP_PORT}")
    
    # Start poller (launches this worker's assigned detection executions)
    await poller_service.start()

    # Exam -> worker allocation: heartbeat into fleet_workers (every worker, FLEET_HEARTBEAT=0 = off);
    # on main with FLEET_ASSIGN_LOOP=1 also the stored-assignment sync loop.
    try:
        from app import fleet_assign as _fa
        _fa.start_heartbeat(lambda: len(getattr(poller_service, "running_scripts", {}) or {}))
        if os.getenv("FLEET_ASSIGN_LOOP", "0") == "1":
            from app.fleet_api import sync_loop as _fleet_sync_loop
            asyncio.create_task(_fleet_sync_loop())
    except Exception as _e:
        logger.warning(f"[fleet] not started: {_e}")

    global known_detection_files, known_detection_by_date
    # Bulk-load all cameras into memory — eliminates per-request DB queries; reloaded periodically.
    await asyncio.to_thread(_init_camera_index)
    asyncio.create_task(_camera_index_refresher())
    # Run initial file scan in thread — 90k files takes ~0.5s synchronously.
    list_started = time.time()
    known_detection_files = await asyncio.to_thread(list_detection_files)
    known_detection_by_date = _build_date_index(known_detection_files)

    # Pre-parse every filename into _basic_detection_meta's cache in the background,
    # so the first all-dates /detections request after a restart isn't the one
    # paying for ~400k filename parses.
    def _warm_detection_meta(snapshot):
        t0 = time.time()
        for paths in snapshot.values():
            for tagged_path in paths:
                _basic_detection_meta(tagged_path.split(":", 1)[-1])
        logger.info(f"[detections] filename meta cache warmed: {_basic_detection_meta.cache_info().currsize} files in {time.time() - t0:.1f}s")
    asyncio.create_task(asyncio.to_thread(_warm_detection_meta, known_detection_files))
    # Same for the operator gpu map of old untagged files (~8 s of DB lookups).
    asyncio.create_task(asyncio.to_thread(_untagged_gpu_map, known_detection_files))
    
    # Background log cleanup task
    async def cleanup_loop():
        while True:
            await asyncio.sleep(24 * 60 * 60)  # Run daily
            log_manager.cleanup_old_logs(30)
            
    cleanup_task = asyncio.create_task(cleanup_loop())
    detection_tasks = [asyncio.create_task(detection_watch_loop(keys, list_started)) for keys in
                       [{k} for k in DETECTION_BIG_TYPES] + [set(DETECTION_FOLDERS) - set(DETECTION_BIG_TYPES)]]
    reconcile_task = asyncio.create_task(detection_reconcile_loop())
    logger.info("Script execution server started successfully")
    
    yield
    
    # Shutdown logic
    logger.info("Shutting down...")
    await poller_service.stop()
    cleanup_task.cancel()
    for _t in detection_tasks:
        _t.cancel()
    reconcile_task.cancel()

# app = FastAPI(lifespan=lifespan)
app = FastAPI(
    lifespan=lifespan,
    root_path="/cctv_dev"
)

# Exam -> worker allocation API (/fleet/*)
try:
    from app.fleet_api import router as _fleet_router
    app.include_router(_fleet_router)
except Exception as _e:                      # never block the server on the new feature
    logging.getLogger(__name__).warning(f"[fleet] API not mounted: {_e}")

# Error code library: request ids + { success, message, code, title, action, requestId,
# detail } on every error reply (see app/errors.py).
register_error_handlers(app)

# ── Detection image directories ──────────────────────────────
RESULTS_DIR = Path(SCRIPTS_DIR).resolve() / "detection" / "results" / "tcs_detections"
RTSP_RESULTS_DIR = Path(SCRIPTS_DIR).resolve() / "detection" / "results"
CLIENT_SELECTED_DIR = Path(SCRIPTS_DIR).resolve() / "detection" / "results" / "client_selected_images"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RTSP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CLIENT_SELECTED_DIR.mkdir(parents=True, exist_ok=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Origin", "X-Requested-With", "Content-Type", "Accept", "Authorization"],
)

@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.debug(f"{request.method} {request.url.path}")
    response = await call_next(request)
    return response


# ── Image serving endpoints (replaces StaticFiles mounts) ─────
# Pre-resolve base dirs once. base_dir.resolve() on an NFS-symlinked dir does
# a readlink syscall per request; doing it at import time saves N NFS round
# trips per image. Symlink targets don't change at runtime here.
_RESULTS_DIR_RESOLVED = str(RESULTS_DIR.resolve())
_RTSP_RESULTS_DIR_RESOLVED = str(RTSP_RESULTS_DIR.resolve())
_CLIENT_SELECTED_DIR_RESOLVED = str(CLIENT_SELECTED_DIR.resolve())



# ── Worker-local alert images (Dec 2026) ─────────────────────
# Workers in LOCAL images mode save alert / classification images on their own disk
# (RESULTS_HOST_DIR in the worker .env) instead of over NFS; a cron job on each worker
# (ops/worker_image_sync.sh) copies them here every minute. Until that copy lands, an image asked for is fetched from the worker
# named by the _gpuN in its file name, written in place and served.
# LOCAL_IMAGES_FALLBACK=0 turns this off (rollback); the map comes from LOCAL_IMAGES_WORKERS,
# e.g. "1=192.168.19.42:8000,3=192.168.19.32:8002" (gpu id = worker index). gpu0 (main) is never fetched.
LOCAL_IMAGES_FALLBACK = os.getenv("LOCAL_IMAGES_FALLBACK", "0").strip() == "1"
_LOCAL_IMAGES_WORKERS = {}
for _pair in os.getenv("LOCAL_IMAGES_WORKERS", "").split(","):
    if "=" in _pair:
        _k, _v = _pair.split("=", 1)
        if _k.strip() and _v.strip():
            _LOCAL_IMAGES_WORKERS[_k.strip()] = _v.strip()
_GPU_TAG_RE = re.compile(r"_gpu(\d+)(?:[_.]|$)")
_fetch_miss = {}            # abs path -> monotonic time of the last failed fetch
_FETCH_MISS_TTL = 30.0


def _fetch_from_worker(abs_path: str) -> bool:
    """Copy one image from the worker that saved it (its own /serve-rtsp-detection-images route,
    which serves the worker's local results dir). True when the file is now on main."""
    if not LOCAL_IMAGES_FALLBACK or not _LOCAL_IMAGES_WORKERS:
        return False
    root = _RTSP_RESULTS_DIR_RESOLVED
    if not abs_path.startswith(root + "/"):
        return False
    m = _GPU_TAG_RE.search(os.path.basename(abs_path))
    host = _LOCAL_IMAGES_WORKERS.get(m.group(1)) if m else None     # "ip:port"
    if not host:
        return False
    now = time.monotonic()
    if now - _fetch_miss.get(abs_path, -1e9) < _FETCH_MISS_TTL:
        return False
    rel = abs_path[len(root) + 1:]
    tmp = f"{abs_path}.fetch-{os.getpid()}-{threading.get_ident()}"
    try:
        r = requests.get(f"http://{host}/serve-rtsp-detection-images/{quote(rel)}", timeout=(3, 10))
        if r.status_code == 200 and r.content:
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(r.content)
            os.replace(tmp, abs_path)
            _fetch_miss.pop(abs_path, None)
            return True
    except Exception as e:
        logger.debug(f"[local-images] fetch {rel} from {host} failed: {e}")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    _fetch_miss[abs_path] = now
    if len(_fetch_miss) > 50000:
        _fetch_miss.clear()
    return False


@lru_cache(maxsize=65536)
def _safe_resolve_cached(base_dir_resolved: str, relative: str) -> str:
    """Cached resolution + existence check for a (base_dir, relative) pair.

    Each call previously made 3-4 NFS round trips (.resolve(), .exists(),
    .is_file()). Detection images are immutable once written, so caching the
    resolved absolute path eliminates the repeat stat storm when the same
    thumbnail is fetched across page loads / multiple tabs.
    """
    base_dir = Path(base_dir_resolved)
    candidate = (base_dir / relative).resolve()
    if not str(candidate).startswith(base_dir_resolved):
        raise HTTPException(status_code=400, detail="Invalid path")
    if (not candidate.exists() or not candidate.is_file()) and not _fetch_from_worker(str(candidate)):
        # Negative results are NOT cached — let the next attempt retry once
        # the file appears. The cache key is only stored on success.
        raise HTTPException(status_code=404, detail="Image not found")
    return str(candidate)


def _safe_resolve(base_dir: Path, relative: str) -> Path:
    """Resolve a relative path against base_dir, preventing directory traversal."""
    if base_dir is RESULTS_DIR:
        base = _RESULTS_DIR_RESOLVED
    elif base_dir is RTSP_RESULTS_DIR:
        base = _RTSP_RESULTS_DIR_RESOLVED
    elif base_dir is CLIENT_SELECTED_DIR:
        base = _CLIENT_SELECTED_DIR_RESOLVED
    else:
        base = str(base_dir.resolve())
    return Path(_safe_resolve_cached(base, relative))


# NOTE: These endpoints are intentionally synchronous (`def`, not `async def`).
# FastAPI runs sync routes in the threadpool, which parallelizes the NFS stat
# work and keeps the event loop free for Socket.IO, /detections, and the
# watcher. Previously these were `async def`, so each NFS round trip blocked
# the loop and one slow image stalled every other request.
@app.get("/serve-detection-images/{file_path:path}")
def serve_detection_image(file_path: str):
    resolved = _safe_resolve(RESULTS_DIR, file_path)
    return FileResponse(resolved, media_type="image/jpeg")


@app.get("/serve-rtsp-detection-images/{file_path:path}")
def serve_rtsp_detection_image(file_path: str):
    resolved = _safe_resolve(RTSP_RESULTS_DIR, file_path)
    return FileResponse(resolved, media_type="image/jpeg")


@app.get("/serve-client-detection-images/{file_path:path}")
def serve_client_detection_image(file_path: str):
    resolved = _safe_resolve(CLIENT_SELECTED_DIR, file_path)
    return FileResponse(resolved, media_type="image/jpeg")


# ── Detection video clips (accepted HLS detections; length per detection type: clip_store.lengths_for) ─────────────────
# Workers record 1-minute chunks of their HLS cameras (pipeline/clip_recorder.py, CLIP_RECORD=1). A clip is
# cut on request from, in order: this server's own recordings, the recordings on the worker that made the
# detection (its /recordings/clip route, found by gpu_id in CLIP_WORKERS / LOCAL_IMAGES_WORKERS), or ECHS
# once ops/worker_clip_transfer.sh has moved the day there. Built clips are cached by uid.
from app import clip_store  # noqa: E402
from starlette.background import BackgroundTask  # noqa: E402

_IST = timezone(timedelta(hours=5, minutes=30))
CLIP_CACHE_DIR = os.getenv("CLIP_CACHE_DIR") or os.path.join(os.path.dirname(clip_store.ROOT), "clip_cache")
CLIP_READY_DELAY_S = int(os.getenv("CLIP_READY_DELAY_S", "20") or 20)
_CLIP_WORKERS = {}
for _pair in (os.getenv("CLIP_WORKERS") or os.getenv("LOCAL_IMAGES_WORKERS", "")).split(","):
    if "=" in _pair:
        _k, _v = _pair.split("=", 1)
        if _k.strip() and _v.strip():
            _CLIP_WORKERS[_k.strip()] = _v.strip()
_clip_locks: dict = {}
_clip_locks_guard = threading.Lock()
_CLIP_UID_RE = re.compile(r"^[A-Za-z0-9-]{4,64}$")
_CLIP_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _clip_lock(uid: str) -> threading.Lock:
    with _clip_locks_guard:
        if len(_clip_locks) > 5000:
            _clip_locks.clear()
        return _clip_locks.setdefault(uid, threading.Lock())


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


@app.get("/detection-clip/{uid}")
def detection_clip(uid: str, authorization: Optional[str] = Header(None)):
    """Main side: the MP4 around an accepted detection (CLIP_BEFORE_S before .. CLIP_AFTER_S after, default
    90 s each = 3 min). Needs a signed-in user (the Node login JWT, same check as /fleet)."""
    from app.fleet_api import verify_login
    verify_login(authorization)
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
    start, end = clip_store.window_for(row.get("detection_type"), center)
    ready_at = end + timedelta(seconds=CLIP_READY_DELAY_S)
    if datetime.now(_IST).replace(tzinfo=None) < ready_at:
        raise AppHTTPException("CLIP_NOT_READY",
                               message=f"The video for this detection will be ready after {ready_at:%H:%M:%S}.")

    out = os.path.join(CLIP_CACHE_DIR, clip_store.cache_name(uid, row.get("detection_type")))
    with _clip_lock(uid):
        if not os.path.exists(out):
            os.makedirs(CLIP_CACHE_DIR, exist_ok=True)
            exam, shift, ch = row["exam_id"], row["shift_id"], row["ch_code"]
            date = center.strftime("%Y-%m-%d")
            gpu = str(row.get("gpu_id") if row.get("gpu_id") is not None else "")
            host = _CLIP_WORKERS.get(gpu) if gpu not in ("", "0") else None
            params = {"exam": exam, "date": date, "shift": shift, "ch": ch,
                      "start": start.isoformat(), "end": end.isoformat()}
            ok = (clip_store.clip_from_local(clip_store.ROOT, exam, date, shift, ch, start, end, out)
                  or (host is not None and _clip_from_worker(host, params, out))
                  or clip_store.clip_from_echs(exam, date, shift, ch, start, end, out))
            if not ok:
                logger.info(f"[clip] {uid}: no recording (exam={exam} shift={shift} ch={ch} {start}..{end} gpu={gpu})")
                raise AppHTTPException("CLIP_NOT_FOUND")
    return FileResponse(out, media_type="video/mp4")

@app.get("/health")
async def health_check():
    import time
    
    # Get worker info if available
    worker_info = {}
    try:
        from app.camera_distributor import distributor
        worker_info = distributor.get_worker_stats()
    except ImportError:
        pass
    
    return {
        "success": True,
        "message": "Script execution server is running",
        "timestamp": datetime.now().isoformat(),
        "uptime": time.monotonic(),
        "worker": worker_info
    }

@app.get("/status")
async def status():
    return {
        "success": True,
        "data": poller_service.get_status()
    }

@app.get("/executions/running")
async def get_running():
    running_scripts = list(poller_service.running_scripts)
    return {
        "success": True,
        "count": len(running_scripts),
        "data": [{"assignmentId": id} for id in running_scripts]
    }

@app.post("/executions/{execution_id}/cancel")
async def cancel_execution(execution_id: str, forwarded: bool = False):
    """
    Manually cancel a running script without stopping the server.
    Sends SIGTERM (then SIGKILL) to the subprocess and its mp.Process workers,
    marks the assignment CANCELLED in the DB, and removes it from the poller's running set.

    The frontend always hits the main worker (nginx routes /ss → main), but a script
    can be running on any worker. So if we don't find the process locally, fan out
    the cancel to every remote worker. The `forwarded` flag prevents infinite loops
    when a remote worker receives the forwarded call.
    """
    from app.script_runner import script_runner

    killed = await script_runner.cancel(execution_id)
    forwarded_kill = False

    # A distributed analytic (detection: entry_exit / crowd / intruder / …, and
    # vision classification) runs the SAME execution_id on EVERY worker at once —
    # each over its own camera shard. So a cancel must reach ALL workers, not just
    # the one that happens to answer first.
    #   Previous bug: fan-out was gated on `not killed` (so if main had a local
    #   copy it never told the others) AND `break` after the first hit — leaving
    #   the rest of the fleet running the cancelled script (observed on worker-6).
    # Fix: always fan out (unless this call is itself a forward), to ALL remote
    # workers concurrently, no early break.
    if not forwarded:
        remote_workers = [
            w for w in GPU_WORKERS
            if w["ip"] not in ("localhost", "127.0.0.1", "0.0.0.0")
        ]

        async def _forward_cancel(w):
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    r = await client.post(
                        f"http://{w['ip']}:{w['port']}/executions/{execution_id}/cancel",
                        params={"forwarded": "true"},
                    )
                    if r.status_code == 200 and r.json().get("process_killed"):
                        logger.info(f"⏹ {execution_id} cancelled on remote worker {w['id']} ({w['ip']}:{w['port']})")
                        return True
            except Exception as e:
                logger.debug(f"Cancel fan-out to {w['id']} ({w['ip']}:{w['port']}) failed: {e}")
            return False

        if remote_workers:
            results = await asyncio.gather(*[_forward_cancel(w) for w in remote_workers])
            forwarded_kill = any(results)

    if not killed and not forwarded_kill:
        # Not in active processes anywhere — check if poller still tracks it.
        if execution_id not in poller_service.running_scripts:
            raise HTTPException(
                status_code=404,
                detail=f"No running script with execution_id={execution_id}"
            )

    # Remove from poller's running set so it won't be re-queued
    poller_service.running_scripts.discard(execution_id)

    # Mark CANCELLED in the main backend DB
    if is_main_worker() and not forwarded:
        await poller_service.update_assignment_status(
            execution_id, "CANCELLED", {"error_log": "Manually cancelled via API"}
        )

    logger.info(f"⏹ Assignment {execution_id} cancelled by user request")
    return {
        "success": True,
        "message": f"Assignment {execution_id} has been cancelled",
        "process_killed": killed or forwarded_kill,
    }

@app.get("/executions/recent")
async def get_recent(limit: int = 20, date: Optional[str] = None):
    try:
        parsed_date = datetime.fromisoformat(date) if date else datetime.now()
    except ValueError:
        parsed_date = datetime.now()
        
    log_files = log_manager.get_log_files_for_date(parsed_date)
    recent = []
    
    for file in log_files[:limit]:
        recent.append({
            "executionId": file["executionId"],
            "filename": file["filename"],
            "summary": log_manager.get_log_summary(file["executionId"], parsed_date)
        })
        
    return {
        "success": True,
        "count": len(recent),
        "data": recent
    }

@app.get("/logs/{execution_id}")
async def get_logs(execution_id: str, date: Optional[str] = None):
    try:
        parsed_date = datetime.fromisoformat(date) if date else datetime.now()
    except ValueError:
        parsed_date = datetime.now()
        
    logs = log_manager.read_logs(execution_id, parsed_date)
    
    if not logs:
        raise HTTPException(status_code=404, detail="Logs not found for this execution")
        
    return {
        "success": True,
        "data": {
            "executionId": execution_id,
            "logs": logs,
            "summary": log_manager.get_log_summary(execution_id, parsed_date)
        }
    }

# ==========================================
# Legacy Manual Analytics Endpoints
# ==========================================

@app.post("/analytics/start", response_model=MessageResponse)
def start_analytics_route(req: StartRequest):
    if req.all:
        started = start_analytics(ALL_ANALYTICS)
        return {"message": f"Started ALL analytics: {started}"}

    if not req.analytics:
        raise HTTPException(400, "Provide analytics list or set all=true")

    started = start_analytics(req.analytics)
    return {"message": f"Started analytics: {started}"}

@app.post("/analytics/stop", response_model=MessageResponse)
def stop_analytics_route(req: StopRequest):
    if req.all:
        stopped = stop_analytics(list(processes.keys()))
        return {"message": f"Stopped ALL analytics: {stopped}"}

    if not req.analytics:
        raise HTTPException(400, "Provide analytics list or set all=true")

    stopped = stop_analytics(req.analytics)
    return {"message": f"Stopped analytics: {stopped}"}

@app.get("/analytics/status", response_model=AnalyticsStatusResponse)
def status_analytics_route():
    running, stopped = status_analytics()
    return {"running": running, "stopped": stopped}


# ==========================================
# GPU Monitoring Endpoints
# ==========================================

@app.get("/gpu-stats")
async def get_local_gpu_stats():
    """
    Get GPU statistics for this local server.
    This endpoint is called by other workers to fetch GPU stats.
    """
    return get_local_gpu_stats_data()


async def fetch_worker_gpu_stats(worker: dict) -> dict:
    """Fetch GPU stats from a single worker server"""
    worker_id = worker["id"]

    # If this is the local server (localhost), call the function directly instead of HTTP request
    if worker['ip'] in ('localhost', '127.0.0.1', '0.0.0.0'):
        try:
            # get_local_gpu_stats_data spawns nvidia-smi subprocesses on cache miss.
            # Even with a TTL cache, the miss path must not run in the event loop
            # or the whole server stalls while nvidia-smi runs.
            local_data = await asyncio.to_thread(get_local_gpu_stats_data)
            _worker_fail_count[worker_id] = 0
            _worker_last_good[worker_id] = local_data
            return {
                "server_id": worker_id,
                "server_name": worker["name"],
                "ip": worker["ip"],
                "status": "online",
                "data": local_data,
                "error": None
            }
        except Exception as e:
            return {
                "server_id": worker_id,
                "server_name": worker["name"],
                "ip": worker["ip"],
                "status": "offline",
                "data": None,
                "error": f"Local GPU stats error: {str(e)}"
            }

    # For remote workers, make HTTP request
    error_msg = None
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            response = await client.get(f"http://{worker['ip']}:{worker['port']}/gpu-stats")
            data = response.json()
            _worker_fail_count[worker_id] = 0
            _worker_last_good[worker_id] = data
            return {
                "server_id": worker_id,
                "server_name": worker["name"],
                "ip": worker["ip"],
                "status": "online",
                "data": data,
                "error": None
            }
    except httpx.TimeoutException:
        error_msg = "Connection timeout"
    except httpx.ConnectError:
        error_msg = "Connection refused - Server not running"
    except Exception as e:
        error_msg = str(e)

    # Increment failure counter; only go offline after threshold consecutive failures
    fails = _worker_fail_count.get(worker_id, 0) + 1
    _worker_fail_count[worker_id] = fails

    if fails < _WORKER_OFFLINE_THRESHOLD and worker_id in _worker_last_good:
        # Return cached data with a stale warning — transient blip
        return {
            "server_id": worker_id,
            "server_name": worker["name"],
            "ip": worker["ip"],
            "status": "online",
            "data": _worker_last_good[worker_id],
            "error": None,
            "stale": True
        }

    return {
        "server_id": worker_id,
        "server_name": worker["name"],
        "ip": worker["ip"],
        "status": "offline",
        "data": None,
        "error": error_msg
    }


@app.get("/gpu-monitor/stats")
async def get_cluster_gpu_stats():
    """
    Get GPU statistics from all worker servers.
    Returns aggregated GPU utilization, processes, and camera counts.
    """
    import asyncio
    
    # Fetch stats from all workers concurrently
    tasks = [fetch_worker_gpu_stats(worker) for worker in GPU_WORKERS]
    results = await asyncio.gather(*tasks)
    
    # Aggregate statistics
    aggregated = {
        "total_servers": len(GPU_WORKERS),
        "online_servers": sum(1 for r in results if r["status"] == "online"),
        "offline_servers": sum(1 for r in results if r["status"] == "offline"),
        "total_gpus": 0,
        "total_processes": 0,
        "total_cameras": 0,
        "servers": []
    }
    
    for result in results:
        if result["status"] == "online" and result["data"]:
            data = result["data"]
            aggregated["total_gpus"] += data.get("total_gpus", 0)
            aggregated["total_processes"] += data.get("total_processes", 0)
            
            # Calculate total cameras from processes
            if data.get("processes"):
                for gpu_procs in data["processes"].values():
                    for proc in gpu_procs:
                        aggregated["total_cameras"] += proc.get("camera_count", 0)
        
        aggregated["servers"].append(result)
    
    return {
        "success": True,
        "timestamp": datetime.now().isoformat(),
        "data": aggregated
    }


@app.get("/gpu-monitor/stats/{server_id}")
async def get_worker_gpu_stats(server_id: str):
    """Get GPU statistics from a specific worker server"""
    worker = next((w for w in GPU_WORKERS if w["id"] == server_id), None)
    
    if not worker:
        raise HTTPException(status_code=404, detail=f"Worker {server_id} not found")
    
    result = await fetch_worker_gpu_stats(worker)
    
    return {
        "success": True,
        "timestamp": datetime.now().isoformat(),
        "data": result
    }


@app.get("/gpu-monitor/servers")
async def get_gpu_servers():
    """Get list of configured GPU worker servers with health status"""
    import asyncio
    
    async def check_health(worker):
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                await client.get(f"http://{worker['ip']}:{worker['port']}/health")
                return {**worker, "status": "online"}
        except Exception:
            return {**worker, "status": "offline"}
    
    tasks = [check_health(worker) for worker in GPU_WORKERS]
    servers = await asyncio.gather(*tasks)
    
    return {
        "success": True,
        "servers": servers
    }


@app.get("/gpu-monitor/local")
async def get_local_gpu_monitor():
    """
    Get GPU statistics for the local server only (no remote calls).
    Useful for quick local monitoring without network overhead.
    """
    # Cache miss path runs nvidia-smi — keep it off the event loop.
    return await asyncio.to_thread(get_local_gpu_stats_data)


@app.get("/metrics")
def prometheus_metrics():
    """Prometheus scrape endpoint — exposes per-worker GPU metrics."""
    from app.metrics import render_metrics
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)


# ── Prometheus query proxy ────────────────────────────────────
# Browser hits the script-server, script-server forwards to Prometheus.
# Keeps Prometheus off the public surface and avoids CORS in the SPA.
PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://localhost:9090").rstrip("/")
_PROM_ALLOWED_PATHS = {"query", "query_range", "series", "labels", "label/__name__/values"}


@app.get("/prometheus-api/{path:path}")
async def prometheus_proxy(path: str, request: Request):
    """Forward whitelisted Prometheus HTTP API calls."""
    if path not in _PROM_ALLOWED_PATHS and not path.startswith("label/"):
        raise HTTPException(status_code=400, detail=f"Path not allowed: {path}")

    url = f"{PROMETHEUS_URL}/api/v1/{path}"
    # Short connect timeout so the browser doesn't spin when Prometheus is down.
    timeout = httpx.Timeout(connect=1.5, read=5.0, write=5.0, pool=1.5)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(url, params=dict(request.query_params))
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
        )
    except httpx.ConnectError:
        raise HTTPException(status_code=503, detail="Prometheus not running (start it via docker-compose.prometheus.yml)")
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Prometheus error: {exc}")


# ==========================================
# Detections Endpoints
# ==========================================

DETECTION_FOLDERS = {
    "proximity":        "proximity_detection",
    "crowd":            "crowd_detection",
    "crowd_biometric":  "crowd_detection_biometric",
    "crowd_five":       "crowd_detection_threshold",
    "crowd_zero":       "zero_person_detection",
    "server":           "server_room_detection",
    "intruder":         "intruder_detection",
    "entry_exit":       "entry_exit_detection",
    "phone":            "phone_detection",
    "blind_spot":       "blind_spot_detection",
    "invigilator":      "invigilator_detection",
    "inversion":        "camera_inversion_detection",
    "tampering":        "camera_tampering_detection",
    "strongroom":       "strongroom_detection",
    "qp_box":           "qp_box_missing",
    "furniture":        "improper_furniture_detection",
    "monitor_tamper":   "monitor_tamper_detection",
    "tablet":           "tablet_detection",
    "podium":           "podium_detection",
    "hhmd":             "hhmd_detection",
    "chair_seat":       "chair_seat_detection",
    "missing_candidate": "missing_candidate_detection",
    "crowd_five_invigilator": "crowd_five_invigilator_detection",
    "vision":           "scene_classification",
}

DETECTION_LABELS = {
    "proximity":        "Close Proximity",
    "crowd":            "Crowd Detection (Entry/Exit)",
    "crowd_biometric":  "Crowd Detection (Biometric)",
    "crowd_five":       "Crowd < 5",
    "crowd_zero":       "Zero Person",
    "server":           "Server Room",
    "intruder":         "Intruder Detection",
    "entry_exit":       "Entry/Exit",
    "phone":            "Phone Detection",
    "blind_spot":       "Blind Spot",
    "invigilator":      "Invigilator Tracking",
    "tampering":        "Camera Tampering",
    "inversion":        "Camera Inversion",
    "strongroom":       "Strong Room Movement",
    "qp_box":           "QP Box Detection",
    "furniture":        "Improper Furniture",
    "monitor_tamper":   "Monitor Tampering",
    "tablet":           "Tablet Missing",
    "podium":           "Podium Identification",
    "hhmd":             "HHMD Identification",
    "chair_seat":       "Frequent Chair Exit",
    "missing_candidate": "Missing Candidate",
    "crowd_five_invigilator": "Crowd < 5 + Invigilator Static",
    "vision":           "Scene Classification",
}

# ── Feed order for the live / queued-review detection pages ──────────────────
# Both pages anchor their paged view at one detection's feed position and send
# it back as `until` (+ `until_source`, `until_id`), so pages 2, 3… stay put
# while new detections wait behind the "N new" pill. Ties within one second
# break on source (hls < rtsp) then row id, matching the frontend's order.
_FEED_SOURCE_RANK = {"hls": 0, "rtsp": 1}


def _parse_feed_until(until):
    """Frontend anchor timestamp -> naive local datetime, or None if absent/invalid."""
    if not until:
        return None
    try:
        dt = datetime.fromisoformat(str(until).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def _feed_iso(value):
    """DB datetime -> naive ISO string the frontend echoes back as `until`."""
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%dT%H:%M:%S")
    return str(value) if value else None


def _uid_feed_id(uid):
    """Stable numeric tie-break for file-based detections (they have no row id).
    First 48 bits of the uuid — fits a JS Number, so the frontend's `until_id`
    round-trips exactly. Non-hex uids fall back to crc32."""
    if not uid:
        return 0
    try:
        return int(uid.replace("-", "")[:12], 16)
    except ValueError:
        import zlib
        return zlib.crc32(uid.encode())


# Operator "Skip" decisions (camera_report_*.skipped). Loaded once from the DB,
# then kept current by the skip/undo endpoints — this single process is the only
# writer, so no periodic rescan of the report tables is needed.
_skipped_uids = set()
_skipped_uids_loaded = False


# Operator gpu sharding for detection files saved before the _gpu{N} filename token
# existed (CTGD / NEET, May 2026): their gpu comes from the camera_report row instead.
# uid -> gpu_id (None = no gpu recorded anywhere). Built once from the file index
# (old files never change; every new file carries the token) and rebuilt at most
# every _UNTAGGED_GPU_TTL_S in case untagged files are added.
_ANY_GPU_TOKEN = re.compile(r'_gpu\d+[_.]', re.IGNORECASE)
_UNTAGGED_GPU_TTL_S = 1800
_untagged_gpu = {"map": None, "built_at": 0.0}
_untagged_gpu_lock = threading.Lock()


def _untagged_gpu_map(snapshot):
    now = time.time()
    if _untagged_gpu["map"] is not None:
        if now - _untagged_gpu["built_at"] >= _UNTAGGED_GPU_TTL_S and not _untagged_gpu_lock.locked():
            # Stale: refresh in the background and keep serving the current map, so
            # no operator request waits on the ~280-query rebuild.
            _untagged_gpu["built_at"] = now
            threading.Thread(target=_build_untagged_gpu_map, args=(known_detection_files, True), daemon=True).start()
        return _untagged_gpu["map"]
    return _build_untagged_gpu_map(snapshot)


def _build_untagged_gpu_map(snapshot, force=False):
    now = time.time()
    with _untagged_gpu_lock:
        if not force and _untagged_gpu["map"] is not None and now - _untagged_gpu["built_at"] < _UNTAGGED_GPU_TTL_S:
            return _untagged_gpu["map"]
        uids = set()
        for paths in snapshot.values():
            for tagged_path in paths:
                base = tagged_path.rsplit("/", 1)[-1]
                if not _ANY_GPU_TOKEN.search(base):
                    uids.add(os.path.splitext(base)[0].split("_")[-1])
        mapping = dict.fromkeys(uids)
        try:
            conn = _get_connection()
            try:
                with conn.cursor() as cur:
                    ids = list(uids)
                    for table in ("camera_report_rtsp", "camera_report_hls"):
                        for i in range(0, len(ids), 1000):
                            chunk = ids[i:i + 1000]
                            cur.execute(
                                f"SELECT unique_id, gpu_id FROM {table} USE INDEX (idx_unique_id) "
                                f"WHERE gpu_id IS NOT NULL AND unique_id IN ({','.join(['%s'] * len(chunk))})",
                                tuple(chunk))
                            for r in cur.fetchall():
                                mapping[r["unique_id"]] = int(r["gpu_id"])
            finally:
                conn.close()
            _untagged_gpu["map"], _untagged_gpu["built_at"] = mapping, now
            logger.info(f"[detections] untagged-file gpu map: {len(mapping)} files, "
                        f"{sum(v is not None for v in mapping.values())} with a DB gpu_id")
        except Exception as e:
            logger.error(f"[detections] untagged-file gpu map failed: {e}")
            return _untagged_gpu["map"] or {}
        return mapping


def _get_skipped_uids():
    global _skipped_uids_loaded
    if _skipped_uids_loaded:
        return _skipped_uids
    try:
        conn = _get_connection()
        try:
            with conn.cursor() as cur:
                for table in ("camera_report_hls", "camera_report_rtsp"):
                    cur.execute(f"SELECT unique_id FROM {table} WHERE skipped = 1")
                    _skipped_uids.update(r["unique_id"] for r in cur.fetchall() if r.get("unique_id"))
        finally:
            conn.close()
        _skipped_uids_loaded = True
    except Exception as e:
        logger.error(f"Failed to load skipped detection uids: {e}")
    return _skipped_uids


# Region filter (admin/client/operator Detections page + Cameras tab). Region
# only exists on camera_links_rtsp (added 2026-09-30), so this covers RTSP
# detections only — HLS items have no region and are excluded when a region
# filter is active. Cached with a short TTL since /detections is polled often.
_region_cache: dict = {"map": {}, "centres": {}, "regions": [], "ts": 0.0}
# unique_ids of the RTSP detections in a region, per (region, exam_id, date); see _region_uids.
_region_uid_cache: dict = {}
_REGION_UID_TTL = 30.0
_REGION_CACHE_TTL = 60.0


def _get_region_map():
    """({device_id}_{camera_no} -> region, sorted distinct regions), TTL-cached."""
    now = time.time()
    if now - _region_cache["ts"] < _REGION_CACHE_TTL and _region_cache["ts"] > 0:
        return _region_cache["map"], _region_cache["regions"]
    try:
        conn = _get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT exam_id, tc_code, device_id, camera_no, region FROM camera_links_rtsp "
                    "WHERE region IS NOT NULL AND region <> ''"
                )
                rows = cur.fetchall()
        finally:
            conn.close()
        m, centres, regions = {}, {}, set()
        for r in rows:
            reg = str(r.get("region") or "").strip()
            if not reg:
                continue
            key = f"{str(r.get('device_id') or '').strip()}_{str(r.get('camera_no') or '').strip()}"
            m[key] = reg
            # Region belongs to the centre; a device id + camera no is not unique (the same pair
            # can be two centres on two camview servers), so filters use exam + tc_code.
            tc = str(r.get("tc_code") or "").strip()
            if tc:
                centres[f"{r.get('exam_id')}|{tc}"] = reg
            regions.add(reg)
        _region_cache["map"] = m
        _region_cache["centres"] = centres
        _region_cache["regions"] = sorted(regions)
        _region_cache["ts"] = now
    except Exception as e:
        logger.error(f"Failed to load region map: {e}")
    return _region_cache["map"], _region_cache["regions"]


def _region_centre_keys(region: str, exam_id=None) -> list:
    """["{exam_id}|{tc_code}", ...] of the centres in `region` (optionally one exam)."""
    _get_region_map()
    keys = [k for k, v in _region_cache["centres"].items() if v == region]
    if exam_id:
        keys = [k for k in keys if k.split("|", 1)[0] == str(exam_id)]
    return keys


def _region_uids(region: str, exam_id=None, date=None) -> set:
    """unique_ids (lower-case) of RTSP detections at the region's centres, matched on exam + tc_code.
    The detection file name only carries device id + camera no, which two centres can share."""
    ck = (region, str(exam_id or ""), str(date or ""))
    hit = _region_uid_cache.get(ck)
    now = time.time()
    if hit and now - hit[0] < _REGION_UID_TTL:
        return hit[1]
    keys = _region_centre_keys(region, exam_id)
    uids = set()
    if keys:
        conds = [f"CONCAT(exam_id, '|', tc_code) IN ({','.join(['%s'] * len(keys))})"]
        params = list(keys)
        if exam_id:
            conds.append("exam_id = %s"); params.append(exam_id)
        if date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(date)):
            # created_at is server time (IST); the session may run in UTC.
            conds.append("created_at >= CONVERT_TZ(%s, 'SYSTEM', @@session.time_zone) "
                         "AND created_at < CONVERT_TZ(%s + INTERVAL 1 DAY, 'SYSTEM', @@session.time_zone)")
            params += [f"{date} 00:00:00", f"{date} 00:00:00"]
        try:
            conn = _get_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT unique_id FROM camera_report_rtsp WHERE {' AND '.join(conds)}", tuple(params))
                    uids = {str(r.get("unique_id") or "").lower() for r in cur.fetchall() if r.get("unique_id")}
            finally:
                conn.close()
        except Exception as e:
            logger.error(f"Failed to load region detections ({region}): {e}")
    _region_uid_cache[ck] = (now, uids)
    if len(_region_uid_cache) > 64:
        for k in sorted(_region_uid_cache, key=lambda k: _region_uid_cache[k][0])[:32]:
            _region_uid_cache.pop(k, None)
    return uids


@app.get("/detections/regions")
async def get_detection_regions():
    """Distinct regions (RTSP camera_links_rtsp) for the Detections page filter dropdown."""
    _, regions = await asyncio.to_thread(_get_region_map)
    return {"success": True, "data": regions}


def parse_detection_filename(
    filename: str,
    type_key: str,
    file_path: Optional[Path] = None,
    is_new_image: bool = False,
    source: str = "hls",
) -> dict:
    """Parse metadata from a detection image filename.

    For RTSP files the naming convention is:
        {script}_{camera_id_pk}_{camera_no}_{date}_{time}_{extra}.jpg
    For HLS files the naming convention is:
        {camera_id}_{date}_{time}_{extra}.jpg
    """
    file_obj = Path(filename)
    basename = file_obj.name
    stem = file_obj.stem  # without extension

    date_str, time_str = "", ""
    camera_id = ""
    suffix = ""
    rtsp_pk = 0
    exam_id = None
    uid = None

    # Extract exam_id if present
    exam_match = re.search(r'_exam(\d+)_', stem, flags=re.IGNORECASE)
    if not exam_match:
        # Check without trailing underscore just in case ts follows directly 
        exam_match = re.search(r'_exam(\d+)', stem, flags=re.IGNORECASE)
    if exam_match:
        exam_id = int(exam_match.group(1))

    # Extract shift_id embedded in the filename as _shift{id}_ (added by the
    # detection workers). This is the execution's shift and is the authoritative
    # source — the camera-metadata shift_id is often NULL (RTSP / all-shifts HLS).
    # A "0" placeholder (tampering / env unset) is treated as absent.
    filename_shift_id = None
    shift_match = re.search(r'_shift(\d+)', stem, flags=re.IGNORECASE)
    if shift_match:
        try:
            _sid = int(shift_match.group(1))
            filename_shift_id = _sid if _sid > 0 else None
        except ValueError:
            filename_shift_id = None

    # Extract gpu_id (= WORKER_INDEX) embedded by detection workers as _gpu{N}_.
    # This is the PRIMARY operator-sharding key. Older files have no _gpu token
    # (gpu_id stays None → falls back to DB enrichment, then admin/client-only).
    gpu_id_fn = None
    gpu_match = re.search(r'_gpu(\d+)', stem, flags=re.IGNORECASE)
    if gpu_match:
        gpu_id_fn = int(gpu_match.group(1))

    # The uid is typically the the last segment of the stem
    uid = stem.split("_")[-1]

    # ── Try RTSP naming pattern: {prefix}_{pk}_{camNo}_{date}_{time}... ──
    # Now agnostic to the source directory to handle complex samarth-style paths
    rtsp_split = _split_rtsp_stem(stem)
    if rtsp_split:
        _, rtsp_device_id, rtsp_camera_no = rtsp_split
        dt_match = re.search(r'(\d{8})_(\d{6})', stem)
        if dt_match:
            date_str = dt_match.group(1)
            time_str = dt_match.group(2)
            camera_id = f"{rtsp_device_id}_{rtsp_camera_no}"
            suffix = stem[dt_match.end():].strip('_')
        else:
            camera_id = stem
    else:
        # ── HLS / legacy naming ──
        dt_match = re.search(r'(\d{8})_(\d{6})', stem)
        if dt_match:
            date_str = dt_match.group(1)
            time_str = dt_match.group(2)
            camera_id = stem[:dt_match.start()].strip('_')
            suffix = stem[dt_match.end():].strip('_')
        else:
            camera_id = stem

    # Format datetime
    detected_at = ""
    if date_str and time_str:
        try:
            dt = datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S")
            detected_at = dt.strftime("%d %b %Y, %I:%M:%S %p")
        except Exception:
            detected_at = f"{date_str} {time_str}"

    # Extract confidence
    conf_match = re.search(r'conf([\d.]+)', suffix)
    confidence = float(conf_match.group(1)) if conf_match else None

    # Extract count (persons / violations)
    count_match = re.search(r'(?:persons|violations)(\d+)', suffix)
    count = int(count_match.group(1)) if count_match else None

    issue_match = re.search(r'([a-zA-Z]+)\d*$', suffix)
    issue_type = issue_match.group(1).lower() if issue_match else ""
    if type_key == "invigilator":
        inv_parts = {p.lower() for p in file_obj.parts}
        if "no_targets" in inv_parts:
            issue_type = "no_targets"
        elif "static_person" in inv_parts:
            issue_type = "static_person"
        else:
            # 13 Oct 2026: the unified detector puts the event in the filename
            # (..._gpuN_static_person_<ts>_<uid>.jpg / ..._no_targets_...). Files saved before
            # that carry no event, so the label stays empty (the regex above only returns noise).
            issue_type = _invigilator_issue_from_name(stem)

    exam_date_iso = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}" if date_str else ""

    # ── Metadata lookup: RTSP uses device_id+camera_no, HLS uses ch_code ──
    cam_meta = {}
    if source == "rtsp":
        rtsp_split = _split_rtsp_stem(stem)
        if rtsp_split:
            _, dev_id, cam_no_part = rtsp_split
            cam_meta = _camera_meta_for_rtsp_device_ch(dev_id, cam_no_part, exam_id)
            logger.debug(f"RTSP metadata lookup: dev_id={dev_id}, cam_no={cam_no_part}, found={bool(cam_meta)}")
    
    # Fallback to HLS lookup if RTSP lookup failed or if source is HLS
    if not cam_meta:
        ch_no = _extract_ch_no(camera_id)
        if ch_no:
            cam_meta = _camera_meta_for_ch(ch_no, exam_date_iso)
            logger.debug(f"HLS metadata lookup: ch_no={ch_no}, exam_date={exam_date_iso}, found={bool(cam_meta)}")
        
        # If HLS lookup failed and we have exam_id, try RTSP lookup as fallback
        if not cam_meta and exam_id and ch_no:
            # Try to find in RTSP table using camera_no
            cam_meta = _camera_meta_for_rtsp_device_ch("", ch_no)
            if cam_meta:
                logger.debug(f"Fallback RTSP metadata lookup succeeded: ch_no={ch_no}")

    ch_no_display = str(cam_meta.get("camera_no") or cam_meta.get("ch_code") or _extract_ch_no(camera_id))
    camera_name = cam_meta.get("camera_name") or camera_id
    center_name = cam_meta.get("centre_name") or ""
    city = cam_meta.get("city") or ""
    state = cam_meta.get("state") or ""
    tc_code = cam_meta.get("tc_code")
    # Prefer the shift embedded in the filename (the execution's shift); fall back
    # to the camera's assigned shift from metadata when the filename has none.
    shift_id = filename_shift_id or cam_meta.get("shift_id")
    category = cam_meta.get("camera_category") or cam_meta.get("classification") or ""
    cctv_url = cam_meta.get("cctv_url") or ""

    now_ms = int(datetime.now().timestamp() * 1000)
    timestamp_iso = datetime.now().isoformat()
    date_display = ""
    if date_str:
        date_display = f"{date_str[6:]}-{date_str[4:6]}-{date_str[:4]}"

    # Calculate detectedAt timestamp in milliseconds from the filename date/time
    detected_at_ms = None
    if date_str and time_str:
        try:
            dt = datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S")
            detected_at_ms = int(dt.timestamp() * 1000)
        except Exception:
            detected_at_ms = now_ms  # Fallback to current time

    # Feed-order key: the filename's own capture time (same clock it was written in).
    created_at_iso = None
    if date_str and time_str:
        try:
            created_at_iso = datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S").strftime("%Y-%m-%dT%H:%M:%S")
        except Exception:
            created_at_iso = None

    image_rel = quote(str(file_obj.as_posix()), safe="/")
    issue_label_map = {
        "no_targets": "Absent (no invigilator)",
        "static_person": "Not moving (static)",
    }

    # ── Image URL: different endpoint for RTSP vs HLS ──
    if source == "rtsp":
        image_url = f"/serve-rtsp-detection-images/{DETECTION_FOLDERS[type_key]}/{image_rel}"
    else:
        image_url = f"/serve-detection-images/{DETECTION_FOLDERS[type_key]}/{image_rel}"

    return {
        "filename":    basename,
        "relativePath": str(file_obj.as_posix()),
        "type":        type_key,
        "label":       DETECTION_LABELS.get(type_key, type_key),
        "camera_id":   camera_id,
        "cameraId":    camera_id,
        "chNo":        int(ch_no_display) if ch_no_display and ch_no_display.isdigit() else None,
        "time":        time_str,
        "rawDate":     date_str,
        "issueType":   issue_type,
        "issueLabel":  issue_label_map.get(issue_type, issue_type.replace("_", " ").title() if issue_type else ""),
        "detectionType": type_key,
        "addedAt":     now_ms,
        "detectedAt":  detected_at_ms,  # ← Actual detection timestamp in ms
        "newBadgeAt":  now_ms if is_new_image else None,
        "timestamp":   timestamp_iso,
        "isNewImage":  is_new_image,
        "source":      source,
        "cameraName":  camera_name,
        "centerName":  center_name,
        "device_id":   cam_meta.get("device_id") or "",
        "camera_no":   cam_meta.get("camera_no") or ch_no_display,
        "city":        city,
        "state":       state,
        "tcCode":      tc_code,
        "tc_code":     tc_code,
        "shift_id":    shift_id,
        "category":    category,
        "cctvUrl":     cctv_url,
        "path":        str(file_path) if file_path else "",
        "detected_at": detected_at,
        "date":        exam_date_iso,
        "examDate":    date_display,
        "confidence":  confidence,
        "count":       count,
        "image_url":   image_url,
        "exam_id":     exam_id,
        "uid":         uid,
        "id":          _uid_feed_id(uid),
        "gpu_id":      gpu_id_fn,
        "created_at":  created_at_iso,
    }



@app.get("/detections")
def list_detections(
    type: Optional[str] = None,
    date: Optional[str] = None,
    search: Optional[str] = None,
    source: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    exam_id: Optional[str] = None,
    shift_id: Optional[str] = None,
    region: Optional[str] = None,      # RTSP-only (camera_links_rtsp.region); see _get_region_map
    gpu_id: Optional[int] = None,      # operator sharding: restrict to this worker's gpu
    page: int = 1,
    limit: int = 50,
    until: Optional[str] = None,       # queued-review anchor (see _FEED_SOURCE_RANK)
    until_source: Optional[str] = None,
    until_id: Optional[int] = None,
    issue: Optional[str] = None,       # invigilator only: static_person | no_targets
):
    selected_types = set(type.split(',')) if type else set()
    check_types = selected_types if selected_types else set(DETECTION_FOLDERS.keys())
    needs_search = bool(search)
    # Filter by shift = filter by that shift's time window (robust on historical
    # data that lacks a reliable shift tag). Fold it into start/end time bounds.
    start_time, end_time = _apply_shift_window(shift_id, start_time, end_time)
    has_extra_filters = bool(exam_id or start_time or end_time)

    # Operator gpu sharding: pre-compile a cheap regex for the _gpu{N}_ token
    # embedded in detection filenames. None = no gpu filter (admin/client).
    _gpu_filter_pat = re.compile(rf'_gpu{int(gpu_id)}[_.]', re.IGNORECASE) if gpu_id is not None else None

    # Take stable references to avoid races with the background watcher.
    snapshot = known_detection_files
    date_index = known_detection_by_date

    region = (region or "").strip()
    region_map = {}
    region_uids = None
    if region:
        region_map, _ = _get_region_map()
        region_uids = _region_uids(region, exam_id, date)

    # Single pass: compute counts for ALL types (for the sidebar / header pill)
    # AND build the candidate list for the requested type(s) only.
    # When a date filter is provided and the index is populated we iterate only
    # the O(k) bucket for that date instead of the full O(N) snapshot.
    all_counts = {k: 0 for k in DETECTION_FOLDERS}
    invigilator_issue_counts = {"static_person": 0, "no_targets": 0, "unknown": 0}
    candidates = []  # (sort_key, type_key, relative_path, origin, feed_id)
    skipped_uids = _get_skipped_uids()
    untagged_gpu = None   # loaded on the first untagged file an operator request hits

    for type_key in DETECTION_FOLDERS:
        # Use date index for O(k) lookup; fall back to full snapshot when the
        # index isn't ready yet or when no date filter is given.
        using_date_index = bool(date and date_index and type_key in date_index)
        if using_date_index:
            tagged_paths = date_index[type_key].get(date, set())
        else:
            tagged_paths = snapshot.get(type_key, set())

        for tagged_path in tagged_paths:
            try:
                origin, relative_path = tagged_path.split(":", 1)
            except ValueError:
                continue

            if source == "rtsp" and origin != "rtsp":
                continue
            if source == "hls" and origin != "hls":
                continue

            # Operator gpu sharding: a file with a _gpu token is shown only to that
            # gpu's operators. Old untagged files use the gpu_id on their DB row, and
            # if none was recorded (no way to shard them) every operator sees them.
            if _gpu_filter_pat is not None:
                basename_for_gpu = relative_path.split("/")[-1] if "/" in relative_path else relative_path
                if not _gpu_filter_pat.search(basename_for_gpu):
                    if _ANY_GPU_TOKEN.search(basename_for_gpu):
                        continue
                    if untagged_gpu is None:
                        untagged_gpu = _untagged_gpu_map(snapshot)
                    db_gpu = untagged_gpu.get(os.path.splitext(basename_for_gpu)[0].split("_")[-1])
                    if db_gpu is not None and db_gpu != int(gpu_id):
                        continue

            # Region filter (RTSP only — no region on HLS cameras): the file's uid must be one of
            # the region's detections (exam + centre), preloaded above in one query.
            if region:
                if origin != "rtsp":
                    continue
                uid_for_region = os.path.splitext(relative_path.split("/")[-1])[0].split("_")[-1].lower()
                if uid_for_region not in region_uids:
                    continue

            # Date is pre-filtered by the index; only run the regex for the
            # remaining filters to avoid redundant filename parsing.
            check_date = None if using_date_index else date
            if (check_date or has_extra_filters) and not _basic_detection_matches(
                relative_path, check_date, exam_id, start_time, end_time
            ):
                continue

            basic = _basic_detection_meta(relative_path)
            # Operator-skipped detections stay in the admin list and counts —
            # every detection is shown, flagged `skipped` below, never hidden.

            all_counts[type_key] += 1

            if type_key == "invigilator":
                _iss = _invigilator_issue_from_name(relative_path) or "unknown"
                invigilator_issue_counts[_iss] = invigilator_issue_counts.get(_iss, 0) + 1
                if issue and _iss != issue:
                    continue

            if type_key in check_types:
                candidates.append((basic["sort_key"], type_key, relative_path, origin, basic["fid"]))

    # Pagination anchor: only detections at-or-before it are paged; newer ones
    # wait behind the "N new" pill. Sidebar counts above stay live. Position is
    # (second, source rank, feed_id) — feed_id is the uid-derived tie-break the
    # item carries as `id`, so same-second ties split exactly like the frontend.
    until_dt = _parse_feed_until(until)
    if until_dt is not None:
        until_pos = (until_dt.strftime("%Y%m%d%H%M%S"),
                     _FEED_SOURCE_RANK.get(until_source, 0), until_id or 0)

        def _at_or_before(c):
            # sort_key is "YYYY-MM-DD" + "HHMMSS"; drop the dashes to compare.
            if until_id is None:
                # Old-style anchor (no id): whole second on the paged side.
                return (c[0].replace("-", ""), _FEED_SOURCE_RANK.get(c[3], 0)) <= until_pos[:2]
            return (c[0].replace("-", ""), _FEED_SOURCE_RANK.get(c[3], 0), c[4]) <= until_pos

        candidates = [c for c in candidates if _at_or_before(c)]

    # Newest first (YYYYMMDDHHMMSS lexicographic == chronological), then source, then feed_id.
    start_idx = (page - 1) * limit
    _order = lambda x: (x[0], _FEED_SOURCE_RANK.get(x[3], 0), x[4])
    total_candidates = len(candidates)
    if not needs_search and start_idx + limit < total_candidates // 4:
        # Only this page is parsed below, so pick just the top start_idx+limit
        # (O(n log k)) instead of sorting every file on disk (O(n log n)).
        candidates = heapq.nlargest(start_idx + limit, candidates, key=_order)
    else:
        candidates.sort(key=_order, reverse=True)

    if needs_search:
        # Search path: parse all filtered candidates, apply text filter, paginate.
        rows = []
        q = search.lower()
        for _, type_key, relative_path, origin, _fid in candidates:
            base_dir = RTSP_RESULTS_DIR if origin == "rtsp" else RESULTS_DIR
            file_path = base_dir / DETECTION_FOLDERS[type_key] / relative_path
            item = parse_detection_filename(
                relative_path, type_key, file_path,
                is_new_image=False, source=origin,
            )
            haystack = " ".join([
                str(item.get("camera_id") or ""),
                str(item.get("cameraName") or ""),
                str(item.get("centerName") or ""),
                str(item.get("city") or ""),
                str(item.get("state") or ""),
                str(item.get("tcCode") or ""),
            ]).lower()
            if q in haystack:
                rows.append(item)

        # Recompute counts from the search-filtered result set.
        all_counts = {k: 0 for k in DETECTION_FOLDERS}
        for item in rows:
            t = item.get("type", "")
            if t in all_counts:
                all_counts[t] += 1

        total = len(rows)
        paginated = rows[start_idx: start_idx + limit]
    else:
        # Fast path: only parse the `limit` items on this page.
        total = total_candidates
        page_candidates = candidates[start_idx: start_idx + limit]
        paginated = []
        for _, type_key, relative_path, origin, _fid in page_candidates:
            base_dir = RTSP_RESULTS_DIR if origin == "rtsp" else RESULTS_DIR
            file_path = base_dir / DETECTION_FOLDERS[type_key] / relative_path
            item = parse_detection_filename(
                relative_path, type_key, file_path,
                is_new_image=False, source=origin,
            )
            paginated.append(item)

    # ── DB: pushed_to_client + gpu_id for the paginated slice only ─────────────
    uids_to_check = [item.get("uid") for item in paginated if item.get("uid")]
    pushed_uids = set()
    uid_db_meta = {}
    if uids_to_check:
        try:
            from scripts.detection.utils.db_client import _get_connection
            conn = _get_connection()
            with conn.cursor() as cur:
                fmt = ','.join(['%s'] * len(uids_to_check))

                try:
                    cur.execute(
                        f"""
                        SELECT cr.unique_id, cr.pushed_to_client, cr.gpu_id,
                               cr.shift_id, cr.tc_code, cr.sms_sent, cr.violation_count,
                               es.shift_name
                        FROM camera_report_hls AS cr USE INDEX (idx_unique_id)
                        LEFT JOIN exam_shifts AS es ON es.id = cr.shift_id
                        WHERE cr.unique_id IN ({fmt})
                        """,
                        tuple(uids_to_check)
                    )
                    for row in cur.fetchall():
                        uid = row.get("unique_id")
                        if uid:
                            meta = uid_db_meta.setdefault(uid, {})
                            if row.get("pushed_to_client") == 1:
                                pushed_uids.add(uid)
                            if row.get("gpu_id") is not None:
                                meta["gpu_id"] = row["gpu_id"]
                            if row.get("shift_id") is not None:
                                meta["shift_id"] = row.get("shift_id")
                            if row.get("shift_name"):
                                meta["shiftName"] = row.get("shift_name")
                            if row.get("tc_code"):
                                meta["tcCode"] = row.get("tc_code")
                            if row.get("sms_sent") is not None:
                                meta["sms_sent"] = row.get("sms_sent")
                            if row.get("violation_count") is not None:
                                meta["violation_count"] = row.get("violation_count")
                except Exception as e:
                    logger.error(f"HLS pushed uids fetch failed: {e}")

                try:
                    cur.execute(
                        f"""
                        SELECT cr.unique_id, cr.pushed_to_client, cr.gpu_id,
                               cr.shift_id, cr.tc_code, cr.sms_sent, cr.violation_count,
                               es.shift_name
                        FROM camera_report_rtsp AS cr USE INDEX (idx_unique_id)
                        LEFT JOIN exam_shifts AS es ON es.id = cr.shift_id
                        WHERE cr.unique_id IN ({fmt})
                        """,
                        tuple(uids_to_check)
                    )
                    for row in cur.fetchall():
                        uid = row.get("unique_id")
                        if uid:
                            meta = uid_db_meta.setdefault(uid, {})
                            if row.get("pushed_to_client") == 1:
                                pushed_uids.add(uid)
                            if row.get("gpu_id") is not None:
                                meta["gpu_id"] = row["gpu_id"]
                            if row.get("shift_id") is not None:
                                meta["shift_id"] = row.get("shift_id")
                            if row.get("shift_name"):
                                meta["shiftName"] = row.get("shift_name")
                            if row.get("tc_code"):
                                meta["tcCode"] = row.get("tc_code")
                            if row.get("sms_sent") is not None:
                                meta["sms_sent"] = row.get("sms_sent")
                            if row.get("violation_count") is not None:
                                meta["violation_count"] = row.get("violation_count")
                except Exception as e:
                    logger.error(f"RTSP pushed uids fetch failed: {e}")
            conn.close()
        except Exception as e:
            logger.error(f"Failed to fetch pushed uids for paginated data: {e}")

    for item in paginated:
        uid = item.get("uid")
        meta = uid_db_meta.get(uid, {})
        item["pushed_to_client"] = 1 if uid in pushed_uids else 0
        item["skipped"] = 1 if uid in skipped_uids else 0
        item["sms_sent"] = 1 if meta.get("sms_sent") == 1 else 0
        if not region_map and item.get("device_id"):
            # Item display doesn't require the `region` query filter to be active —
            # load the map lazily (still TTL-cached) so cards can show region too.
            region_map, _ = _get_region_map()
        tc_for_region = meta.get("tcCode") or item.get("tc_code")
        reg = (_region_cache["centres"].get(f"{item.get('exam_id')}|{tc_for_region}") if tc_for_region else None) \
            or region_map.get(f"{item.get('device_id')}_{item.get('camera_no')}")
        if reg:
            item["region"] = reg
        # Filename gpu_id is primary (e.g. _gpu4_ token); only fall back to the
        # DB column when the filename had no _gpu token (older detections).
        db_gpu = meta.get("gpu_id")
        if db_gpu is not None and item.get("gpu_id") is None:
            item["gpu_id"] = db_gpu
        if meta.get("shift_id") is not None:
            item["shift_id"] = meta.get("shift_id")
        if meta.get("shiftName"):
            item["shiftName"] = meta.get("shiftName")
            item["shift_name"] = meta.get("shiftName")
        if meta.get("tcCode"):
            item["tcCode"] = meta.get("tcCode")
            item["tc_code"] = meta.get("tcCode")
        # Proximity repeat count ("Proximity Violation N" on the card).
        if meta.get("violation_count") is not None:
            item["violation_count"] = meta.get("violation_count")

    # Resolve shift names for the page (covers filename-derived shift_ids whose
    # camera_report row had a NULL shift_id) so the cards always show the shift.
    _attach_shift_names(paginated)

    return {
        "success": True,
        "total":   total,
        "page":    page,
        "limit":   limit,
        "counts":  all_counts,
        "invigilatorIssueCounts": invigilator_issue_counts,
        "data":    paginated,
    }



def _validate_relative_path(path_str: str) -> Path:
    candidate = Path(path_str)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise HTTPException(status_code=400, detail="Invalid relative path")
    return candidate


def _resolve_detection_source_path(source: str, type_key: str, relative_path: str) -> Path:
    if source not in {"hls", "rtsp"}:
        raise HTTPException(status_code=400, detail="Invalid source")
    if type_key not in DETECTION_FOLDERS:
        raise HTTPException(status_code=400, detail="Invalid detection type")

    folder_name = DETECTION_FOLDERS[type_key]
    base_dir = RESULTS_DIR if source == "hls" else RTSP_RESULTS_DIR
    safe_rel = _validate_relative_path(relative_path)
    abs_path = (base_dir / folder_name / safe_rel).resolve()

    if not str(abs_path).startswith(str((base_dir / folder_name).resolve())):
        raise HTTPException(status_code=400, detail="Invalid relative path")
    if (not abs_path.exists() or not abs_path.is_file()) and not _fetch_from_worker(str(abs_path)):
        raise HTTPException(status_code=404, detail=f"Source file not found: {relative_path}")

    return abs_path


class DetectionSkipRequest(BaseModel):
    uid: str


def _set_detection_skipped(uid: str, skipped: bool) -> int:
    """Persist an operator skip (or its undo) on whichever report table holds the uid."""
    conn = _get_connection()
    updated = 0
    try:
        with conn.cursor() as cur:
            for table in ("camera_report_hls", "camera_report_rtsp"):
                if skipped:
                    cur.execute(f"UPDATE {table} SET skipped = 1, skipped_at = NOW() WHERE unique_id = %s", (uid,))
                else:
                    cur.execute(f"UPDATE {table} SET skipped = 0, skipped_at = NULL WHERE unique_id = %s", (uid,))
                updated += cur.rowcount
        conn.commit()
    finally:
        conn.close()
    return updated


@app.post("/detections/skip")
async def skip_detection(payload: DetectionSkipRequest):
    """Operator reviewed this detection and chose not to push it — hide it for good."""
    try:
        updated = await asyncio.to_thread(_set_detection_skipped, payload.uid, True)
    except Exception as e:
        logger.error(f"[skip_detection] {payload.uid}: {e}")
        raise HTTPException(status_code=500, detail="Failed to skip detection")
    (await asyncio.to_thread(_get_skipped_uids)).add(payload.uid)
    return {"success": True, "uid": payload.uid, "updated": updated}


@app.post("/detections/skip/undo")
async def unskip_detection(payload: DetectionSkipRequest):
    """Reverse a skip (mis-click recovery)."""
    try:
        updated = await asyncio.to_thread(_set_detection_skipped, payload.uid, False)
    except Exception as e:
        logger.error(f"[unskip_detection] {payload.uid}: {e}")
        raise HTTPException(status_code=500, detail="Failed to undo skip")
    (await asyncio.to_thread(_get_skipped_uids)).discard(payload.uid)
    return {"success": True, "uid": payload.uid, "updated": updated}


class ClientDetectionCopyItem(BaseModel):
    source: str
    type: str
    relativePath: str
    uid: Optional[str] = None


class ClientDetectionCopyRequest(BaseModel):
    items: list[ClientDetectionCopyItem]
    # User id of the operator pushing these detections to the client.
    pushedBy: Optional[int] = None


# Strong refs to fire-and-forget background tasks so they are not GC'd mid-flight.
_BACKGROUND_TASKS: set = set()


async def _trigger_sms_alert(uid: str, source: str) -> None:
    """Fire-and-forget call to the Node SMS bridge after a detection is pushed.

    All gating (NTA exam, invigilator/proximity template, per-assignment toggle,
    idempotency, recipient resolution) lives in the Node endpoint. Any failure
    here must never affect the push, so everything is swallowed.
    """
    if not uid:
        return
    try:
        url = f"{MAIN_BACKEND_URL}/sms/send-push-alert"
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, json={"uid": uid, "source": source})
            try:
                logger.info(f"SMS bridge {uid} ({source}) -> {resp.status_code}: {resp.text[:200]}")
            except Exception:
                pass
    except Exception as e:
        logger.warning(f"SMS bridge call failed for uid={uid}: {e}")


# ── Proximity repeat count as the CLIENT sees it ─────────────────────────────
# The worker counts every report of the same pair (violation_count 1, 2, 3 ...), false
# positives included. Operators push only the true ones, so the client could see "2"
# without ever having seen "1". At push time the client count is worked out instead:
#   - the pair's previous detection (same violation_chain, earlier time) was pushed and
#     is still on the client's side, AND it is at most PROXIMITY_CLIENT_MAX_GAP_S older
#       → continue: its client count + 1
#   - otherwise (no previous one, previous was not pushed / was pulled back, or the gap
#     is longer)  → restart at 1
# violation_count keeps the worker's raw count for operators.
PROXIMITY_CLIENT_MAX_GAP_S = int(os.environ.get("PROXIMITY_CLIENT_MAX_GAP_S", "150"))


def _report_time(value):
    for fmt in ("%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(str(value).strip(), fmt)
        except (TypeError, ValueError):
            continue
    return None


def _client_violation_count(cur, table: str, row: dict):
    """Client-facing repeat count for a proximity detection being pushed; None otherwise."""
    if row.get("detection_type") != "proximity_detection" or row.get("violation_count") is None:
        return None
    if row.get("client_violation_count") is not None:      # pushed before: keep what the client saw
        return int(row["client_violation_count"])
    chain = row.get("violation_chain")
    t = _report_time(row.get("date_time"))
    if not chain or t is None:
        return 1
    cur.execute(
        f"SELECT id, date_time, pushed_to_client, remove_from_client, client_violation_count "
        f"FROM {table} WHERE violation_chain = %s AND id <> %s",
        (chain, row.get("id")),
    )
    prev, prev_t = None, None
    for r in cur.fetchall():
        rt = _report_time(r.get("date_time"))
        if rt is None or rt > t or (rt == t and r["id"] > row.get("id", 0)):
            continue
        if prev_t is None or rt > prev_t or (rt == prev_t and r["id"] > prev["id"]):
            prev, prev_t = r, rt
    if prev is None:
        return 1
    sent = (int(prev.get("pushed_to_client") or 0) == 1
            and int(prev.get("remove_from_client") or 0) == 0
            and prev.get("client_violation_count") is not None)
    if sent and (t - prev_t).total_seconds() <= PROXIMITY_CLIENT_MAX_GAP_S:
        return int(prev["client_violation_count"]) + 1
    return 1


@app.post("/client-detections/copy")
async def copy_client_detections(payload: ClientDetectionCopyRequest):
    copied = []
    failed = []
    pushed_by = payload.pushedBy
    pushed_by_name = _user_names_for_ids([pushed_by]).get(pushed_by) if pushed_by else None

    conn = _get_connection()
    try:
        with conn.cursor() as cur:
            for item in payload.items:
                if not item.uid:
                    failed.append({"relativePath": item.relativePath, "error": "No uid provided"})
                    continue
                
                table_name = "camera_report_rtsp" if item.source == "rtsp" else "camera_report_hls"
                folder_name = DETECTION_FOLDERS.get(item.type, item.type)
                item_uid = str(item.uid).lower()
                filename = Path(item.relativePath).name
                row = None
                
                # Fetch first. MySQL UPDATE rowcount can be 0 when the row is already pushed.
                try:
                    cur.execute(f"SELECT * FROM {table_name} WHERE unique_id = %s LIMIT 1", (item_uid,))
                    row = cur.fetchone()

                    if not row:
                        failed.append({"uid": item.uid, "error": f"uid {item.uid} not found"})
                        continue

                    pushed_at_dt = datetime.now().replace(microsecond=0)
                    client_count = _client_violation_count(cur, table_name, row)
                    cur.execute(
                        f"""
                        UPDATE {table_name}
                        SET pushed_to_client = 1,
                            pushed_by = %s,
                            pushed_at = %s,
                            unique_id = COALESCE(NULLIF(unique_id, ''), %s),
                            client_violation_count = COALESCE(%s, client_violation_count)
                        WHERE id = %s
                        """,
                        (pushed_by, pushed_at_dt, item_uid, client_count, row.get("id")),
                    )
                    row["client_violation_count"] = client_count
                    if not row.get("unique_id"):
                        row["unique_id"] = item_uid
                    pushed_at_ms = int(datetime.now().timestamp() * 1000)
                except Exception as e:
                    failed.append({"uid": item.uid, "error": f"DB update failed on {table_name}: {e}"})
                    continue
                
                if row:
                    imageurl_full = str(row.get("imageurl", ""))
                    filename = imageurl_full.split("/")[-1] if "/" in imageurl_full else imageurl_full
                    
                    copied_item = parse_detection_filename(
                        filename,
                        item.type,
                        file_path=None,
                        is_new_image=False,
                        source=item.source,
                    )
                    
                    copied_item.update({
                        "source": item.source,
                        "type": item.type,
                        "relativePath": item.relativePath,
                        "id": row.get("id"),
                        "cameraName": row.get("camera_name"),
                        "centerName": row.get("center_name", "") or row.get("centre_name", ""),
                        "city": row.get("city"),
                        "state": row.get("state"),
                        "tcCode": row.get("tc_code"),
                        "tc_code": row.get("tc_code"),
                        "shift_id": row.get("shift_id"),
                        "category": row.get("camera_category", ""),
                        "uid": row.get("unique_id"),
                        "updatedAt": pushed_at_ms,
                        "updated_at": pushed_at_ms,
                        # SMS now fires when the client ACCEPTS (not on push).
                        "sms_sent": 0,
                        "accepted": 0,
                        # What the client sees (see _client_violation_count); raw count otherwise.
                        "violation_count": (row.get("client_violation_count")
                                            if row.get("client_violation_count") is not None
                                            else row.get("violation_count")),
                        "pushedBy": pushed_by,
                        "pushed_by": pushed_by,
                        "pushedByName": pushed_by_name,
                        # Client feed position (see _FEED_SOURCE_RANK).
                        "pushed_at": _feed_iso(pushed_at_dt),
                        "created_at": _feed_iso(row.get("created_at")),
                    })
                    # Region (RTSP only) so the client page's live region filter can keep this push.
                    if item.source == "rtsp" and row.get("tc_code"):
                        _get_region_map()
                        reg = _region_cache["centres"].get(f"{row.get('exam_id')}|{str(row.get('tc_code')).strip()}")
                        if reg:
                            copied_item["region"] = reg
                    copied.append(copied_item)
                    
            shift_name_map = _shift_names_for_ids(item.get("shift_id") for item in copied)
            for item in copied:
                shift_id = item.get("shift_id")
                try:
                    shift_name = shift_name_map.get(int(shift_id)) if shift_id is not None else None
                except (TypeError, ValueError):
                    shift_name = None
                if shift_name:
                    item["shiftName"] = shift_name
                    item["shift_name"] = shift_name

            # After all updates, emit client detections and updated client counts
            for item in copied:
                await sio.emit("client-detection:new", item)
                
                # Emit detection:pushed event for multi-user synchronization
                # This notifies all connected users that this detection has been pushed
                await sio.emit("detection:pushed", {
                    "uid": item.get("uid"),
                    "pushedBy": pushed_by,
                    "pushedByName": pushed_by_name,
                    "pushedAt": item.get("updatedAt")
                })
            
            # Re-fetch total client counts for today
            try:
                today_iso = datetime.now().date().isoformat()
                cur.execute("""
                    SELECT camera_category, COUNT(*) as count 
                    FROM camera_report_hls 
                    WHERE exam_date = %s 
                    AND pushed_to_client = 1 
                    AND (remove_from_client IS NULL OR remove_from_client = 0)
                    GROUP BY camera_category
                """, (today_iso,))
                hls_c = cur.fetchall()
                
                cur.execute("""
                    SELECT camera_category, COUNT(*) as count 
                    FROM camera_report_rtsp 
                    WHERE exam_date = %s 
                    AND pushed_to_client = 1 
                    AND (remove_from_client IS NULL OR remove_from_client = 0)
                    GROUP BY camera_category
                """, (today_iso,))
                rtsp_c = cur.fetchall()
                
                client_counts = {}
                for row in hls_c + rtsp_c:
                    cat = row["camera_category"]
                    client_counts[cat] = client_counts.get(cat, 0) + row["count"]
                
                await sio.emit("client-detection:counts", client_counts)
                logger.info(f"Emitted client counts after copy: {client_counts}")
            except Exception as e:
                logger.error(f"Failed to emit client counts: {e}")
                
        conn.commit()
    except Exception as e:
        logger.error(f"DB Error in /client-detections/copy: {e}")
        return {"success": False, "error": str(e)}
    finally:
        conn.close()

    # NOTE: SMS alerts are NO LONGER sent on push. They are now sent when the
    # CLIENT accepts a detection (cctv_backend POST /client-detections/accept),
    # which delivers to the tc_code-mapped observer number(s). The push-time
    # _trigger_sms_alert bridge is intentionally not called here anymore.

    return {"success": True, "copied": copied, "failed": failed}


@app.get("/client-detections")
def list_client_detections(
    page: int = 1,
    limit: int = 100,
    source: Optional[str] = None,
    type: Optional[str] = None,
    date: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    search: Optional[str] = None,
    exam_id: Optional[int] = None,
    shift_id: Optional[int] = None,
    user_role: Optional[str] = None,
    user_id: Optional[int] = None,
    user_company: Optional[str] = None,
    until: Optional[str] = None,       # queued-review anchor (see _FEED_SOURCE_RANK)
    until_source: Optional[str] = None,
    until_id: Optional[int] = None,
    region: Optional[str] = None,      # RTSP-only (camera_links_rtsp.region)
):
    all_counts = {k: 0 for k in DETECTION_FOLDERS}

    # Shift filter = that shift's time window folded into start/end (robust on
    # historical rows whose stored shift_id is NULL).
    start_time, end_time = _apply_shift_window(shift_id, start_time, end_time)

    region = (region or "").strip()

    conn = _get_connection()
    try:
        with conn.cursor() as cur:
            # Resolve user exam IDs for non-admin role filtering via user_exam_assignments.
            user_exam_ids = []
            if user_role and user_role not in ('ADMIN', 'OPERATOR', 'service'):
                if user_id:
                    cur.execute(
                        "SELECT exam_id FROM user_exam_assignments WHERE user_id = %s",
                        (user_id,)
                    )
                    user_exam_ids = [row['exam_id'] for row in cur.fetchall()]
                    if not user_exam_ids:
                        return {
                            "success": True, "total": 0, "page": page, "limit": limit,
                            "counts": {k: 0 for k in DETECTION_FOLDERS}, "data": [],
                        }

            sql_folder_names: List[str] = []
            if type:
                sql_folder_names = [
                    DETECTION_FOLDERS[k] for k in type.split(',')
                    if k.strip() in DETECTION_FOLDERS
                ]

            # Date/time are filtered on created_at (an indexed TIMESTAMP that equals the
            # detection's insert time, ~seconds after capture) instead of the unreliable
            # varchar date_time. This lets total/per-type counts/pagination be computed
            # accurately in SQL (COUNT / GROUP BY / LIMIT-OFFSET) instead of capping the
            # fetch at 5000 and counting in Python (which under-reported the real total).
            created_lo = created_hi = None
            if date:
                try:
                    _d = datetime.strptime(str(date)[:10], "%Y-%m-%d")
                    created_lo = _d.strftime("%Y-%m-%d 00:00:00")
                    created_hi = (_d + timedelta(days=1)).strftime("%Y-%m-%d 00:00:00")
                except Exception:
                    created_lo = created_hi = None

            def _build_where(include_type: bool) -> tuple:
                """WHERE shared by count/group/data queries. `include_type` adds the
                detection_type filter (kept OUT for the sidebar counts pass)."""
                # Accepted detections move to the "Accepted Detections" page and
                # should not linger here after a refresh — same convention as
                # remove_from_client already excluding removed ones.
                conds = ["pushed_to_client = 1", "remove_from_client = 0",
                         "(accepted_by_client IS NULL OR accepted_by_client = 0)"]
                params: list = []
                if exam_id:
                    conds.append("exam_id = %s"); params.append(exam_id)
                elif user_exam_ids:
                    ph = ','.join(['%s'] * len(user_exam_ids))
                    conds.append(f"exam_id IN ({ph})"); params.extend(user_exam_ids)
                if created_lo and created_hi:
                    conds.append("created_at >= %s AND created_at < %s")
                    params.extend([created_lo, created_hi])
                if start_time:
                    conds.append("TIME(created_at) >= %s"); params.append(f"{start_time}:00")
                if end_time:
                    conds.append("TIME(created_at) <= %s"); params.append(f"{end_time}:59")
                if search:
                    like = f"%{search}%"
                    conds.append("(camera_name LIKE %s OR center_name LIKE %s OR city LIKE %s "
                                 "OR state LIKE %s OR tc_code LIKE %s OR imageurl LIKE %s)")
                    params.extend([like] * 6)
                if include_type and sql_folder_names:
                    ph = ','.join(['%s'] * len(sql_folder_names))
                    conds.append(f"detection_type IN ({ph})"); params.extend(sql_folder_names)
                # Region has no HLS equivalent — dropping camera_report_hls from
                # active_tables below (when region is set) is what actually excludes
                # HLS rows; this condition only needs to run for the RTSP table.
                if region:
                    # Match the centre (exam + tc_code): a device id + camera no can be two
                    # centres in different regions, which put one region's detections in another.
                    keys = _region_centre_keys(region, exam_id)
                    if keys:
                        conds.append(f"CONCAT(exam_id, '|', tc_code) IN ({','.join(['%s'] * len(keys))})")
                        params.extend(keys)
                    else:
                        conds.append("1 = 0")
                return " AND ".join(conds), params

            where_data, params_data = _build_where(include_type=True)
            where_cnt,  params_cnt  = _build_where(include_type=False)

            # The client feed is ordered by when a detection was PUSHED (an
            # operator can push an hours-old one and it belongs at the top).
            # The anchor bounds the total and page rows, never the sidebar counts.
            feed_at = "COALESCE(pushed_at, created_at)"
            until_dt = _parse_feed_until(until)
            until_str = until_dt.strftime("%Y-%m-%d %H:%M:%S") if until_dt else None
            anchor_rank = _FEED_SOURCE_RANK.get(until_source)

            def _paged_where(table):
                if not until_str:
                    return where_data, list(params_data)
                my_rank = _FEED_SOURCE_RANK["rtsp" if table.endswith("rtsp") else "hls"]
                if anchor_rank is None or until_id is None or my_rank < anchor_rank:
                    return f"{where_data} AND {feed_at} <= %s", list(params_data) + [until_str]
                if my_rank > anchor_rank:
                    return f"{where_data} AND {feed_at} < %s", list(params_data) + [until_str]
                return (f"{where_data} AND ({feed_at} < %s OR ({feed_at} = %s AND id <= %s))",
                        list(params_data) + [until_str, until_str, int(until_id)])

            active_tables = []
            for table in ("camera_report_hls", "camera_report_rtsp"):
                if source == "rtsp" and table == "camera_report_hls":
                    continue
                if source == "hls" and table == "camera_report_rtsp":
                    continue
                # No region data on HLS cameras — a region filter can never match
                # camera_report_hls, and its rows have no device_id/camera_no
                # columns for the subquery above to run against.
                if region and table == "camera_report_hls":
                    continue
                active_tables.append(table)

            # ── Accurate total: SQL COUNT(*) summed across the active tables ──
            total = 0
            for table in active_tables:
                try:
                    w, p = _paged_where(table)
                    cur.execute(f"SELECT COUNT(*) AS c FROM {table} WHERE {w}",
                                tuple(p) if p else None)
                    total += int((cur.fetchone() or {}).get("c") or 0)
                except Exception as e:
                    logger.error(f"Client detections count failed ({table}): {e}")

            # ── Per-type sidebar counts: SQL GROUP BY (type filter excluded) ──
            for table in active_tables:
                try:
                    cur.execute(f"SELECT detection_type, COUNT(*) AS c FROM {table} "
                                f"WHERE {where_cnt} GROUP BY detection_type",
                                tuple(params_cnt) if params_cnt else None)
                    for r in cur.fetchall():
                        folder_name = r.get("detection_type", "")
                        key = next((k for k, v in DETECTION_FOLDERS.items() if v == folder_name), folder_name)
                        if key in all_counts:
                            all_counts[key] += int(r.get("c") or 0)
                except Exception as e:
                    logger.error(f"Client detections counts failed ({table}): {e}")

            # ── Page data: SQL ORDER BY created_at DESC, fetch up to this page, then
            #    merge the two tables and slice. No 5000 cap — any page is reachable. ──
            need = max(1, page * limit)
            db_rows: List[dict] = []
            for table in active_tables:
                try:
                    w, p = _paged_where(table)
                    cur.execute(f"SELECT *, {feed_at} AS feed_at FROM {table} WHERE {w} "
                                f"ORDER BY feed_at DESC, id DESC LIMIT {int(need)}",
                                tuple(p) if p else None)
                    for r in cur.fetchall():
                        r["_source"] = "rtsp" if table.endswith("rtsp") else "hls"
                        db_rows.append(r)
                except Exception as e:
                    logger.error(f"Client detections fetch failed ({table}): {e}")

            db_rows.sort(key=lambda x: (str(x.get("feed_at") or ""),
                                        _FEED_SOURCE_RANK.get(x.get("_source"), 0),
                                        int(x.get("id") or 0)), reverse=True)
            start_idx = (page - 1) * limit
            page_rows = db_rows[start_idx: start_idx + limit]

            shift_name_map = _shift_names_for_ids(row.get("shift_id") for row in page_rows)
            user_name_map = _user_names_for_ids(row.get("pushed_by") for row in page_rows)

            page_slice: List[tuple] = []  # (row, filename, type_key, source_part)
            for row in page_rows:
                imageurl_full = str(row.get("imageurl", ""))
                filename = imageurl_full.split("/")[-1] if "/" in imageurl_full else imageurl_full
                folder_name = row.get("detection_type", "")
                type_key = next((k for k, v in DETECTION_FOLDERS.items() if v == folder_name), folder_name)
                source_part = row.get("_source") or ("rtsp" if "rtsp" in imageurl_full else "hls")
                page_slice.append((row, filename, type_key, source_part))

            # ── Full parse only for the current page (at most `limit` rows) ──
            rows = []
            for row, filename, type_key, source_part in page_slice:
                item = parse_detection_filename(
                    filename, type_key, file_path=None, is_new_image=False, source=source_part,
                )
                item.update({
                    "source":      source_part,
                    "type":        type_key,
                    "filename":    filename,
                    "relativePath": filename,
                    "cameraName":  row.get("camera_name"),
                    "centerName":  row.get("center_name", "") or row.get("centre_name", ""),
                    "city":        row.get("city"),
                    "state":       row.get("state"),
                    "tcCode":      row.get("tc_code"),
                    "tc_code":     row.get("tc_code"),
                    # DB row shift_id wins; fall back to the shift parsed from the
                    # filename (set by parse_detection_filename) when the row is NULL.
                    "shift_id":    row.get("shift_id") or item.get("shift_id"),
                    "shiftName":   shift_name_map.get(row.get("shift_id")) or item.get("shiftName"),
                    "shift_name":  shift_name_map.get(row.get("shift_id")) or item.get("shift_name"),
                    # DB camera_category (HLS) wins; fall back to the scene
                    # classification parsed via cam_meta (RTSP classification),
                    # which is what the admin /detections endpoint already returns.
                    "category":    row.get("camera_category") or item.get("category") or "",
                    "exam_id":     row.get("exam_id"),
                    "uid":         row.get("unique_id"),
                    "pushedBy":    row.get("pushed_by"),
                    "pushed_by":   row.get("pushed_by"),
                    "pushedByName": user_name_map.get(row.get("pushed_by")),
                    "sms_sent":    1 if row.get("sms_sent") == 1 else 0,
                    "sms_sent_at": _epoch_ms(row.get("sms_sent_at")),
                    # Client "Accept" state (cctv_backend sets accepted_by_client).
                    "accepted":    1 if row.get("accepted_by_client") == 1 else 0,
                    "accepted_at": _epoch_ms(row.get("accepted_at")),
                    # Client feed: the client-facing count when it was set at push time.
                    "violation_count": (row.get("client_violation_count")
                                        if row.get("client_violation_count") is not None
                                        else row.get("violation_count")),
                    "_mtime":      _epoch_ms(row.get("created_at")) or 0,
                    "updatedAt":   _epoch_ms(row.get("updated_at")),
                    "updated_at":  _epoch_ms(row.get("updated_at")),
                    # Feed position for the queued-review page (see _FEED_SOURCE_RANK).
                    "id":          row.get("id"),
                    "pushed_at":   _feed_iso(row.get("feed_at")),
                    "created_at":  _feed_iso(row.get("created_at")),
                })
                rows.append(item)

            _attach_shift_names(rows)

    finally:
        conn.close()

    return {
        "success": True,
        "total":   total,
        "page":    page,
        "limit":   limit,
        "counts":  all_counts,
        "data":    rows,
    }

class ClientDetectionRemoveRequest(BaseModel):
    uid: str

@app.post("/client-detections/remove")
async def remove_client_detection(payload: ClientDetectionRemoveRequest):
    conn = _get_connection()
    try:
        with conn.cursor() as cur:
            try:
                sql_hls = "UPDATE camera_report_hls SET remove_from_client = 1 WHERE unique_id = %s"
                cur.execute(sql_hls, (payload.uid,))
            except Exception: pass
            
            try:
                sql_rtsp = "UPDATE camera_report_rtsp SET remove_from_client = 1 WHERE unique_id = %s"
                cur.execute(sql_rtsp, (payload.uid,))
            except Exception: pass
            
            # Re-fetch total client counts after removal
            try:
                today_iso = datetime.now().date().isoformat()
                cur.execute("""
                    SELECT camera_category, COUNT(*) as count 
                    FROM camera_report_hls 
                    WHERE exam_date = %s 
                    AND pushed_to_client = 1 
                    AND (remove_from_client IS NULL OR remove_from_client = 0)
                    GROUP BY camera_category
                """, (today_iso,))
                hls_c = cur.fetchall()
                
                cur.execute("""
                    SELECT camera_category, COUNT(*) as count 
                    FROM camera_report_rtsp 
                    WHERE exam_date = %s 
                    AND pushed_to_client = 1 
                    AND (remove_from_client IS NULL OR remove_from_client = 0)
                    GROUP BY camera_category
                """, (today_iso,))
                rtsp_c = cur.fetchall()
                
                client_counts = {}
                for row in hls_c + rtsp_c:
                    cat = row["camera_category"]
                    client_counts[cat] = client_counts.get(cat, 0) + row["count"]
                
                # Emit updated counts to all connected clients
                await sio.emit("client-detection:counts", client_counts)
                logger.info(f"Emitted updated client counts after removal: {client_counts}")
            except Exception as e:
                logger.error(f"Failed to emit client counts after removal: {e}")
        
        conn.commit()
        
        await sio.emit("client-detection:remove", {"uid": payload.uid, "success": True})
        
        return {"success": True, "message": "Removed successfully"}
    except Exception as e:
        logger.error(f"DB Error in /client-detections/remove: {e}")
        return {"success": False, "error": str(e)}
    finally:
        conn.close()


# ============================================================
# Operator sharding: operators see only detections from their assigned gpu_ids.
# admin / client roles (and unauthenticated) see ALL detections.
# ============================================================

def get_operator_gpu_ids(user_id) -> list:
    """Return the list of gpu_ids assigned to an operator (empty if none)."""
    try:
        conn = _get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT gpu_id FROM users WHERE id = %s", (int(user_id),))
                rows = cur.fetchall()
                if rows and rows[0].get("gpu_id") is not None:
                    return [int(rows[0]["gpu_id"])]
                return []
        finally:
            conn.close()
    except Exception as e:
        logger.error(f"[operator_shard] lookup failed for user {user_id}: {e}")
        return []


@sio.event
async def connect(sid, environ, auth):
    """Role-based rooms:
       - operator with an assigned gpu → join only gpu:{id} rooms for their gpu_ids
       - operator with no gpu assigned → the 'all' room, like admin: their
         detections list is unfiltered too, so live updates must match it
       - admin/client/unauthenticated → join the 'all' room (every detection)
    """
    auth = auth or {}
    role = str(auth.get("role") or "").strip().lower()
    user_id = auth.get("user_id")

    joined = []
    if role == "operator" and user_id not in (None, "", 0, "0"):
        gpu_ids = await asyncio.to_thread(get_operator_gpu_ids, user_id)
        for g in gpu_ids:
            await sio.enter_room(sid, f"gpu:{g}")
            joined.append(f"gpu:{g}")
        if not joined:
            await sio.enter_room(sid, "all")
            joined.append("all")
    else:
        # admin / client / unauthenticated → see everything
        await sio.enter_room(sid, "all")
        joined.append("all")

    logger.info(f"Socket.IO connected sid={sid} role={role or 'none'} rooms={joined}")
    await sio.emit("detections:connected", {"success": True, "role": role, "rooms": joined}, to=sid)


@sio.event
async def disconnect(sid):
    logger.info(f"Socket.IO client disconnected: {sid}")


fastapi_app = app
_socket_app = socketio.ASGIApp(sio, other_asgi_app=fastapi_app, socketio_path="socket.io")


class _ResilientASGIApp:
    """Top-level ASGI guard.

    The embedded Socket.IO/engineio polling handler intermittently raises
    ``RuntimeError: Response content longer/shorter than Content-Length`` under
    heavy ``/socket`` load. As the outermost ASGI app that exception propagated
    into uvicorn's serve TaskGroup and crashed the whole process — which made pm2
    restart the poller and SIGINT-kill any in-flight (multi-hour) NEET
    classification job, so classification never completed.

    Swallow per-request (http/websocket) errors here so one bad request can never
    take down the server. Lifespan errors are always re-raised (startup/shutdown
    must surface). Errors after the response has started can't be recovered, but
    ending the request quietly is far better than killing the process.
    """

    def __init__(self, app):
        self._app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "lifespan":
            await self._app(scope, receive, send)
            return
        try:
            await self._app(scope, receive, send)
        except RuntimeError as exc:
            if "Content-Length" in str(exc):
                logger.warning(
                    f"Suppressed ASGI Content-Length error on {scope.get('path')!r}: {exc}"
                )
                return
            logger.exception(f"Suppressed ASGI RuntimeError on {scope.get('path')!r}")
            return
        except Exception:  # noqa: BLE001 — never let a request crash the server
            logger.exception(f"Suppressed unhandled ASGI error on {scope.get('path')!r}")
            return


app = _ResilientASGIApp(_socket_app)
