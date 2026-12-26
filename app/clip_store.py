"""Detection video clips: where the 1-minute recordings live and how a clip is cut from them.

Shared by the recorder (scripts/detection/pipeline/clip_recorder.py, on every worker), the worker's
/recordings/clip route and main's /detection-clip/{uid} route, so all three agree on the layout:

    <ROOT>/<exam>/<YYYY-MM-DD>/<shift>/<tc_code>/hls_<ch_code>/<HH-MM-SS>.ts

One file per camera per clock minute (ffmpeg segment muxer, stream copy). The file name is the wall-clock
time the chunk starts: normally HH-MM-00, mid-minute after a (re)connect. After the day's shifts end
ops/worker_clip_transfer.sh moves the <exam>/<date>/<shift> folders to ECHS (same layout under ECHS_DIR).

Lookup does not trust tc_code (a camera row and the recorder can disagree on it): it searches every
<tc_code> folder of the shift for hls_<ch_code>.
"""
from __future__ import annotations

import glob
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta

log = logging.getLogger("clip_store")

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.getenv("CLIP_RECORD_ROOT") or os.path.join(
    os.path.dirname(_HERE), "scripts", "detection", "results", "clip_recordings")

CLIP_BEFORE_S = int(os.getenv("CLIP_BEFORE_S", "90") or 90)
CLIP_AFTER_S = int(os.getenv("CLIP_AFTER_S", "90") or 90)
# 23 Dec 2026: an invigilator alert (not present / static) is about the minutes BEFORE it, so its video is longer
# before and shorter after. Only this detection type; crowd_five_invigilator is another script and keeps the default.
CLIP_BEFORE_INVIGILATOR_S = int(os.getenv("CLIP_BEFORE_INVIGILATOR_S", "300") or 300)
CLIP_AFTER_INVIGILATOR_S = int(os.getenv("CLIP_AFTER_INVIGILATOR_S", "10") or 10)
# Re-encode the clip (H.264, exact cut, plays in every browser). 0 = stream copy: faster, cut on keyframes.
CLIP_REENCODE = os.getenv("CLIP_REENCODE", "1").strip() not in ("0", "false", "no", "off")

ECHS_HOST = os.getenv("ECHS_HOST", "172.31.102.10")
ECHS_PORT = os.getenv("ECHS_PORT", "2227")
ECHS_USER = os.getenv("ECHS_USER", "root")
ECHS_DIR = os.getenv("ECHS_DIR", "/data/cctv_recordings")

CHUNK_MAX_S = int(os.getenv("CLIP_CHUNK_MAX_S", "75") or 75)
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
_CHUNK_RE = re.compile(r"^(\d{2})-(\d{2})-(\d{2})\.ts$")


def slug(v, max_len, fallback):
    return _SAFE.sub("_", str(v or ""))[:max_len].strip("_") or fallback


def shift_rel(exam, date: str, shift) -> str:
    """<exam>/<YYYY-MM-DD>/<shift> — the unit that is transferred to ECHS."""
    return f"{slug(exam, 20, 'no_exam')}/{slug(date, 10, 'no_date')}/{slug(shift, 20, 'no_shift')}"


def camera_rel(exam, date: str, shift, tc_code, ch_code) -> str:
    return f"{shift_rel(exam, date, shift)}/{slug(tc_code, 40, 'no_tc')}/{camera_folder(ch_code)}"


def camera_folder(ch_code) -> str:
    return f"hls_{slug(ch_code, 70, 'camera')}"


def window(center: datetime, before_s: int = CLIP_BEFORE_S, after_s: int = CLIP_AFTER_S):
    return center - timedelta(seconds=before_s), center + timedelta(seconds=after_s)


def lengths_for(detection_type):
    """(seconds before, seconds after) of the video of this detection type (camera_report_*.detection_type)."""
    if str(detection_type or "").strip().lower() == "invigilator_detection":
        return CLIP_BEFORE_INVIGILATOR_S, CLIP_AFTER_INVIGILATOR_S
    return CLIP_BEFORE_S, CLIP_AFTER_S


def window_for(detection_type, center: datetime):
    return window(center, *lengths_for(detection_type))


def cache_name(uid: str, detection_type) -> str:
    """File name of the built clip. A length other than the default is part of the name, so a clip built before
    the length changed is never served as the new one."""
    before_s, after_s = lengths_for(detection_type)
    if (before_s, after_s) == (CLIP_BEFORE_S, CLIP_AFTER_S):
        return f"{uid}.mp4"
    return f"{uid}_b{before_s}a{after_s}.mp4"


def duration_s(path: str):
    """Length of a video file in seconds, or None when it cannot be read."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20)
        return float(r.stdout.decode().strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


# ── choosing chunks ──────────────────────────────────────────────────────────

def _chunk_start(date: str, name: str):
    m = _CHUNK_RE.match(name)
    if not m:
        return None
    try:
        return datetime.strptime(f"{date} {m.group(1)}:{m.group(2)}:{m.group(3)}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def select_chunks(paths, date: str, start: datetime, end: datetime):
    """[(chunk_start, path)] of the chunks overlapping [start, end), oldest first. A chunk runs until the
    next one starts (at most CHUNK_MAX_S)."""
    chunks = sorted((t, p) for p in paths for t in [_chunk_start(date, os.path.basename(p))] if t)
    picked = []
    for i, (t, p) in enumerate(chunks):
        nxt = chunks[i + 1][0] if i + 1 < len(chunks) else None
        # a chunk lasts until the next one starts, at most CHUNK_MAX_S (segment-flow files run a few seconds past
        # their minute: the last 10 s segment that STARTS in the minute is in it)
        stop = min(nxt, t + timedelta(seconds=CHUNK_MAX_S)) if nxt else t + timedelta(seconds=CHUNK_MAX_S)
        if t < end and stop > start:
            picked.append((t, p))
    return picked


def local_chunk_paths(root: str, exam, date: str, shift, ch_code):
    """Every chunk of this camera in this shift under root (any tc_code folder)."""
    base = os.path.join(root, shift_rel(exam, date, shift))
    return glob.glob(os.path.join(glob.escape(base), "*", camera_folder(ch_code), "*.ts"))


# ── cutting a clip ───────────────────────────────────────────────────────────

def build_clip(chunks, start: datetime, end: datetime, out_path: str, timeout: float = 180) -> bool:
    """Join the chunks and cut [start, end) into an MP4 at out_path. chunks = [(chunk_start, path)] from
    select_chunks. True when out_path was written."""
    if not chunks:
        return False
    first = chunks[0][0]
    offset = max(0.0, (start - first).total_seconds())
    duration = (end - max(start, first)).total_seconds()
    if duration <= 0:
        return False
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fd, list_path = tempfile.mkstemp(suffix=".txt", prefix="clip-")
    tmp_out = f"{out_path}.part.mp4"
    try:
        with os.fdopen(fd, "w") as f:
            for _, p in chunks:
                f.write("file '%s'\n" % p.replace("'", r"'\''"))
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "concat", "-safe", "0", "-i", list_path,
               "-ss", f"{offset:.2f}", "-t", f"{duration:.2f}",
               "-map", "0:v:0", "-map", "0:a:0?"]
        if CLIP_REENCODE:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "64k"]
        else:
            cmd += ["-c", "copy"]
        cmd += ["-movflags", "+faststart", tmp_out]
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout)
        if r.returncode != 0 or not os.path.exists(tmp_out) or os.path.getsize(tmp_out) == 0:
            log.warning("clip build failed (rc=%s): %s", r.returncode, r.stderr.decode(errors="replace")[-500:])
            return False
        os.replace(tmp_out, out_path)
        return True
    except subprocess.TimeoutExpired:
        log.warning("clip build timed out after %ss", timeout)
        return False
    finally:
        for p in (list_path, tmp_out):
            try:
                os.remove(p)
            except OSError:
                pass


def clip_from_local(root: str, exam, date: str, shift, ch_code, start: datetime, end: datetime,
                    out_path: str) -> bool:
    chunks = select_chunks(local_chunk_paths(root, exam, date, shift, ch_code), date, start, end)
    return build_clip(chunks, start, end, out_path)


# ── ECHS (after the nightly transfer) ────────────────────────────────────────

def _echs_env():
    pw = os.getenv("ECHS_SSH_PASSWORD", "")
    if not pw or not shutil.which("sshpass"):
        return None
    env = dict(os.environ)
    env["SSHPASS"] = pw
    return env


def _ssh_opts():
    return ["-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=15", "-o", "BatchMode=no"]


def clip_from_echs(exam, date: str, shift, ch_code, start: datetime, end: datetime, out_path: str) -> bool:
    """Find this camera's chunks on ECHS, copy the ones the window needs here, cut the clip."""
    env = _echs_env()
    if env is None:
        log.warning("ECHS fetch skipped: ECHS_SSH_PASSWORD not set or sshpass missing")
        return False
    base = f"{ECHS_DIR.rstrip('/')}/{shift_rel(exam, date, shift)}"
    find = (f"find {shlex.quote(base)} -mindepth 3 -maxdepth 3 -type f "
            f"-path {shlex.quote('*/' + camera_folder(ch_code) + '/*')} -name '*.ts' 2>/dev/null")
    try:
        r = subprocess.run(["sshpass", "-e", "ssh", "-p", str(ECHS_PORT), *_ssh_opts(),
                            f"{ECHS_USER}@{ECHS_HOST}", find],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=40)
    except subprocess.TimeoutExpired:
        log.warning("ECHS listing timed out")
        return False
    if r.returncode not in (0, 1):
        log.warning("ECHS listing failed (rc=%s): %s", r.returncode, r.stderr.decode(errors="replace")[-300:])
        return False
    remote = [ln.strip() for ln in r.stdout.decode(errors="replace").splitlines() if ln.strip()]
    picked = select_chunks(remote, date, start, end)
    if not picked:
        return False
    tmp = tempfile.mkdtemp(prefix="echs-clip-")
    try:
        # paths are built from slug() parts (letters, digits . _ -), so they need no quoting; quoting would
        # break scp's SFTP mode, which does not pass the path through a shell
        srcs = [f"{ECHS_USER}@{ECHS_HOST}:{p}" for _, p in picked]
        try:
            r = subprocess.run(["sshpass", "-e", "scp", "-q", "-P", str(ECHS_PORT), *_ssh_opts(), *srcs, tmp + "/"],
                               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120)
        except subprocess.TimeoutExpired:
            log.warning("ECHS copy timed out")
            return False
        if r.returncode != 0:
            log.warning("ECHS copy failed (rc=%s): %s", r.returncode, r.stderr.decode(errors="replace")[-300:])
            return False
        local = [(t, os.path.join(tmp, os.path.basename(p))) for t, p in picked]
        local = [(t, p) for t, p in local if os.path.exists(p)]
        return build_clip(local, start, end, out_path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
