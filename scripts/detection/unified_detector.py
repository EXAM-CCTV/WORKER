"""
Unified Detector — ONE shared YOLO pass per frame, dispatched to many analytics.
====================================================================================

WHY THIS EXISTS
---------------
Today every analytic (crowd, proximity, intruder, ...) is a separate worker process
that loads the SAME model (`models/yolov10m.pt`) and runs it independently. An
inside-lab camera matches ~10 analytics, so its frame is run through YOLO ~10×.
~90% of that inference is duplicated work — the boxes are identical.

This module runs the detector **once** per frame and fans the resulting boxes out to
each enabled analytic as a cheap rule. Capacity gain ≈ M× (M = analytics/camera).

FLEXIBILITY PRESERVED
---------------------
Each packet carries `enabled_scripts` (the per-camera analytic set, from the SAME
classification config used today). An analytic runs only if it's in that set — so
"trigger crowd but not proximity on camera X" is fully supported; the model running
once does NOT mean every rule runs.

STATUS
------
Additive proof-of-concept. The existing per-script workers in `workers/` are left
intact. Crowd is implemented as the reference evaluator; other analytics follow the
same pattern (refactor each `detect_*_batch` to accept a precomputed `results`).

INTEGRATION (not wired yet — flip after evaluators exist for all needed scripts):
  In master_pipeline.run_rtsp_pipeline, instead of one queue+worker per script_code,
  create ONE queue + one `unified_worker` process, and have producers push packets
  carrying `enabled_scripts` = the camera's matched analytics.
"""

import os
_DET_GPU_ID = int(os.environ["WORKER_INDEX"]) if os.environ.get("WORKER_INDEX", "").strip().isdigit() else int("".join(c for c in os.environ.get("WORKER_ID", "main").split("-")[-1] if c.isdigit()) or "0")
try:                                         # Fleet servers: their server number (same rule as db_client)
    from utils.db_client import _get_gpu_id as _fleet_gpu_id
    _DET_GPU_ID = _fleet_gpu_id()
except Exception:
    pass
import sys
import time
import uuid
import importlib
import queue as queue_module
from concurrent.futures import ThreadPoolExecutor
import logging
import threading

import cv2
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Optional per-process VRAM cap for hosts whose GPU is shared with other workloads
# (e.g. worker-4). Unset = no cap, the behaviour every other worker keeps.
_VRAM_FRACTION = os.environ.get("UNIFIED_GPU_MEMORY_FRACTION", "").strip()
if _VRAM_FRACTION and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(_VRAM_FRACTION))
    logger.info(f"[Unified] per-process VRAM cap: {float(_VRAM_FRACTION):.0%} of GPU")

# ============================================================
# Models — each analytic reads the boxes of exactly one model
# ============================================================
from detection_models import BACKENDS
try:
    from alert_cap import keep_alert          # 23 Dec 2026: per-exam % of alerts to keep (alert_caps.json)
except Exception:                             # never stop detection because of the cap
    def keep_alert(*_):
        return True

CONF_THRESHOLD = 0.45          # base detector confidence; per-rule filters tighten further

# Analytics that only look at person boxes (class 0). They can read either
# yolov10m (COCO) or the fine-tuned person+monitor model, whose person is also class 0.
# 21 Oct 2026: "temporal" = the temporal proximity system (proximity_temporal_det.py: yolo11m + pose + depth,
# per-camera tracking, roles by mobility, self-calibration, sustained closeness over the camera's samples);
# "new" = the Proximity_New_Script logic (proximity_new_det.py: own yolo11m + pose models, closeness rules,
# pair confirmed over two samples); "old" = close_proximity.py on the shared person model.
# 27 Nov 2026: "cubicle" = the cubicle system (proximity_cubicle_det.py / cubicle_proximity/: seat map, staff
# classifier, the client's three timed rules). Opt-in: it needs a continuous ~5 fps feed per camera, which
# master_pipeline gives proximity cameras (dedicated cubicle detector processes) only with this engine.
PROXIMITY_ENGINE = os.environ.get("PROXIMITY_ENGINE", "temporal").strip().lower()
if PROXIMITY_ENGINE not in ("temporal", "new", "old", "cubicle"):
    PROXIMITY_ENGINE = "temporal"

PERSON_ANALYTICS = {
    "crowd", "crowd_zero", "crowd_five", "crowd_biometric", "proximity", "intruder",
    "entry_exit", "server", "invigilator", "strongroom", "blind_spot",
    "crowd_five_invigilator",
}


def _env_choice(name, default, allowed):
    value = os.environ.get(name, default).strip().lower()
    if value not in allowed:
        logger.warning(f"[Unified] {name}={value!r} is not one of {allowed}; using {default!r}")
        return default
    return value


# Per-worker switches. The person default keeps the behaviour from before the
# fine-tuned models, so nothing changes on a worker until it is set. monitor_tamper
# defaults to RF-DETR, the model shipped with monitor_alerts_deploy_v2.
# UNIFIED_PERSON_BACKEND (if set) wins over UNIFIED_PERSON_MODEL: a key added to .env reaches
# the workers on a plain restart, while a key already in the container env needs a recreate.
# "rfdetr" = the RF-DETR person+monitor model (same file as monitor_tamper) for every person
# analytic, read through _as_ultralytics_result.
PERSON_MODEL = (_env_choice("UNIFIED_PERSON_BACKEND", "finetuned", ("yolov10m", "finetuned", "rfdetr"))
                if os.environ.get("UNIFIED_PERSON_BACKEND", "").strip()
                else _env_choice("UNIFIED_PERSON_MODEL", "yolov10m", ("yolov10m", "finetuned")))
MONITOR_MODEL = _env_choice("UNIFIED_MONITOR_MODEL", "rfdetr", ("rfdetr", "yolo26m"))
# 12 Oct 2026: phone model switch - "yolo" (best_mobile_model.pt) or "rfdetr" (mobile_rfdetr.pth).
PHONE_MODEL = _env_choice("UNIFIED_PHONE_BACKEND", "yolo", ("yolo", "rfdetr"))


def model_for(script):
    """The one model whose boxes this analytic reads. There is no fallback: if that
    model isn't loaded, the analytic doesn't run (and says so in the log) rather than
    quietly reading a different model's boxes."""
    if script in ("phone", "phone_tablet"):          # phone_tablet: the same phone model, plus the tablet logic
        return "mobile_rfdetr" if PHONE_MODEL == "rfdetr" else "mobile"
    if script == "proximity_cubicle":                 # chosen per exam (script code), whatever PROXIMITY_ENGINE says
        return "proximity_cubicle"
    if script == "tablet":
        return "tablet"
    if script in ("podium", "hhmd"):                  # Dec 2026: frisking analytics (one YOLOE pass for both)
        return "frisk"
    if script in ("chair_seat", "missing_candidate"):  # Dec 2026: seat analytics (posture + persons [+ chairs])
        return "chair_seat"
    if script == "monitor_tamper":
        return "person_monitor_rfdetr" if MONITOR_MODEL == "rfdetr" else "person_monitor_yolo26m"
    if script == "proximity" and PROXIMITY_ENGINE == "cubicle":
        return "proximity_cubicle"
    if script == "proximity" and PROXIMITY_ENGINE == "temporal":
        return "proximity_temporal"
    if script == "proximity" and PROXIMITY_ENGINE == "new":
        return "proximity_people"
    if script in PERSON_ANALYTICS and PERSON_MODEL == "rfdetr":
        return "person_monitor_rfdetr"
    if script in PERSON_ANALYTICS and PERSON_MODEL == "finetuned":
        return "person_monitor_yolo26m"
    return "yolov10m"


# Throttle for the "model not loaded, analytic skipped" error (model -> last log time).
_SKIP_LOG_EVERY_S = 60.0
_last_skip_log = {}


def _log_skipped(model, scripts):
    now = time.time()
    if now - _last_skip_log.get(model, 0) >= _SKIP_LOG_EVERY_S:
        _last_skip_log[model] = now
        logger.error(f"[Unified] {model} is not loaded — NOT running {sorted(scripts)} "
                     f"(load is retried in the background)")


# ============================================================
# Batch config (mirrors the per-script workers)
# ============================================================
# Env-overridable so a worker can be tuned to its host. Larger, fuller batches improve H200
# throughput; a deeper queue absorbs RR pool bursts without dropping frames before inference.
GPU_BATCH_SIZE     = int(os.environ.get("UNIFIED_GPU_BATCH_SIZE", "24"))
GPU_QUEUE_SIZE     = int(os.environ.get("UNIFIED_GPU_QUEUE_SIZE", "128"))
BATCH_WAIT_TIMEOUT = float(os.environ.get("UNIFIED_BATCH_WAIT_TIMEOUT", "0.2"))

# Per-analytic cooldowns. Mirrors the COOLDOWN_TIME constants in each detection
# script. Each is overridable via COOLDOWN_TIME_<KEY>, and script_runner.py's
# generic COOLDOWN_TIME (set from the UI's per-shift-script Frequency field)
# is used as a fallback for whichever analytic doesn't have its own override —
# this matches script_runner today only setting one global value per execution.
_COOLDOWN_DEFAULTS = {
    "crowd":      120,
    "crowd_zero": 1800,
    "crowd_five": 120,
    "proximity":  120,
    "intruder":   0,
    "entry_exit": 120,
    "server":     60,
    "phone":      90,
    "phone_tablet": 90,
    "proximity_cubicle": 120,
    "tablet":     0,      # one alert per missing desk tablet, at the check
    "podium":     0,      # Podium Identification: one alert per podium per 20 s; the module decides
    "hhmd":       0,      # HHMD Identification: one alert per camera per 20 s; the module decides
    "chair_seat": 120,    # Frequent Chair Exit: the next count of a still-empty seat after this (the Frequency)
    "missing_candidate": 0,   # Missing Candidate: one alert 5 min after the first detection; the module decides
    "strongroom": 180,
    "qp_box":     240,
    "blind_spot": 180,
    "furniture":  300,
    "invigilator": 420,
    "crowd_five_invigilator": 420,
    "monitor_tamper": 15,   # monitor_alerts_deploy_v2; incident grouping stops repeats
}
_GLOBAL_COOLDOWN = os.environ.get("COOLDOWN_TIME")
# Analytics that group repeat alerts into incidents themselves and must NOT inherit the
# generic COOLDOWN_TIME (a merged group's representative Frequency, e.g. 120 s): only their
# own COOLDOWN_TIME_<KEY> or the default above applies.
_OWN_COOLDOWN_ONLY = {"monitor_tamper"}
COOLDOWNS = {
    key: int(os.environ.get(f"COOLDOWN_TIME_{key.upper()}",
                            default if key in _OWN_COOLDOWN_ONLY else (_GLOBAL_COOLDOWN or default)))
    for key, default in _COOLDOWN_DEFAULTS.items()
}
# Blind spot fires on edge strips / people near the frame edge, which is true for most lab cameras
# almost all the time (14 Oct 2026: ~100 alerts a minute). Whatever the assignment's Frequency says,
# one camera never alerts more often than this (seconds).
BLIND_SPOT_MIN_COOLDOWN = int(os.environ.get("BLIND_SPOT_MIN_COOLDOWN", "420"))
COOLDOWNS["blind_spot"] = max(COOLDOWNS["blind_spot"], BLIND_SPOT_MIN_COOLDOWN)

RESULTS_ROOT = os.path.join(BASE_DIR, "results")


# ============================================================
# Box helpers — extract once from the shared result
# ============================================================
def persons_from_result(result, conf=CONF_THRESHOLD):
    """COCO class 0 = person."""
    return [b for b in result.boxes
            if int(b.cls[0]) == 0 and float(b.conf[0]) >= conf]


def class_from_result(result, class_ids, conf=CONF_THRESHOLD):
    cls_set = set(class_ids)
    return [b for b in result.boxes
            if int(b.cls[0]) in cls_set and float(b.conf[0]) >= conf]


# ============================================================
# Reporting helper (shared by all evaluators)
# ============================================================
# Saving an alert = create the folder, write the JPEG, stamp the GPU id into its EXIF (re-opens and rewrites the file),
# report it to the database. On a Fleet server the results folder is the NFS share of the main host, and a batch of
# frames can hold dozens of alerts, so doing this inside the detector loop made the person detectors of the remote
# servers wait on NFS (28 Oct 2026 stack dumps: _save_and_report -> makedirs / imwrite / _embed -> PIL open+save;
# 3 passes in 170 s, GPU 0 %, 96 frames dropped as stale). The loop now only queues the job; a small thread pool
# does the I/O. UNIFIED_SAVE_THREADS=0 restores the old inline behaviour.
SAVE_THREADS = int(os.environ.get("UNIFIED_SAVE_THREADS", "8"))
SAVE_MAX_PENDING = int(os.environ.get("UNIFIED_SAVE_MAX_PENDING", "500"))   # more waiting than this: save inline (backpressure)
_save_pool = None
_save_pending = {"n": 0}
_save_lock = threading.Lock()
_made_dirs = set()


ALERT_UPLOAD_HTTP = os.environ.get("ALERT_UPLOAD_HTTP", "0").strip().lower() in ("1", "true", "yes")
_upload_local = threading.local()


def _upload_jpeg(path, data):
    """Fleet servers (ALERT_UPLOAD_HTTP=1): send the image to the main server in ONE request (POST /fleet/frames, the
    route remote servers already use) instead of writing it on the NFS share - 28 Oct 2026: under load each NFS save
    took tens of seconds and remote detections reached the page 6-8 minutes late. True when the backend stored it."""
    try:
        import requests
        rel = os.path.relpath(path, RESULTS_ROOT)
        if rel.startswith(".."):
            return False
        s = getattr(_upload_local, "s", None)
        if s is None:
            s = _upload_local.s = requests.Session()
        base = os.environ.get("MAIN_BACKEND_URL", "").rstrip("/")
        r = s.post(f"{base}/fleet/frames", params={"path": rel}, data=data, timeout=15,
                   headers={"X-API-Key": os.environ.get("API_KEY", ""), "Content-Type": "application/octet-stream"})
        return r.status_code == 200
    except Exception as e:
        logger.warning(f"[Unified] image upload failed ({e}); writing it on the share instead")
        return False


def _write_jpeg(path, frame, fname):
    """ONE write: encode the JPEG with the EXIF gpu_id stamp in memory and write the bytes (before: imwrite, then the
    gateway re-opened the file and saved it again to add the stamp - three round trips on the NFS share per alert).
    The stamp is the one db_client._embed_gpu_id_in_image writes (UserComment "gpu_id=N", PIL default quality), so the
    Detections page reads it as before. Falls back to the plain write if anything in the encode fails."""
    try:
        import io
        from PIL import Image
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        exif = img.getexif()
        exif[0x9286] = f"gpu_id={_DET_GPU_ID}"
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif.tobytes())
        if not (ALERT_UPLOAD_HTTP and _upload_jpeg(path, buf.getvalue())):
            _ensure_dir(os.path.dirname(path))
            with open(path, "wb") as f:
                f.write(buf.getvalue())
        from utils import db_client
        db_client.mark_stamped(fname)
    except Exception:
        _ensure_dir(os.path.dirname(path))
        cv2.imwrite(path, frame)


def _ensure_dir(d):
    if d not in _made_dirs:                    # one makedirs per folder, not one per alert
        os.makedirs(d, exist_ok=True)
        _made_dirs.add(d)


def _do_save(frame, path, save_folder, folder, script_name, device_id, camera_no, exam_id, shift_id, source_type,
             violation_count, violation_chain, issue, fname):
    try:
        _write_jpeg(path, frame, fname)            # creates the folder only when it writes on the share
        try:
            if str(source_type).upper() == "HLS":
                from utils.db_client import report_to_db_hls
                report_to_db_hls(ch_code=str(camera_no), image_name=fname, folder=folder,
                                 violation_count=violation_count, violation_chain=violation_chain)
            else:
                from utils.db_client import report_to_db_rtsp
                report_to_db_rtsp(device_id=str(device_id), camera_no=str(camera_no),
                                  image_name=fname, folder=folder,
                                  violation_count=violation_count, violation_chain=violation_chain)
        except Exception as e:
            logger.error(f"[Unified] DB report error ({script_name}): {e}")
        logger.warning(f"[Unified] 🚨 {script_name} saved → {path}")
    except Exception as e:
        logger.error(f"[Unified] could not save {script_name} alert {path}: {e}")


def _wait_saves(timeout_s):
    """Wait (at most timeout_s) until every queued alert has been written."""
    end = time.time() + timeout_s
    while _save_pending["n"] > 0 and time.time() < end:
        time.sleep(0.1)
    if _save_pending["n"] > 0:
        logger.warning(f"[Unified] {_save_pending['n']} alert(s) were still being written when the worker stopped")


def _done(_fut):
    with _save_lock:
        _save_pending["n"] -= 1


def _save_and_report(frame, *, folder, script_name, device_id, camera_no,
                     exam_id, shift_id, source_type="RTSP", violation_count=None,
                     violation_chain=None, issue=""):
    """Save the annotated detection and report it, using the schema-correct identifier:
       - RTSP: device_id + camera_no  (filename `{dev}_{camera_no}`, report_to_db_rtsp)
       - HLS : ch_code (= camera_no)  (filename `ch{ch_code}`,        report_to_db_hls)
    The file and the report are written by a writer pool (see SAVE_THREADS), not by the caller.
    Matches the convention used by the per-script workers."""
    if not keep_alert(exam_id, shift_id, script_name):
        return
    ts = time.strftime("%Y%m%d_%H%M%S")
    global _save_pool
    uid = str(uuid.uuid4())
    # Event of the alert (invigilator: static_person / no_targets) sits in the name, after the gpu token,
    # where the Detections list reads it; empty for every other script, so their names do not change.
    issue_tok = f"_{issue}" if issue else ""

    if str(source_type).upper() == "HLS":
        save_folder = os.path.join(RESULTS_ROOT, "tcs_detections", folder)
        fname = f"{script_name}_ch{camera_no}_exam{exam_id}_shift{shift_id}_gpu{_DET_GPU_ID}{issue_tok}_{ts}_{uid}.jpg"
    else:
        save_folder = os.path.join(RESULTS_ROOT, folder)
        fname = f"{script_name}_{device_id}_{camera_no}_exam{exam_id}_shift{shift_id}_gpu{_DET_GPU_ID}{issue_tok}_{ts}_{uid}.jpg"
    path = os.path.join(save_folder, fname)
    args = (path, save_folder, folder, script_name, device_id, camera_no, exam_id, shift_id, source_type,
            violation_count, violation_chain, issue, fname)

    if SAVE_THREADS <= 0 or _save_pending["n"] >= SAVE_MAX_PENDING:
        _do_save(frame, *args)
        return
    if _save_pool is None:
        with _save_lock:
            if _save_pool is None:
                from concurrent.futures import ThreadPoolExecutor
                _save_pool = ThreadPoolExecutor(max_workers=SAVE_THREADS, thread_name_prefix="alert-save")
    with _save_lock:
        _save_pending["n"] += 1
    # the detector reuses/annotates frames after this call returns: the writer gets its own copy
    _save_pool.submit(_do_save, frame.copy(), *args).add_done_callback(_done)


# ============================================================
# Evaluators — each is a pure function over the SHARED result.
# Signature: (result, item, state) -> None  (handles its own save/report)
# Reuse the existing detection-script rule code wherever possible.
# ============================================================
CONSEC_THRESHOLD = 2  # require 2 consecutive hits (matches crowd_worker)


def _passed_gate(state, script, now):
    """Shared consecutive-hit + client-cooldown gate. Returns True if we should report."""
    cd = COOLDOWNS.get(script, 120)
    state["consec"] = state.get("consec", 0) + 1
    if state["consec"] < CONSEC_THRESHOLD:
        return False
    if now - state.get("last_save", 0) < cd:
        return False
    state["last_save"] = now
    state["consec"] = 0
    return True


# script_code -> (module, batch_fn, report_folder)
# Each batch_fn has been refactored to accept `results=` so it reuses the SHARED
# inference instead of re-running yolov10m. `report_folder` matches the basename of
# each script's existing SAVE_FOLDER (so DB/image reporting is unchanged).
ANALYTIC_SPEC = {
    "crowd":          ("Crowd_det_complete",  "detect_crowd_batch",           "crowd_detection"),
    "crowd_zero":     ("crowd_zero_det",      "detect_crowd_zero_batch",      "zero_person_detection"),
    "crowd_five":     ("crowd_five_det",      "detect_crowd_five_batch",      "crowd_detection_threshold"),
    "proximity":      ("close_proximity",     "detect_proximity_batch",       "proximity_detection"),
    "intruder":       ("Intruder_det",        "detect_intruder_batch",        "intruder_detection"),
    "entry_exit":     ("Entry_exit_det",      "detect_entry_exit_batch",      "entry_exit_detection"),
    "server":         ("Server_room_det",     "detect_persons_batch",         "server_room_detection"),
    "phone":          ("phone_det_complete",  "detect_phone_batch",           "phone_detection"),
    # Dec 2026: phone for tablet exams (phone_tablet_det.py = phone_det_complete + tablet seat logic); saved and
    # reported as a phone detection (REPORT_AS), so `phone` and `phone_tablet` look the same on every page.
    "phone_tablet":   ("phone_tablet_det",    "detect_phone_batch",           "phone_detection"),
    "qp_box":         ("qp_box_det",          "detect_qp_box_batch",          "qp_box_missing"),
    "strongroom":     ("StrongRoom_det",      "detect_strongroom_batch",      "strongroom_detection"),
    "invigilator":    ("invigilator_tracking","detect_invigilator_batch",     "invigilator_detection"),
    "blind_spot":     ("blind_spot_det",      "detect_blind_spot_batch",      "blind_spot_detection"),
    "crowd_biometric":("Crowd_det_biometric", "detect_crowd_biometric_batch", "crowd_detection_biometric"),
    "furniture":      ("improper_furniture_det", "detect_improper_furniture_batch", "improper_furniture_detection"),
    "crowd_five_invigilator": ("crowd_five_invigilator_det", "detect_crowd_five_invigilator_batch",
                               "crowd_five_invigilator_detection"),
    # NOTE: 'tamper' and 'inversion' are classical-CV checks (no YOLO boxes) and stay
    # as their own workers — they don't consume the shared detector output.
}


# Person analytics read Ultralytics-style results (result.boxes; box.cls[0] / conf[0] /
# xyxy[0]). RF-DETR returns supervision.Detections, so wrap it. Boxes under
# RFDETR_PERSON_MIN_CONF are dropped first - the RF-DETR backend runs at 0.15 for
# monitor_tamper's weak-monitor fallback, the YOLO person backend ran at 0.35.
RFDETR_PERSON_MIN_CONF = float(os.environ.get("RFDETR_PERSON_MIN_CONF", "0.35"))


class _Boxes(list):
    def __init__(self, xyxy, conf, cls):
        super().__init__(_Box(xyxy[i:i + 1], conf[i:i + 1], cls[i:i + 1]) for i in range(len(conf)))
        self.xyxy, self.conf, self.cls = xyxy, conf, cls


class _Box:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls


class _UltralyticsLike:
    def __init__(self, boxes, names=None):
        self.boxes = boxes
        self.names = names or {}


# Class names of the RF-DETR models whose consumers look classes up by name (phone).
_RFDETR_NAMES = {"phone": {0: "mobile"}, "phone_tablet": {0: "mobile"}}

# Script codes that are a VARIANT of an existing detection: their alerts are saved and reported under the existing
# name (filename prefix; the folder comes from the spec), so the dashboards, client pages and SMS need no change.
REPORT_AS = {"phone_tablet": "phone", "proximity_cubicle": "proximity"}


def _as_ultralytics_result(result, names=None):
    if hasattr(result, "boxes"):
        return result
    xyxy = np.asarray(result.xyxy, dtype=np.float32).reshape(-1, 4)
    conf = np.asarray(result.confidence, dtype=np.float32).reshape(-1)
    cls = np.asarray(result.class_id, dtype=np.float32).reshape(-1)
    keep = conf >= RFDETR_PERSON_MIN_CONF
    return _UltralyticsLike(_Boxes(torch.from_numpy(xyxy[keep]), torch.from_numpy(conf[keep]),
                                   torch.from_numpy(cls[keep])), names)


def _make_evaluator(module_name, fn_name, folder, script_code):
    """Build an evaluator that runs the script's rule over the SHARED result (no re-inference)."""
    _cache = {}

    def _eval(result, item, state):
        fn = _cache.get("fn")
        if fn is None:
            mod = importlib.import_module(module_name)
            fn = getattr(mod, fn_name)
            _cache["fn"] = fn
        # Reuse the script's own rule + annotation by passing the shared result.
        outputs = fn([item], results=[_as_ultralytics_result(result, _RFDETR_NAMES.get(script_code))])
        out = outputs[0]
        annotated, detected = out[0], out[1]   # all return (annotated, detected, count[, ...])
        if not detected:
            state["consec"] = 0
            return
        if not _passed_gate(state, script_code, time.time()):
            return
        violation_count = violation_chain = None
        if script_code == "proximity" and len(out) > 3:
            # Same pair at the same spot as this camera's earlier report → 2, 3, ...
            # Keys match workers/close_proximity_worker.py so both paths share counts.
            from proximity_repeat import next_violation
            is_hls = str(item.get("source_type", "RTSP")).upper() == "HLS"
            camera_key = (f"hls_ch{item['camera_no']}" if is_hls
                          else f"rtsp_{item['device_id']}_{item['camera_no']}")
            violation_count, violation_chain = next_violation(
                camera_key, out[3], item.get("exam_id", "0"), item.get("shift_id", "0"))
        _save_and_report(
            annotated, folder=folder, script_name=REPORT_AS.get(script_code, script_code),
            device_id=item["device_id"], camera_no=item["camera_no"],
            exam_id=item.get("exam_id", "0"), shift_id=item.get("shift_id", "0"),
            source_type=item.get("source_type", "RTSP"),
            violation_count=violation_count,
            violation_chain=violation_chain,
            issue=(getattr(out, "issue", "") or "") if script_code == "invigilator" else "",
        )

    return _eval


def _make_stateful_evaluator(module_name, folder, script_code):
    """For analytics that track each camera over time and decide themselves when to
    alert (own cooldown and incident grouping): no consecutive-hit gate.
    module.evaluate(result, frame, state, t, camera_id, cooldown_s, session) and
    module.flush(state, now) return [(annotated_frame, event_type)] to report; flush
    reports alerts the module held back (e.g. waiting for evidence frames), and is
    called by the worker about once a second and with now=None at shutdown."""
    _cache = {}

    def _module():
        mod = _cache.get("mod")
        if mod is None:
            mod = _cache["mod"] = importlib.import_module(module_name)
        return mod

    def _report(state, alerts):
        # an alert is (frame, event_type) or (frame, event_type, {extra _save_and_report fields}),
        # e.g. proximity's violation_count / violation_chain
        for alert in alerts:
            extra = alert[2] if len(alert) > 2 else {}
            _save_and_report(alert[0], folder=folder, script_name=REPORT_AS.get(script_code, script_code),
                             **state["report_to"], **extra)

    def _eval(result, item, state):
        state["posture"] = item.get("posture")      # RF-DETR posture boxes of this frame, None = not run
        exam_id, shift_id = item.get("exam_id", "0"), item.get("shift_id", "0")
        state["report_to"] = dict(device_id=item["device_id"], camera_no=item["camera_no"],
                                  exam_id=exam_id, shift_id=shift_id,
                                  source_type=item.get("source_type", "RTSP"))
        camera_id = f"{item['device_id']}_{item['camera_no']}"
        # Saved per-camera state is only trusted within the same exam shift.
        session = None if str(exam_id) == "0" and str(shift_id) == "0" else f"exam{exam_id}_shift{shift_id}"
        _report(state, _module().evaluate(result, item["frame"], state, item.get("captured_at") or time.time(),
                                          camera_id, COOLDOWNS.get(script_code, 120), session))

    def _flush(state, now):
        if "report_to" in state:
            _report(state, _module().flush(state, now))

    _eval.flush = _flush
    return _eval


# script_code -> (module, report_folder); see _make_stateful_evaluator.
STATEFUL_SPEC = {
    "monitor_tamper": ("monitor_tamper_det", "monitor_tamper_detection"),
    # Dec 2026 (Tablet-Integration): the cubicle proximity system as its own script code, so an exam chooses it
    # (proximity_cubicle) or the default proximity engine (proximity) in its assignment; alerts report as proximity.
    "proximity_cubicle": ("proximity_cubicle_det", "proximity_detection"),
    # The exam-tablet audit: register the desk tablets at the start, TABLET_MISSING at the check (tablet_det.py).
    "tablet": ("tablet_det", "tablet_detection"),
    # Dec 2026: frisking analytics on one shared YOLOE look (frisk_det.py): a person standing on the frisking podium
    # (podium_det.py) and a handheld metal detector in a person's hand (hhmd_det.py).
    "podium": ("podium_det", "podium_detection"),
    "hhmd": ("hhmd_det", "hhmd_detection"),
    # Dec 2026: Chair-Seat - a candidate leaving the seat (seat_exit) and a seated candidate's chair rolled out of its
    # place (chair_moved, cameras with row lines only), chair_seat_det.py.
    "chair_seat": ("chair_seat_det", "chair_seat_detection"),
    # 19 Dec 2026: Frequent Chair Exit = chair_seat (renamed; seat_exit with a repeat count while the seat stays
    # empty). Missing Candidate: the same seat tracker, one alert once a candidate has been away 5 min.
    "missing_candidate": ("missing_candidate_det", "missing_candidate_detection"),
}
if PROXIMITY_ENGINE != "old":
    ANALYTIC_SPEC.pop("proximity", None)
    PERSON_ANALYTICS.discard("proximity")      # it has its own model, not the shared person result
    STATEFUL_SPEC["proximity"] = ({"temporal": "proximity_temporal_det", "new": "proximity_new_det",
                                   "cubicle": "proximity_cubicle_det"}[PROXIMITY_ENGINE], "proximity_detection")

# Registry: script_code -> evaluator (all analytics, driven by the shared inference).
EVALUATORS = {
    code: _make_evaluator(mod, fn, folder, code)
    for code, (mod, fn, folder) in ANALYTIC_SPEC.items()
}
EVALUATORS.update({
    code: _make_stateful_evaluator(mod, folder, code)
    for code, (mod, folder) in STATEFUL_SPEC.items()
})


# ============================================================
# Unified worker — each model runs ONCE per batch, dispatched per camera/script
# ============================================================
STATS_EVERY_S = float(os.environ.get("UNIFIED_STATS_EVERY_S", "300"))
FLUSH_EVERY_S = 1.0  # how often stateful analytics may report alerts they held back


def _flush_stateful(states, now):
    """Report held alerts of every stateful analytic (now=None: all of them)."""
    for (dev, cam_no, script), state in states.items():
        flush = getattr(EVALUATORS.get(script), "flush", None)
        if flush is None:
            continue
        try:
            flush(state, now)
        except Exception as e:
            logger.error(f"[Unified] flush '{script}' error ({dev}_{cam_no}): {e}")


# 14 Oct 2026: the invigilator scripts also get the posture model's boxes (item["posture"]) and fire
# STATIC only on a person it calls standing. INVIGILATOR_POSTURE_GATE=0 switches the pass off.
POSTURE_SCRIPTS = {"invigilator", "crowd_five_invigilator"}
POSTURE_MODEL = "posture_rfdetr"
POSTURE_GATE = os.environ.get("INVIGILATOR_POSTURE_GATE", "1").strip() not in ("0", "false", "no", "")
# 15 Oct 2026: the new proximity (PROXIMITY_ENGINE=new / temporal) also gets the posture boxes and does not report
# a pair in which someone is standing: standing people behind desks pass the script's own ankle check.
# The cubicle engine reads posture from its own seat map, so it does not use the posture model.
PROXIMITY_POSTURE = (PROXIMITY_ENGINE not in ("old", "cubicle")
                     and os.environ.get("PROXIMITY_POSTURE", "1").strip() not in ("0", "false", "no", ""))


# 14 Oct 2026: Crowd on LAB cameras also counts standing people with the posture model (Crowd_det_complete).
CROWD_LAB_POSTURE = os.environ.get("CROWD_LAB_POSTURE", "1").strip() not in ("0", "false", "no", "")
_LAB_TYPES = ("computer lab", "inside lab", "classroom", "exam lab")


def _is_lab(classification):
    c = str(classification or "").lower()
    return any(t in c for t in _LAB_TYPES)


def _posture_boxes(result):
    """RF-DETR posture result -> [(xyxy, class_id, conf)]."""
    try:
        return [(tuple(float(v) for v in b), int(c), float(s))
                for b, c, s in zip(result.xyxy, result.class_id, result.confidence)]
    except Exception:
        return None


# Stateful analytics that pick their own frames: before the model pass, module.wants(camera key, t) says whether
# this camera needs the model now (tablet: every 5 s while registering / checking, every 2 min in between).
_WANTS_MODULE = {"tablet": "tablet_det", "chair_seat": "chair_seat_det", "missing_candidate": "chair_seat_det",
                 "podium": "frisk_det", "hhmd": "frisk_det"}
_wants_fns = {}


def _wants(script, pkt):
    mod = _WANTS_MODULE.get(script)
    if mod is None:
        return True
    fn = _wants_fns.get(script)
    if fn is None:
        try:
            fn = _wants_fns[script] = importlib.import_module(mod).wants
        except Exception as e:
            logger.error(f"[Unified] {mod}.wants unavailable ({e}); {script} runs on every frame")
            fn = _wants_fns[script] = (lambda key, t: True)
    dev = pkt.get("device_id", "unknown")
    cam = pkt.get("camera_no") or pkt.get("ch_no") or "1"
    return fn(f"{dev}_{cam}" if dev else str(cam), pkt.get("captured_at") or time.time())


def _plan_batch(batch, served=None):
    """Map each (frame, analytic) to its model. Analytics whose model isn't loaded are
    skipped for this batch. Returns ({model: [frame idx]}, {(idx, script): model})."""
    need, assign, skipped = {}, {}, {}
    for idx, pkt in enumerate(batch):
        for script in pkt.get("enabled_scripts", []):
            if script not in EVALUATORS:
                continue  # not yet converted to the unified path
            if served is not None and script not in served:
                continue  # another detector process runs it (e.g. cubicle proximity)
            if not _wants(script, pkt):
                continue  # the analytic does not need this frame (no model pass, no evaluation)
            model = model_for(script)
            if not BACKENDS[model].ready():
                skipped.setdefault(model, set()).add(script)
                continue
            assign[(idx, script)] = model
            need.setdefault(model, set()).add(idx)
            # Check whether the analytic uses posture BEFORE ready(): ready() starts loading the model, and a
            # process none of whose analytics use it (cubicle proximity) must not load it (27 Nov: two cubicle
            # processes each loaded RF-DETR posture for nothing and ran a 22 GB L4 out of memory).
            if ((POSTURE_GATE and script in POSTURE_SCRIPTS) or (script == "proximity" and PROXIMITY_POSTURE)
                    or (script == "crowd" and CROWD_LAB_POSTURE and _is_lab(pkt.get("classification")))) \
                    and BACKENDS[POSTURE_MODEL].ready():
                need.setdefault(POSTURE_MODEL, set()).add(idx)
    for model, scripts in skipped.items():
        _log_skipped(model, scripts)
    return {m: sorted(idxs) for m, idxs in need.items()}, assign


def _run_passes(need, frames, pool, stats):
    """Run every needed model in parallel over just the frames that need it.
    Returns ({(model, idx): result}, [models that failed])."""
    def run(model):
        t = time.time()
        res = BACKENDS[model].predict([frames[i] for i in need[model]])
        st = stats.setdefault(model, [0, 0, 0.0])
        st[0] += 1; st[1] += len(need[model]); st[2] += time.time() - t
        return res

    futures = {model: pool.submit(run, model) for model in need}
    out, failed = {}, []
    for model, fut in futures.items():
        try:
            for i, r in zip(need[model], fut.result()):
                out[(model, i)] = r
        except Exception as e:
            logger.error(f"[Unified] {model} inference error ({len(need[model])} frames): {e}")
            failed.append(model)
    return out, failed


def _person_view(result):
    """Person analytics see the fine-tuned model's boxes at the same confidence floor
    they had with yolov10m (that pass runs lower for the monitor analytic)."""
    return result[result.boxes.conf >= CONF_THRESHOLD]


def unified_worker(frame_queue, scripts=None, session=None, only=None):
    """
    RTSP worker entry (drop-in replacement for the N per-script workers).

    Expects packets (dict) carrying:
        frame, device_id, ch_no, camera_id_pk, exam_id, shift_id,
        enabled_scripts: list[str]   # the analytics this camera should run

    `scripts` = every analytic in this run. Only the models those analytics read are
    loaded, before the first frame (None = load each model the first time a frame needs it).

    `only` (list): run just these analytics on the frames (other enabled_scripts are another process's).

    `session` (shift-session mode, master_pipeline.run_rtsp_session): this process's name and
    the shared arrays the camera producers read. After each analytic's verdict the worker asks
    for the confirming frame soon (first hit: "confirm") or tells the producer to skip that
    camera until the cooldown ends (alert saved: "hold"); it also publishes a load factor that
    stretches the producers' intervals while its queue is backed up, and drops stale frames.
    """
    sess = session or {}
    tag = f"[Unified {sess['name']}]" if sess.get("name") else "[Unified]"
    fb_idx = sess.get("idx") or {}
    no_hold, no_feedback = set(sess.get("no_hold") or []), set(sess.get("no_feedback") or [])
    max_age = float(sess.get("max_age_s") or 0)
    qmax = int(sess.get("qmax") or 0)
    stale = 0
    last_load = time.time()
    logger.info(f"🟢 {tag} worker started (person model: {PERSON_MODEL}, monitor model: {MONITOR_MODEL})")
    # `only`: the analytics this process runs; a frame's other enabled_scripts belong to another detector
    # process (with PROXIMITY_ENGINE=cubicle one camera's frame goes to the main worker AND a cubicle
    # proximity process). None = every analytic in the frame (as before).
    served = set(only) if only else None
    by_model = {}
    for s in scripts or []:
        if s in EVALUATORS:
            by_model.setdefault(model_for(s), []).append(s)
    _posture_users = ((POSTURE_SCRIPTS if POSTURE_GATE else set()) | ({"crowd"} if CROWD_LAB_POSTURE else set())
                      | ({"proximity"} if PROXIMITY_POSTURE else set()))
    if _posture_users & set(scripts or []):
        by_model.setdefault(POSTURE_MODEL, []).extend(sorted(_posture_users & set(scripts or [])))
    for name, users in sorted(by_model.items()):
        if BACKENDS[name].load_now():
            logger.info(f"{tag} {name} loaded for {sorted(users)}")
        else:
            logger.error(f"{tag} {name} FAILED to load — {sorted(users)} will not run until it does")
    pool = ThreadPoolExecutor(max_workers=len(BACKENDS), thread_name_prefix="unified-model")
    stats, last_stats = {}, time.time()

    # Stall watchdog (28 Oct 2026: the person detectors of the remote servers did 3 passes in 170 s while 96
    # frames waited, GPU 0 %, and nothing in the logs said where the time went). If this loop does not come round
    # for UNIFIED_STALL_DUMP_S seconds, write every thread's stack to the log (at most once a minute).
    _beat = {"t": time.time()}
    _stall_s = float(os.environ.get("UNIFIED_STALL_DUMP_S", "30"))
    if _stall_s > 0:
        def _stall_watch():
            import faulthandler, sys
            last_dump = 0.0
            while True:
                time.sleep(5)
                now = time.time()
                if now - _beat["t"] > _stall_s and now - last_dump > 60:
                    last_dump = now
                    logger.error(f"{tag} no loop progress for {now - _beat['t']:.0f}s — thread stacks follow")
                    try:
                        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                    except Exception:
                        pass
        threading.Thread(target=_stall_watch, name="stall-watchdog", daemon=True).start()
    last_flush = time.time()
    # per-(camera, script) cooldown/consec state
    states = {}

    def state_for(dev, ch, script):
        return states.setdefault((dev, ch, script), {})

    def feedback(pkt, script, st, consec_before, save_before):
        """Tell the camera's producer what this verdict means for its next frame."""
        slot, i = pkt.get("slot"), fb_idx.get(script)
        if slot is None or i is None or script in no_feedback:
            return
        k = slot * len(fb_idx) + i
        now = time.time()
        if st.get("last_save", 0) != save_before:
            if script not in no_hold:          # alert saved: nothing new before its cooldown ends
                sess["hold"][k] = now + max(COOLDOWNS.get(script, 120) - sess.get("confirm_s", 10), 0)
        elif consec_before == 0 and st.get("consec", 0) == 1:
            sess["confirm"][k] = now + sess.get("confirm_s", 10)   # first hit: confirm it soon

    while True:
        _beat["t"] = time.time()
        # Also runs while no frames arrive, so a held alert is not stuck waiting for
        # its camera's next frame.
        if time.time() - last_flush >= FLUSH_EVERY_S:
            last_flush = time.time()
            _flush_stateful(states, last_flush)

        batch = []
        try:
            pkt = frame_queue.get(timeout=0.1)
        except queue_module.Empty:
            continue
        if pkt is None:
            break
        if max_age and pkt.get("captured_at") and time.time() - pkt["captured_at"] > max_age:
            stale += 1                         # waited too long in the queue: a newer frame is coming
            continue
        if pkt.get("cooldowns"):              # shift session: each analytic's frequency from the session file
            COOLDOWNS.update(pkt["cooldowns"])
        batch.append(pkt)

        stop = False
        deadline = time.time() + BATCH_WAIT_TIMEOUT
        while len(batch) < GPU_BATCH_SIZE and time.time() < deadline:
            try:
                nxt = frame_queue.get_nowait()
                if nxt is None:        # shutdown sentinel mid-batch: process what we have, then stop
                    stop = True
                    break
                if max_age and nxt.get("captured_at") and time.time() - nxt["captured_at"] > max_age:
                    stale += 1
                    continue
                if nxt.get("cooldowns"):
                    COOLDOWNS.update(nxt["cooldowns"])
                batch.append(nxt)
            except queue_module.Empty:
                time.sleep(0.002)

        # shift session: producers send the small substream frame and ask for the zoom here,
        # so the queue carries ~0.3 MB per frame instead of ~3.7 MB
        for p in batch:
            zw = p.pop("zoom", 0)
            f = p["frame"]
            if zw and f.shape[1] < zw:
                h, w = f.shape[:2]
                p["frame"] = cv2.resize(f, (zw, int(round(h * zw / w))), interpolation=cv2.INTER_LINEAR)

        # ---- each needed model runs once, in parallel, over only its frames ----
        frames = [p["frame"] for p in batch]
        need, assign = _plan_batch(batch, served)
        # A model whose pass errored gives its analytics no result for this batch (logged
        # in _run_passes); they are skipped below, never re-run on another model.
        out, _failed = _run_passes(need, frames, pool, stats)

        # ---- dispatch boxes to each camera's enabled analytics ----
        person_views = {}
        for idx, pkt in enumerate(batch):
            dev = pkt.get("device_id", "unknown")
            # RTSP: camera_no is the camera number; HLS: it's the ch_code.
            cam_no = pkt.get("camera_no") or pkt.get("ch_no") or "1"
            src    = pkt.get("source_type", "RTSP")
            item = {
                "frame":       pkt["frame"],
                "camera_no":   cam_no,
                "ch_no":       cam_no,   # kept for detect_*_batch compatibility
                "device_id":   dev,
                "camera_id":   dev,
                "exam_id":     pkt.get("exam_id", "0"),
                "shift_id":    pkt.get("shift_id", "0"),
                "source_type": src,
                # Server_room_det reads tc_code to pick that centre's person
                # threshold (get_min_persons). Without it the lookup misses and
                # falls back to DEFAULT_MIN_PERSONS=1, i.e. a server-room alert
                # on ANY single person. The per-script workers pass it, so the
                # unified path has to as well.
                "tc_code":     pkt.get("tc_code", ""),
                # Camera type (Entry / Outside / Computer Lab ...): the crowd rule counts people differently outdoors.
                "classification": pkt.get("classification", ""),
                # Set by the producers; stateful analytics time their rules on it.
                "captured_at": pkt.get("captured_at"),
            }
            # Posture boxes for the invigilator STATIC gate; None = posture model not run / not ready.
            _pr = out.get((POSTURE_MODEL, idx))
            item["posture"] = _posture_boxes(_pr) if _pr is not None else None
            for script in pkt.get("enabled_scripts", []):
                if served is not None and script not in served:
                    continue
                model = assign.get((idx, script))
                result = out.get((model, idx)) if model else None
                if result is None:
                    continue  # no model output for this frame (loading / failed)
                try:
                    if model == "person_monitor_yolo26m" and script in PERSON_ANALYTICS:
                        if idx not in person_views:
                            person_views[idx] = _person_view(result)
                        result = person_views[idx]
                    st = state_for(dev, cam_no, script)
                    consec_before, save_before = st.get("consec", 0), st.get("last_save", 0)
                    EVALUATORS[script](result, item, st)
                    if sess:
                        feedback(pkt, script, st, consec_before, save_before)
                except Exception as e:
                    logger.error(f"[Unified] evaluator '{script}' error ({dev}_{cam_no}): {e}")

        for p in batch:
            p.pop("frame", None)

        if sess.get("load") is not None and qmax and time.time() - last_load >= 2.0:
            last_load = time.time()
            try:
                backlog_now = frame_queue.qsize()
            except Exception:
                backlog_now = 0
            li = sess["load_i"]
            if backlog_now > 0.75 * qmax:      # behind: producers stretch their intervals
                sess["load"][li] = min(sess["load"][li] * 1.15, 4.0)
            elif backlog_now < 0.25 * qmax:
                sess["load"][li] = max(sess["load"][li] / 1.15, 1.0)

        if time.time() - last_stats >= STATS_EVERY_S:
            elapsed = time.time() - last_stats
            parts = [f"{m}: {n} passes, {f} frames, {1000 * sec / max(n, 1):.0f} ms/pass, "
                     f"GPU busy {100 * sec / elapsed:.0f}%" for m, (n, f, sec) in sorted(stats.items())]
            try:
                backlog = frame_queue.qsize()
            except Exception:
                backlog = "?"
            extra = ""
            if sess:
                extra = f" — stale dropped {stale}"
                if sess.get("load") is not None and sess.get("load_i") is not None:
                    extra += f", load x{sess['load'][sess['load_i']]:.2f}"
                stale = 0
            logger.info(f"{tag} last {elapsed:.0f}s — queue backlog {backlog}{extra} — " + "; ".join(parts))
            stats.clear(); last_stats = time.time()

        if stop:
            break

    _flush_stateful(states, None)
    _wait_saves(10.0)                       # alerts still being written (see _save_and_report)
    pool.shutdown(wait=False)
    logger.info(f"🔴 {tag} worker stopped")
