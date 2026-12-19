"""
Chair-Seat analytic (script code `chair_seat`, Dec 2026): the Chair-Analytics prototype
(/root/Proximity-script/Chair-Analytics: seat_occupancy/ + chair_lines.py, run there by live_both.py) as an analytic of
the unified detector. One camera, two checks, one alert folder (chair_seat_detection):

SEAT EXIT (every camera) - seat_occupancy, PDF "Seat Occupancy and Exit Counting":
  1. Calibration: for the first CHAIR_SEAT_CALIB_S (180) seconds a frame every 5 s goes through the posture model;
     sitting boxes seen at the same place in half of those frames are the camera's seats (seat_calibrate.cluster).
     Seats touching the picture border or tiny (far) are switched off (seat_vet).
  2. Monitoring, a frame every CHAIR_SEAT_SAMPLE_S (2) seconds: each seat is matched to a sitting box. A seated
     candidate missing for 20 s (and 10 frames) is a departure - unless the person detector still finds someone in a
     wider area around the seat (seat_presence) or the seat picture still looks like it did with the sitter on it
     (appearance check); those are "held" and only logged. A video hole longer than MAX_STEP drops pending decisions.
  -> alert `seat_exit`: the occupied and the empty frame side by side with close-ups (seat_evidence.composite).

CHAIR ROLLED OUT (only cameras with row lines) - chair_lines.SlotWatch:
  needs CHAIR_SEAT_ROWS_DIR/<camera key>.json ({"rows": [...]}, see chair_seat/chair_lines.py; camera key =
  "<device>_<camera no>" for RTSP, the channel code for HLS). Every 5 s the chairs are detected (yolov10x at 640, 960
  and 1920 px). Slots of occupied chairs are learnt in the first 180 s; afterwards an occupied chair standing more than
  half a chair width farther from the desk than its slot for 30 s is reported once.
  -> alert `chair_moved`: whole room + close-up, green = earlier place, red = now.

Alerts are reported as detection type chair_seat_detection; the event (seat_exit / chair_moved) is in the image name
(like the invigilator's events). State is per camera and per exam shift; a restart calibrates again.

Models (detection_models.ChairSeatBackend, loaded once in the chair_seat detector process): posture_rfdetr on every
frame this module asks for (wants()); yolov10x chairs and monitor_person_yolo26m persons only when needed.

Entry points used by unified_detector: evaluate(...), flush(...) and wants(...).
"""
import datetime
import json
import logging
import os
import threading

import cv2

from chair_seat import chair_lines as L
from chair_seat import seat_calibrate, seat_presence, seat_vet
from chair_seat import seat_config as K
from chair_seat import seat_engine as E
from chair_seat import seat_evidence as EV

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_S = float(os.environ.get("CHAIR_SEAT_SAMPLE_S", "2"))      # live_both.py --sample (default 2)
CALIB_S = float(os.environ.get("CHAIR_SEAT_CALIB_S", "180"))       # live.monitor calib_s
CHAIR_ON = os.environ.get("CHAIR_SEAT_CHAIR", "1").strip() not in ("0", "false", "no", "")
CONFIG_DIR = os.environ.get("CHAIR_SEAT_CONFIG_DIR", "") or os.path.join(BASE_DIR, "results", "chair_seat_config")
ROWS_DIR = os.environ.get("CHAIR_SEAT_ROWS_DIR", "") or os.path.join(CONFIG_DIR, "rows")
SEATS_DIR = os.path.join(CONFIG_DIR, "seats")
K.SAMPLE_S = SAMPLE_S
MAX_STEP = max(K.MAX_GAP_S, 3 * K.SAMPLE_S)                         # run.MAX_STEP

# Exam times are India time whatever the container's clock zone is (as tablet_det).
TZ = datetime.timezone(datetime.timedelta(minutes=float(os.environ.get("CHAIR_SEAT_TZ_OFFSET_MIN", "330"))))

_due = {}                       # camera key -> epoch of the next frame this module wants
_due_lock = threading.Lock()


def _tod(t):
    """epoch -> seconds since midnight, exam time zone (evidence pictures print it as HH:MM:SS)."""
    d = datetime.datetime.fromtimestamp(t, TZ)
    return d.hour * 3600 + d.minute * 60 + d.second + d.microsecond / 1e6


def _set_due(key, t):
    with _due_lock:
        _due[key] = t


def wants(key, t):
    """Asked by unified_detector._plan_batch before the model pass: does this camera need the models now?"""
    with _due_lock:
        due = _due.get(key)
    return due is None or t >= due - 0.25


def _camera_key(state, camera_id):
    rt = state.get("report_to") or {}
    dev, ch = rt.get("device_id"), rt.get("camera_no")
    if ch is None:
        return camera_id
    return f"{dev}_{ch}" if dev else str(ch)


def _safe(key):
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in str(key))


def _label(state, key):
    rt = state.get("report_to") or {}
    return f"{rt.get('tc_code') or ''} {rt.get('device_id') or ''} ch{rt.get('camera_no')}".strip() or str(key)


def _scaled(rows, data, frame_shape):
    """Row lines drawn on a frame of data["width"] x data["height"] -> this camera's frames, which can come at another
    size: the HLS reader (tcs_hls_utils ffmpeg pipe) fits every stream inside 1280x720 and pads the rest (a 640x480
    camera becomes 960x720 with black bars left and right). Same mapping: scale to fit, then centre. No size in the
    file: the lines are used as drawn."""
    w0, h0 = data.get("width"), data.get("height")
    if not w0 or not h0 or frame_shape is None:
        return rows
    H, W = frame_shape[0], frame_shape[1]
    k = min(W / float(w0), H / float(h0))
    ox, oy = (W - w0 * k) / 2.0, (H - h0 * k) / 2.0
    if abs(k - 1) < 1e-6 and abs(ox) < 1e-6 and abs(oy) < 1e-6:
        return rows
    kx = ky = k
    out = []
    for r in rows:
        r = dict(r)
        for k in ("p1", "p2"):
            if k in r:
                r[k] = [int(round(r[k][0] * kx + ox)), int(round(r[k][1] * ky + oy))]   # ints: cv2 drawing needs them
        if "points" in r:
            r["points"] = [[int(round(x * kx + ox)), int(round(y * ky + oy))] for x, y in r["points"]]
        out.append(r)
    return out


def _rows_for(key, camera_no=None, frame_shape=None):
    """Row lines of this camera, or None (no chair check on it). Looked up as <camera key>.json, then as
    <camera no>.json (HLS: the channel code). Optional "width"/"height" in the file: the frame size the lines
    were drawn on; they are then scaled to frame_shape."""
    if not CHAIR_ON:
        return None
    names = [_safe(key)] + ([_safe(camera_no)] if camera_no not in (None, "") and str(camera_no) != str(key) else [])
    for name in names:
        path = os.path.join(ROWS_DIR, name + ".json")
        try:
            if os.path.exists(path):
                with open(path) as f:
                    data = json.load(f) or {}
                rows = data.get("rows") or []
                return _scaled(rows, data, frame_shape) or None
        except Exception as e:
            logger.error(f"[chair_seat] cannot read the row lines {path}: {e}")
    return None


def _init(state, t, key, session, frame_shape=None):
    st = state.get("chair_seat")
    if st is not None and st.get("session") == session:
        return st
    rows = _rows_for(key, (state.get("report_to") or {}).get("camera_no"), frame_shape)
    st = state["chair_seat"] = dict(
        session=session, key=key, t0=t, phase="calibrate", cal_boxes=[], cal_frame=None, cal_due=t,
        seats=[], boxes=[], cfg=[], refs={}, holding=set(), last_t=None, gaps=0, frames=0, departures=0, held=0,
        rows=rows, watch=L.SlotWatch() if rows else None, chair_due=t, chair_pic=False, chair_alerts=0)
    logger.info(f"[chair_seat] {key}: new session {session} - calibrating seats for {CALIB_S:.0f} s; chair check "
                f"{'ON (' + str(len(rows)) + ' row lines)' if rows else 'off (no row lines for this camera)'}")
    return st


# ------------------------------------------------------------------------------------------------ seat exit
def _look(frame, box, n=48):
    """run.look: small grey picture of a seat."""
    x1, y1, x2, y2 = [max(0, int(v)) for v in box]
    c = frame[y1:y2, x1:x2]
    return cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (n, n)).astype("float32") if c.size else None


def _similar(a, b):
    """run.similar: correlation of two seat pictures at or above ALIKE_NCC."""
    if a is None or b is None:
        return False
    a, b = a - a.mean(), b - b.mean()
    d = float((a * a).sum() * (b * b).sum()) ** 0.5
    return d > 0 and float((a * b).sum()) / d >= K.ALIKE_NCC


def _finish_calibration(st, label):
    """live.monitor after the calibration window: cluster, vet, save the seat map."""
    frame, n_cal = st["cal_frame"], len(st["cal_boxes"])
    seats = seat_calibrate.cluster(st["cal_boxes"])
    h, w = frame.shape[:2]
    if K.VET:
        seats = seat_vet.vet(seats, w, h)
    st["cfg"] = [s for s in seats if s.get("enabled", True)]
    st["boxes"] = [s["box"] for s in st["cfg"]]
    st["seats"] = [E.Seat(s["seat_id"]) for s in st["cfg"]]
    st["phase"], st["cal_boxes"] = "monitor", []
    try:
        os.makedirs(SEATS_DIR, exist_ok=True)
        base = os.path.join(SEATS_DIR, _safe(st["key"]))
        with open(base + "_seats.json", "w") as f:
            json.dump(dict(camera=st["key"], session=st["session"], frames=n_cal, width=w, height=h,
                           seats=seats), f, indent=1)
        img = frame.copy()
        for s in seats:
            x1, y1, x2, y2 = s["box"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 0) if s.get("enabled", True) else (120, 120, 120), 1)
            cv2.putText(img, s["seat_id"], (x1, y1 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        cv2.imwrite(base + "_seats.jpg", img)
    except Exception as e:
        logger.warning(f"[chair_seat] {label}: cannot write the seat map: {e}")
    st["cal_frame"] = None
    logger.info(f"[chair_seat] {label}: {len(st['seats'])} seats watched ({len(seats)} found) from {n_cal} frames")


def _seat_step(st, t, frame, sitting, unsure, models, label):
    """run.process, one sampled frame. Returns the seat-exit alerts."""
    if st["last_t"] is not None and t - st["last_t"] > MAX_STEP:
        st["gaps"] += 1                      # lost video is not an empty seat
        for s in st["seats"]:
            s.clear_pending()
            s.clear_return()
    st["last_t"] = t
    st["frames"] += 1
    seats, boxes, refs, holding = st["seats"], st["boxes"], st["refs"], st["holding"]
    if not seats:
        return []
    found = E.match(boxes, sitting)
    vague = E.match(boxes, unsure)
    data = EV.jpeg(frame)
    for i in found:
        refs[i] = _look(frame, boxes[i])
    alike = {i: _similar(_look(frame, boxes[i]), refs[i]) for i, s in enumerate(seats)
             if s.status == 1 and i not in found and i in refs}
    near = {}
    waiting = [i for i, s in enumerate(seats) if s.status == 1 and i not in found and i not in vague]
    if waiting:
        persons = models.persons(frame)
        for i in waiting:
            taken = [sitting[j] for k, j in found.items() if k != i]
            near[i] = seat_presence.near(boxes[i], persons, taken)
    alerts = []
    for i, seat in enumerate(seats):
        since = seat.pending_since
        what = seat.update(t, i in found, i in vague, data, bool(near.get(i)), alike.get(i, False))
        if i in found:
            holding.discard(i)
        if what == "held":
            if i not in holding:             # one log line per absence
                holding.add(i)
                st["held"] += 1
                logger.info(f"[chair_seat] {label}: seat {seat.seat_id} exit held - someone is still there")
        elif what == "departed":
            occ_t, occ = seat.last_occupied
            since = t if since is None else since
            st["departures"] += 1
            job = dict(camera=label, seat=seat.seat_id, count=seat.exit_count, box=boxes[i],
                       occupied=(_tod(occ_t), occ), empty=(_tod(t), data))
            try:
                img = EV.composite(job)
            except Exception as e:
                logger.error(f"[chair_seat] {label}: seat {seat.seat_id} exit picture failed: {e}")
                continue
            logger.warning(f"[chair_seat] {label}: SEAT EXIT seat {seat.seat_id} (missing {t - since:.0f} s, "
                           f"departure count {seat.exit_count})")
            alerts.append((img, "seat_exit", {"issue": "seat_exit"}))
    return alerts


# ------------------------------------------------------------------------------------------------ chair moved
def _chair_step(st, t, frame, sitting, models, label):
    """live_both.chair_hook (SlotWatch), one sample every chair_lines.STEP_S."""
    rel = t - st["t0"]
    chairs = models.chairs(frame)
    if not st["chair_pic"] and rel >= 30:   # the first seconds of a stream are blurred
        try:
            os.makedirs(SEATS_DIR, exist_ok=True)
            cv2.imwrite(os.path.join(SEATS_DIR, _safe(st["key"]) + "_rows.jpg"), L.draw(frame, st["rows"]))
        except Exception as e:
            logger.warning(f"[chair_seat] {label}: cannot write the row picture: {e}")
        st["chair_pic"] = True
    alerts = []
    for al in st["watch"].update(rel, chairs, sitting, st["rows"], frame.shape[0]):
        st["chair_alerts"] += 1
        logger.warning(f"[chair_seat] {label}: CHAIR ROLLED OUT row {al['row']} - {al['behind_px']} px behind its "
                       f"place ({al['share']} chair widths) for {al['t'] - al['since']:.0f} s")
        alerts.append((L.draw(frame, st["rows"], al), "chair_moved", {"issue": "chair_moved"}))
    return alerts


# ------------------------------------------------------------------------------------------------ entry points
def evaluate(result, frame, state, t, camera_id, cooldown_s, session):
    """result: ChairSeatBackend's dict(frame, sitting, unsure, models, damaged) for this frame."""
    if not result or frame is None:
        return []
    key = _camera_key(state, camera_id)
    fr = result.get("frame")
    st = _init(state, t, key, session or "nosession", None if fr is None else fr.shape)
    label = _label(state, key)
    if result.get("damaged"):               # grey decoder-loss frame: skipped, as the prototype's readers did
        _set_due(key, t + 0.5)
        return []
    frame, sitting, unsure, models = result["frame"], result["sitting"], result["unsure"], result["models"]
    alerts = []

    if st["phase"] == "calibrate":
        if t >= st["cal_due"]:
            st["cal_boxes"].append(sitting)
            st["cal_frame"], st["cal_due"] = frame, t + K.CALIB_STEP_S
        if t - st["t0"] >= CALIB_S:
            _finish_calibration(st, label)
        seat_next = st["cal_due"] if st["phase"] == "calibrate" else t + SAMPLE_S
    elif t >= st.get("seat_due", 0.0) - 0.25:      # wants() is asked for a whole batch before any evaluation:
        alerts += _seat_step(st, t, frame, sitting, unsure, models, label)   # keep the SAMPLE_S spacing here too
        seat_next = st["seat_due"] = t + SAMPLE_S
    else:
        seat_next = st["seat_due"]

    if st["watch"] is not None and t >= st["chair_due"] - 0.25:
        st["chair_due"] = t + L.STEP_S
        try:
            alerts += _chair_step(st, t, frame, sitting, models, label)
        except Exception as e:
            logger.error(f"[chair_seat] {label}: chair check failed: {e}")
    nxt = seat_next if st["watch"] is None else min(seat_next, st["chair_due"])
    _set_due(key, nxt)
    return alerts


def flush(state, now):
    """Nothing is held back for later: alerts are reported when they are decided. At shutdown, log the summary."""
    st = state.get("chair_seat")
    if now is None and st:
        logger.info(f"[chair_seat] {st['key']}: run ended - {len(st['seats'])} seats, {st['frames']} frames, "
                    f"{st['gaps']} video gaps, {st['departures']} seat exits, {st['held']} held, "
                    f"{st['chair_alerts']} chair alerts")
    return []
