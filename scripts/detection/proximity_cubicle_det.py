"""
Proximity - the cubicle system (cubicle_proximity/, delivered 27 Nov 2026) as an analytic of the unified
detector. PROXIMITY_ENGINE=cubicle (opt-in; the default engine stays "temporal").

The client's three rules, as cubicle_proximity/README.md describes them:
  staff_at_cubicle    an invigilator standing still at a seated candidate's cubicle (or the row beside it)
                      for >= 20 s
  staff_group         two or more staff standing still together for >= 10 s
  staff_sitting_long  two staff seated together for >= 60 s
  student_intrusion   a candidate leaning into / standing in another occupied cubicle (>= 3 s / >= 5 s)
Nothing is raised until the camera has watched the room for 2 minutes (it learns the seats) and while
fewer than 3 candidates are seated.

The rules are TIMED, so this engine needs a continuous feed instead of the one sample per frequency the
other engines get: master_pipeline sends every proximity camera to dedicated cubicle detector processes (see
CUBICLE_* there) when this engine is on. 1 Dec 2026: the feed is adaptive (CUBICLE_ADAPTIVE): the cameras share
the GPU evenly, up to 5 frames/s each; the rules and tracker were made to hold at sparse feeds (>= ~0.5 fps).

What comes from the package unchanged: the models and their settings (perception.PerceptionModels: YOLO11m,
YOLO11m-pose, Depth-Anything-V2, loaded once per process - detection_models.CubicleProximityBackend), the
ByteTrack config, the staff/candidate classifier (CLIP + models/role_head.npz), the seat map and every rule
and threshold (cubicle_system.P; override with PROXIMITY_CUBICLE_PARAMS='{"T_STAFF_AT": 25}').

What this module adds:
  - one CameraTracker + CameraMonitor per camera (the package's live wrapper), fed with the producers'
    capture time; damaged (grey) frames are skipped as run_camera.py does.
  - the evidence image: ONE picture per detection, like the other analytics: the last moment the violation was
    seen with everyone involved in view (the alert is raised by a check every 10 s, by when the invigilator
    may have walked off - 30 Nov the "raised" frame often had nobody boxed), the people involved boxed (as
    run_camera.py), with a header naming the rule and how long it lasted.
  - reporting through the unified detector (_save_and_report: image in results/proximity_detection,
    camera_report row), the alert kind in the file name (..._gpu{N}_<kind>_<ts>_<uid>.jpg), and the repeat
    count / chain from proximity_repeat.next_violation over the boxes of the people involved.
  - the assignment's frequency still applies, per EVENT: the same staff member at a cubicle (or the same
    people for the other kinds) is not reported again within cooldown_s; other people still are (two
    invigilators stopping at two cubicles a minute apart are two alerts).

Entry points used by unified_detector._make_stateful_evaluator: evaluate(...) and flush(...).
"""
import collections
import json
import logging
import math
import os
import sys

import cv2
import numpy as np

logger = logging.getLogger(__name__)

PKG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cubicle_proximity")
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)          # the package imports its own modules by plain name

from perception import CameraTracker, is_damaged, resize_frame   # noqa: E402
from monitor import CameraMonitor                                  # noqa: E402

KINDS = {k.strip() for k in os.environ.get(
    "PROXIMITY_CUBICLE_KINDS", "staff_at_cubicle,staff_group,staff_sitting_long,student_intrusion").split(",")
    if k.strip()}
FROZEN_DIFF = float(os.environ.get("PROXIMITY_CUBICLE_FROZEN_DIFF", "0.15"))  # mean |diff| (0-255, 160 px gray) = same picture
FROZEN_BOX_PX = float(os.environ.get("PROXIMITY_CUBICLE_FROZEN_BOX_PX", "2.0"))  # all people still to the pixel = re-sent picture
EVIDENCE_EVERY_S = 1.0     # frames kept (as JPEG, with everyone's boxes) to draw the alert at its last-seen moment
EVIDENCE_JPEG_Q = 85
STATUS_EVERY_S = float(os.environ.get("PROXIMITY_CUBICLE_STATUS_S", "300"))

LABELS = {
    "staff_at_cubicle": "Invigilator stopped at a candidate's cubicle",
    "staff_group": "Invigilators gathered",
    "staff_sitting_long": "Invigilators seated together",
    "student_intrusion": "Candidate in another candidate's cubicle",
}
COLORS = {"staff_at_cubicle": (0, 0, 255), "staff_group": (255, 0, 255), "staff_sitting_long": (255, 0, 128),
          "student_intrusion": (0, 165, 255)}


def _params():
    raw = os.environ.get("PROXIMITY_CUBICLE_PARAMS", "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception as e:
        logger.error(f"[ProximityCubicle] PROXIMITY_CUBICLE_PARAMS is not JSON ({e}); using the defaults")
        return None


PARAMS = _params()


def _role_classifier():
    """The CLIP staff/candidate classifier loaded with the models (shared by every camera)."""
    from detection_models import BACKENDS
    return BACKENDS["proximity_cubicle"]._model.rc


def _camera(state):
    cam = state.get("cubicle")
    if cam is None:
        cam = state["cubicle"] = dict(
            tracker=CameraTracker(),
            monitor=CameraMonitor(params=PARAMS, role_classifier=_role_classifier()),
            recent=collections.deque(),      # (t, jpeg, {tid: box}) about once a second
            t_recent=None, damaged=0, frames=0, alerts=0, t_status=None, last_event={},
            f_status=0, sent_at=[])          # sent_at: (event t1, kind, place, ids) of reported alerts
    return cam


def _remember(cam, t, frame, present):
    """Keep about one frame a second for the last window_s + 60 s (an event starts at most window_s back)."""
    if cam["t_recent"] is None or t - cam["t_recent"] >= EVIDENCE_EVERY_S:
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, EVIDENCE_JPEG_Q])
        if ok:
            cam["t_recent"] = t
            cam["recent"].append((t, jpg, {tid: o["box"] for tid, o in present.items()}))
    horizon = cam["monitor"].window_s + 60.0
    while cam["recent"] and t - cam["recent"][0][0] > horizon:
        cam["recent"].popleft()


def _last_seen(cam, frame, present, alert):
    """(frame, {tid: box}) of the last moment the violation was seen with its people in view: the current frame
    when they are all still there, else the newest kept frame inside the event that shows them all, else the
    kept frame showing most of them (nearest the event's end)."""
    ids = set(alert["ids"])
    if ids <= set(present):
        return frame, {tid: o["box"] for tid, o in present.items()}
    t0, t1 = alert.get("t0", 0.0), alert.get("t1", 0.0)
    best, best_key = None, None
    for t, jpg, boxes in cam["recent"]:
        key = (len(ids & set(boxes)), t0 - 1.0 <= t <= t1 + 1.0, -abs(t - t1))
        if best_key is None or key > best_key:
            best, best_key = (jpg, boxes), key
    if best is not None and best_key[0] > len(ids & set(present)):
        img = cv2.imdecode(best[0], cv2.IMREAD_COLOR)
        if img is not None and img.shape == frame.shape:
            return img, best[1]
    return frame, {tid: o["box"] for tid, o in present.items()}


def _draw(frame, boxes, alert):
    img = frame.copy()
    c = COLORS.get(alert["kind"], (0, 0, 255))
    s = max(0.5, img.shape[1] / 1280.0)
    for tid, b in boxes.items():
        x1, y1, x2, y2 = (int(v) for v in b)
        hit = tid in alert["ids"]
        cv2.rectangle(img, (x1, y1), (x2, y2), c if hit else (200, 200, 200), max(2, int(3 * s)) if hit else 1)
        if hit:
            role = alert["roles"].get(tid) or "?"
            cv2.putText(img, role, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, c, 2)
    return img


def _evidence_image(cam, frame, present, alert, count, seen=None):
    """One picture: the last moment the violation was seen (_last_seen, or `seen` when already looked up), the
    people involved boxed, with a header naming the rule."""
    img, boxes = seen if seen is not None else _last_seen(cam, frame, present, alert)
    out = _draw(img, boxes, alert)
    s = max(0.5, frame.shape[1] / 1280.0)
    lines = [(f"PROXIMITY VIOLATION {count} - {LABELS.get(alert['kind'], alert['kind'])}", (0, 0, 255)),
             (f"{alert['dur']:.0f} s", (255, 255, 255))]
    # header in its own band above the picture, so it never covers the people involved
    band = np.zeros((int((32 * len(lines) + 14) * s), out.shape[1], 3), np.uint8)
    for i, (text, color) in enumerate(lines):
        cv2.putText(band, text, (int(12 * s), int((28 + 32 * i) * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    (0.8 if i == 0 else 0.6) * s, color, 2 if i == 0 else 1)
    return cv2.vconcat([band, out])


FAMILY = {"staff_group": "staff_gathered", "staff_sitting_long": "staff_gathered"}


def _place(alert, boxes=None):
    """([(cx, cy) of each person involved], body width) of an alert, or None without boxes. boxes = {tid: box}
    of the last moment the event was seen (_last_seen); the alert's own boxes are only those still in view."""
    boxes = boxes if boxes is not None else alert.get("boxes", {})
    bs = [boxes[i] for i in alert["ids"] if i in boxes]
    if not bs:
        return None
    return [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in bs], max(4.0, max(0.5 * (b[2] - b[0]) for b in bs))


SAME_PLACE_FRAME = 0.05     # "same place" radius: at least this share of the frame width (far, small people)


def _same_place(a, b, frame_w):
    """Any person of one alert within max(2 body widths, SAME_PLACE_FRAME x frame width) of any person of the
    other: the staff member who stays put matches even when the partner changes."""
    r = max(2.0 * max(a[1], b[1]), SAME_PLACE_FRAME * frame_w)
    return any(math.hypot(x1 - x2, y1 - y2) <= r for x1, y1 in a[0] for x2, y2 in b[0])


def _pairs(alert):
    """Box pairs of the people involved (first id = the staff member / intruder) for proximity_repeat."""
    ids = [i for i in alert["ids"] if i in alert["boxes"]]
    return [(alert["boxes"][ids[0]], alert["boxes"][j]) for j in ids[1:]] if len(ids) >= 2 else []


def _camera_key(state, camera_id):
    rep = state.get("report_to") or {}
    if str(rep.get("source_type", "RTSP")).upper() == "HLS":
        return f"hls_ch{rep.get('camera_no')}"
    return f"rtsp_{camera_id}"


def evaluate(result, frame, state, t, camera_id, cooldown_s, session=None):
    """One frame of one camera. `result` = the perception.FrameInference the shared model pass computed on
    resize_frame(frame). Returns [(annotated_frame, "proximity", {extra report fields}), ...]."""
    cam = _camera(state)
    frame = resize_frame(frame)              # the backend ran on this same resized frame
    if is_damaged(frame):
        cam["damaged"] += 1                  # skipped entirely: the rules see it as "not observed"
        return []
    # Frozen video (2 Dec 2026): DVRs repeat the last picture for seconds (a stalled stream). A walker caught on a
    # frozen stretch then "stands still" for 10-20 s and passes the timed rules. The engine's own repeated-box test
    # misses it (the tracker's smoothed boxes still drift), so compare the PICTURE with the last distinct one: an
    # identical frame is marked frozen (kept as time, not counted as evidence).
    small = cv2.cvtColor(cv2.resize(frame, (160, max(1, frame.shape[0] * 160 // frame.shape[1])),
                                    interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.int16)
    prev = cam.get("prev_small")
    frozen = bool(prev is not None and prev.shape == small.shape and float(np.abs(small - prev).mean()) < FROZEN_DIFF)
    # DVRs also re-send the SAME picture with fresh encoding noise (pixel difference 0.4-1.7, so the test above misses
    # it). The detector then returns the same boxes to the pixel: every person within FROZEN_BOX_PX of where they
    # were. In a live room someone always moves > 3 px within a second (measured on SICPO footage, 2 Dec 2026).
    boxes = np.asarray(result.boxes, dtype=np.float32).reshape(-1, 4)
    pb = cam.get("prev_boxes")
    if not frozen and pb is not None and len(boxes) >= 2 and len(boxes) == len(pb):
        shift = np.array([np.abs(pb - b).max(axis=1).min() for b in boxes])
        frozen = bool(shift.max() <= FROZEN_BOX_PX)
    cam["prev_boxes"] = boxes
    if frozen:
        cam["frozen"] = cam.get("frozen", 0) + 1
    else:
        cam["prev_small"] = small
    present = cam["tracker"].update(frame, result, t)
    if frozen:                               # kept in the timeline (a stop goes on while the video is frozen) but
        for o in present.values():           # marked: the rules count only unfrozen frames as EVIDENCE (seen
            o["frozen"] = True               # share, standing still at one spot)
    _remember(cam, t, frame, present)
    cam["frames"] += 1
    mon = cam["monitor"]
    alerts = mon.push(t, present, frame=frame)

    if cam["t_status"] is None or t - cam["t_status"] >= STATUS_EVERY_S:
        fps = (cam["frames"] - cam["f_status"]) / (t - cam["t_status"]) if cam["t_status"] is not None else 0.0
        cam["t_status"], cam["f_status"] = t, cam["frames"]
        logger.info(f"[ProximityCubicle] {camera_id}: frames={cam['frames']} fps={fps:.2f} "
                    f"damaged_skipped={cam['damaged']} frozen_skipped={cam.get('frozen', 0)} people={len(present)} "
                    f"seats={len(mon.seat_map.seats) if mon.seat_map else 'learning'} alerts={cam['alerts']}"
                    + (" (below 0.5 fps: GPU overloaded, timed rules lose events - fewer cameras or more GPUs)"
                       if cam["frames"] > 50 and 0 < fps < 0.5 else ""))

    out = []
    rep = state.get("report_to") or {}
    for al in alerts:
        kind = al["kind"]
        if kind not in KINDS:
            continue
        # same key as CameraMonitor's event dedup: the staff member for staff_at_cubicle, else the people
        key = (kind, al["ids"][0]) if kind == "staff_at_cubicle" else (kind, tuple(sorted(al["ids"])))
        last = cam["last_event"].get(key)
        if last is not None and t - last < cooldown_s:
            logger.info(f"[ProximityCubicle] {camera_id}: {kind} ids={al['ids']} again within the {cooldown_s}s "
                        f"frequency - not reported")
            continue
        # the same situation under new track ids (a person re-detected after an occlusion gets a new id): same
        # kind at the same place within the frequency -> the same event, not a new one
        # (place = the people's boxes at the last moment the event was seen: the alert's own boxes are only those
        # still in view at the evaluation, often none for a group that just broke up)
        seen_img, seen_boxes = _last_seen(cam, frame, present, al)
        where = _place(al, seen_boxes)
        fam = FAMILY.get(kind, kind)
        # compared on the EVENT's time (t0..t1), not when it was raised: a late-raised event of the same moment
        # under other ids is the same event. Same people (any id shared) or same place = same event.
        e_t0 = al.get("t0", t)
        if any(FAMILY.get(k, k) == fam and e_t0 - s_t1 < cooldown_s and
               ((set(al["ids"]) & s_ids) or (where is not None and pl is not None and
                                             _same_place(where, pl, frame.shape[1])))
               for s_t1, k, pl, s_ids in cam["sent_at"]):
            logger.info(f"[ProximityCubicle] {camera_id}: {kind} ids={al['ids']} at the place of an alert sent "
                        f"within the {cooldown_s}s frequency - not reported")
            cam["last_event"][key] = t
            continue
        try:
            from proximity_repeat import next_violation
            count, chain = next_violation(_camera_key(state, camera_id), _pairs(al),
                                          rep.get("exam_id"), rep.get("shift_id"))
        except Exception as e:                # a counter problem must not lose the alert
            logger.error(f"[ProximityCubicle] violation counter failed for {camera_id}: {e}")
            count, chain = 1, None
        cam["last_event"][key] = t
        cam["last_event"] = {k: v for k, v in cam["last_event"].items() if t - v < max(cooldown_s, 1.0)}
        cam["sent_at"] = [x for x in cam["sent_at"] if t - x[0] < max(cooldown_s, 1.0) + 600.0] + [
            (al.get("t1", t), kind, where, set(al["ids"]))]
        cam["alerts"] += 1
        state["last_save"], state["consec"] = t, 0
        logger.warning(f"[ProximityCubicle] {camera_id}: {kind} ids={al['ids']} roles={al['roles']} "
                       f"p_staff={al['p_staff']} dur={al['dur']}s seat={al.get('seat')} -> violation {count}")
        out.append((_evidence_image(cam, frame, present, al, count, (seen_img, seen_boxes)), "proximity",
                    {"violation_count": count, "violation_chain": chain, "issue": kind}))
    return out


def flush(state, now):
    """Nothing is held back: an alert is reported the moment the monitor raises it."""
    return []
