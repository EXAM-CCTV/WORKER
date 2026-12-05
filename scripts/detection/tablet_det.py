"""
Tablet detection (script code `tablet`, Tablet-Integration, Dec 2026): the Tablet-Detection system
(/root/Proximity-script/Tablet-Detection) as an analytic of the unified detector, on RTSP and HLS. Two modes:

TABLET_MODE=track (default) - the client SOP of Dec 2026. Assign Tablet from 1 h 30 min BEFORE the exam start to 15 min
after it (exam 08:30-10:00 -> Tablet 07:00-08:45). The tablets are already on the desks when it starts. Every desk
tablet is registered in the first minutes and tracked continuously (1 frame/s) until the assignment ends; a tablet
that leaves its desk, whoever takes it, raises TABLET_MISSING after about 2 minutes (see "track mode" below). New desk
tablets are accepted until TABLET_REG_OPEN_MIN (90) minutes after the start. The registry for phone_tablet is written
TABLET_REGISTRY_AFTER_MIN (5) minutes after the start and again whenever a desk tablet is added.

TABLET_MODE=audit - tablet_audit.py: REGISTER the desk tablets in the first reg_min (10) minutes of the assignment
(a frame every 5 s; persistence + the edge / weak / no_candidate / pile / seat rules), CHECK them once just before the
assignment ends (TABLET_CHECK_LEAD_S, 120 s; or TABLET_CHECK_AT) -> TABLET_MISSING per desk not on its spot. For that
mode assign Tablet from the exam start to about 12 minutes after the exam end. Settings: TABLET_PARAMS overrides
tablet_audit.P; TABLET_CHECK_AT, TABLET_CHECK_LEAD_S, TABLET_REG_MIN_SAMPLES, TABLET_REG_MAX_MIN,
TABLET_CHECK_MIN_SAMPLES, TABLET_CHECK_MAX_S.

Both: the models are the tablet detector (OWLv2 + exemplar bank + scorers, tablet_detection/tablet_monitor.TabletDetector)
and YOLO11m persons (detection_models.TabletBackend). The registry is
results/tablet_detection/registry/<device>_<camera no>_registry.json; a pipeline restart in the same shift and day
re-uses it. Alerts go to results/tablet_detection with a before / now picture and are reported like every other
detection. The detector runs on a camera only when this module wants a frame (wants(), asked by
unified_detector._plan_batch before the model pass).

Entry points used by unified_detector._make_stateful_evaluator: evaluate(...) and flush(...); wants(...) by _plan_batch.
"""
import datetime
import json
import logging
import os
import sys
import threading
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.join(BASE_DIR, "tablet_detection")
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)          # the package imports its own modules by plain name

import tablet_audit as TA                 # noqa: E402

MODELS = os.path.join(PKG_DIR, "models")
REGISTRY_DIR = os.path.join(BASE_DIR, "results", "tablet_detection", "registry")

P = dict(TA.P)
try:
    P.update(json.loads(os.environ.get("TABLET_PARAMS", "") or "{}"))
except ValueError as e:
    logger.error(f"[tablet] TABLET_PARAMS is not JSON, ignored: {e}")

CHECK_LEAD_S = float(os.environ.get("TABLET_CHECK_LEAD_S", "120"))
REG_MIN_SAMPLES = int(os.environ.get("TABLET_REG_MIN_SAMPLES", "20"))
REG_MAX_S = float(os.environ.get("TABLET_REG_MAX_MIN", "30")) * 60
CHECK_MIN_SAMPLES = int(os.environ.get("TABLET_CHECK_MIN_SAMPLES", "3"))
CHECK_MAX_S = float(os.environ.get("TABLET_CHECK_MAX_S", "300"))
JPEG_Q = int(os.environ.get("TABLET_JPEG_QUALITY", "92"))
FALLBACK_KEEP = 3                        # frames kept for the end-of-run check when no check time is known

_due = {}                                # camera key -> epoch of the next frame this module wants
_due_lock = threading.Lock()


# ------------------------------------------------------------------------------------------------ time helpers
# Exam times are India time whatever the worker's clock zone is (containers run in UTC); the backend sends end_at as
# naive IST, as script_runner reads it.
TZ = datetime.timezone(datetime.timedelta(minutes=float(os.environ.get("TABLET_TZ_OFFSET_MIN", "330"))))


def _local(t):
    """epoch -> 'local epoch' (epoch + the exam time zone's offset): tablet_audit formats times with x % 86400 (hms)."""
    return t + TZ.utcoffset(None).total_seconds()


def _parse_when(s, now):
    """HH:MM[:SS] (today, exam time zone) or epoch seconds or ISO date-time (naive = exam time zone) -> epoch;
    None if empty / bad."""
    s = str(s or "").strip()
    if not s:
        return None
    try:
        v = float(s)
        if v > 1e9:
            return v
    except ValueError:
        pass
    try:
        if "T" in s or "-" in s:
            d = datetime.datetime.fromisoformat(s)
            return (d if d.tzinfo else d.replace(tzinfo=TZ)).timestamp()
        parts = [int(x) for x in s.split(":")] + [0, 0]
        d = datetime.datetime.fromtimestamp(now, TZ).replace(hour=parts[0], minute=parts[1], second=parts[2], microsecond=0)
        return d.timestamp()
    except Exception:
        return None


_session_cache = {"at": 0.0, "end": None}


def _assignment_end(now):
    """End of the Tablet assignment's window: shift session file (windows of 'tablet'), else END_AT."""
    path = os.environ.get("SESSION_FILE", "")
    if path and now - _session_cache["at"] > 60:
        _session_cache["at"] = now
        try:
            with open(path) as f:
                wins = ((json.load(f) or {}).get("analytics") or {}).get("tablet", {}).get("windows") or []
            ends = [float(w["end"]) for w in wins if w.get("end") and (not w.get("start") or float(w["start"]) <= now + 60)]
            _session_cache["end"] = max(ends) if ends else None
        except Exception as e:
            logger.debug(f"[tablet] session file {path}: {e}")
    if _session_cache["end"]:
        return _session_cache["end"]
    return _parse_when(os.environ.get("END_AT", ""), now)


def check_time(now):
    """When the check burst starts (epoch), or None if unknown."""
    t = _parse_when(os.environ.get("TABLET_CHECK_AT", ""), now)
    if t is not None:
        return t
    end = _assignment_end(now)
    return None if end is None else end - CHECK_LEAD_S


# ------------------------------------------------------------------------------------------------ frame scheduling
def _set_due(key, t):
    with _due_lock:
        _due[key] = t


def wants(key, t):
    """Called by unified_detector._plan_batch before the model pass: does this camera need the tablet model now?"""
    with _due_lock:
        due = _due.get(key)
    return due is None or t >= due - 0.25


# ------------------------------------------------------------------------------------------------ state
def _enc(frame):
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    return buf if ok else None


def _dec(buf):
    return None if buf is None else cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _camera_key(state, camera_id):
    """The phone script's camera key: "<device>_<camera no>" (just the camera no when there is no device id)."""
    rt = state.get("report_to") or {}
    dev, ch = rt.get("device_id"), rt.get("camera_no")
    if ch is None:
        return camera_id
    return f"{dev}_{ch}" if dev else str(ch)


def _safe(key):
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in str(key))


def _label(state, key):
    rt = state.get("report_to") or {}
    return f"{rt.get('tc_code') or ''} {rt.get('device_id') or ''} ch{rt.get('camera_no')}".strip()


def _init(state, t, key, session):
    st = state.setdefault("tablet", None)
    if st is not None and st.get("session") == session:
        return st
    st = state["tablet"] = dict(session=session, key=key, phase="register", t0=t, reg=[], frames={},
                                wait_mg=None, check=[], check_t0=None, reg_result=None, fallback=[],
                                regfile=os.path.join(REGISTRY_DIR, _safe(key) + "_registry.json"))
    _reuse_registry(st, t)
    return st


def _reuse_registry(st, t):
    """A restart within the same exam shift and day: keep the registration already made."""
    f = st["regfile"]
    try:
        if not os.path.exists(f):
            return
        r = json.load(open(f))
        same_day = (datetime.datetime.fromtimestamp(float(r.get("ready_at", 0)), TZ).date()
                    == datetime.datetime.fromtimestamp(t, TZ).date())
        if r.get("session") != st["session"] or not same_day:
            return
        mg = f.replace("_registry.json", "_mingray.npy")
        r["_min_gray"] = np.load(mg) if os.path.exists(mg) else None
        st["reg_result"], st["phase"] = r, "wait"
        ev = f.replace("_registry.json", "_evidence.npz")
        if os.path.exists(ev):
            z = np.load(ev, allow_pickle=True)
            st["frames"] = {float(k): v for k, v in z["frames"].item().items()}
        logger.info(f"[tablet] {st['key']}: re-using the registration of {r.get('window')} "
                    f"({len(r.get('tablets', []))} desk tablets)")
    except Exception as e:
        logger.warning(f"[tablet] {st['key']}: cannot re-use {f}: {e}")


# ------------------------------------------------------------------------------------------------ phases
def _sample(result, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return result.get("dets") or [], result.get("persons") or [], gray


def _finish_registration(st, t, label):
    samples = []
    for w, dets, persons, buf in st["reg"]:
        fr = _dec(buf)
        if fr is not None:
            samples.append((w, dets, persons, cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)))
    reg = TA.register(iter(samples), P)
    w0, w1 = (st["reg"][0][0], st["reg"][-1][0]) if st["reg"] else (_local(t), _local(t))
    # keep only the frames the evidence needs: each tablet's clearest registration frame, and the middle frame
    times = [s[0] for s in st["reg"]]
    keep = set()
    for x in reg.get("tablets", []):                    # best_seen_s is rounded to 0.1 s: take the nearest frame
        if x.get("best_seen_s") is not None and times:
            nearest = min(times, key=lambda w: abs(w - float(x["best_seen_s"])))
            keep.add(nearest)
            x["best_seen_s"] = nearest
    mid = min(times, key=lambda w: abs(w - (w0 + w1) / 2), default=None)
    if mid is not None:
        keep.add(mid)
    st["frames"] = {w: buf for w, _, _, buf in st["reg"] if w in keep}
    st["mid_w"] = mid
    st["reg"] = []
    rt = st.get("report_to") or {}
    out = dict(camera=f"{rt.get('device_id') or 'hls'}_{rt.get('camera_no')}", key=st["key"], session=st["session"],
               window=[TA.hms(w0), TA.hms(w1)], ready_at=t,
               **{k: v for k, v in reg.items() if not k.startswith("_") and k not in ("camera", "window")})
    try:
        os.makedirs(REGISTRY_DIR, exist_ok=True)
        tmp = st["regfile"] + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1)
        os.replace(tmp, st["regfile"])                       # the phone script never reads a half-written file
        if reg.get("_min_gray") is not None:
            np.save(st["regfile"].replace("_registry.json", "_mingray.npy"), reg["_min_gray"])
        np.savez(st["regfile"].replace("_registry.json", "_evidence.npz"),
                 frames=np.array(st["frames"], dtype=object))
        fr = _dec(st["frames"].get(mid)) if mid is not None else None
        if fr is not None:
            cv2.imwrite(st["regfile"].replace("_registry.json", "_1_registered.jpg"), TA.draw_registry(fr, reg))
    except Exception as e:
        logger.error(f"[tablet] {label}: cannot write the registry: {e}")
    out["_min_gray"] = reg.get("_min_gray")
    st["reg_result"], st["phase"] = out, "wait"
    rej = {}
    for r in reg.get("rejected", []):
        rej[r["why"]] = rej.get(r["why"], 0) + 1
    logger.info(f"[tablet] {label}: registered {len(reg.get('tablets', []))} desk tablets from {reg.get('n_samples', 0)} "
                f"samples ({out['window'][0]}-{out['window'][1]}), rejected {rej}")


def _run_check(st, label):
    """tablet_audit.audit + drop_osd over the check frames; returns [(alert image, 'tablet_missing'), ...]."""
    reg = dict(st["reg_result"])
    reg["tablets"] = list(reg.get("tablets", []))
    reg["rejected"] = list(reg.get("rejected", []))
    samples = st["check"] or st["fallback"]
    st["phase"] = "done"
    if not reg["tablets"]:
        logger.info(f"[tablet] {label}: check - no desk tablet registered on this camera")
        return []
    aud = TA.audit(reg, iter([(w, d, p, cv2.cvtColor(_dec(b), cv2.COLOR_BGR2GRAY)) for w, d, p, b in samples
                              if _dec(b) is not None]), P)
    if aud.get("_min_gray") is not None and st.get("wait_mg") is not None and st["wait_mg"].shape == aud["_min_gray"].shape:
        aud["_min_gray"] = np.minimum(aud["_min_gray"], st["wait_mg"])
    TA.drop_osd(reg, aud, P)
    try:
        with open(st["regfile"].replace("_registry.json", "_audit.json"), "w") as f:
            json.dump(dict(key=st["key"], session=st["session"], **aud), f, indent=1, default=str)
    except Exception as e:
        logger.warning(f"[tablet] {label}: cannot write the audit: {e}")
    miss = [x for x in aud["tablets"] if x["verdict"] == "MISSING"]
    present = sum(x["verdict"] == "PRESENT" for x in aud["tablets"])
    logger.info(f"[tablet] {label}: check over {aud['n_samples']} frames - {present} present, {len(miss)} MISSING "
                f"({sum(x.get('occluded', False) for x in miss)} with a person over the desk)")
    if not miss or not samples:
        return []
    w_end, b_end = samples[-1][0], samples[-1][3]
    fr_end = _dec(b_end)
    mid = st.get("mid_w")
    alerts = []
    for x in miss:
        t = next((t for t in reg["tablets"] if t["desk"] == x["desk"]), None)
        if t is None:
            continue
        ws = float(t.get("best_seen_s", mid or w_end))
        buf = st["frames"].get(ws)
        if buf is None and st["frames"]:
            buf = st["frames"][min(st["frames"], key=lambda k: abs(k - ws))]
        fs = _dec(buf)
        if fs is None or fr_end is None or fs.shape != fr_end.shape:
            continue
        sheet = TA.alert_sheet("cam_" + label.replace("_", "-").replace(" ", "/"), t, x, fs, TA.hms(ws),
                               fr_end, TA.hms(w_end), True)
        alerts.append((sheet, "tablet_missing"))
    return alerts


# ------------------------------------------------------------------------------------------------ audit mode
def _evaluate_audit(result, frame, state, t, camera_id, cooldown_s, session):
    """TABLET_MODE=audit: register at the start, check once at the end (tablet_audit.py)."""
    if result is None or frame is None:
        return []
    key = _camera_key(state, camera_id)
    st = _init(state, t, key, session or "nosession")
    st["report_to"] = state.get("report_to")
    label = _label(state, key)
    w = _local(t)
    ct = check_time(t)
    step = float(P["step_s"])

    if st["phase"] == "register":
        buf = _enc(frame)
        if buf is not None:
            st["reg"].append((w, result.get("dets") or [], result.get("persons") or [], buf))
        elapsed = t - st["t0"]
        enough = elapsed >= P["reg_min"] * 60 and len(st["reg"]) >= REG_MIN_SAMPLES
        if enough or elapsed >= REG_MAX_S or (ct is not None and t >= ct):
            _finish_registration(st, t, label)
        _set_due(key, t + step)
        return []

    if st["phase"] == "wait":
        if ct is not None and t >= ct:
            st["phase"], st["check_t0"] = "check", t          # this frame is the first check frame
        else:
            _, _, gray = _sample(result, frame)
            st["wait_mg"] = gray.copy() if st["wait_mg"] is None or st["wait_mg"].shape != gray.shape \
                else np.minimum(st["wait_mg"], gray)
            if ct is None:                                     # fallback: keep the last frames for a check at stop
                buf = _enc(frame)
                if buf is not None:
                    st["fallback"] = (st["fallback"] + [(w, result.get("dets") or [], result.get("persons") or [], buf)])[-FALLBACK_KEEP:]
            nxt = t + float(P["osd_step_s"])
            _set_due(key, min(nxt, ct) if ct is not None else nxt)
            return []

    if st["phase"] == "check":
        buf = _enc(frame)
        if buf is not None:
            st["check"].append((w, result.get("dets") or [], result.get("persons") or [], buf))
        done = (t - st["check_t0"] >= P["check_win_s"] and len(st["check"]) >= CHECK_MIN_SAMPLES) \
            or t - st["check_t0"] >= CHECK_MAX_S
        if done:
            _set_due(key, t + 3600)
            return _run_check(st, label)
        _set_due(key, t + float(P["check_step_s"]))
        return []

    _set_due(key, t + 3600)                                    # done: nothing more for this shift
    return []


def _flush_audit(state, now):
    """now=None: the run is stopping. A camera still registering keeps what it has; one whose check never came
    (no check time known, or the run stopped early) is checked on the frames it has."""
    st = state.get("tablet")
    if now is not None or not st:
        return []
    label = _label(state, st.get("key"))
    try:
        if st["phase"] == "register" and st["reg"]:
            _finish_registration(st, time.time(), label)
        if st["phase"] in ("wait", "check") and (st["check"] or st["fallback"]) and st.get("reg_result"):
            logger.warning(f"[tablet] {label}: run stopping before the check finished - checking the last "
                           f"{len(st['check'] or st['fallback'])} frames")
            return _run_check(st, label)
    except Exception as e:
        logger.error(f"[tablet] {label}: final check failed: {e}")
    return []


# ------------------------------------------------------------------------------------------------ track mode
# Client SOP (Dec 2026): the tablets are on the desks before the Tablet assignment starts (exam start - 1 h 30 min).
# From its first frame every desk tablet is registered and tracked CONTINUOUSLY until the assignment ends (exam start
# + 15 min); a registered tablet that leaves its desk - whoever takes it - is TABLET_MISSING. The logic is the tracker
# of tablet_detection/tablet_monitor.py (TabletTracker, alert_mode v1), unchanged:
#   * a tablet seen at one spot for slot_dwell_s (60 s) is a registered desk tablet (D01, D02, ... in the order found);
#   * it stays "present" while the detector finds it there, a weaker detection sits exactly on it, the desk patch still
#     matches its appearance, or it is in use next to its desk;
#   * TABLET_MISSING when it has not been present for missing_after_s (120 s) AND nobody has been at the seat for
#     person_grace_s (60 s) - a candidate holding or covering it at the seat is not an alert; latched until it is seen
#     on the desk again (TABLET_RETURNED, logged), then a new removal is a new alert.
# Added here: new desk tablets are accepted only during the first TABLET_REG_OPEN_MIN (90) minutes (= until the exam
# starts); desks on the frame border, on the camera's on-screen text or in a pile of tablets never alert (the tracker's
# own exclusion rules); black-and-white night-mode frames are skipped and nothing is timed across them.
TABLET_MODE = os.environ.get("TABLET_MODE", "track").strip().lower()
TRACK_STEP_S = float(os.environ.get("TABLET_TRACK_STEP_S", "1"))
REG_OPEN_S = float(os.environ.get("TABLET_REG_OPEN_MIN", "90")) * 60
REGISTRY_AFTER_S = float(os.environ.get("TABLET_REGISTRY_AFTER_MIN", "5")) * 60
NIGHT_SAT = float(os.environ.get("TABLET_NIGHT_SAT", "12"))
try:
    TRACK_OVERRIDES = json.loads(os.environ.get("TABLET_TRACK_PARAMS", "") or "{}")
except ValueError as e:
    TRACK_OVERRIDES = {}
    logger.error(f"[tablet] TABLET_TRACK_PARAMS is not JSON, ignored: {e}")


DUP_INSIDE = float(os.environ.get("TABLET_DUP_INSIDE", "0.5"))


def _contained(a, b):
    """share of the smaller of two boxes that lies inside the other"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def _tm():
    import tablet_monitor          # torch / transformers: imported only where the model runs
    return tablet_monitor


def _track_cfg():
    cfg = dict(_tm().CFG)
    # tmpl_inner: a bare desk no longer counts as the tablet; slot_freeze: a registered desk's spot / look stay fixed
    cfg.update(alert_mode="v1", tmpl_inner=True, slot_freeze=True)
    cfg.update(TRACK_OVERRIDES)
    return cfg


def _init_track(state, t, key, session):
    st = state.get("tablet")
    if st is not None and st.get("session") == session and st.get("mode") == "track":
        return st
    TM = _tm()
    st = state["tablet"] = dict(session=session, key=key, mode="track", t0=t, trk=TM.TabletTracker(_track_cfg()),
                                desk={}, n_desk=0, closed=False, night=False, reg_dirty=False, reg_written=None,
                                min_gray=None, n_day=0, alerts=0, regfile=os.path.join(REGISTRY_DIR, _safe(key) + "_registry.json"))
    _restore_track(st, t)
    return st


def _restore_track(st, t):
    """Restart within the same shift and day: the desk tablets registered before the restart are tracked again."""
    f = st["regfile"]
    try:
        if not os.path.exists(f):
            return
        r = json.load(open(f))
        same_day = (datetime.datetime.fromtimestamp(float(r.get("ready_at", 0)), TZ).date()
                    == datetime.datetime.fromtimestamp(t, TZ).date())
        if r.get("session") != st["session"] or not same_day or r.get("mode") != "track":
            return
        TM, trk = _tm(), st["trk"]
        for x in r.get("tablets", []):
            tr = TM.Track(dict(box=x["box"], prob=1.0, score=1.0), t, trk.cfg["confirm_window"])
            tr.id, TM.Track._next = TM.Track._next, TM.Track._next + 1
            tr.confirmed = tr.slot = True
            tr.slot_since, tr.state, tr.dwell = t, "visible", trk.cfg["slot_dwell_s"]
            tr.home, tr.box = list(x["box"]), list(x["box"])
            tr.tmpl = None if x.get("tmpl") is None else np.array(x["tmpl"], np.float32)
            tr.tmpl_in = None if x.get("tmpl_in") is None else np.array(x["tmpl_in"], np.float32)
            tr.mean_in = x.get("mean_in")
            trk.tracks.append(tr)
            st["desk"][tr.id] = x["desk"]
        st["n_desk"] = len(st["desk"])
        st["t0"] = float(r.get("t0", t))
        st["reg_written"] = float(r.get("ready_at", t))
        logger.info(f"[tablet] {st['key']}: restart - tracking the {st['n_desk']} desk tablets registered earlier")
    except Exception as e:
        logger.warning(f"[tablet] {st['key']}: cannot re-use {f}: {e}")


def _write_track_registry(st, t, frame):
    """The registry phone_tablet_det.py reads: every registered desk tablet with its box and appearance."""
    trk = st["trk"]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out = []
    for tr in trk.slots():
        g = gray
        if tr.seen_crop is not None and tr.seen_crop[1] is not None and tr.seen_crop[1].shape == frame.shape:
            g = cv2.cvtColor(tr.seen_crop[1], cv2.COLOR_BGR2GRAY)
        tin, mean_in = (tr.tmpl_in, tr.mean_in) if getattr(tr, "tmpl_in", None) is not None else TA._inner(g, tr.home)
        out.append(dict(desk=st["desk"].get(tr.id, f"S{tr.id}"), box=[round(v, 1) for v in tr.home],
                        tmpl=None if tr.tmpl is None else tr.tmpl.tolist(),
                        tmpl_in=None if tin is None else tin.tolist(), mean_in=round(mean_in, 1)))
    out.sort(key=lambda x: x["desk"])
    rt = st.get("report_to") or {}
    reg = dict(camera=f"{rt.get('device_id') or 'hls'}_{rt.get('camera_no')}", key=st["key"], session=st["session"],
               mode="track", window=[TA.hms(_local(st["t0"])), TA.hms(_local(t))], t0=st["t0"], ready_at=t,
               frame_hw=list(gray.shape), tablets=out, rejected=[])
    try:
        os.makedirs(REGISTRY_DIR, exist_ok=True)
        tmp = st["regfile"] + ".tmp"
        with open(tmp, "w") as f:
            json.dump(reg, f, indent=1)
        os.replace(tmp, st["regfile"])
        im = frame.copy()
        for x in out:
            b = [int(v) for v in x["box"]]
            cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), (0, 220, 0), 1)
            cv2.putText(im, x["desk"], (b[0], max(9, b[1] - 2)), 0, 0.35, (0, 220, 0), 1, cv2.LINE_AA)
        cv2.imwrite(st["regfile"].replace("_registry.json", "_1_registered.jpg"), im)
    except Exception as e:
        logger.error(f"[tablet] {st['key']}: cannot write the registry: {e}")
    st["reg_written"], st["reg_dirty"] = t, False
    return len(out)


def _missing_sheet(label, desk, box, fr_seen, t_seen, fr_now, t_now):
    """Alert image, laid out like the Monitor Tampering report: TWO full frames stacked - on top the desk when its
    tablet was registered / last seen there (green box), below the same desk now with the tablet missing (red box),
    a grey separator between them (3 Dec 2026: was 4 tiles - two small frames + two zoomed crops)."""
    w = fr_now.shape[1]
    th = max(2, w // 400)
    fs = max(0.6, w / 1600)
    rows = []
    for fr, col, lab in ((fr_seen, (0, 200, 0), f"REGISTERED  tablet on desk {desk}  last seen {TA.hms(_local(t_seen))}"),
                         (fr_now, (0, 0, 255), f"MISSING  tablet NOT on desk {desk}  now {TA.hms(_local(t_now))}  {label}")):
        im = fr.copy()
        if im.shape[1] != w:
            im = cv2.resize(im, (w, round(im.shape[0] * w / im.shape[1])))
        cv2.rectangle(im, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), col, max(3, th + 1))
        bh = int(36 * fs / 0.6)
        bar = np.zeros((bh, w, 3), np.uint8)
        cv2.putText(bar, lab, (10, int(bh * 0.7)), 0, fs, col, th, cv2.LINE_AA)
        rows.append(np.vstack([bar, im]))
    sep = np.full((6, w, 3), 128, np.uint8)
    return np.vstack([rows[0], sep, rows[1]])


def _evaluate_track(result, frame, state, t, camera_id, session):
    key = _camera_key(state, camera_id)
    st = _init_track(state, t, key, session or "nosession")
    st["report_to"] = state.get("report_to")
    label = _label(state, key)
    trk = st["trk"]
    _set_due(key, t + TRACK_STEP_S)

    # black-and-white (night-mode / IR) frames: the detector is untested there - skip them, and time nothing across
    sat = float(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1].mean())
    night = sat < (NIGHT_SAT + 6 if st["night"] else NIGHT_SAT)
    if night:
        if not st["night"]:
            logger.warning(f"[tablet] {label}: camera in night (black-and-white) mode - tracking paused")
        st["night"] = True
        return []
    if st["night"]:
        st["night"] = False
        for tr in trk.slots():               # a fresh start for every desk: nothing was observed meanwhile
            tr.last = tr.last_person = t; tr.misses = 0
        logger.info(f"[tablet] {label}: camera back in colour - tracking resumed")

    if not st["closed"] and t - st["t0"] >= REG_OPEN_S:   # exam started: no new desk tablets from now on
        st["closed"] = True
        trk.cfg["slot_dwell_s"] = float("inf")
        logger.info(f"[tablet] {label}: registration closed - {len(trk.slots())} desk tablets tracked")

    trk.update(result.get("dets") or [], t, frame=frame, persons=result.get("persons") or [])
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)          # for the on-screen-text exclusion (_excluded)
    trk.min_gray = gray.copy() if getattr(trk, "min_gray", None) is None or trk.min_gray.shape != gray.shape \
        else np.minimum(trk.min_gray, gray)
    trk.n_day = getattr(trk, "n_day", 0) + 1

    alerts = []
    for e, tr in trk.new_events:
        kind = e["event"]
        if tr is None:
            continue
        if kind == "SLOT_ESTABLISHED":
            dup = next((o for o in trk.slots() if o is not tr and _contained(tr.home, o.home) >= DUP_INSIDE), None)
            if dup is not None:                    # the same tablet registered a second time (its box shifted a little)
                trk.tracks = [x for x in trk.tracks if x is not tr]
                logger.info(f"[tablet] {label}: {[round(v) for v in tr.home]} is desk tablet "
                            f"{st['desk'].get(dup.id)} again - not registered twice")
                continue
            st["n_desk"] += 1
            st["desk"][tr.id] = f"D{st['n_desk']:02d}"
            st["reg_dirty"] = True
            logger.info(f"[tablet] {label}: desk tablet {st['desk'][tr.id]} registered at "
                        f"{[round(v) for v in tr.home]}")
        elif kind == "TABLET_MISSING":
            desk = st["desk"].get(tr.id, f"S{tr.id}")
            why = trk._excluded(tr)
            if why:
                logger.info(f"[tablet] {label}: {desk} not on its desk, but its spot is excluded ({why}) - no alert")
                continue
            seen = tr.seen_crop
            if seen is None or seen[1] is None or seen[1].shape != frame.shape:
                logger.warning(f"[tablet] {label}: {desk} MISSING but no earlier picture of it - no alert image")
                continue
            st["alerts"] += 1
            logger.warning(f"[tablet] {label}: TABLET_MISSING {desk} (last seen on the desk {TA.hms(_local(tr.last))})")
            alerts.append((_missing_sheet(label, desk, tr.home, seen[1], seen[0], frame, t), "tablet_missing"))
        elif kind == "TABLET_RETURNED":
            logger.info(f"[tablet] {label}: {st['desk'].get(tr.id, tr.id)} back on its desk")
    trk.new_events = []

    if (st["reg_dirty"] or st["reg_written"] is None) and t - st["t0"] >= REGISTRY_AFTER_S:
        n = _write_track_registry(st, t, frame)
        logger.info(f"[tablet] {label}: registry written ({n} desk tablets)")
    return alerts


def _flush_track(state, now):
    st = state.get("tablet")
    if now is None and st and st.get("mode") == "track":
        sl = st["trk"].slots()
        logger.info(f"[tablet] {_label(state, st['key'])}: stopped - {len(sl)} desk tablets, "
                    f"{sum(tr.state == 'missing' for tr in sl)} missing now, {st['alerts']} alerts raised")
    return []


# ------------------------------------------------------------------------------------------------ entry points
def evaluate(result, frame, state, t, camera_id, cooldown_s, session):
    """One frame of one camera with the tablet model's output (dict dets / persons). Returns alerts to report."""
    if result is None or frame is None:
        return []
    if TABLET_MODE == "audit":
        return _evaluate_audit(result, frame, state, t, camera_id, cooldown_s, session)
    return _evaluate_track(result, frame, state, t, camera_id, session)


def flush(state, now):
    if TABLET_MODE == "audit":
        return _flush_audit(state, now)
    return _flush_track(state, now)
