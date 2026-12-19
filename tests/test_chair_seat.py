"""Seat analytics - Frequent Chair Exit (chair_seat) and Missing Candidate (missing_candidate), one seat tracker
(chair_seat_det.py + missing_candidate_det.py + chair_seat/): rule tests with made-up detections, no models, no video.

The scenarios are the Chair-Analytics prototype's own tests (seat_occupancy/test_engine.py, test_lines.py), run here
through the worker's code: the seat scenarios go through chair_seat_det.evaluate exactly as unified_detector calls it
(a frame only when wants() asks for one), so calibration, sampling, gap handling and alert pictures are covered.
"""
import os
import sys
import tempfile

import numpy as np
import pytest

DET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "detection")
sys.path.insert(0, DET)

os.environ.setdefault("CHAIR_SEAT_CONFIG_DIR", tempfile.mkdtemp())

import chair_seat_det as M  # noqa: E402
import missing_candidate_det as MC  # noqa: E402
from chair_seat import chair_lines as L  # noqa: E402
from chair_seat.seat_engine import match  # noqa: E402
from chair_seat.seat_presence import near  # noqa: E402

A, B = [100, 100, 200, 250], [210, 100, 310, 250]
FRAME = np.full((400, 500, 3), 40, np.uint8)
T0 = 1_800_000_000.0


class Models:
    def __init__(self, persons=None, chairs=None):
        self._p, self._c = persons or (lambda t: []), chairs or (lambda t: [])
        self.t = None

    def persons(self, frame):
        return self._p(self.t)

    def chairs(self, frame):
        return self._c(self.t)


ENTRY = {"chair_seat": M.evaluate, "missing_candidate": MC.evaluate}


def run(sitting_at, until, persons=None, unsure_at=None, gaps=(), key="9001", chairs=None, rows=None,
        kinds=("chair_seat",), cooldown=0):
    """Drive one camera through evaluate() of each analytic in kinds, in that order on every frame, as
    unified_detector does. sitting_at(t) -> sitting boxes at t seconds after the start.
    gaps: [(from, to)] seconds with no frames at all. Returns (alerts, tracker)."""
    models, alerts = Models(persons, chairs), []
    states = {k: {"report_to": dict(device_id="dev", camera_no=key, exam_id="1", shift_id="1", source_type="RTSP")}
              for k in kinds}
    M._trackers.pop((f"dev_{key}", "exam1_shift1"), None)
    if rows is not None:
        os.makedirs(M.ROWS_DIR, exist_ok=True)
        import json
        with open(os.path.join(M.ROWS_DIR, f"dev_{key}.json"), "w") as f:
            json.dump({"rows": rows}, f)
    M._due.pop(f"dev_{key}", None)
    t = 0.0
    while t <= until:
        if not any(a <= t < b for a, b in gaps) and M.wants(f"dev_{key}", T0 + t):
            models.t = t
            res = dict(frame=FRAME, sitting=sitting_at(t), unsure=(unsure_at(t) if unsure_at else []),
                       models=models, damaged=False)
            for k in kinds:
                alerts += ENTRY[k](res, FRAME, states[k], T0 + t, f"dev_{key}", cooldown, "exam1_shift1")
        t += 1.0
    return alerts, states[kinds[0]]["chair_seat"]


CAL = M.CALIB_S + 5                     # first second after calibration


def seq(*parts):
    """parts: (seconds, boxes) after calibration; the seat is occupied during calibration."""
    def at(t):
        if t < CAL:
            return [A]
        t -= CAL
        for secs, boxes in parts:
            if t < secs:
                return boxes
            t -= secs
        return parts[-1][1]
    return at, CAL + sum(s for s, _ in parts)


def exits(alerts):
    """The departures (exit count 1); the repeat counts while the seat stays empty are counts(...)."""
    return [a for a in alerts if a[1] == "seat_exit" and a[2]["violation_count"] == 1]


def counts(alerts):
    return [a[2]["violation_count"] for a in alerts if a[1] == "seat_exit"]


def missing(alerts):
    return [a for a in alerts if a[1] == "missing_candidate"]


SIT, GONE = [A], []


@pytest.mark.parametrize("name,parts,want", [
    ("stays seated", [(120, SIT)], 0),
    ("short detector drop-outs", [(30, SIT), (8, GONE), (20, SIT), (15, GONE), (20, SIT)], 0),
    ("one departure, counted once", [(30, SIT), (120, GONE)], 1),
    ("return does not add", [(30, SIT), (40, GONE), (30, SIT)], 1),
    ("three departures", [(30, SIT)] + [(40, GONE), (30, SIT)] * 3, 3),
    ("flicker while empty is not a return", [(30, SIT), (40, GONE), (2, SIT), (40, GONE)], 1),
    ("sitter elsewhere does not fill the seat", [(30, SIT), (40, [[350, 100, 450, 250]])], 1),
])
def test_seat_rules(name, parts, want):
    at, until = seq(*parts)
    alerts, st = run(at, until, key=name.replace(" ", "")[:20])
    assert len(st["seats"]) == 1, "the seat is found by calibration"
    assert len(exits(alerts)) == want, name


def test_unsure_box_keeps_the_seat():
    at, until = seq((30, SIT), (60, GONE))
    alerts, _ = run(at, until, unsure_at=lambda t: [A] if t >= CAL + 30 else [], key="unsure")
    assert exits(alerts) == []


def test_lost_video_is_not_an_empty_seat():
    at, until = seq((30, SIT), (10, GONE), (120, GONE), (10, GONE), (20, SIT))
    alerts, st = run(at, until, gaps=[(CAL + 40, CAL + 160)], key="gap")
    assert exits(alerts) == [] and st["gaps"] >= 1


def test_someone_still_at_the_seat_holds_the_exit():
    at, until = seq((30, SIT), (90, GONE))
    alerts, st = run(at, until, persons=lambda t: [A], key="held")
    assert exits(alerts) == [] and st["held"] == 1


def test_person_walks_away_later_exit_is_delayed_not_lost():
    at, until = seq((30, SIT), (120, GONE))
    alerts, st = run(at, until, persons=lambda t: [A] if t < CAL + 60 else [], key="later")
    assert len(exits(alerts)) == 1 and st["held"] == 1


def test_seat_exit_alert_picture_and_event():
    at, until = seq((30, SIT), (60, GONE))
    alerts, _ = run(at, until, key="pic")
    img, kind, extra = alerts[0]
    assert kind == "seat_exit" and extra["issue"] == "seat_exit" and extra["violation_count"] == 1
    assert len(extra["violation_chain"]) == 12
    assert img.ndim == 3 and img.shape[1] == 1920 and img.shape[0] > 700


def test_no_seat_no_alert_and_sampling():
    alerts, st = run(lambda t: [], 400, key="empty")
    assert alerts == [] and st["seats"] == []
    # calibration every 5 s, then one frame every SAMPLE_S
    assert st["frames"] == pytest.approx((400 - CAL) / M.SAMPLE_S, abs=3)


def test_session_change_recalibrates():
    state = {"report_to": dict(device_id="dev", camera_no="7", exam_id="1", shift_id="1")}
    res = dict(frame=FRAME, sitting=[A], unsure=[], models=Models(), damaged=False)
    M.evaluate(res, FRAME, state, T0, "dev_7", 0, "exam1_shift1")
    first = state["chair_seat"]
    M.evaluate(res, FRAME, state, T0 + 1, "dev_7", 0, "exam1_shift2")
    assert state["chair_seat"] is not first and state["chair_seat"]["phase"] == "calibrate"


def test_damaged_frame_is_skipped():
    state = {"report_to": dict(device_id="dev", camera_no="8", exam_id="1", shift_id="1")}
    assert M.evaluate(dict(damaged=True), FRAME, state, T0, "dev_8", 0, "s") == []
    assert state["chair_seat"]["frames"] == 0 and state["chair_seat"]["cal_boxes"] == []


def test_one_detection_fills_one_seat_and_presence_filters():
    assert len(match([A, B], [[150, 100, 260, 250]])) == 1
    assert near(A, [[400, 100, 500, 250]]) == [] and near(A, [B], taken=[B]) == []


# ---- chair rolled out (SlotWatch), the prototype's test_lines.py -------------------------------------------------
ROWS = [{"name": "A", "p1": [0, 600], "p2": [1000, 600], "behind": "down"}]


def chair(top, x=500, bottom=None):
    return [x - 50, top, x + 50, bottom or top + 160]


BASE = [chair(400, x=300), chair(400, x=500), chair(400, x=700)]


def roll(top, x=500):
    return [chair(400, x=300), chair(top, x=x), chair(400, x=700)]


def slot_play(steps, seated=True):
    w, out, t = L.SlotWatch(), 0, 0.0
    for _ in range(40):
        out += len(w.update(t, BASE, BASE if seated else [], ROWS, 1000))
        t += 5.0
    for seconds, chairs in steps:
        for _ in range(int(seconds / 5)):
            out += len(w.update(t, chairs, chairs if seated else [], ROWS, 1000))
            t += 5.0
    return out


@pytest.mark.parametrize("name,steps,seated,want", [
    ("all at the desk", [(300, BASE)], True, 0),
    ("rolled out and stays", [(120, roll(480))], True, 1),
    ("small shift", [(200, roll(430))], True, 0),
    ("rolls back and forth", [(15, roll(480)), (15, BASE)] * 6, True, 0),
    ("empty chair rolled out", [(120, roll(480))], False, 0),
    ("half-hidden chair", [(120, [chair(400, x=300), [450, 480, 550, 520], chair(400, x=700)])], True, 0),
    ("neighbour chair still in the slot",
     [(120, [chair(400, x=300), chair(480, x=500), chair(400, x=520), chair(400, x=700)])], True, 0),
    ("out, back, out again", [(60, roll(480)), (60, BASE), (60, roll(480))], True, 2),
    ("pushed towards the desk", [(120, roll(320))], True, 0),
])
def test_slot_rules(name, steps, seated, want):
    assert slot_play(steps, seated) == want, name


def test_chair_check_through_the_module(monkeypatch):
    """Row lines for the camera switch the chair check on; a seated chair rolled out raises one chair_moved alert."""
    monkeypatch.setattr(M, "CHAIR_ON", True)
    frame_chairs = lambda t: BASE if t < 300 else roll(480)            # noqa: E731
    big = np.full((1000, 1000, 3), 40, np.uint8)
    global FRAME
    keep, FRAME = FRAME, big
    try:
        alerts, st = run(lambda t: frame_chairs(t), 420, key="chairs", chairs=frame_chairs, rows=ROWS)
    finally:
        FRAME = keep
    moved = [a for a in alerts if a[1] == "chair_moved"]
    assert st["watch"] is not None and len(moved) == 1 and moved[0][2] == {"issue": "chair_moved"}


def test_no_row_lines_no_chair_check():
    _, st = run(lambda t: [A], 30, key="norows")
    assert st["watch"] is None


# ---- wiring ------------------------------------------------------------------------------------------------------
def test_registered_everywhere():
    import unified_detector as U
    assert U.model_for("chair_seat") == "chair_seat"
    assert "chair_seat" in U.EVALUATORS and hasattr(U.EVALUATORS["chair_seat"], "flush")
    assert U.STATEFUL_SPEC["chair_seat"] == ("chair_seat_det", "chair_seat_detection")
    assert U.COOLDOWNS["chair_seat"] == 120
    from detection_models import BACKENDS, ChairSeatBackend
    assert isinstance(BACKENDS["chair_seat"], ChairSeatBackend)
    from pipeline import master_pipeline as P
    assert "chair_seat" in P.UNIFIED_SCRIPTS and "chair_seat" in P.CONTINUOUS_SCRIPTS
    assert P._session_group("chair_seat") == "chair_seat" and "chair_seat" in P._SESSION_GROUPS
    assert P._session_interval("chair_seat", 5) == P.CHAIR_SEAT_STEP_S
    # existing analytics keep their groups
    assert [P._session_group(s) for s in ("tablet", "phone", "monitor_tamper", "crowd", "proximity_cubicle")] == \
        ["tablet", "phone", "monitor", "person", "cubicle"]


def test_two_frames_of_one_camera_in_one_batch_keep_the_sample_spacing():
    """unified_detector asks wants() for a whole batch first: a second frame 1 s later must not be a seat sample."""
    state = {"report_to": dict(device_id="dev", camera_no="11", exam_id="1", shift_id="1")}
    res = dict(frame=FRAME, sitting=[A], unsure=[], models=Models(), damaged=False)
    t = 0.0
    while t <= CAL:
        M.evaluate(res, FRAME, state, T0 + t, "dev_11", 0, "s")
        t += 5.0
    st = state["chair_seat"]
    assert st["phase"] == "monitor"
    n = st["frames"]
    M.evaluate(res, FRAME, state, T0 + t, "dev_11", 0, "s")
    M.evaluate(res, FRAME, state, T0 + t + 1, "dev_11", 0, "s")
    assert st["frames"] == n + 1


def test_row_lines_found_by_channel_code(monkeypatch):
    """HLS: the packet's device id is the camera row id; row files are named by the channel code."""
    monkeypatch.setattr(M, "CHAIR_ON", True)
    import json
    os.makedirs(M.ROWS_DIR, exist_ok=True)
    with open(os.path.join(M.ROWS_DIR, "555001.json"), "w") as f:
        json.dump({"rows": ROWS}, f)
    assert M._rows_for("8812_555001", "555001") == ROWS
    assert M._rows_for("8812_555002", "555002") is None


def test_hls_jobs_with_chair_seat_hold_their_cameras_open():
    from pipeline import master_pipeline as P
    assert P._hls_hold_open([{"enabled_scripts": ["phone"]}, {"enabled_scripts": ["chair_seat", "phone"]}])
    assert not P._hls_hold_open([{"enabled_scripts": ["phone", "tablet"]}])   # other jobs: unchanged


def test_scheduler_force_persistent(monkeypatch):
    import threading
    from workers import hls_scheduler as H
    monkeypatch.setattr(H, "HLS_RR_POOL_SIZE", 2)
    seen, stop = [], threading.Event()

    def cam(cfg, stop_event, *a, **kw):
        seen.append(("state" in kw, cfg["id"]))     # persistent calls never get a round-robin state
        stop.set()

    H.run_hls_cameras([{"id": i} for i in range(5)], stop, cam, force_persistent=True)
    assert seen and all(not has_state for has_state, _ in seen)


def test_row_lines_scaled_to_the_frame(monkeypatch):
    import json
    monkeypatch.setattr(M, "CHAIR_ON", True)
    os.makedirs(M.ROWS_DIR, exist_ok=True)
    with open(os.path.join(M.ROWS_DIR, "555003.json"), "w") as f:
        json.dump({"width": 640, "height": 480, "rows": [{"name": "A", "points": [[100, 200], [300, 240]],
                                                          "behind": "down"}]}, f)
    rows = M._rows_for("x_555003", "555003", (720, 1280, 3))
    assert rows[0]["points"] == [[310.0, 300.0], [610.0, 360.0]]          # 640x480 fitted in 1280x720: x1.5, +160 px
    same_aspect = M._rows_for("x_555003", "555003", (960, 1280, 3))[0]["points"]
    assert same_aspect == [[200.0, 400.0], [600.0, 480.0]]
    assert M._rows_for("x_555003", "555003", (480, 640, 3))[0]["points"] == [[100, 200], [300, 240]]


def test_hls_pipe_capture_has_grab_and_retrieve():
    """master_pipeline._hls_unified_persistent calls grab()/retrieve() on whatever open_hls_stream returns."""
    import sys
    sys.path.insert(0, os.path.join(DET, "tcs"))
    import tcs_hls_utils as T
    cap = T.HLSPipeCapture.__new__(T.HLSPipeCapture)
    frames = iter([(True, FRAME), (False, None)])
    cap.read = lambda: next(frames)
    assert cap.grab() is True
    ok, f = cap.retrieve()
    assert ok and f is FRAME and cap.retrieve() == (False, None)
    assert cap.grab() is False


# ---- Frequent Chair Exit count, Missing Candidate timer (19 Dec 2026) --------------------------------------------
def test_chair_check_is_off_by_default():
    assert not M.CHAIR_ON and M._rows_for("x_555001", "555001") is None


def test_exit_count_goes_up_at_the_frequency_while_the_seat_stays_empty():
    at, until = seq((30, SIT), (100, GONE))
    alerts, st = run(at, until, key="count", cooldown=30)      # the assignment's Frequency: 30 s
    assert counts(alerts) == [1, 2, 3]                          # first detection ~20 s after leaving, then every 30 s
    assert len({a[2]["violation_chain"] for a in alerts}) == 1  # one absence, one chain
    assert missing(alerts) == []                                # Missing Candidate not assigned: nothing drawn for it


def test_exit_count_resets_when_the_candidate_comes_back():
    at, until = seq((30, SIT), (70, GONE), (30, SIT), (70, GONE))
    alerts, _ = run(at, until, key="reset", cooldown=30)
    assert counts(alerts) == [1, 2, 1, 2]
    chains = [a[2]["violation_chain"] for a in alerts]
    assert chains[0] == chains[1] != chains[2] == chains[3]


def test_sitting_back_down_stops_the_count_before_the_return_is_confirmed():
    """A seated candidate seen again (return not yet confirmed, CONFIRM_RETURN_S) gets no further count."""
    at, until = seq((30, SIT), (49, GONE), (4, SIT), (30, SIT))
    alerts, _ = run(at, until, key="sitting", cooldown=30)
    assert counts(alerts) == [1]


@pytest.mark.parametrize("name,parts,want", [
    ("away 5 min 30 s", [(30, SIT), (330, GONE)], 1),
    ("away 4 min", [(30, SIT), (240, GONE)], 0),
    ("away 12 min: one alert", [(30, SIT), (720, GONE)], 1),
    ("back before 5 min resets the timer", [(30, SIT), (240, GONE), (30, SIT), (240, GONE)], 0),
    ("back, then away 5 min again", [(30, SIT), (330, GONE), (30, SIT), (330, GONE)], 2),
])
def test_missing_candidate_timer(name, parts, want):
    at, until = seq(*parts)
    alerts, _ = run(at, until, key="m" + name.replace(" ", "")[:18], kinds=("missing_candidate",))
    assert len(missing(alerts)) == want, name
    assert [a for a in alerts if a[1] != "missing_candidate"] == []      # only its own alerts
    for img, _, extra in missing(alerts):
        assert extra == {"issue": "missing_candidate"} and img.ndim == 3 and img.shape[1] == 1920


def test_missing_timer_starts_at_the_first_detection():
    """First detection ~20 s after the candidate left: the alert comes 300 s after it, ~320 s after leaving."""
    at, until = seq((30, SIT), (312, GONE))
    alerts, _ = run(at, until, key="mfrom1", kinds=("chair_seat", "missing_candidate"))
    assert missing(alerts) == [] and len(exits(alerts)) == 1
    at, until = seq((30, SIT), (325, GONE))
    alerts, _ = run(at, until, key="mfrom2", kinds=("chair_seat", "missing_candidate"))
    kinds = [a[1] for a in alerts]
    assert kinds.count("missing_candidate") == 1 and kinds.index("missing_candidate") > kinds.index("seat_exit")


def test_without_a_frequency_the_count_comes_every_120_s():
    at, until = seq((30, SIT), (300, GONE))
    alerts, st = run(at, until, key="dflt")                     # no Frequency on the assignment (0 / None)
    assert counts(alerts) == [1, 2, 3] and st["repeat_s"] == 120   # ~20 s, ~140 s, ~260 s after leaving
    alerts, st = run(at, until, key="freq300", cooldown=300)
    assert counts(alerts) == [1] and st["repeat_s"] == 300


def test_both_analytics_share_one_tracker():
    at, until = seq((30, SIT), (330, GONE))
    one, st1 = run(at, until, key="solo")
    both, st2 = run(at, until, key="both", kinds=("chair_seat", "missing_candidate"))
    assert st2["frames"] == st1["frames"]                       # the seat is stepped once per sample, not twice
    assert counts(both) == counts(one) == [1, 2, 3]
    assert len(missing(both)) == 1


def test_lost_video_during_an_absence_waits_before_timing_out():
    """After a hole in the video nothing is raised until the seat has been seen empty again for CONFIRM_EMPTY_S;
    a candidate who came back during the hole is seen sitting and the absence ends."""
    at, until = seq((30, SIT), (60, GONE), (400, GONE), (6, GONE), (40, SIT))   # first frames after the hole miss her
    alerts, st = run(at, until, gaps=[(CAL + 90, CAL + 490)], key="mgap1", kinds=("chair_seat", "missing_candidate"),
                     cooldown=30)
    assert missing(alerts) == [] and counts(alerts) == [1, 2] and st["absent"] == {}
    at, until = seq((30, SIT), (60, GONE), (400, GONE), (40, GONE))
    alerts, _ = run(at, until, gaps=[(CAL + 90, CAL + 490)], key="mgap2", kinds=("chair_seat", "missing_candidate"))
    assert len(missing(alerts)) == 1


def test_missing_candidate_registered_everywhere():
    import unified_detector as U
    assert U.model_for("missing_candidate") == "chair_seat"
    assert U.STATEFUL_SPEC["missing_candidate"] == ("missing_candidate_det", "missing_candidate_detection")
    assert U.COOLDOWNS["missing_candidate"] == 0 and hasattr(U.EVALUATORS["missing_candidate"], "flush")
    from pipeline import master_pipeline as P
    assert "missing_candidate" in P.UNIFIED_SCRIPTS and "missing_candidate" in P.CONTINUOUS_SCRIPTS
    assert P._session_group("missing_candidate") == "chair_seat" and "missing_candidate" in P._SELF_PACED
    assert P._hls_hold_open([{"enabled_scripts": ["missing_candidate"]}])
    assert MC.wants is M.wants


def test_force_persistent_opens_every_camera_beyond_the_pool(monkeypatch):
    """Held-open cameras never give their thread back: all of them must start, not only the first pool-size ones."""
    import threading
    import time as _t
    from workers import hls_scheduler as H
    monkeypatch.setattr(H, "HLS_RR_POOL_SIZE", 2)
    started, stop = set(), threading.Event()

    def cam(cfg, stop_event, *a, **kw):
        started.add(cfg["id"])
        stop_event.wait(5)

    th = threading.Thread(target=H.run_hls_cameras, args=([{"id": i} for i in range(5)], stop, cam),
                          kwargs={"force_persistent": True}, daemon=True)
    th.start()
    deadline = _t.time() + 3
    while len(started) < 5 and _t.time() < deadline:
        _t.sleep(0.05)
    seen = set(started)                  # before releasing them: a queued camera would start once one returns
    stop.set()
    th.join(5)
    assert seen == set(range(5))
