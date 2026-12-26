"""Frisking analytics - Podium Identification (podium) and HHMD Identification (hhmd), one YOLOE look
(frisk_det.py + podium_det.py + hhmd_det.py + frisk/core.py): rule tests with made-up detections, no model, no video.
Each scenario goes through podium_det / hhmd_det.evaluate exactly as unified_detector calls it, with the
FriskBackend result shape dict(dets=[(class, box, conf)])."""
import os
import sys

import numpy as np

DET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "detection")
sys.path.insert(0, DET)

import frisk_det as F  # noqa: E402
import hhmd_det  # noqa: E402
import podium_det  # noqa: E402

FRAME = np.full((720, 1280, 3), 40, np.uint8)
PERSON = [600, 200, 700, 600]
PODIUM = [590, 540, 710, 620]          # low box under the person's feet
WAND = [640, 380, 660, 440]            # small box in the person's hand region
T0 = 1_800_000_000.0


def res(*dets):
    return {"dets": list(dets)}


def run(mod, frames, state=None, step=1.0):
    state = {} if state is None else state
    out = []
    for k, r in enumerate(frames):
        for img, event, extra in mod.evaluate(r, FRAME, state, T0 + k * step, "cam", 0, "s1"):
            out.append((k, event, img.shape))
    return out


# ── podium ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_podium_person_standing_on_it():
    look = res(("podium", PODIUM, 0.6), ("person", PERSON, 0.9))
    out = run(podium_det, [look] * 6)
    # podium trusted after 3 sightings, then the same person on it for 3 looks -> look 5; then the 20 s cooldown
    assert out == [(4, "podium", FRAME.shape)]


def test_podium_cooldown_then_again():
    look = res(("podium", PODIUM, 0.6), ("person", PERSON, 0.9))
    out = run(podium_det, [look] * 26)
    assert [k for k, *_ in out] == [4, 24]


def test_podium_without_person_or_person_beside_it():
    alone = res(("podium", PODIUM, 0.6))
    beside = res(("podium", PODIUM, 0.6), ("person", [760, 200, 860, 600], 0.9))
    assert run(podium_det, [alone] * 10) == []
    assert run(podium_det, [beside] * 10) == []


def test_podium_walker_passing_is_not_reported():
    frames = [res(("podium", PODIUM, 0.6), ("person", [600 + 150 * k, 200, 700 + 150 * k, 600], 0.9))
              for k in range(8)]
    assert run(podium_det, frames) == []


def test_podium_chair_sized_box_is_not_a_podium():
    tall = [590, 400, 710, 620]        # as tall as half the person: a chair / table
    assert run(podium_det, [res(("podium", tall, 0.6), ("person", PERSON, 0.9))] * 10) == []


# ── hhmd ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_hhmd_in_hand_two_of_three_looks():
    look = res(("hhmd", WAND, 0.5), ("person", PERSON, 0.9))
    out = run(hhmd_det, [look, look, look])
    assert out == [(1, "hhmd", FRAME.shape)]


def test_hhmd_single_look_is_not_enough():
    look = res(("hhmd", WAND, 0.5), ("person", PERSON, 0.9))
    empty = res(("person", PERSON, 0.9))
    assert run(hhmd_det, [look, empty, empty, look, empty, empty]) == []


def test_hhmd_not_in_a_hand():
    pole = res(("hhmd", [300, 300, 320, 360], 0.5), ("person", PERSON, 0.9))       # no person around it
    assert run(hhmd_det, [pole] * 4) == []


def test_hhmd_unsure_box_needs_yellow():
    look = res(("hhmd", WAND, 0.2), ("person", PERSON, 0.9))
    assert run(hhmd_det, [look] * 3) == []
    global FRAME
    saved = FRAME
    try:
        FRAME = saved.copy()
        FRAME[400:420, 645:655] = (0, 220, 240)                                    # yellow (BGR) on the wand
        assert [k for k, *_ in run(hhmd_det, [look] * 3)] == [1]
    finally:
        FRAME = saved


# ── shared look / hidden gate check ────────────────────────────────────────────────────────────────────────────────
def test_wants_one_look_per_second_shared_by_both_scripts():
    key = "shared_cam"
    assert podium_det.wants(key, T0)
    assert hhmd_det.wants(key, T0)            # same frame: hhmd gets the same look
    assert not podium_det.wants(key, T0 + 0.2)
    assert not hhmd_det.wants(key, T0 + 0.2)
    assert podium_det.wants(key, T0 + 1.0)
    assert hhmd_det.wants(key, T0 + 1.0)


def test_gate_alarm_hidden_by_default():
    assert not F.GATE_ALARM
    gate = res(("gate", [500, 100, 640, 600], 0.6))
    for k in range(40):
        assert F.evaluate(gate, FRAME, {}, T0 + k, "cam", 0, "s1", kind="gate_alarm") == []


def test_bad_result_and_session_reset():
    assert podium_det.evaluate(None, FRAME, {}, T0, "cam", 0, "s1") == []
    assert podium_det.evaluate([], FRAME, {}, T0, "cam", 0, "s1") == []
    look = res(("podium", PODIUM, 0.6), ("person", PERSON, 0.9))
    st = {}
    for k in range(4):
        podium_det.evaluate(look, FRAME, st, T0 + k, "cam", 0, "s1")
    # a new session forgets the podium: no alert on the next look
    assert podium_det.evaluate(look, FRAME, st, T0 + 4, "cam", 0, "s2") == []


# ── which cameras: Entry/Exit + Outside, and only the ones named for frisking ─────────────────────────────────────
def test_frisk_camera_names():
    from utils import camera_loader as L
    for name in ("08002/FRISK/S82", "15804/RECEPTION FRISKNG AREA", "42973/FRSK Area", "08348/GIRLS FRIKSING PATHW/C75",
                 "4460/Entry_Exit_Frishking", "41622-Maingate Frisking_L2"):
        assert L.camera_name_matches("podium", name) and L.camera_name_matches("hhmd", name), name
    for name in ("Main Gate", "ENTRY EXIT", "Parking", "", None):
        assert not L.camera_name_matches("podium", name) and not L.camera_name_matches("hhmd", name), name
    assert L.camera_name_matches("intruder", "Main Gate")          # other analytics: no name filter


def test_frisk_default_camera_types_use_the_sheet_category():
    from utils import camera_loader as L
    for cat in ("Entry/Exit", "Outside"):
        assert L._camera_matches_script(cat, "podium") and L._camera_matches_script(cat, "hhmd")
    for cat in ("Inside Lab", "Server Room"):
        assert not L._camera_matches_script(cat, "podium") and not L._camera_matches_script(cat, "hhmd")


def test_session_active_applies_the_name_filter():
    sys.path.insert(0, os.path.join(DET, "pipeline"))
    from pipeline import master_pipeline as M
    conf = {"podium": {"windows": [{"start": 0, "end": 1e12, "freq": 5, "cls": None}]},
            "entry_exit": {"windows": [{"start": 0, "end": 1e12, "freq": 5, "cls": None}]}}
    assert set(M._session_active("Entry", conf, 100, camera_name="9066/ENTRY-EXIT-FRISKING/CAM11")) == {"podium", "entry_exit"}
    assert set(M._session_active("Entry", conf, 100, camera_name="Main Gate")) == {"entry_exit"}
