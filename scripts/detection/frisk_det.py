"""
Frisking-area analytics (Dec 2026) on one shared YOLOE pass, from the frisk_detect.py prototype
(/root/cctv/frisk_detection, tuned on the CCE 20-Dec-2026 Shift 1 frisking cameras):

  PODIUM IDENTIFICATION (script code `podium`, folder podium_detection, podium_det.py)
    A person standing ON the frisking podium (feet on its top surface, the same person still for FRISK_PODIUM_HOLD
    looks): the podium and the person in boxes. One alert per podium per FRISK_PODIUM_COOLDOWN_S (20 s).
  HHMD IDENTIFICATION (script code `hhmd`, folder hhmd_detection, hhmd_det.py)
    A handheld metal detector in a person's hand (2 of the last 3 looks): the wand and the person in boxes.
    One alert per camera per FRISK_HHMD_COOLDOWN_S (20 s).
  Gate red light (hidden, no script code): kind "gate_alarm", only with FRISK_GATE_ALARM=1 (needs ~5 looks/s).

Model: detection_models.FriskBackend (YOLOE yoloe-11l-seg.pt + models/frisk_yoloe_pe.pt), returns one
dict(dets=[(class, box, conf)]) per frame. The rules are frisk/core.py.

Frames: wants() gives every camera one look per FRISK_STEP_S (1 s). Podium and HHMD on the same camera share the look
(same frame time -> both get it), so YOLOE runs once for both. Entry points used by unified_detector: evaluate,
flush, wants (through podium_det / hhmd_det).
"""
import os
import threading

from frisk import core as C

GATE_ALARM = os.environ.get("FRISK_GATE_ALARM", "0").strip() in ("1", "true", "yes")
STEP_S = float(os.environ.get("FRISK_STEP_S", "0.2" if GATE_ALARM else "1"))

_looks = {}                     # camera key -> captured_at of its current look
_looks_lock = threading.Lock()


def wants(key, t):
    """One look per camera every STEP_S; the second analytic asking about the same frame gets it too."""
    with _looks_lock:
        last = _looks.get(key)
        if last is not None and t == last:
            return True
        if last is None or t - last >= STEP_S * 0.9 or t < last:
            _looks[key] = t
            return True
        return False


def _state(state, session):
    if state.get("session", "") != session or "pods" not in state:
        state.clear()
        state.update(session=session, pods=C.Podiums(), wands=C.Wands(), gates=C.GateTracker(), red={},
                     last_model_t=-1e9)
    return state


def evaluate(result, frame, state, t, camera_id, cooldown_s, session, kind="podium"):
    """result: FriskBackend output for this frame (dict(dets=...)) or None. Returns [(image, event, extra)]."""
    if frame is None or not isinstance(result, dict) or "dets" not in result:
        return []
    st = _state(state, session)
    dets, persons = C.filter_dets(result["dets"], frame)
    alerts = []

    if kind == "podium":
        for pod, who in st["pods"].update([(b, sc) for cls, b, sc in dets if cls == "podium"], persons, t):
            img = C.draw(frame, [("podium", pod["box"], "podium"), ("on podium", who, "person")],
                         "PERSON ON PODIUM")
            alerts.append((img, "podium", {}))

    elif kind == "hhmd":
        wands = [d for d in dets if d[0] == "hhmd"]
        best = st["wands"].update(wands, t)
        if best is not None:
            holder = next((p for p in persons if C.overlap_frac(best[1], p) > 0.5), None)
            boxes = [(f"HHMD {best[2]:.2f}", best[1], "hhmd")] + ([("", holder, "person")] if holder else [])
            alerts.append((C.draw(frame, boxes, "HANDHELD METAL DETECTOR"), "hhmd", {}))

    elif kind == "gate_alarm" and GATE_ALARM:
        for tr in st["gates"].update([(b, sc) for cls, b, sc in dets if cls == "gate"]):
            rl = st["red"].setdefault(id(tr), C.RedLight())
            px = rl.update(*C.panel_lamps(frame, tr["box"]), tr["box"], t)
            if px:
                img = C.draw(frame, [("gate", tr["box"], "gate")], "RED ALARM LAMP ON")
                alerts.append((img, "gate_alarm", {"issue": "gate_alarm"}))
    return alerts


def flush(state, now, kind="podium"):
    return []                    # every alert is reported from evaluate()
