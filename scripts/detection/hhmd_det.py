"""
HHMD Identification (script code `hhmd`, Dec 2026): a handheld metal detector in a person's hand -> one alert per
camera per 20 s, the wand and the person in boxes (folder hhmd_detection). Rules: frisk/core.py; the shared YOLOE look
and per-camera state: frisk_det.py. Entry points used by unified_detector: evaluate, flush, wants.
"""
import frisk_det as _frisk

wants = _frisk.wants                     # same camera key, same look schedule as podium


def evaluate(result, frame, state, t, camera_id, cooldown_s, session):
    return _frisk.evaluate(result, frame, state, t, camera_id, cooldown_s, session, kind="hhmd")


def flush(state, now):
    return _frisk.flush(state, now, kind="hhmd")
