"""
Podium Identification (script code `podium`, Dec 2026): a person standing on the frisking podium -> one alert per
podium per 20 s, the podium and the person in boxes (folder podium_detection). Rules: frisk/core.py; the shared
YOLOE look and per-camera state: frisk_det.py. Entry points used by unified_detector: evaluate, flush, wants.
"""
import frisk_det as _frisk

wants = _frisk.wants                     # same camera key, same look schedule as hhmd


def evaluate(result, frame, state, t, camera_id, cooldown_s, session):
    return _frisk.evaluate(result, frame, state, t, camera_id, cooldown_s, session, kind="podium")


def flush(state, now):
    return _frisk.flush(state, now, kind="podium")
