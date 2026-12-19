"""
Missing Candidate analytic (script code `missing_candidate`, Dec 2026): a seated candidate away from the seat for
MISSING_CANDIDATE_S (300 s, timed from the last frame they were seen in it) -> one alert, the seat in a red box
(event missing_candidate, folder missing_candidate_detection). Back before that -> the timer resets.

It runs on the same per-camera seat tracker as Frequent Chair Exit (chair_seat_det.py: calibration, posture and
person passes, the seat state); see the note there. Entry points used by unified_detector: evaluate, flush, wants.
"""
import chair_seat_det as _seat

wants = _seat.wants                      # same camera key, same frame schedule


def evaluate(result, frame, state, t, camera_id, cooldown_s, session):
    return _seat.evaluate(result, frame, state, t, camera_id, cooldown_s, session, kind="missing_candidate")


def flush(state, now):
    return _seat.flush(state, now, kind="missing_candidate")
