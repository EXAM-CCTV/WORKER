"""Keep only a percentage of the saved alerts of chosen analytics, per exam (23 Dec 2026).

unified_detector._save_and_report() asks keep_alert() before it saves an alert. A dropped alert
gets no image and no DB row. Settings (percent to KEEP; exams and scripts not listed keep 100%):

    alert_caps.json    {"54": {"entry_exit": 20, "crowd_five": 20}}

The file is read again every RELOAD_S seconds, so a change or `rollback.sh off` needs no restart.
Every detector process counts for itself: 20 = every 5th alert, so all workers together also keep 20%.
Any problem (no file, broken file, bad value, bug here) keeps the alert.
Deploy and rollback: script-server/ops/alert_cap/README.md
"""
import json
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
# H200 workers: <script-server>/data is a host folder that survives a container recreate, so it goes
# first. Main and B300 keep the file next to this module. The first file that exists is used.
CAPS_FILES = [os.path.join(os.path.dirname(os.path.dirname(_HERE)), "data", "alert_caps.json"),
              os.path.join(_HERE, "alert_caps.json")]
RELOAD_S = 60
LOG_EVERY_S = 300

_lock = threading.Lock()
_caps = {}           # exam id -> {script: percent}
_next_load = 0.0
_next_log = 0.0
_credit = {}         # (exam, shift, script) -> percent saved up towards the next kept alert
_counts = {}         # (exam, shift, script) -> [kept, dropped]


def load_caps():
    """Settings from the first file that exists; {} = no caps. Raises on a file that cannot be used."""
    for path in CAPS_FILES:
        try:
            with open(path) as f:
                raw = json.load(f)
        except FileNotFoundError:
            continue
        caps = {}
        for exam, scripts in raw.items():
            for script, percent in scripts.items():
                if isinstance(percent, bool) or not isinstance(percent, (int, float)) or not 0 <= percent <= 100:
                    raise ValueError(f"exam {exam} {script}: percent must be 0-100, got {percent!r}")
                caps.setdefault(str(exam), {})[script] = percent
        return caps
    return {}


def _reload():
    global _caps
    try:
        caps = load_caps()
    except Exception as e:
        caps = {}
        logger.error(f"[AlertCap] settings not usable, keeping every alert: {e}")
    if caps != _caps:
        logger.warning(f"[AlertCap] percent kept is now: {caps or 'no caps, every alert is kept'}")
        _credit.clear()
    _caps = caps


def _keep(exam_id, shift_id, script):
    global _next_load, _next_log
    with _lock:
        now = time.monotonic()
        if now >= _next_load:
            _next_load = now + RELOAD_S
            _reload()
        percent = _caps.get(str(exam_id), {}).get(script)
        if percent is None:
            return True
        key = (str(exam_id), str(shift_id), script)
        credit = _credit.get(key, 50.0) + percent
        keep = credit >= 100
        _credit[key] = credit - 100 if keep else credit
        _counts.setdefault(key, [0, 0])[0 if keep else 1] += 1
        if now >= _next_log:
            _next_log = now + LOG_EVERY_S
            logger.info("[AlertCap] kept/dropped since start: " + ", ".join(
                f"exam{e} shift{s} {name} {k}/{d}" for (e, s, name), (k, d) in sorted(_counts.items())))
        return keep


def keep_alert(exam_id, shift_id, script):
    """True = save and report this alert, False = drop it."""
    try:
        return _keep(exam_id, shift_id, script)
    except Exception as e:
        logger.error(f"[AlertCap] error, alert kept: {e}")
        return True
