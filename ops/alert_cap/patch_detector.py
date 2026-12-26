"""Add the alert-cap check to a copy of unified_detector.py: patch_detector.py <in> <out>.
Main and the workers hold slightly different versions, so each one's own file is patched, never replaced by main's."""
import ast
import sys

IMP = "from detection_models import BACKENDS\n"
IMP_NEW = IMP + '''try:
    from alert_cap import keep_alert          # 23 Dec 2026: per-exam % of alerts to keep (alert_caps.json)
except Exception:                             # never stop detection because of the cap
    def keep_alert(*_):
        return True
'''
BODY = '''    Matches the convention used by the per-script workers."""
    ts = time.strftime("%Y%m%d_%H%M%S")'''
BODY_NEW = '''    Matches the convention used by the per-script workers."""
    if not keep_alert(exam_id, shift_id, script_name):
        return
    ts = time.strftime("%Y%m%d_%H%M%S")'''


def patch(source):
    for old, new in ((IMP, IMP_NEW), (BODY, BODY_NEW)):
        if source.count(old) != 1:
            raise ValueError(f"expected exactly one place for: {old.splitlines()[0]!r}, found {source.count(old)}")
        source = source.replace(old, new)
    ast.parse(source)
    return source


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8", newline="") as f:
        out = patch(f.read())
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
        f.write(out)
