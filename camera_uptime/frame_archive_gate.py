"""Exit 0 in the gap between shifts: no exam shift window and no classification run is active right now; 1 = busy; 2 = could not tell.

Used by the worker's frame-archive sync (docs/frame_archive.md) so slot frames only travel to main when no
shift, classification run or other scheduled job (±GATE_MARGIN) is active. Reads the same DB as the service.
"""
import os
import sys

from uptime import config
from uptime.db import Database

BEFORE = int(os.getenv("FRAME_SYNC_MARGIN_BEFORE_MIN", "2"))
AFTER = int(os.getenv("FRAME_SYNC_MARGIN_AFTER_MIN", "3"))

SQL = """
SELECT 1 FROM (
  SELECT COALESCE(a.custom_start_time, s.start_time) AS st, COALESCE(a.custom_end_time, s.end_time) AS en
  FROM shift_script_assignments a JOIN exam_shifts s ON s.id = a.shift_id JOIN scripts sc ON sc.id = a.script_id
  WHERE a.is_active = 1 AND a.assignment_date = CURDATE() AND a.status IN ('PENDING', 'RUNNING')
    AND sc.name LIKE '%%lassification%%'
  UNION ALL
  SELECT s.start_time AS st, s.end_time AS en FROM exam_shifts s
  WHERE s.is_active = 1 AND EXISTS (SELECT 1 FROM shift_script_assignments a
                                    WHERE a.shift_id = s.id AND a.assignment_date = CURDATE() AND a.is_active = 1)
) w
WHERE TIME(NOW()) >= SUBTIME(w.st, SEC_TO_TIME(%s)) AND TIME(NOW()) <= ADDTIME(w.en, SEC_TO_TIME(%s))
LIMIT 1
"""


def main() -> int:
    try:
        s = config.load()
        rows = Database(s).query(SQL, (BEFORE * 60, AFTER * 60))
    except Exception as exc:  # DB down etc.: treat as busy so nothing moves
        print(f"gate: cannot tell ({exc})", file=sys.stderr)
        return 2
    return 1 if rows else 0


if __name__ == "__main__":
    sys.exit(main())
