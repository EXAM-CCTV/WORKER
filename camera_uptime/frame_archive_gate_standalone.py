"""Same gate as frame_archive_gate.py but needs only pymysql + the DB_HOST/DB_PORT/DB_USER/DB_PASSWORD/DB_NAME
environment (a worker's script-server container has them). Exit 0 = free, 1 = busy, 2 = cannot tell."""
import os
import sys

import pymysql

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
try:
    c = pymysql.connect(host=os.environ["DB_HOST"], port=int(os.getenv("DB_PORT", "3306")), user=os.environ["DB_USER"],
                        password=os.environ["DB_PASSWORD"], database=os.environ["DB_NAME"], connect_timeout=10,
                        init_command="SET time_zone = '+05:30'")
    with c.cursor() as cur:
        cur.execute(SQL, (BEFORE * 60, AFTER * 60))
        busy = cur.fetchone() is not None
    sys.exit(1 if busy else 0)
except SystemExit:
    raise
except Exception as exc:
    print(f"gate: cannot tell ({exc})", file=sys.stderr)
    sys.exit(2)
