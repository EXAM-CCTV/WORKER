"""Day gate for ops/worker_clip_transfer.sh: have today's shifts all ended?

Exit 0 = every shift that has an active assignment today ended at least CLIP_DAY_GATE_MARGIN_MIN minutes ago
(today's recordings can move to ECHS), 1 = a shift is still running or yet to come, 2 = cannot tell.
Needs only pymysql + DB_HOST/DB_PORT/DB_USER/DB_PASSWORD/DB_NAME (a worker's script-server container has them).
"""
import os
import sys

import pymysql

MARGIN = int(os.getenv("CLIP_DAY_GATE_MARGIN_MIN", "15"))
SQL = """
SELECT 1
FROM shift_script_assignments a JOIN exam_shifts s ON s.id = a.shift_id
WHERE a.is_active = 1 AND a.assignment_date = CURDATE()
  AND TIME(NOW()) <= ADDTIME(COALESCE(a.custom_end_time, s.end_time), SEC_TO_TIME(%s))
LIMIT 1
"""
try:
    c = pymysql.connect(host=os.environ["DB_HOST"], port=int(os.getenv("DB_PORT", "3306")), user=os.environ["DB_USER"],
                        password=os.environ["DB_PASSWORD"], database=os.environ["DB_NAME"], connect_timeout=10,
                        init_command="SET time_zone = '+05:30'")
    with c.cursor() as cur:
        cur.execute(SQL, (MARGIN * 60,))
        busy = cur.fetchone() is not None
    sys.exit(1 if busy else 0)
except SystemExit:
    raise
except Exception as exc:
    print(f"clip day gate: cannot tell ({exc})", file=sys.stderr)
    sys.exit(2)
