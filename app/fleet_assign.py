"""
Exam -> worker allocation with STORED per-camera assignment (feature branch feat/exam-worker-allocation).

How it works
------------
* An admin picks the workers of an exam (table exam_worker_allocation).
* Main (the ONLY writer) deals every camera of an (exam, date, shift, link type) slot to one of those
  workers, equally (counts differ by at most 1, hardware is ignored), and stores it in
  camera_worker_assignment. Every change bumps exam_assignment_state.version in the same transaction.
* A worker loads only the rows assigned to it (an indexed sub-query added to the camera SELECT).
  A running job checks the slot's version every ~10 s and re-reads its cameras when it changes, so
  reassigned cameras are picked up mid-shift.
* sync      : new cameras -> least-loaded worker; deleted cameras dropped; cameras of a worker that left
              the allocation (or is down, when failover is on) -> least-loaded remaining workers.
              Nothing else moves.
* rebalance : minimum number of moves so every worker is equal again (button on the page).

Switches (all default OFF, so deploying this changes nothing):
  FLEET_ASSIGNED=1   worker: use the stored assignment for slots that have one (others keep the hash split)
  FLEET_ASSIGN_LOOP=1  main: background sync of today's allocated slots every FLEET_SYNC_S seconds
  FLEET_FAILOVER=1   main: a worker without heartbeat for FLEET_DOWN_AFTER_S counts as down in sync
  FLEET_HEARTBEAT=0  worker: stop writing the fleet_workers heartbeat (default on: one UPSERT / 30 s)

Pure planning functions (plan_sync / plan_rebalance) are separated from DB code so they are unit-tested.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import socket
import subprocess
import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

LINK_TYPES = ("RTSP", "HLS")

DDL = [
    """CREATE TABLE IF NOT EXISTS fleet_workers (
        worker_name    VARCHAR(64) NOT NULL PRIMARY KEY,
        worker_index   INT NULL,
        host           VARCHAR(128) NULL,
        lan_ip         VARCHAR(64) NULL,
        api_port       INT NULL,
        kind           VARCHAR(16) NULL,
        cpu_model      VARCHAR(255) NULL,
        cpu_cores      INT NULL,
        ram_gb         DECIMAL(10,1) NULL,
        gpu_model      VARCHAR(255) NULL,
        gpu_count      INT NULL,
        vram_total_gb  DECIMAL(10,1) NULL,
        disk_free_gb   DECIMAL(12,1) NULL,
        cpu_pct        DECIMAL(5,1) NULL,
        ram_free_gb    DECIMAL(10,1) NULL,
        gpu_pct        DECIMAL(5,1) NULL,
        vram_free_gb   DECIMAL(10,1) NULL,
        net_in_mbps    DECIMAL(10,1) NULL,
        jobs_running   INT NULL,
        status         VARCHAR(16) NOT NULL DEFAULT 'up',
        last_heartbeat DATETIME NULL,
        updated_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
    ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
    """CREATE TABLE IF NOT EXISTS exam_worker_allocation (
        id          INT AUTO_INCREMENT PRIMARY KEY,
        exam_id     INT NOT NULL,
        worker_name VARCHAR(64) NOT NULL,
        created_by  VARCHAR(128) NULL,
        created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE KEY uq_exam_worker (exam_id, worker_name)
    ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
    """CREATE TABLE IF NOT EXISTS exam_assignment_state (
        exam_id      INT NOT NULL,
        exam_date    DATE NOT NULL,
        shift_id     INT NOT NULL,
        link_type    VARCHAR(8) NOT NULL,
        version      INT NOT NULL DEFAULT 0,
        camera_count INT NOT NULL DEFAULT 0,
        worker_count INT NOT NULL DEFAULT 0,
        last_change  VARCHAR(255) NULL,
        changed_by   VARCHAR(128) NULL,
        updated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
        PRIMARY KEY (exam_id, exam_date, shift_id, link_type)
    ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
    """CREATE TABLE IF NOT EXISTS camera_worker_assignment (
        id             BIGINT AUTO_INCREMENT PRIMARY KEY,
        exam_id        INT NOT NULL,
        exam_date      DATE NOT NULL,
        shift_id       INT NOT NULL,
        link_type      VARCHAR(8) NOT NULL,
        camera_link_id INT NOT NULL,
        worker_name    VARCHAR(64) NOT NULL,
        version        INT NOT NULL,
        reason         VARCHAR(16) NOT NULL,
        assigned_at    DATETIME NOT NULL,
        UNIQUE KEY uq_slot_camera (exam_id, exam_date, shift_id, link_type, camera_link_id),
        KEY idx_worker_slot (worker_name, exam_id, exam_date, shift_id, link_type)
    ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
    """CREATE TABLE IF NOT EXISTS fleet_assignment_audit (
        id          BIGINT AUTO_INCREMENT PRIMARY KEY,
        ts          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        exam_id     INT NULL,
        exam_date   DATE NULL,
        shift_id    INT NULL,
        link_type   VARCHAR(8) NULL,
        action      VARCHAR(32) NOT NULL,
        moved       INT NOT NULL DEFAULT 0,
        version     INT NULL,
        actor       VARCHAR(128) NULL,
        detail      TEXT NULL,
        KEY idx_slot (exam_id, exam_date, shift_id)
    ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci""",
]


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def worker_name() -> str:
    """This container's name in the fleet registry / assignment table."""
    return (os.environ.get("FLEET_WORKER_NAME") or os.environ.get("WORKER_ID") or "main").strip()


# ─────────────────────────────────────────────────────────────────────────────
# Pure planning (no DB) — unit tested
# ─────────────────────────────────────────────────────────────────────────────
Move = Tuple[int, Optional[str], str, str]          # (camera, old worker or None, new worker, reason)


def _least_loaded(load: Dict[str, int], order: Sequence[str]) -> str:
    return min(order, key=lambda w: (load[w], order.index(w)))


def plan_sync(current: Dict[int, str], cameras: Iterable[int], workers: Sequence[str]) -> Tuple[Dict[int, str], List[Move], List[int]]:
    """Keep every camera that still exists on its worker if that worker is still eligible.
    New cameras and cameras of workers no longer eligible go one by one to the least-loaded worker.
    Returns (new mapping, moves, dropped cameras). With an empty `current` this is the initial
    equal deal (counts differ by at most 1)."""
    workers = list(dict.fromkeys(workers))
    cams = sorted(set(int(c) for c in cameras))
    if not workers:
        raise ValueError("no eligible workers")
    camset = set(cams)
    dropped = sorted(c for c in current if c not in camset)
    new: Dict[int, str] = {}
    load = {w: 0 for w in workers}
    orphans: List[Tuple[int, Optional[str], str]] = []
    for c in cams:
        w = current.get(c)
        if w is not None and w in load:
            new[c] = w
            load[w] += 1
        else:
            orphans.append((c, w, "new_camera" if w is None else "reassign"))
    moves: List[Move] = []
    for c, old, reason in orphans:
        w = _least_loaded(load, workers)
        new[c] = w
        load[w] += 1
        moves.append((c, old, w, "initial" if not current else reason))
    return new, moves, dropped


def plan_rebalance(current: Dict[int, str], workers: Sequence[str]) -> Tuple[Dict[int, str], List[Move]]:
    """Fewest moves that make every worker's count n//k or n//k+1. Cameras of workers not in
    `workers` are moved too (they must be). The +1 slots go to the workers that already hold the
    most, which is what minimises the moves."""
    workers = list(dict.fromkeys(workers))
    if not workers:
        raise ValueError("no eligible workers")
    n, k = len(current), len(workers)
    lo, r = divmod(n, k)
    by_w: Dict[str, List[int]] = {w: [] for w in workers}
    homeless: List[int] = []
    for c in sorted(current):
        (by_w[current[c]] if current[c] in by_w else homeless).append(c)
    ranked = sorted(workers, key=lambda w: (-len(by_w[w]), workers.index(w)))
    target = {w: lo + (1 if i < r else 0) for i, w in enumerate(ranked)}
    pool: List[Tuple[int, Optional[str]]] = [(c, current[c]) for c in homeless]
    for w in workers:
        extra = len(by_w[w]) - target[w]
        if extra > 0:
            for c in by_w[w][-extra:]:            # highest ids leave: deterministic
                pool.append((c, w))
            by_w[w] = by_w[w][:-extra]
    new = {c: w for w, cs in by_w.items() for c in cs}
    moves: List[Move] = []
    pool.sort()
    for w in workers:
        need = target[w] - len(by_w[w])
        for _ in range(need):
            c, old = pool.pop(0)
            new[c] = w
            moves.append((c, old, w, "rebalance"))
    assert not pool, "rebalance left cameras unplaced"
    return new, moves


def counts(mapping: Dict[int, str], workers: Sequence[str] = ()) -> Dict[str, int]:
    out = {w: 0 for w in workers}
    for w in mapping.values():
        out[w] = out.get(w, 0) + 1
    return out


# ─────────────────────────────────────────────────────────────────────────────
# DB helpers (main = writer, workers = readers)
# ─────────────────────────────────────────────────────────────────────────────
def db_connect(**over):
    import pymysql
    cfg = dict(
        host=os.environ.get("DB_HOST", "localhost"),
        port=int(os.environ.get("DB_PORT", 3306)),
        user=os.environ.get("DB_USER", "root"),
        password=os.environ.get("DB_PASSWORD", ""),
        database=os.environ.get("FLEET_DB_NAME") or os.environ.get("DB_NAME", "cctv_monitoring"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=5, read_timeout=30, write_timeout=30,
        autocommit=False,
    )
    cfg.update(over)
    return pymysql.connect(**cfg)


_ddl_done = False


def ensure_tables(conn) -> None:
    global _ddl_done
    if _ddl_done:
        return
    with conn.cursor() as cur:
        for sql in DDL:
            cur.execute(sql)
    conn.commit()
    _ddl_done = True


def _schedule_sql(table: str) -> str:
    """Same centre-schedule rule as utils/db_client._rtsp_schedule_sql (keep in step):
    no uploaded schedule for the exam = no restriction."""
    return f"""
          AND (NOT EXISTS (SELECT 1 FROM exam_slot_schedule ss0 WHERE ss0.exam_id = {table}.exam_id)
               OR EXISTS (SELECT 1 FROM exam_slot_schedule ss WHERE ss.exam_id = {table}.exam_id
                           AND ss.exam_date = %s AND ss.shift_id = %s AND ss.is_running = 1))
          AND (NOT EXISTS (SELECT 1 FROM exam_centre_schedule cs0 WHERE cs0.exam_id = {table}.exam_id)
               OR EXISTS (SELECT 1 FROM exam_centre_schedule cs WHERE cs.exam_id = {table}.exam_id
                           AND cs.tc_code = {table}.tc_code
                           AND cs.exam_date = %s AND cs.shift_id = %s AND cs.is_running = 1))"""


def slot_camera_ids(cur, exam_id: int, exam_date: str, shift_id: int, link_type: str) -> List[int]:
    """Every active camera row of the slot after the centre schedule (accessibility is NOT applied:
    a flapping stream must not move between workers)."""
    lt = link_type.upper()
    if lt == "RTSP":
        base = "SELECT id FROM camera_links_rtsp WHERE exam_id = %s AND is_active = 1"
        params = [exam_id]
        table = "camera_links_rtsp"
    elif lt == "HLS":
        base = ("SELECT id FROM camera_links_hls WHERE exam_id = %s AND is_active = 1"
                " AND (shift_id = %s OR shift_id IS NULL) AND (exam_date = %s OR exam_date IS NULL)")
        params = [exam_id, shift_id, exam_date]
        table = "camera_links_hls"
    else:
        raise ValueError(f"bad link_type {link_type!r}")
    try:
        cur.execute(base + _schedule_sql(table), (*params, exam_date, shift_id, exam_date, shift_id))
    except Exception as e:                       # schedule tables missing etc.: same fallback as loaders
        logger.warning(f"[fleet] schedule filter failed ({e}); using unrestricted camera list")
        cur.execute(base, tuple(params))
    return [int(r["id"]) for r in cur.fetchall()]


def _lock_state(cur, slot) -> dict:
    # Lock the existing row first: INSERT IGNORE on an EXISTING row takes a shared lock, and two
    # callers upgrading their shared locks deadlock. Only a brand-new slot is inserted (that race is
    # covered by apply_op's deadlock retry).
    sel = "SELECT * FROM exam_assignment_state WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s FOR UPDATE"
    cur.execute(sel, slot)
    row = cur.fetchone()
    if row:
        return row
    cur.execute("INSERT IGNORE INTO exam_assignment_state (exam_id, exam_date, shift_id, link_type) VALUES (%s,%s,%s,%s)", slot)
    cur.execute(sel, slot)
    return cur.fetchone()


def _read_mapping(cur, slot) -> Dict[int, str]:
    cur.execute("SELECT camera_link_id, worker_name FROM camera_worker_assignment "
                "WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s FOR UPDATE", slot)
    return {int(r["camera_link_id"]): r["worker_name"] for r in cur.fetchall()}


def apply_op(conn, slot, op: str, workers: Sequence[str], actor: str = "system",
             cameras: Optional[List[int]] = None) -> dict:
    """Retries on InnoDB deadlock / lock wait timeout (concurrent callers on a new slot)."""
    for attempt in range(8):
        try:
            return _apply_op(conn, slot, op, workers, actor, cameras)
        except Exception as e:
            code = e.args[0] if getattr(e, "args", None) else None
            if code in (1213, 1205) and attempt < 7:
                time.sleep(0.1 * (attempt + 1) + random.random() * 0.2)
                continue
            raise


def _apply_op(conn, slot, op: str, workers: Sequence[str], actor: str = "system",
              cameras: Optional[List[int]] = None) -> dict:
    """op = 'sync' | 'rebalance'. Reads, plans and writes the slot in ONE transaction (the state row
    is locked, so two callers never interleave). Returns a summary."""
    slot = (int(slot[0]), str(slot[1])[:10], int(slot[2]), str(slot[3]).upper())
    workers = [w for w in dict.fromkeys(workers) if w]
    with conn.cursor() as cur:
        try:
            state = _lock_state(cur, slot)
            current = _read_mapping(cur, slot)
            if cameras is None:
                cameras = slot_camera_ids(cur, slot[0], slot[1], slot[2], slot[3])
            if not workers:
                conn.rollback()
                return {"ok": False, "error": "no eligible workers", "slot": slot}
            if op == "sync":
                new, moves, dropped = plan_sync(current, cameras, workers)
            elif op == "rebalance":
                # rebalance works on the cameras that exist now: sync first (in the same transaction)
                synced, m1, dropped = plan_sync(current, cameras, workers)
                new, m2 = plan_rebalance(synced, workers)
                moved_final = {c for c, *_ in m2}
                moves = [m for m in m1 if m[0] not in moved_final] + m2
            else:
                raise ValueError(f"bad op {op!r}")
            changed = bool(moves or dropped)
            version = int(state["version"]) + (1 if changed else 0)
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            if dropped:
                for i in range(0, len(dropped), 1000):
                    part = dropped[i:i + 1000]
                    cur.execute(
                        "DELETE FROM camera_worker_assignment WHERE exam_id=%s AND exam_date=%s AND shift_id=%s "
                        f"AND link_type=%s AND camera_link_id IN ({','.join(['%s'] * len(part))})", (*slot, *part))
            if moves:
                rows = [(*slot, c, w, version, reason, now) for c, _old, w, reason in moves]
                for i in range(0, len(rows), 1000):
                    cur.executemany(
                        "INSERT INTO camera_worker_assignment (exam_id, exam_date, shift_id, link_type, camera_link_id, "
                        "worker_name, version, reason, assigned_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
                        "ON DUPLICATE KEY UPDATE worker_name=VALUES(worker_name), version=VALUES(version), "
                        "reason=VALUES(reason), assigned_at=VALUES(assigned_at)", rows[i:i + 1000])
            per = counts(new, workers)
            summary = {"ok": True, "slot": slot, "op": op, "version": version, "cameras": len(new),
                       "workers": per, "moved": len(moves), "dropped": len(dropped),
                       "moved_from": counts({c: (o or "(new)") for c, o, _w, _r in moves})}
            if changed:
                cur.execute("UPDATE exam_assignment_state SET version=%s, camera_count=%s, worker_count=%s, "
                            "last_change=%s, changed_by=%s WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s",
                            (version, len(new), len(workers), f"{op}: moved {len(moves)}, dropped {len(dropped)}",
                             actor, *slot))
                cur.execute("INSERT INTO fleet_assignment_audit (exam_id, exam_date, shift_id, link_type, action, moved, "
                            "version, actor, detail) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                            (*slot, op, len(moves), version, actor,
                             json.dumps({"workers": per, "dropped": len(dropped), "moved_from": summary["moved_from"]})))
            else:
                cur.execute("UPDATE exam_assignment_state SET camera_count=%s, worker_count=%s "
                            "WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s",
                            (len(new), len(workers), *slot))
            conn.commit()
            return summary
        except Exception:
            conn.rollback()
            raise


def preview(cur, slot, op: str, workers: Sequence[str]) -> dict:
    """What apply_op would do, without writing (for the page's confirm dialog)."""
    slot = (int(slot[0]), str(slot[1])[:10], int(slot[2]), str(slot[3]).upper())
    cur.execute("SELECT camera_link_id, worker_name FROM camera_worker_assignment "
                "WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s", slot)
    current = {int(r["camera_link_id"]): r["worker_name"] for r in cur.fetchall()}
    cameras = slot_camera_ids(cur, *slot)
    synced, m1, dropped = plan_sync(current, cameras, workers)
    if op == "rebalance":
        new, m2 = plan_rebalance(synced, workers)
        moved = {c for c, *_ in m2}
        moves = [m for m in m1 if m[0] not in moved] + m2
    else:
        new, moves = synced, m1
    return {"slot": slot, "op": op, "cameras": len(new), "workers": counts(new, workers), "moved": len(moves),
            "dropped": len(dropped), "current": counts(current)}


def remove_worker_now(conn, exam_id: int, worker: str, slots: List[tuple], actor: str) -> List[dict]:
    """Take `worker` out of the exam's allocation and move only its cameras in the given slots."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM exam_worker_allocation WHERE exam_id=%s AND worker_name=%s", (exam_id, worker))
    conn.commit()
    workers = get_allocation(conn, exam_id)
    return [apply_op(conn, s, "sync", workers, actor) for s in slots]


def get_allocation(conn, exam_id: int) -> List[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT worker_name FROM exam_worker_allocation WHERE exam_id=%s ORDER BY worker_name", (exam_id,))
        return [r["worker_name"] for r in cur.fetchall()]


def set_allocation(conn, exam_id: int, workers: Sequence[str], actor: str) -> List[str]:
    workers = [w for w in dict.fromkeys(workers) if w]
    with conn.cursor() as cur:
        cur.execute("DELETE FROM exam_worker_allocation WHERE exam_id=%s", (exam_id,))
        if workers:
            cur.executemany("INSERT INTO exam_worker_allocation (exam_id, worker_name, created_by) VALUES (%s,%s,%s)",
                            [(exam_id, w, actor) for w in workers])
        cur.execute("INSERT INTO fleet_assignment_audit (exam_id, action, actor, detail) VALUES (%s,'allocation',%s,%s)",
                    (exam_id, actor, json.dumps({"workers": workers})))
    conn.commit()
    return workers


def slots_for_date(conn, exam_date: str, exam_id: Optional[int] = None) -> List[tuple]:
    """(exam_id, date, shift_id, link_type) of every shift with an active assignment on that date,
    for exams that have an allocation."""
    sql = ("SELECT DISTINCT es.exam_id, ssa.shift_id, UPPER(e.link_type) AS link_type "
           "FROM shift_script_assignments ssa JOIN exam_shifts es ON es.id = ssa.shift_id "
           "JOIN exams e ON e.id = es.exam_id "
           "WHERE ssa.assignment_date = %s AND ssa.is_active = 1 "
           "AND es.exam_id IN (SELECT DISTINCT exam_id FROM exam_worker_allocation)")
    params = [exam_date]
    if exam_id is not None:
        sql += " AND es.exam_id = %s"
        params.append(exam_id)
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [(int(r["exam_id"]), str(exam_date)[:10], int(r["shift_id"]), r["link_type"])
                for r in cur.fetchall() if (r["link_type"] or "").upper() in LINK_TYPES]


def eligible_workers(conn, exam_id: int) -> List[str]:
    """Allocation minus workers that are down (only when FLEET_FAILOVER=1) or in maintenance."""
    workers = get_allocation(conn, exam_id)
    if not workers:
        return []
    down_after = int(os.environ.get("FLEET_DOWN_AFTER_S", "180"))
    with conn.cursor() as cur:
        cur.execute(f"SELECT worker_name, status, TIMESTAMPDIFF(SECOND, last_heartbeat, NOW()) AS age "
                    f"FROM fleet_workers WHERE worker_name IN ({','.join(['%s'] * len(workers))})", workers)
        info = {r["worker_name"]: r for r in cur.fetchall()}
    out = []
    for w in workers:
        r = info.get(w)
        if r and r["status"] == "maintenance":
            continue
        if _flag("FLEET_FAILOVER") and (r is None or r["age"] is None or r["age"] > down_after):
            continue
        out.append(w)
    return out


def sync_date(conn, exam_date: str, actor: str = "auto-sync") -> List[dict]:
    """Sync every allocated slot of the date: new cameras placed, deleted ones dropped, cameras of
    workers that left (or are down, with failover on) moved. Never rebalances."""
    out = []
    for slot in slots_for_date(conn, exam_date):
        workers = eligible_workers(conn, slot[0])
        if not workers:
            out.append({"ok": False, "slot": slot, "error": "no eligible workers — left unchanged"})
            continue
        try:
            out.append(apply_op(conn, slot, "sync", workers, actor))
        except Exception as e:
            logger.exception(f"[fleet] sync {slot} failed")
            out.append({"ok": False, "slot": slot, "error": str(e)})
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Worker side (reader)
# ─────────────────────────────────────────────────────────────────────────────
def assigned_mode() -> bool:
    return _flag("FLEET_ASSIGNED")


def slot_version(cur, exam_id, exam_date, shift_id, link_type) -> Optional[int]:
    """Version of the slot, or None when the slot has no stored assignment (use the hash split)."""
    cur.execute("SELECT version FROM exam_assignment_state WHERE exam_id=%s AND exam_date=%s AND shift_id=%s "
                "AND link_type=%s AND version > 0", (exam_id, str(exam_date)[:10], shift_id, str(link_type).upper()))
    r = cur.fetchone()
    if not r:
        return None
    return int(r["version"] if isinstance(r, dict) else r[0])


def assigned_clause(cur, exam_id, exam_date, shift_id, link_type) -> Optional[Tuple[str, tuple]]:
    """SQL fragment restricting a camera SELECT (outer table camera_links_*) to this worker's rows,
    or None when FLEET_ASSIGNED is off / the slot has no assignment / the slot is incomplete."""
    if not assigned_mode() or not exam_id or not exam_date or shift_id in (None, ""):
        return None
    try:
        v = slot_version(cur, int(exam_id), exam_date, int(shift_id), link_type)
    except Exception as e:
        if not (e.args and e.args[0] == 1146):        # table missing = feature not installed
            logger.warning(f"[fleet] assignment lookup failed ({e}); using the hash split")
        return None
    if v is None:
        return None
    sql = (" AND id IN (SELECT a.camera_link_id FROM camera_worker_assignment a WHERE a.exam_id=%s AND a.exam_date=%s"
           " AND a.shift_id=%s AND a.link_type=%s AND a.worker_name=%s)")
    return sql, (int(exam_id), str(exam_date)[:10], int(shift_id), str(link_type).upper(), worker_name())


def current_version(exam_id, exam_date, shift_id, link_type) -> Optional[int]:
    """Own short connection; None when off / not assigned / any error (callers then do nothing)."""
    if not assigned_mode() or not exam_id or not exam_date or shift_id in (None, ""):
        return None
    try:
        conn = db_connect(autocommit=True)
        try:
            with conn.cursor() as cur:
                return slot_version(cur, int(exam_id), exam_date, int(shift_id), link_type)
        finally:
            conn.close()
    except Exception as e:
        logger.debug(f"[fleet] version check failed: {e}")
        return None


def my_camera_ids(exam_id, exam_date, shift_id, link_type) -> Optional[set]:
    if not assigned_mode():
        return None
    try:
        conn = db_connect(autocommit=True)
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT camera_link_id FROM camera_worker_assignment WHERE worker_name=%s AND exam_id=%s "
                            "AND exam_date=%s AND shift_id=%s AND link_type=%s",
                            (worker_name(), int(exam_id), str(exam_date)[:10], int(shift_id), str(link_type).upper()))
                return {int(r["camera_link_id"]) for r in cur.fetchall()}
        finally:
            conn.close()
    except Exception as e:
        logger.debug(f"[fleet] my cameras failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Heartbeat (worker side): specs once, live load every FLEET_HEARTBEAT_S
# ─────────────────────────────────────────────────────────────────────────────
def _sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def collect_specs() -> dict:
    mem = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            mem[k] = int(v.strip().split()[0])
    except Exception:
        pass
    cpu_model = ""
    try:
        cpu_model = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
    except Exception:
        pass
    gpus = [l for l in _sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits").splitlines() if l]
    gname = gpus[0].split(",")[0].strip() if gpus else None
    vram = sum(float(l.split(",")[1]) for l in gpus) / 1024 if gpus else None
    try:
        st = os.statvfs(os.environ.get("FLEET_DISK_PATH", "/app/scripts/detection/results"))
        disk = st.f_bavail * st.f_frsize / 1e9
    except Exception:
        disk = None
    try:
        lan_ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        lan_ip = None
    return {"cpu_model": cpu_model[:255], "cpu_cores": os.cpu_count(), "ram_gb": round(mem.get("MemTotal", 0) / 1048576, 1),
            "gpu_model": gname, "gpu_count": len(gpus), "vram_total_gb": round(vram, 1) if vram else None,
            "disk_free_gb": round(disk, 1) if disk else None,
            "host": os.environ.get("FLEET_HOST_LABEL") or socket.gethostname(),
            "lan_ip": os.environ.get("FLEET_LAN_IP") or lan_ip,
            "kind": "B300" if (gname or "").find("B300") >= 0 else ("H200" if (gname or "").find("H200") >= 0 else None)}


_net_prev = {}


def collect_live() -> dict:
    out = {}
    try:
        a = open("/proc/stat").readline().split()[1:]
        time.sleep(0.5)
        b = open("/proc/stat").readline().split()[1:]
        a, b = list(map(int, a)), list(map(int, b))
        idle = (b[3] + b[4]) - (a[3] + a[4]); total = sum(b) - sum(a)
        out["cpu_pct"] = round(100.0 * (1 - idle / total), 1) if total > 0 else None
    except Exception:
        pass
    try:
        mem = {l.split(":")[0]: int(l.split(":")[1].split()[0]) for l in open("/proc/meminfo")}
        out["ram_free_gb"] = round(mem.get("MemAvailable", 0) / 1048576, 1)
    except Exception:
        pass
    g = [l for l in _sh("nvidia-smi --query-gpu=utilization.gpu,memory.total,memory.used --format=csv,noheader,nounits").splitlines() if l]
    if g:
        try:
            out["gpu_pct"] = round(sum(float(l.split(",")[0]) for l in g) / len(g), 1)
            out["vram_free_gb"] = round(sum(float(l.split(",")[1]) - float(l.split(",")[2]) for l in g) / 1024, 1)
        except Exception:
            pass
    try:
        rx = sum(int(l.split(":")[1].split()[0]) for l in open("/proc/net/dev").readlines()[2:]
                 if not l.strip().startswith(("lo:", "docker", "veth", "br-")))
        now = time.time()
        if "rx" in _net_prev:
            out["net_in_mbps"] = round((rx - _net_prev["rx"]) * 8 / 1e6 / max(now - _net_prev["t"], 1), 1)
        _net_prev.update(rx=rx, t=now)
    except Exception:
        pass
    return out


def heartbeat_once(conn, specs: Optional[dict], jobs_running: Optional[int] = None) -> None:
    live = collect_live()
    row = {"worker_name": worker_name(), "last_heartbeat": time.strftime("%Y-%m-%d %H:%M:%S"),
           "jobs_running": jobs_running, **live}
    try:
        row["worker_index"] = int(os.environ.get("WORKER_INDEX", ""))
    except ValueError:
        pass
    try:
        row["api_port"] = int(os.environ.get("WORKER_HTTP_PORT") or os.environ.get("HTTP_PORT") or 8000)
    except ValueError:
        pass
    if specs:
        row.update({k: v for k, v in specs.items() if v is not None})
    cols = list(row)
    upd = ", ".join(f"{c}=VALUES({c})" for c in cols if c != "worker_name")
    with conn.cursor() as cur:
        cur.execute(f"INSERT INTO fleet_workers ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
                    f"ON DUPLICATE KEY UPDATE {upd}", [row[c] for c in cols])
    conn.commit()


def start_heartbeat(jobs_fn=None) -> Optional[threading.Thread]:
    """Daemon thread: one UPSERT into fleet_workers every FLEET_HEARTBEAT_S (default 30 s).
    Never raises; FLEET_HEARTBEAT=0 disables it."""
    if not _flag("FLEET_HEARTBEAT", "1"):
        return None
    every = float(os.environ.get("FLEET_HEARTBEAT_S", "30"))

    def run():
        specs, sent_specs_at, conn = None, 0.0, None
        while True:
            try:
                if conn is None:
                    conn = db_connect()
                    ensure_tables(conn)
                if specs is None or time.time() - sent_specs_at > 3600:
                    specs, sent_specs_at = collect_specs(), time.time()
                    heartbeat_once(conn, specs, jobs_fn() if jobs_fn else None)
                else:
                    heartbeat_once(conn, None, jobs_fn() if jobs_fn else None)
            except Exception as e:
                logger.debug(f"[fleet] heartbeat failed: {e}")
                try:
                    conn and conn.close()
                except Exception:
                    pass
                conn = None
            time.sleep(every)

    t = threading.Thread(target=run, name="fleet-heartbeat", daemon=True)
    t.start()
    logger.info(f"[fleet] heartbeat every {every:.0f}s as {worker_name()!r}")
    return t
