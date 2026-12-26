"""
/fleet/* API for the Exam -> Worker allocation page (served by main's FastAPI, reached by the
frontend through /cctv_dev like the GPU Monitor). Read endpoints are open like the GPU Monitor;
every endpoint that changes something needs the Node login JWT (HS256, FLEET_JWT_SECRET) of an
ADMIN user.
"""

from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import hmac
import io
import json
import logging
import os
import time
from datetime import date as _date
from typing import List, Optional

from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from app import fleet_assign as fa

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/fleet", tags=["fleet"])


# ── auth ─────────────────────────────────────────────────────────────────────
def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def verify_login(authorization: Optional[str]) -> dict:
    """Verify the Node backend's login JWT (HS256, FLEET_JWT_SECRET = backend JWT_SECRET) and return its
    payload. Any signed-in user passes; 401 otherwise. Used by /fleet admin routes and /detection-clip."""
    secret = os.environ.get("FLEET_JWT_SECRET", "")
    if not secret:
        raise HTTPException(503, "FLEET_JWT_SECRET not configured on main")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "login required")
    token = authorization.split(" ", 1)[1].strip()
    try:
        h, p, sig = token.split(".")
        header = json.loads(_b64d(h))
        if header.get("alg") != "HS256":
            raise ValueError("alg")
        good = hmac.new(secret.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(good, _b64d(sig)):
            raise ValueError("sig")
        payload = json.loads(_b64d(p))
        if payload.get("exp") and time.time() > float(payload["exp"]):
            raise ValueError("expired")
    except Exception:
        raise HTTPException(401, "invalid or expired login")
    return payload


def _admin(authorization: Optional[str]) -> str:
    """Verify the Node backend's JWT and require role ADMIN. Returns 'username (id)'."""
    if os.environ.get("FLEET_API_NOAUTH", "0") == "1":          # tests only
        return "test"
    payload = verify_login(authorization)
    uid = payload.get("id") or payload.get("userId")
    conn = fa.db_connect(autocommit=True)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id, username, role FROM users WHERE id=%s", (uid,))
            u = cur.fetchone()
    finally:
        conn.close()
    if not u or str(u["role"]).upper() != "ADMIN":
        raise HTTPException(403, "admin only")
    return f"{u['username']} ({u['id']})"


def _conn():
    conn = fa.db_connect()
    fa.ensure_tables(conn)
    return conn


def _today() -> str:
    return _date.today().isoformat()


# ── models ───────────────────────────────────────────────────────────────────
class AllocationIn(BaseModel):
    exam_id: int
    workers: List[str]
    date: Optional[str] = None          # slots of this date are synced right away (default today)


class SlotOpIn(BaseModel):
    exam_id: int
    date: Optional[str] = None
    shift_id: Optional[int] = None      # None = every slot of the exam on that date


class RemoveIn(BaseModel):
    exam_id: int
    worker: str
    date: Optional[str] = None


class PreviewIn(BaseModel):
    exam_id: int
    date: Optional[str] = None
    op: str = "sync"
    workers: Optional[List[str]] = None


class WorkerStatusIn(BaseModel):
    worker: str
    status: str                         # up | maintenance


def _slots(conn, exam_id: int, d: str, shift_id: Optional[int] = None):
    s = fa.slots_for_date(conn, d, exam_id)
    return [x for x in s if shift_id is None or x[2] == shift_id]


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "isoformat"):
        return o.isoformat()
    try:
        json.dumps(o)
        return o
    except TypeError:
        return str(o)


# ── read ─────────────────────────────────────────────────────────────────────
@router.get("/workers")
def workers():
    conn = _conn()
    try:
        down_after = int(os.environ.get("FLEET_DOWN_AFTER_S", "180"))
        with conn.cursor() as cur:
            cur.execute("SELECT *, TIMESTAMPDIFF(SECOND, last_heartbeat, NOW()) AS age_s FROM fleet_workers "
                        "ORDER BY kind DESC, worker_index, worker_name")
            rows = cur.fetchall()
            cur.execute("SELECT worker_name, GROUP_CONCAT(DISTINCT exam_id) AS exams FROM exam_worker_allocation GROUP BY worker_name")
            alloc = {r["worker_name"]: [int(x) for x in (r["exams"] or "").split(",") if x] for r in cur.fetchall()}
            cur.execute("SELECT worker_name, exam_id, COUNT(*) n FROM camera_worker_assignment WHERE exam_date=CURDATE() "
                        "GROUP BY worker_name, exam_id")
            cams = {}
            for r in cur.fetchall():
                cams.setdefault(r["worker_name"], {})[int(r["exam_id"])] = int(r["n"])
        for r in rows:
            age = r.get("age_s")
            r["live"] = "maintenance" if r["status"] == "maintenance" else ("up" if age is not None and age <= down_after else "down")
            r["exams"] = alloc.get(r["worker_name"], [])
            r["cameras_today"] = cams.get(r["worker_name"], {})
        return {"success": True, "down_after_s": down_after, "failover": fa._flag("FLEET_FAILOVER"),
                "assigned_mode_note": "workers use stored assignment only with FLEET_ASSIGNED=1", "workers": _jsonable(rows)}
    finally:
        conn.close()


@router.get("/exams")
def exams(date: Optional[str] = None):
    """Exams that run on `date` (have an active assignment), with their workers, slots and per-worker counts."""
    d = (date or _today())[:10]
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT es.exam_id, e.exam_name, UPPER(e.link_type) link_type, ssa.shift_id, es.shift_name, "
                        "MIN(ssa.custom_start_time) start_t, MAX(ssa.custom_end_time) end_t, COUNT(*) n_scripts "
                        "FROM shift_script_assignments ssa JOIN exam_shifts es ON es.id=ssa.shift_id JOIN exams e ON e.id=es.exam_id "
                        "WHERE ssa.assignment_date=%s AND ssa.is_active=1 GROUP BY es.exam_id, e.exam_name, e.link_type, ssa.shift_id, es.shift_name "
                        "ORDER BY es.exam_id, start_t", (d,))
            rows = cur.fetchall()
            out = {}
            for r in rows:
                ex = out.setdefault(int(r["exam_id"]), {"exam_id": int(r["exam_id"]), "exam_name": r["exam_name"],
                                                        "link_type": r["link_type"], "workers": [], "slots": []})
                slot = (int(r["exam_id"]), d, int(r["shift_id"]), r["link_type"])
                cur.execute("SELECT version, camera_count, worker_count, last_change, changed_by, updated_at FROM exam_assignment_state "
                            "WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s", slot)
                st = cur.fetchone()
                cur.execute("SELECT worker_name, COUNT(*) n FROM camera_worker_assignment WHERE exam_id=%s AND exam_date=%s "
                            "AND shift_id=%s AND link_type=%s GROUP BY worker_name ORDER BY worker_name", slot)
                per = {x["worker_name"]: int(x["n"]) for x in cur.fetchall()}
                total = len(fa.slot_camera_ids(cur, *slot)) if r["link_type"] in fa.LINK_TYPES else 0
                ex["slots"].append({"shift_id": int(r["shift_id"]), "shift_name": r["shift_name"],
                                    "start": str(r["start_t"]) if r["start_t"] else None, "end": str(r["end_t"]) if r["end_t"] else None,
                                    "scripts": int(r["n_scripts"]), "cameras": total, "assigned": sum(per.values()),
                                    "per_worker": per, "state": _jsonable(st) if st else None})
            for ex in out.values():
                ex["workers"] = fa.get_allocation(conn, ex["exam_id"])
        return {"success": True, "date": d, "exams": list(out.values())}
    finally:
        conn.close()


@router.get("/owners")
def owners(exam_id: int, shift_id: int, date: Optional[str] = None, format: str = "json"):
    d = (date or _today())[:10]
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT UPPER(link_type) lt FROM exams WHERE id=%s", (exam_id,))
            e = cur.fetchone()
            if not e:
                raise HTTPException(404, "exam not found")
            tbl = "camera_links_rtsp" if e["lt"] == "RTSP" else "camera_links_hls"
            name = "CONCAT(c.device_id, ':', IFNULL(c.camera_no,''))" if e["lt"] == "RTSP" else "c.ch_code"
            cur.execute(f"SELECT a.camera_link_id, {name} AS camera, c.camera_name, c.tc_code, c.centre_name, a.worker_name, "
                        f"a.reason, a.version, a.assigned_at FROM camera_worker_assignment a LEFT JOIN {tbl} c ON c.id=a.camera_link_id "
                        f"WHERE a.exam_id=%s AND a.exam_date=%s AND a.shift_id=%s AND a.link_type=%s ORDER BY a.worker_name, c.tc_code, a.camera_link_id",
                        (exam_id, d, shift_id, e["lt"]))
            rows = _jsonable(cur.fetchall())
        if format == "csv":
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()) if rows else ["camera_link_id"])
            w.writeheader(); w.writerows(rows)
            return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                                     headers={"Content-Disposition": f'attachment; filename="camera_owners_exam{exam_id}_{d}_shift{shift_id}.csv"'})
        return {"success": True, "rows": rows}
    finally:
        conn.close()


@router.get("/audit")
def audit(exam_id: Optional[int] = None, limit: int = Query(100, le=1000)):
    conn = _conn()
    try:
        with conn.cursor() as cur:
            if exam_id:
                cur.execute("SELECT * FROM fleet_assignment_audit WHERE exam_id=%s ORDER BY id DESC LIMIT %s", (exam_id, limit))
            else:
                cur.execute("SELECT * FROM fleet_assignment_audit ORDER BY id DESC LIMIT %s", (limit,))
            return {"success": True, "rows": _jsonable(cur.fetchall())}
    finally:
        conn.close()


@router.post("/preview")
def preview(body: PreviewIn):
    d = (body.date or _today())[:10]
    conn = _conn()
    try:
        workers = body.workers if body.workers is not None else fa.eligible_workers(conn, body.exam_id)
        if not workers:
            return {"success": True, "slots": [], "note": "no workers selected"}
        with conn.cursor() as cur:
            res = []
            for slot in _slots(conn, body.exam_id, d) or _guess_slots(conn, body.exam_id, d):
                res.append(fa.preview(cur, slot, body.op, workers))
        return {"success": True, "slots": _jsonable(res)}
    finally:
        conn.close()


def _guess_slots(conn, exam_id, d):
    """Slots of the exam on date d even before it has an allocation (for the first preview)."""
    with conn.cursor() as cur:
        cur.execute("SELECT DISTINCT ssa.shift_id, UPPER(e.link_type) lt FROM shift_script_assignments ssa "
                    "JOIN exam_shifts es ON es.id=ssa.shift_id JOIN exams e ON e.id=es.exam_id "
                    "WHERE ssa.assignment_date=%s AND ssa.is_active=1 AND es.exam_id=%s", (d, exam_id))
        return [(exam_id, d, int(r["shift_id"]), r["lt"]) for r in cur.fetchall() if r["lt"] in fa.LINK_TYPES]


# ── write (admin) ────────────────────────────────────────────────────────────
@router.post("/allocation")
def set_allocation(body: AllocationIn, authorization: Optional[str] = Header(None)):
    actor = _admin(authorization)
    d = (body.date or _today())[:10]
    conn = _conn()
    try:
        workers = fa.set_allocation(conn, body.exam_id, body.workers, actor)
        results = []
        if workers:
            elig = fa.eligible_workers(conn, body.exam_id) or workers
            for slot in _slots(conn, body.exam_id, d):
                results.append(fa.apply_op(conn, slot, "sync", elig, actor))
        return {"success": True, "workers": workers, "slots": _jsonable(results)}
    finally:
        conn.close()


@router.post("/rebalance")
def rebalance(body: SlotOpIn, authorization: Optional[str] = Header(None)):
    actor = _admin(authorization)
    d = (body.date or _today())[:10]
    conn = _conn()
    try:
        workers = fa.eligible_workers(conn, body.exam_id)
        if not workers:
            raise HTTPException(400, "exam has no eligible workers")
        res = [fa.apply_op(conn, s, "rebalance", workers, actor) for s in _slots(conn, body.exam_id, d, body.shift_id)]
        return {"success": True, "slots": _jsonable(res)}
    finally:
        conn.close()


@router.post("/sync")
def sync(body: SlotOpIn, authorization: Optional[str] = Header(None)):
    actor = _admin(authorization)
    d = (body.date or _today())[:10]
    conn = _conn()
    try:
        workers = fa.eligible_workers(conn, body.exam_id)
        if not workers:
            raise HTTPException(400, "exam has no eligible workers")
        res = [fa.apply_op(conn, s, "sync", workers, actor) for s in _slots(conn, body.exam_id, d, body.shift_id)]
        return {"success": True, "slots": _jsonable(res)}
    finally:
        conn.close()


@router.post("/remove-worker")
def remove_worker(body: RemoveIn, authorization: Optional[str] = Header(None)):
    actor = _admin(authorization)
    d = (body.date or _today())[:10]
    conn = _conn()
    try:
        left = [w for w in fa.get_allocation(conn, body.exam_id) if w != body.worker]
        if not left:
            raise HTTPException(400, "cannot remove the last worker of an exam")
        res = fa.remove_worker_now(conn, body.exam_id, body.worker, _slots(conn, body.exam_id, d), actor)
        return {"success": True, "slots": _jsonable(res)}
    finally:
        conn.close()


@router.post("/worker-status")
def worker_status(body: WorkerStatusIn, authorization: Optional[str] = Header(None)):
    actor = _admin(authorization)
    if body.status not in ("up", "maintenance"):
        raise HTTPException(400, "status must be up or maintenance")
    conn = _conn()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE fleet_workers SET status=%s WHERE worker_name=%s", (body.status, body.worker))
            cur.execute("INSERT INTO fleet_assignment_audit (action, actor, detail) VALUES ('worker_status', %s, %s)",
                        (actor, json.dumps({"worker": body.worker, "status": body.status})))
        conn.commit()
        return {"success": True}
    finally:
        conn.close()


# ── background sync on main (FLEET_ASSIGN_LOOP=1) ────────────────────────────
async def sync_loop():
    every = float(os.environ.get("FLEET_SYNC_S", "60"))
    logger.info(f"[fleet] assignment sync loop every {every:.0f}s (failover={'on' if fa._flag('FLEET_FAILOVER') else 'off'})")
    while True:
        try:
            def run():
                conn = _conn()
                try:
                    return fa.sync_date(conn, _today())
                finally:
                    conn.close()
            res = await asyncio.to_thread(run)
            for r in res:
                if r.get("ok") and (r.get("moved") or r.get("dropped")):
                    logger.info(f"[fleet] sync {r['slot']}: moved {r['moved']}, dropped {r['dropped']} -> v{r['version']} {r['workers']}")
                elif not r.get("ok"):
                    logger.warning(f"[fleet] sync {r.get('slot')}: {r.get('error')}")
        except Exception as e:
            logger.warning(f"[fleet] sync loop error: {e}")
        await asyncio.sleep(every)
