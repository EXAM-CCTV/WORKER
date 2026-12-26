"""
Tests for the Exam -> Worker stored camera assignment (app/fleet_assign.py, app/fleet_api.py and the
db_client / master_pipeline hooks).

Pure planning tests always run. DB tests need FLEET_TEST_DB (an EMPTY scratch database with the
schema of exams, exam_shifts, scripts, shift_script_assignments, camera_links_rtsp/hls,
exam_slot_schedule, exam_centre_schedule, users) and DB_HOST/DB_USER/DB_PASSWORD; they never touch
any other database. Run:
    FLEET_TEST_DB=cctv_fleet_test PYTHONPATH=<pytest dir> venv/bin/python -m pytest tests/test_fleet_assign.py -q
"""
import base64
import hashlib
import hmac
import importlib
import json
import os
import random
import sys
import threading
import time
from datetime import date

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "detection"))

TEST_DB = os.environ.get("FLEET_TEST_DB", "")
if TEST_DB:
    assert TEST_DB != "cctv_monitoring", "never run the tests against the live database"
    os.environ["DB_NAME"] = TEST_DB
    os.environ["FLEET_DB_NAME"] = TEST_DB

from app import fleet_assign as fa  # noqa: E402

needs_db = pytest.mark.skipif(not TEST_DB, reason="FLEET_TEST_DB not set")
TODAY = date.today().isoformat()


# ─────────────────────────────────────────────────────────────────────────────
# Pure planning
# ─────────────────────────────────────────────────────────────────────────────
def spread(m, workers):
    c = fa.counts(m, workers)
    return max(c.values()) - min(c.values())


@pytest.mark.parametrize("n,k", [(0, 1), (1, 1), (5, 7), (7, 7), (4985, 7), (4985, 18), (1150, 6), (1, 18), (100000, 9)])
def test_initial_deal_equal(n, k):
    W = [f"w{i}" for i in range(k)]
    m, moves, dropped = fa.plan_sync({}, range(n), W)
    assert len(m) == n and len(moves) == n and not dropped
    assert spread(m, W) <= 1
    assert all(r == "initial" for *_x, r in moves)


def test_initial_deal_deterministic_and_input_order_free():
    W = ["a", "b", "c"]
    cams = list(range(1000))
    m1, _, _ = fa.plan_sync({}, cams, W)
    random.shuffle(cams)
    m2, _, _ = fa.plan_sync({}, cams, W)
    assert m1 == m2


def test_remove_worker_moves_only_its_cameras():
    W = [f"w{i}" for i in range(7)]
    m, _, _ = fa.plan_sync({}, range(4985), W)
    left = [w for w in W if w != "w3"]
    m2, moves, dropped = fa.plan_sync(m, range(4985), left)
    own = {c for c, w in m.items() if w == "w3"}
    assert {c for c, *_ in moves} == own                     # exactly w3's cameras moved
    assert all(m2[c] == m[c] for c in m if c not in own)    # nobody else moved
    assert spread(m2, left) <= 1
    assert all(r == "reassign" for *_x, r in moves)


def test_new_cameras_go_least_loaded_and_keep_equal():
    W = [f"w{i}" for i in range(6)]
    m, _, _ = fa.plan_sync({}, range(1000), W)
    m2, moves, _ = fa.plan_sync(m, range(1300), W)
    assert len(moves) == 300 and all(r == "new_camera" for *_x, r in moves)
    assert all(m2[c] == m[c] for c in m)
    assert spread(m2, W) <= 1


def test_deleted_cameras_dropped_without_moves():
    W = ["a", "b", "c"]
    m, _, _ = fa.plan_sync({}, range(300), W)
    m2, moves, dropped = fa.plan_sync(m, range(200), W)
    assert not moves and dropped == list(range(200, 300))
    assert all(m2[c] == m[c] for c in m2)


@pytest.mark.parametrize("seed", range(200))
def test_rebalance_property(seed):
    rnd = random.Random(seed)
    k0 = rnd.randint(1, 12)
    W = [f"w{i}" for i in range(k0)]
    n = rnd.randint(0, 3000)
    m, _, _ = fa.plan_sync({}, range(n), W)
    # random churn: add/remove workers, add/remove cameras
    W2 = [w for w in W if rnd.random() > 0.3] or [W[0]]
    W2 += [f"n{i}" for i in range(rnd.randint(0, 4))]
    cams = [c for c in range(n) if rnd.random() > 0.1] + list(range(n, n + rnd.randint(0, 500)))
    synced, _, _ = fa.plan_sync(m, cams, W2)
    new, moves = fa.plan_rebalance(synced, W2)
    assert set(new) == set(synced)
    assert spread(new, W2) <= 1
    # minimal: moves == cameras above target (the +1 targets go to the fullest workers)
    lo, r = divmod(len(synced), len(W2))
    c = fa.counts(synced, W2)
    ranked = sorted(W2, key=lambda w: (-c[w], W2.index(w)))
    target = {w: lo + (1 if i < r else 0) for i, w in enumerate(ranked)}
    ideal = sum(max(0, c[w] - target[w]) for w in W2)
    assert len(moves) == ideal
    assert all(new[cm] == synced[cm] for cm in synced if cm not in {x for x, *_ in moves})


def test_add_worker_then_rebalance_moves_one_share():
    W = [f"w{i}" for i in range(7)]
    m, _, _ = fa.plan_sync({}, range(4985), W)
    W8 = W + ["w7"]
    new, moves = fa.plan_rebalance(m, W8)
    assert spread(new, W8) <= 1
    assert len(moves) == fa.counts(new, W8)["w7"] in (623, 624)


def test_no_workers_raises():
    with pytest.raises(ValueError):
        fa.plan_sync({}, [1, 2], [])
    with pytest.raises(ValueError):
        fa.plan_rebalance({1: "a"}, [])


# ─────────────────────────────────────────────────────────────────────────────
# DB fixtures: test exams + dummy camera uploads
# ─────────────────────────────────────────────────────────────────────────────
W7 = [f"tw-{i}" for i in range(1, 8)]


def _db():
    return fa.db_connect()


def _exec(sql, params=(), many=False):
    conn = _db()
    try:
        with conn.cursor() as cur:
            (cur.executemany if many else cur.execute)(sql, params)
            conn.commit()
            return cur.lastrowid
    finally:
        conn.close()


def _q(sql, params=()):
    conn = _db()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()
    finally:
        conn.close()


@pytest.fixture(scope="module")
def world():
    """Two test exams like tomorrow's: RTSP (SSC-like, 5,000 cameras, 180 centres, schedule with
    10 centres OFF in shift 1) and HLS (CCE-like, 1,200 cameras per shift). Cameras are inserted
    the way the upload does (camera_links_* rows)."""
    if not TEST_DB:
        pytest.skip("no test db")
    conn = _db()
    with conn.cursor() as cur:
        for t in ("camera_worker_assignment", "exam_assignment_state", "exam_worker_allocation", "fleet_assignment_audit",
                  "fleet_workers"):
            cur.execute(f"DROP TABLE IF EXISTS {t}")
        for t in ("shift_script_assignments", "camera_links_rtsp", "camera_links_hls", "exam_slot_schedule",
                  "exam_centre_schedule", "exam_shifts", "scripts", "exams", "users"):
            cur.execute(f"DELETE FROM {t}")
    conn.commit()
    fa._ddl_done = False
    fa.ensure_tables(conn)
    with conn.cursor() as cur:
        cur.execute("INSERT INTO exams (exam_name, link_type, start_date, end_date) VALUES ('TEST SSC RTSP', 'RTSP', %s, %s)", (TODAY, TODAY))
        rtsp_exam = cur.lastrowid
        cur.execute("INSERT INTO exams (exam_name, link_type, start_date, end_date) VALUES ('TEST CCE HLS', 'HLS', %s, %s)", (TODAY, TODAY))
        hls_exam = cur.lastrowid
        cur.execute("INSERT INTO scripts (script_id, name) VALUES ('crowd', 'Crowd'), ('phone', 'Phone')")
        cur.execute("SELECT id FROM scripts ORDER BY id")
        sids = [r["id"] for r in cur.fetchall()]
        shifts = {}
        for ex in (rtsp_exam, hls_exam):
            for i, (a, b) in enumerate((("09:00", "11:00"), ("13:00", "15:00"), ("17:00", "19:00")), 1):
                cur.execute("INSERT INTO exam_shifts (exam_id, shift_name, start_time, end_time) VALUES (%s,%s,%s,%s)",
                            (ex, f"Shift {i}", a, b))
                sh = cur.lastrowid
                shifts.setdefault(ex, []).append(sh)
                for sid in sids:
                    cur.execute("INSERT INTO shift_script_assignments (shift_id, script_id, assignment_date, custom_start_time, "
                                "custom_end_time, is_active) VALUES (%s,%s,%s,%s,%s,1)", (sh, sid, TODAY, a, b))
        # RTSP "upload": 180 centres, 5,000 cameras, 3% inactive, 85% Accessible
        rows = []
        rnd = random.Random(7)
        for i in range(5000):
            tc = f"TC{i % 180:03d}"
            rows.append((f"DEV{i // 16:04d}", rtsp_exam, f"Centre {tc}", tc, f"Lab cam {i}", str(i % 16 + 1),
                         f"http://dss.example/{i}", 0 if rnd.random() < 0.03 else 1,
                         "Accessible" if rnd.random() < 0.85 else "Inaccessible"))
        cur.executemany("INSERT INTO camera_links_rtsp (device_id, exam_id, centre_name, tc_code, camera_name, camera_no, cctv_url, "
                        "is_active, status) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)", rows)
        # schedule: shift 1 has 10 centres NOT running
        for sh in shifts[rtsp_exam]:
            cur.execute("INSERT INTO exam_slot_schedule (exam_id, exam_date, shift_id, is_running) VALUES (%s,%s,%s,1)",
                        (rtsp_exam, TODAY, sh))
            cur.executemany("INSERT INTO exam_centre_schedule (exam_id, tc_code, exam_date, shift_id, is_running) VALUES (%s,%s,%s,%s,%s)",
                            [(rtsp_exam, f"TC{t:03d}", TODAY, sh, 0 if (sh == shifts[rtsp_exam][0] and t < 10) else 1)
                             for t in range(180)])
        # HLS "upload": per shift 1,200 cameras (ch_code unique per shift)
        rows = []
        for sh in shifts[hls_exam]:
            for i in range(1200):
                tc = f"H{i % 60:03d}"
                rows.append((hls_exam, f"Centre {tc}", tc, f"Cam {i}", f"CH{sh}_{i}", f"https://tcs.example/{sh}/{i}.m3u8",
                             TODAY, sh, 1, "Accessible" if i % 10 else "Inaccessible"))
        cur.executemany("INSERT INTO camera_links_hls (exam_id, centre_name, tc_code, camera_name, ch_code, cctv_url, exam_date, "
                        "shift_id, is_active, status) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", rows)
        cur.execute("INSERT INTO users (username, email, password_hash, role) VALUES ('admin_t','a@t','x','ADMIN'), "
                    "('viewer_t','v@t','x','VIEWER')")
    conn.commit()
    conn.close()
    return {"rtsp": rtsp_exam, "hls": hls_exam, "shifts": shifts}


def slot_of(world, kind, n=0):
    ex = world[kind]
    return (ex, TODAY, world["shifts"][ex][n], kind.upper())


def mapping(slot):
    return {r["camera_link_id"]: r["worker_name"] for r in
            _q("SELECT camera_link_id, worker_name FROM camera_worker_assignment WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s", slot)}


def version(slot):
    r = _q("SELECT version FROM exam_assignment_state WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s", slot)
    return r[0]["version"] if r else None


def expected_cams(slot):
    conn = _db()
    try:
        with conn.cursor() as cur:
            return set(fa.slot_camera_ids(cur, *slot))
    finally:
        conn.close()


def load_as(worker, slot, accessible=True, assigned=True):
    """Run the REAL worker loader (utils.db_client) as `worker` in a fresh import."""
    env = {"WORKER_ID": worker, "FLEET_ASSIGNED": "1" if assigned else "0", "ASSIGNMENT_DATE": slot[1],
           "SHIFT_ID": str(slot[2]), "DISTRIBUTION_MODE": "auto", "TOTAL_WORKERS": "7", "WORKER_INDEX": "0"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        import app.camera_distributor as cd
        importlib.reload(cd)
        import utils.db_client as dbc
        if slot[3] == "RTSP":
            rows = dbc.get_rtsp_cameras_accessible(slot[0]) if accessible else dbc.get_rtsp_cameras(slot[0])
        else:
            rows = (dbc.get_hls_cameras_accessible if accessible else dbc.get_hls_cameras)(slot[0], slot[2], slot[1])
        return {int(r["id"]) for r in rows}
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ─────────────────────────────────────────────────────────────────────────────
# DB integration
# ─────────────────────────────────────────────────────────────────────────────
@needs_db
def test_allocation_and_initial_assignment(world):
    conn = _db()
    try:
        fa.set_allocation(conn, world["rtsp"], W7, "test")
        fa.set_allocation(conn, world["hls"], W7[:6], "test")
        res = fa.sync_date(conn, TODAY)
    finally:
        conn.close()
    assert len(res) == 6 and all(r["ok"] for r in res)
    for kind, W in (("rtsp", W7), ("hls", W7[:6])):
        for n in range(3):
            s = slot_of(world, kind, n)
            m = mapping(s)
            assert set(m) == expected_cams(s)
            assert spread(m, W) <= 1
            assert version(s) == 1
    # schedule respected: shift 1 RTSP excludes the 10 centres that are off
    s1, s2 = slot_of(world, "rtsp", 0), slot_of(world, "rtsp", 1)
    assert len(mapping(s1)) < len(mapping(s2))


@needs_db
def test_sync_is_idempotent(world):
    conn = _db()
    try:
        v0 = version(slot_of(world, "rtsp"))
        res = fa.sync_date(conn, TODAY)
    finally:
        conn.close()
    assert all(r["moved"] == 0 and r["dropped"] == 0 for r in res)
    assert version(slot_of(world, "rtsp")) == v0


@needs_db
@pytest.mark.parametrize("kind", ["rtsp", "hls"])
def test_workers_load_only_their_cameras_disjoint_and_complete(world, kind):
    s = slot_of(world, kind)
    W = W7 if kind == "rtsp" else W7[:6]
    seen = {}
    for w in W:
        mine = load_as(w, s, accessible=False)
        for c in mine:
            assert c not in seen, f"camera {c} loaded by {seen[c]} and {w}"
            seen[c] = w
    assert set(seen) == expected_cams(s)
    # accessible loader = assigned ∩ accessible
    acc = set().union(*(load_as(w, s, accessible=True) for w in W))
    acc_db = {r["id"] for r in _q(f"SELECT id FROM camera_links_{kind} WHERE status='Accessible'")} & expected_cams(s)
    assert acc == acc_db


@needs_db
def test_feature_off_or_unassigned_slot_uses_hash(world):
    s = slot_of(world, "rtsp")
    hashed = load_as("tw-1", s, accessible=False, assigned=False)
    assert hashed != load_as("tw-1", s, accessible=False, assigned=True)
    # a slot with no stored assignment (other date) -> hash split even with FLEET_ASSIGNED=1
    other = slot_of(world, "rtsp", 2)
    v = version(other)
    _exec("UPDATE exam_assignment_state SET version=0 WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s", other)
    try:
        a = load_as("tw-1", other, accessible=False, assigned=True)
        b = load_as("tw-1", other, accessible=False, assigned=False)
    finally:
        _exec("UPDATE exam_assignment_state SET version=%s WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s", (v, *other))
    assert a == b and len(a) > 0


@needs_db
def test_remove_worker_live(world):
    s = slot_of(world, "rtsp")
    before, v0 = mapping(s), version(s)
    conn = _db()
    try:
        res = fa.remove_worker_now(conn, world["rtsp"], "tw-4", fa.slots_for_date(conn, TODAY, world["rtsp"]), "test")
    finally:
        conn.close()
    after = mapping(s)
    left = [w for w in W7 if w != "tw-4"]
    own = {c for c, w in before.items() if w == "tw-4"}
    assert {c for c in after if after[c] != before[c]} == own
    assert "tw-4" not in set(after.values())
    assert spread(after, left) <= 1
    assert version(s) == v0 + 1
    assert load_as("tw-4", s, accessible=False) == set()     # removed worker now loads nothing
    assert all(r["moved"] == len(own) or r["slot"] != s for r in res)


@needs_db
def test_dummy_upload_and_delete_mid_exam(world):
    s = slot_of(world, "rtsp", 1)
    W = fa.get_allocation(_db(), world["rtsp"])
    before = mapping(s)
    rows = [(f"NEW{i:03d}", world["rtsp"], "Centre TC001", "TC001", f"New cam {i}", "1", f"http://dss/new/{i}", 1, "Accessible")
            for i in range(250)]
    _exec("INSERT INTO camera_links_rtsp (device_id, exam_id, centre_name, tc_code, camera_name, camera_no, cctv_url, is_active, status) "
          "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)", rows, many=True)
    gone = sorted(before)[:120]
    _exec(f"UPDATE camera_links_rtsp SET is_active=0 WHERE id IN ({','.join(map(str, gone))})")
    conn = _db()
    try:
        r = [x for x in fa.sync_date(conn, TODAY) if tuple(x["slot"]) == s][0]
    finally:
        conn.close()
    after = mapping(s)
    assert r["moved"] == 250 and r["dropped"] == 120
    assert set(after) == expected_cams(s)
    assert all(after[c] == before[c] for c in before if c in after)   # nothing else moved
    assert spread(after, W) <= 2      # deletions may leave a gap of 1 extra; Rebalance fixes it


@needs_db
def test_add_worker_and_rebalance(world):
    conn = _db()
    try:
        W = fa.get_allocation(conn, world["rtsp"]) + ["tw-9"]
        fa.set_allocation(conn, world["rtsp"], W, "test")
        s = slot_of(world, "rtsp", 1)
        fa.apply_op(conn, s, "sync", W, "test")
        before = mapping(s)
        assert fa.counts(before, W)["tw-9"] <= 2      # sync alone only gives it new cameras
        r = fa.apply_op(conn, s, "rebalance", W, "test")
    finally:
        conn.close()
    after = mapping(s)
    assert spread(after, W) <= 1
    moved = {c for c in after if after[c] != before[c]}
    assert len(moved) == r["moved"]
    assert all(after[c] == "tw-9" for c in moved)    # only cameras to the new worker moved
    assert fa.counts(after, W)["tw-9"] >= len(after) // len(W)


@needs_db
def test_failover_and_maintenance(world, monkeypatch):
    conn = _db()
    try:
        W = fa.get_allocation(conn, world["hls"])
        with conn.cursor() as cur:
            for w in W:
                cur.execute("INSERT INTO fleet_workers (worker_name, status, last_heartbeat) VALUES (%s,'up',NOW()) "
                            "ON DUPLICATE KEY UPDATE status='up', last_heartbeat=NOW()", (w,))
            cur.execute("UPDATE fleet_workers SET last_heartbeat = NOW() - INTERVAL 10 MINUTE WHERE worker_name=%s", (W[0],))
            cur.execute("UPDATE fleet_workers SET status='maintenance' WHERE worker_name=%s", (W[1],))
        conn.commit()
        s = slot_of(world, "hls", 0)
        before = mapping(s)
        monkeypatch.setenv("FLEET_FAILOVER", "0")
        assert fa.eligible_workers(conn, world["hls"]) == [w for w in W if w != W[1]]   # maintenance always out
        monkeypatch.setenv("FLEET_FAILOVER", "1")
        elig = fa.eligible_workers(conn, world["hls"])
        assert elig == W[2:]
        fa.sync_date(conn, TODAY)
        after = mapping(s)
        assert not {W[0], W[1]} & set(after.values())
        assert all(after[c] == before[c] for c in before if before[c] not in (W[0], W[1]))
        assert spread(after, elig) <= 1
        # worker comes back: nothing moves back until Rebalance
        with conn.cursor() as cur:
            cur.execute("UPDATE fleet_workers SET last_heartbeat=NOW(), status='up' WHERE worker_name IN (%s,%s)", (W[0], W[1]))
        conn.commit()
        fa.sync_date(conn, TODAY)
        assert mapping(s) == after
        fa.apply_op(conn, s, "rebalance", fa.eligible_workers(conn, world["hls"]), "test")
        assert spread(mapping(s), W) <= 1
    finally:
        conn.close()


@needs_db
def test_all_workers_down_leaves_slot_unchanged(world, monkeypatch):
    monkeypatch.setenv("FLEET_FAILOVER", "1")
    conn = _db()
    try:
        s = slot_of(world, "hls", 2)
        before = mapping(s)
        _exec("UPDATE fleet_workers SET last_heartbeat = NOW() - INTERVAL 1 HOUR")
        res = [r for r in fa.sync_date(conn, TODAY) if r["slot"][0] == world["hls"]]
        assert res and all(not r["ok"] for r in res)
        assert mapping(s) == before
        _exec("UPDATE fleet_workers SET last_heartbeat = NOW()")
    finally:
        conn.close()


@needs_db
def test_concurrent_ops_stay_consistent(world):
    s = slot_of(world, "hls", 1)
    W = fa.get_allocation(_db(), world["hls"])
    errors = []
    v0 = version(s)

    def worker(i):
        conn = _db()
        try:
            for j in range(6):
                op = "rebalance" if (i + j) % 3 == 0 else "sync"
                ws = W if (i + j) % 2 else W[:-1]
                fa.apply_op(conn, s, op, ws, f"t{i}")
        except Exception as e:
            errors.append(repr(e))
        finally:
            conn.close()

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors, errors
    m = mapping(s)
    assert set(m) == expected_cams(s)                          # every camera exactly once
    assert len(_q("SELECT camera_link_id FROM camera_worker_assignment WHERE exam_id=%s AND exam_date=%s AND shift_id=%s "
                  "AND link_type=%s GROUP BY camera_link_id HAVING COUNT(*)>1", s)) == 0
    assert version(s) >= v0
    st = _q("SELECT camera_count FROM exam_assignment_state WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s", s)[0]
    assert st["camera_count"] == len(m)


@needs_db
def test_version_and_my_ids_helpers(world, monkeypatch):
    s = slot_of(world, "hls", 0)
    monkeypatch.setenv("FLEET_ASSIGNED", "0")
    assert fa.current_version(*s) is None
    monkeypatch.setenv("FLEET_ASSIGNED", "1")
    assert fa.current_version(*s) == version(s)
    w = next(iter(set(mapping(s).values())))
    monkeypatch.setenv("WORKER_ID", w)
    assert fa.my_camera_ids(*s) == {c for c, x in mapping(s).items() if x == w}


@needs_db
def test_heartbeat_row(monkeypatch):
    monkeypatch.setenv("WORKER_ID", "hb-test")
    monkeypatch.setenv("WORKER_INDEX", "11")
    conn = _db()
    try:
        fa.heartbeat_once(conn, fa.collect_specs(), 3)
    finally:
        conn.close()
    r = _q("SELECT * FROM fleet_workers WHERE worker_name='hb-test'")[0]
    assert r["worker_index"] == 11 and r["jobs_running"] == 3 and r["cpu_cores"] and r["last_heartbeat"]


@needs_db
def test_loader_query_uses_index(world):
    s = slot_of(world, "rtsp", 1)
    plan = _q("EXPLAIN SELECT camera_link_id FROM camera_worker_assignment WHERE worker_name=%s AND exam_id=%s AND exam_date=%s "
              "AND shift_id=%s AND link_type=%s", ("tw-1", *s))
    assert any(p.get("key") in ("idx_worker_slot", "uq_slot_camera") for p in plan)
    t0 = time.time()
    for _ in range(20):
        load_as("tw-1", s, accessible=True)
    assert (time.time() - t0) / 20 < 0.5


# ─────────────────────────────────────────────────────────────────────────────
# API (FastAPI TestClient, test DB)
# ─────────────────────────────────────────────────────────────────────────────
def _jwt(secret, payload):
    enc = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()
    h = enc(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    p = enc(json.dumps(payload).encode())
    s = enc(hmac.new(secret.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest())
    return f"{h}.{p}.{s}"


@pytest.fixture()
def client(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.fleet_api import router
    monkeypatch.setenv("FLEET_JWT_SECRET", "test-secret")
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@needs_db
def test_api_auth(world, client):
    body = {"exam_id": world["hls"], "workers": W7[:6]}
    assert client.post("/fleet/allocation", json=body).status_code == 401
    assert client.post("/fleet/allocation", json=body, headers={"Authorization": "Bearer a.b.c"}).status_code == 401
    admin = _q("SELECT id FROM users WHERE username='admin_t'")[0]["id"]
    viewer = _q("SELECT id FROM users WHERE username='viewer_t'")[0]["id"]
    bad = _jwt("wrong", {"id": admin, "exp": time.time() + 60})
    assert client.post("/fleet/allocation", json=body, headers={"Authorization": f"Bearer {bad}"}).status_code == 401
    exp = _jwt("test-secret", {"id": admin, "exp": time.time() - 5})
    assert client.post("/fleet/allocation", json=body, headers={"Authorization": f"Bearer {exp}"}).status_code == 401
    v = _jwt("test-secret", {"id": viewer, "exp": time.time() + 60})
    assert client.post("/fleet/allocation", json=body, headers={"Authorization": f"Bearer {v}"}).status_code == 403
    a = _jwt("test-secret", {"id": admin, "exp": time.time() + 60})
    r = client.post("/fleet/allocation", json=body, headers={"Authorization": f"Bearer {a}"})
    assert r.status_code == 200, r.text and r.json()["success"]


@needs_db
def test_api_flow(world, client):
    admin = _q("SELECT id FROM users WHERE username='admin_t'")[0]["id"]
    H = {"Authorization": f"Bearer {_jwt('test-secret', {'id': admin, 'exp': time.time() + 600})}"}
    ex = world["rtsp"]
    r = client.get("/fleet/exams", params={"date": TODAY}).json()
    e = [x for x in r["exams"] if x["exam_id"] == ex][0]
    assert len(e["slots"]) == 3 and all(s["assigned"] == s["cameras"] for s in e["slots"])
    p = client.post("/fleet/preview", json={"exam_id": ex, "date": TODAY, "op": "rebalance"}).json()
    assert p["success"] and len(p["slots"]) == 3
    r = client.post("/fleet/remove-worker", json={"exam_id": ex, "worker": "tw-9", "date": TODAY}, headers=H).json()
    assert r["success"] and all("tw-9" not in s["workers"] for s in r["slots"])
    r = client.post("/fleet/rebalance", json={"exam_id": ex, "date": TODAY}, headers=H).json()
    assert all(max(s["workers"].values()) - min(s["workers"].values()) <= 1 for s in r["slots"])
    sh = world["shifts"][ex][0]
    o = client.get("/fleet/owners", params={"exam_id": ex, "shift_id": sh, "date": TODAY}).json()
    assert len(o["rows"]) == len(mapping(slot_of(world, "rtsp", 0))) and o["rows"][0]["camera"]
    csv_r = client.get("/fleet/owners", params={"exam_id": ex, "shift_id": sh, "date": TODAY, "format": "csv"})
    assert csv_r.status_code == 200 and csv_r.text.startswith("camera_link_id")
    w = client.get("/fleet/workers").json()
    assert w["success"] and any(x["worker_name"] == "hb-test" for x in w["workers"])
    a = client.get("/fleet/audit", params={"exam_id": ex}).json()
    assert a["rows"] and {"allocation", "rebalance", "sync"} & {x["action"] for x in a["rows"]}
    assert client.post("/fleet/remove-worker", json={"exam_id": ex, "worker": "nobody", "date": TODAY}, headers=H).status_code == 200
    # cannot remove the last worker
    client.post("/fleet/allocation", json={"exam_id": ex, "workers": ["tw-1"], "date": TODAY}, headers=H)
    assert client.post("/fleet/remove-worker", json={"exam_id": ex, "worker": "tw-1", "date": TODAY}, headers=H).status_code == 400
    r = client.post("/fleet/allocation", json={"exam_id": ex, "workers": W7, "date": TODAY}, headers=H).json()
    assert all(set(s["workers"]) == set(W7) for s in r["slots"])


# ─────────────────────────────────────────────────────────────────────────────
# Live pick-up inside REAL running jobs (master_pipeline), streams stubbed
# ─────────────────────────────────────────────────────────────────────────────
def _load_master_pipeline():
    import importlib.util
    sys.path.insert(0, os.path.join(ROOT, "scripts", "detection", "pipeline"))
    spec = importlib.util.spec_from_file_location("mp_under_test", os.path.join(ROOT, "scripts/detection/pipeline/master_pipeline.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.FLEET_VERSION_CHECK_S = 1.0
    m._publish_camera_count = lambda *a, **k: None
    return m


def _slot_env(monkeypatch, s, worker):
    for k, v in {"FLEET_ASSIGNED": "1", "EXAM_ID": str(s[0]), "ASSIGNMENT_DATE": s[1], "SHIFT_ID": str(s[2]),
                 "LINK_TYPE": s[3], "WORKER_ID": worker}.items():
        monkeypatch.setenv(k, v)


def _wait(cond, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return time.time() - t0
        time.sleep(0.2)
    raise AssertionError("condition not reached in time")


@needs_db
def test_hls_job_picks_up_and_drops_cameras_live(world, monkeypatch):
    m = _load_master_pipeline()
    s = slot_of(world, "hls", 2)
    conn = _db()
    W = ["lv-a", "lv-b", "lv-c"]
    fa.set_allocation(conn, world["hls"], W, "test")
    _exec("DELETE FROM camera_worker_assignment WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s", s)
    fa.apply_op(conn, s, "sync", W, "test")
    _slot_env(monkeypatch, s, "lv-a")

    runs = []                                   # every capture start: set of camera ids

    class FakeSched:
        HLS_RR_POOL_SIZE, HLS_RR_ENABLED = 10 ** 6, False

        @staticmethod
        def run_hls_cameras(cfgs, stop, fn, **kw):
            runs.append({int(c["camera_id_pk"]) for c in cfgs})
            stop.wait()

    monkeypatch.setitem(sys.modules, "workers.hls_scheduler", FakeSched)
    monkeypatch.setattr(m, "_hls_hold_open", lambda cfgs: False)
    monkeypatch.setattr(m, "_hls_seat_camera", lambda c: False)
    monkeypatch.setattr(m, "_hls_collapse", lambda group, su, ss: (group, None))

    def reload_fn():                            # what the job's loader returns now (accessible + mine)
        ids = load_as(os.environ["WORKER_ID"], s, accessible=True)
        return [{"camera_id": str(i), "camera_id_pk": str(i), "enabled_scripts": ["crowd"], "side_scripts": []} for i in sorted(ids)]

    initial = reload_fn()
    stop = threading.Event()
    th = threading.Thread(target=m._hls_capture_supervisor,
                          args=(initial, reload_fn, stop, None, {}, {"crowd"}, set()), kwargs={"interval": 300}, daemon=True)
    th.start()
    _wait(lambda: len(runs) == 1)
    first = runs[-1]
    assert first == {int(c["camera_id_pk"]) for c in initial}

    # another worker is removed live -> lv-a gains cameras within a few seconds (no 300 s wait)
    fa.remove_worker_now(conn, world["hls"], "lv-b", [s], "test")
    took = _wait(lambda: len(runs) >= 2)
    gained = runs[-1] - first
    assert gained and runs[-1] == load_as("lv-a", s, accessible=True)
    assert took < 5, f"pick-up took {took:.1f}s"

    # lv-a itself is removed -> its capture is stopped (cameras dropped)
    fa.remove_worker_now(conn, world["hls"], "lv-a", [s], "test")
    time.sleep(4)                                # > 3 version checks
    assert len(runs) == 2                        # capture stopped, no restart with an empty list
    stop.set()
    th.join(timeout=10)
    conn.close()


def _dummy_producer(cfg, queues, session_file, slot, fb):
    d = os.environ["FLEET_TEST_PRODUCER_DIR"]
    open(os.path.join(d, f"{cfg['camera_id_pk']}.{os.getpid()}"), "w").close()
    time.sleep(3600)


def _alive(pid):
    try:
        return open(f"/proc/{pid}/status").read().split("State:")[1].split()[0] not in ("Z", "X")
    except Exception:
        return False


@needs_db
def test_rtsp_session_picks_up_and_closes_cameras_live(world, monkeypatch, tmp_path):
    m = _load_master_pipeline()
    s = slot_of(world, "rtsp", 2)
    conn = _db()
    W = ["ls-a", "ls-b", "ls-c", "ls-d"]
    fa.set_allocation(conn, world["rtsp"], W, "test")
    _exec("DELETE FROM camera_worker_assignment WHERE exam_id=%s AND exam_date=%s AND shift_id=%s AND link_type=%s", s)
    fa.apply_op(conn, s, "sync", W, "test")
    _slot_env(monkeypatch, s, "ls-a")
    monkeypatch.setenv("FLEET_TEST_PRODUCER_DIR", str(tmp_path))

    class Conf:
        def __init__(self, *_a): pass
        def get(self): return {"fake_script": {"windows": [{}]}}

    monkeypatch.setattr(m, "_SessionConfig", Conf)
    monkeypatch.setattr(m, "_window_parts", lambda sc, w: (0, time.time() + 3600))
    monkeypatch.setattr(m, "_session_active", lambda *a, **k: ["fake_script"])
    monkeypatch.setattr(m, "session_producer", _dummy_producer)
    monkeypatch.setattr(m, "SESSION_MAX_STREAMS", 2000)
    monkeypatch.setattr(m, "SESSION_START_STAGGER_S", 0.0)
    monkeypatch.setattr(m, "SESSION_RELOAD_S", 1.0)
    monkeypatch.setattr(m, "get_server_token", lambda srv: True)
    m.STOP = False

    def running():
        out = {}
        for f in os.listdir(tmp_path):
            cam, pid = f.split(".")
            if _alive(int(pid)):
                out.setdefault(int(cam), []).append(int(pid))
        return out

    th = threading.Thread(target=m.run_rtsp_session, args=(s[0], s[2]), daemon=True)
    th.start()
    mine0 = load_as("ls-a", s, accessible=True)
    _wait(lambda: set(running()) == mine0, timeout=60)

    fa.remove_worker_now(conn, world["rtsp"], "ls-b", [s], "test")
    mine1 = load_as("ls-a", s, accessible=True)
    assert mine1 > mine0
    took = _wait(lambda: set(running()) == mine1, timeout=60)
    assert took < 10, f"pick-up took {took:.1f}s"

    # move cameras AWAY from ls-a: re-add ls-b and rebalance -> ls-a's lost streams close at once
    fa.set_allocation(conn, world["rtsp"], ["ls-a", "ls-b", "ls-c", "ls-d"], "test")
    fa.apply_op(conn, s, "rebalance", ["ls-a", "ls-b", "ls-c", "ls-d"], "test")
    mine2 = load_as("ls-a", s, accessible=True)
    assert mine2 < mine1
    took = _wait(lambda: set(running()) == mine2, timeout=60)
    assert took < 15, f"close took {took:.1f}s"
    assert all(len(p) == 1 for p in running().values())   # never two streams for one camera
    m.STOP = True
    th.join(timeout=30)
    conn.close()
