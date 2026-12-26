"""HLS_CAPTURE=segment + HLS_DETECTORS=N (21 Dec 2026, HLS_implementation_plan_20261221.pdf WP1-WP4).

Unit tests (no GPU, no network) plus a local synthetic-HLS harness on 127.0.0.1 (real ffmpeg segments, real
SegmentReader, fake detector queues). Run: venv/bin/python -m pytest tests/test_hls_multidetector.py -q
"""
import http.server
import os
import queue
import shutil
import socketserver
import subprocess
import sys
import threading
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "detection"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "detection", "pipeline"))

from workers.hls_shards import ShardMap, ShardRouter, parse_weights, cam_key, DEFAULT_WEIGHTS  # noqa: E402
from pipeline import master_pipeline as P  # noqa: E402

HAVE_FFMPEG = shutil.which("ffmpeg") is not None


@pytest.fixture(autouse=True)
def _no_live_cadence(monkeypatch):
    """Importing master_pipeline loads this server's results/hls_settings.env; its per-analytic cadences
    (HLS_CADENCE_<SCRIPT>_S) must not change what the tests see."""
    for k in [k for k in os.environ if k.startswith("HLS_CADENCE_")]:
        monkeypatch.delenv(k)


# ── ShardMap ─────────────────────────────────────────────────────────────────
def _cams(n, scripts, start=0):
    return [{"ch_no": str(start + i), "enabled_scripts": list(scripts)} for i in range(n)]


def test_weights_parse():
    w = parse_weights("proximity:6, chair_seat:3,bad,x:y")
    assert w == {"proximity": 6.0, "chair_seat": 3.0, "default": 1.0}


def test_shards_balanced_lab_and_outside():
    """200 lab cameras (proximity + phone + invigilator) and 54 outside (crowd) over 4 detectors: even load."""
    s = ShardMap(4, parse_weights(DEFAULT_WEIGHTS))
    cams = _cams(200, ["proximity", "phone", "invigilator"]) + _cams(54, ["crowd"], start=1000)
    s.assign(cams)
    assert max(s.load) / min(s.load) <= 1.15
    lab = [s.of[cam_key(c)] for c in cams[:200]]
    assert all(lab.count(i) >= 45 for i in range(4))          # heavy cameras spread, not piled on one


def test_shards_sticky_across_refreshes_and_new_goes_to_least_loaded():
    s = ShardMap(3)
    cams = _cams(30, ["phone"])
    s.assign(cams)
    before = dict(s.of)
    s.assign(cams + _cams(1, ["phone"], start=500))           # refresh with one new camera
    assert all(s.of[k] == v for k, v in before.items())       # nobody moved
    assert s.load[s.of["500"]] == max(s.load)                  # it went where there was room (ties: lowest)
    s.remove("0")
    assert "0" not in s.of and abs(sum(s.load) - 30) < 1e-9


def test_shards_unknown_key_is_still_sticky():
    s = ShardMap(4)
    assert s.queue_index("x") == s.queue_index("x")


def test_router_full_raises_and_counts():
    s = ShardMap(2)
    s.assign(_cams(2, ["phone"]))
    qs = [queue.Queue(maxsize=1), queue.Queue(maxsize=1)]
    r = ShardRouter(qs, s)
    k0 = [k for k, i in s.of.items() if i == 0][0]
    r.put({"ch_no": k0}, timeout=0.01)
    with pytest.raises(queue.Full):
        r.put({"ch_no": k0}, timeout=0.01)
    st = r.take_stats()
    assert st[0] == (1, 1, 1) and st[1] == (0, 0, 0)
    assert r.take_stats()[0][:2] == (0, 0)                     # counters reset


def test_router_same_camera_same_queue():
    s = ShardMap(3)
    s.assign(_cams(9, ["phone"]))
    qs = [queue.Queue() for _ in range(3)]
    r = ShardRouter(qs, s)
    for _ in range(5):
        for i in range(9):
            r.put({"ch_no": str(i)})
    for qi, q in enumerate(qs):
        got = set()
        while not q.empty():
            got.add(q.get()["ch_no"])
        assert all(s.of[k] == qi for k in got)


# ── cadence router ───────────────────────────────────────────────────────────
def _feed(due, stamps):
    out = []
    for t in stamps:
        a, b = due(t)
        if a or b:
            out.append((t, tuple(a), tuple(b)))
    return out


def test_cadence_defaults_equal_today(monkeypatch):
    """Defaults: seat every picture, every other analytic and the side queue every 3 s of video."""
    monkeypatch.setattr(P, "HLS_CADENCE_DEFAULT_S", 3.0)
    monkeypatch.setattr(P, "HLS_CADENCE_SIDE_S", 3.0)
    out = _feed(P._hls_cadence_router(["phone", "proximity"], ["monitor_tamper"]), [float(t) for t in range(60)])
    assert [o[0] for o in out] == [float(t) for t in range(0, 60, 3)]
    assert all(o[1] == ("phone", "proximity") and o[2] == ("monitor_tamper",) for o in out)
    seat = _feed(P._hls_cadence_router(["chair_seat", "phone"], []), [float(t) for t in range(12)])
    assert len(seat) == 12 and sum("phone" in o[1] for o in seat) == 4


def test_cadence_override_and_gap_gives_one_packet(monkeypatch):
    monkeypatch.setattr(P, "HLS_CADENCE_DEFAULT_S", 3.0)
    monkeypatch.setenv("HLS_CADENCE_PROXIMITY_S", "15")
    out = _feed(P._hls_cadence_router(["phone", "proximity"], []), [float(t) for t in range(60)])
    assert sum("proximity" in o[1] for o in out) == 4 and sum("phone" in o[1] for o in out) == 20
    gap = _feed(P._hls_cadence_router(["phone"], []), [0.0, 1.0, 41.0, 42.0, 43.0, 44.0])
    assert [o[0] for o in gap] == [0.0, 41.0, 44.0]           # 40 s hole -> one picture, not a burst


def test_reader_fps(monkeypatch):
    monkeypatch.setattr(P, "HLS_CADENCE_DEFAULT_S", 3.0)
    monkeypatch.setattr(P, "HLS_CADENCE_SIDE_S", 3.0)
    assert P._hls_reader_fps(["chair_seat"], []) is None       # seat: reader default (1/s)
    assert abs(P._hls_reader_fps(["phone"], []) - 1 / 3) < 1e-9
    monkeypatch.setenv("HLS_CADENCE_PHONE_S", "10")
    assert abs(P._hls_reader_fps(["phone"], ["monitor_tamper"]) - 1 / 3) < 1e-9   # side keeps 3 s


# ── per-camera supervisor (segment mode) ─────────────────────────────────────
def test_supervisor_segment_mode_touches_only_changed_cameras(monkeypatch):
    starts, stops = [], []

    def fake_capture(cfg, ev, uq, sq, state=None):
        starts.append((cfg["ch_no"], tuple(cfg["enabled_scripts"])))
        ev.wait()
        stops.append(cfg["ch_no"])

    monkeypatch.setattr(P, "HLS_CAPTURE", "segment")
    monkeypatch.setattr(P, "_hls_segment_capture", fake_capture)
    monkeypatch.setattr(P, "_fleet_version", lambda: None)
    monkeypatch.setattr(P, "_publish_camera_count", lambda *a, **k: None)
    from workers import hls_scheduler as H
    monkeypatch.setattr(H, "HLS_RR_STAGGER", 0.0)

    rows = [[{"ch_no": "1", "script_code": "phone"}, {"ch_no": "2", "script_code": "phone"}]]
    cfgs, _ = P._hls_collapse(rows[0], {"phone", "proximity"}, set())
    stop = threading.Event()
    shards = ShardMap(2)
    t = threading.Thread(target=P._hls_capture_supervisor,
                         args=(cfgs, lambda: rows[0], stop, None, {}, {"phone", "proximity"}, set()),
                         kwargs={"interval": 0.2, "shards": shards}, daemon=True)
    t.start()
    time.sleep(0.5)
    assert sorted(s[0] for s in starts) == ["1", "2"]
    rows[0] = rows[0] + [{"ch_no": "3", "script_code": "phone"}, {"ch_no": "2", "script_code": "proximity"}]
    time.sleep(0.8)
    stop.set()
    t.join(timeout=5)
    time.sleep(0.2)
    assert [s for s in starts if s[0] == "1"] == [("1", ("phone",))]            # camera 1 never restarted
    assert ("3", ("phone",)) in starts                                          # new camera started alone
    assert ("2", ("phone", "proximity")) in starts                              # widened camera restarted
    assert set(shards.of) == {"1", "2", "3"}
    assert sorted(stops) == ["1", "2", "2", "3"]                                 # old 2 stopped, all stopped at end


# ── local synthetic-HLS harness: real segments, real reader, 2 fake detectors ──
SEG_S = 2


@pytest.fixture(scope="module")
def hls_server(tmp_path_factory):
    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg missing")
    d = tmp_path_factory.mktemp("hls")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=10", "-t", str(3 * SEG_S), "-c:v", "libx264", "-preset", "ultrafast",
                    "-g", "10", "-f", "segment", "-segment_time", str(SEG_S), "-reset_timestamps", "1",
                    str(d / "clip_%d.ts")], check=True)
    t0 = time.time()

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.endswith(".m3u8"):
                seq = int((time.time() - t0) / SEG_S) + 10
                body = f"#EXTM3U\n#EXT-X-TARGETDURATION:{SEG_S}\n#EXT-X-MEDIA-SEQUENCE:{seq}\n" + "".join(
                    f"#EXTINF:{SEG_S}.0,\nseg_{s}.ts\n" for s in range(seq, seq + 3))
                data, ctype = body.encode(), "application/vnd.apple.mpegurl"
            else:
                n = int(self.path.rsplit("_", 1)[1].split(".")[0]) % 3
                data, ctype = (d / f"clip_{n}.ts").read_bytes(), "video/mp2t"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_harness_segment_capture_two_detectors(hls_server, monkeypatch, tmp_path):
    import types
    from app import clip_store
    monkeypatch.setattr(clip_store, "ROOT", str(tmp_path))           # throttle lock file lives here
    fake = types.ModuleType("tcs_hls_utils")                          # never touch the real module cache
    fake.extract_hls_streaming_url = lambda u: u
    monkeypatch.setitem(sys.modules, "tcs_hls_utils", fake)
    monkeypatch.setattr(P, "_frame_archive", None)
    monkeypatch.setattr(P, "HLS_CADENCE_DEFAULT_S", 2.0)
    monkeypatch.setattr(P, "HLS_CADENCE_SIDE_S", 2.0)
    monkeypatch.setattr(P, "_clip_records", lambda cfg: False)

    n = 6
    cfgs = [{"ch_no": str(i), "camera_id": f"cam{i}", "exam_id": "57", "shift_id": "197", "tc_code": "TC",
             "cctv_url": f"{hls_server}/cam{i}/index.m3u8", "enabled_scripts": ["phone", "proximity"],
             "side_scripts": ["monitor_tamper"]} for i in range(n)]
    shards = ShardMap(2)
    shards.assign(cfgs)
    det_q = [queue.Queue(maxsize=1000), queue.Queue(maxsize=1000)]
    router = ShardRouter(det_q, shards)
    side_q = {"monitor_tamper": queue.Queue(maxsize=1000)}
    cams = P._HlsCameraSet(P._hls_segment_capture, (router, side_q))
    import resource
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    stop = threading.Event()
    cams.start_many(cfgs, stop, gap=0.05)
    time.sleep(14)
    t_stop = time.time()
    cams.stop_all()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)

    per_det = []
    for qi, q in enumerate(det_q):
        pkts = []
        while not q.empty():
            pkts.append(q.get())
        per_det.append(pkts)
        assert all(shards.of[str(p["ch_no"])] == qi for p in pkts)       # sticky routing
    by_cam = {}
    for p in per_det[0] + per_det[1]:
        by_cam.setdefault(p["ch_no"], []).append(p["captured_at"])
    assert sorted(by_cam) == [str(i) for i in range(n)]                    # every camera delivered
    for st in by_cam.values():
        gaps = [b - a for a, b in zip(st, st[1:])]
        assert len(st) >= 3 and all(g >= 1.9 for g in gaps)                 # cadence held on the video clock
    assert side_q["monitor_tamper"].qsize() >= 3 * n
    cpu = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
    print(f"\n[harness] {n} cameras, 14 s: packets {sum(map(len, by_cam.values()))}, "
          f"per detector {[len(x) for x in per_det]}, CPU {cpu:.1f}s ({100 * cpu / 14 / n:.1f}% of a core per camera)")
    time.sleep(1.0)
    with P._hls_unified_stats_lock:
        assert P._hls_unified_stats["streams_live"] == 0                    # every reader stopped
    assert time.time() - t_stop < 15


def test_unified_worker_named_session_stats_line(monkeypatch):
    """N detectors pass session={"name", "max_age_s"}: the stats line must not need the RTSP session's load arrays,
    and stale pictures are dropped."""
    import numpy as np
    import unified_detector as U
    monkeypatch.setattr(U, "STATS_EVERY_S", 0.0)
    q = queue.Queue()
    q.put({"frame": np.zeros((8, 8, 3), np.uint8), "captured_at": time.time() - 100, "enabled_scripts": [],
           "ch_no": "1", "device_id": "d"})                        # stale -> dropped
    q.put({"frame": np.zeros((8, 8, 3), np.uint8), "captured_at": time.time(), "enabled_scripts": [],
           "ch_no": "1", "device_id": "d"})
    q.put(None)
    U.unified_worker(q, [], {"name": "hls-1", "max_age_s": 20})       # returns on the sentinel, no exception


def test_settings_file_overrides_only_hls_keys(tmp_path, monkeypatch):
    f = tmp_path / "hls_settings.env"
    f.write_text("# canary\nHLS_CAPTURE=segment\nHLS_DETECTORS=2\nDB_PASSWORD=x\nUNIFIED_GPU_MEMORY_FRACTION=0.2\n")
    monkeypatch.setenv("HLS_SETTINGS_FILE", str(f))
    monkeypatch.delenv("DB_PASSWORD", raising=False)
    for k in ("HLS_CAPTURE", "HLS_DETECTORS", "UNIFIED_GPU_MEMORY_FRACTION"):
        monkeypatch.delenv(k, raising=False)
    got = P._load_hls_settings_file()
    assert got == {"HLS_CAPTURE": "segment", "HLS_DETECTORS": "2", "UNIFIED_GPU_MEMORY_FRACTION": "0.2"}
    assert os.environ["HLS_CAPTURE"] == "segment" and "DB_PASSWORD" not in os.environ
    monkeypatch.setenv("HLS_SETTINGS_FILE", str(tmp_path / "missing.env"))
    assert P._load_hls_settings_file() == {}
