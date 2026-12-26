"""Detection video clips (21 Dec 2026): chunk selection, real ffmpeg cut, recorder rules, login check.

Run: venv/bin/python -m pytest tests/test_clips.py -q
"""
import base64
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from datetime import datetime, timedelta

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "detection"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "detection", "pipeline"))

from app import clip_store  # noqa: E402
import clip_recorder as cr  # noqa: E402

HAVE_FFMPEG = shutil.which("ffmpeg") is not None


# ── window + chunk selection ─────────────────────────────────────────────────

def test_window_is_three_minutes_by_default():
    c = datetime(2026, 12, 21, 9, 30, 0)
    s, e = clip_store.window(c)
    assert (c - s).total_seconds() == 90 and (e - c).total_seconds() == 90


def _names(*hms):
    return [f"/x/{h}.ts" for h in hms]


def test_select_chunks_overlap():
    d = "2026-12-21"
    paths = _names("09-28-00", "09-29-00", "09-30-00", "09-31-00", "09-32-00", "09-33-00")
    s, e = clip_store.window(datetime(2026, 12, 21, 9, 30, 30))      # 09:29:00 .. 09:32:00
    got = [os.path.basename(p) for _, p in clip_store.select_chunks(paths, d, s, e)]
    assert got == ["09-29-00.ts", "09-30-00.ts", "09-31-00.ts"]


def test_select_chunks_mid_minute_reconnect_and_gap():
    d = "2026-12-21"
    paths = _names("09-29-00", "09-29-40", "09-31-00", "junk.ts")    # 09-30 missing (outage)
    s, e = datetime(2026, 12, 21, 9, 29, 50), datetime(2026, 12, 21, 9, 31, 10)
    got = [os.path.basename(p) for _, p in clip_store.select_chunks(paths, d, s, e)]
    assert got == ["09-29-40.ts", "09-31-00.ts"]                    # 09-29-00 ends at 09:29:40


def test_select_chunks_none():
    s, e = clip_store.window(datetime(2026, 12, 21, 12, 0, 0))
    assert clip_store.select_chunks(_names("09-00-00"), "2026-12-21", s, e) == []


def test_local_chunk_paths_any_tc_folder(tmp_path):
    rel = clip_store.camera_rel(57, "2026-12-21", 197, "TC 1/x", "CH-9")
    os.makedirs(tmp_path / rel)
    (tmp_path / rel / "09-30-00.ts").write_bytes(b"x")
    other = clip_store.camera_rel(57, "2026-12-21", 197, "OTHER", "CH-9")
    os.makedirs(tmp_path / other)
    (tmp_path / other / "09-31-00.ts").write_bytes(b"x")
    got = sorted(os.path.basename(p) for p in clip_store.local_chunk_paths(str(tmp_path), 57, "2026-12-21", 197, "CH-9"))
    assert got == ["09-30-00.ts", "09-31-00.ts"]
    assert "/" not in clip_store.slug("TC 1/x", 40, "x")


# ── real ffmpeg: chunks -> 3-minute clip ─────────────────────────────────────

def _make_chunk(path, seconds=60):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", f"testsrc=size=160x120:rate=5:duration={seconds}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-g", "10", "-f", "mpegts", str(path)], check=True)


def _duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                       stdout=subprocess.PIPE, check=True)
    return float(r.stdout.decode().strip())


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg missing")
def test_build_clip_three_minutes(tmp_path):
    rel = clip_store.camera_rel(57, "2026-12-21", 197, "TC1", "CH1")
    d = tmp_path / rel
    os.makedirs(d)
    for hm in ("09-28-00", "09-29-00", "09-30-00", "09-31-00", "09-32-00"):
        _make_chunk(d / f"{hm}.ts")
    out = tmp_path / "clip.mp4"
    s, e = clip_store.window(datetime(2026, 12, 21, 9, 30, 30))
    assert clip_store.clip_from_local(str(tmp_path), 57, "2026-12-21", 197, "CH1", s, e, str(out))
    assert abs(_duration(out) - 180) < 2.5


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg missing")
def test_build_clip_partial_and_missing(tmp_path):
    rel = clip_store.camera_rel(57, "2026-12-21", 197, "TC1", "CH2")
    os.makedirs(tmp_path / rel)
    _make_chunk(tmp_path / rel / "09-30-00.ts")                      # only one minute recorded
    out = tmp_path / "p.mp4"
    s, e = clip_store.window(datetime(2026, 12, 21, 9, 30, 30))
    assert clip_store.clip_from_local(str(tmp_path), 57, "2026-12-21", 197, "CH2", s, e, str(out))
    assert 55 < _duration(out) < 62
    assert not clip_store.clip_from_local(str(tmp_path), 57, "2026-12-21", 197, "NOPE", s, e, str(tmp_path / "n.mp4"))


# ── recorder rules ───────────────────────────────────────────────────────────

def cam(ch, script="invigilator", pk=None, lt="HLS"):
    return {"cctv_url": f"http://x/{ch}", "ch_no": ch, "camera_id": ch, "camera_id_pk": str(pk or abs(hash(ch)) % 10**6),
            "script_code": script, "tc_code": "TC1", "exam_id": 57, "shift_id": 197, "link_type": lt}


def test_only_intruder_and_invigilator_hls_cameras():
    r = cr.ClipRecorder(57, 197)
    got = r._wanted([cam("A", "invigilator"), cam("B", "intruder"), cam("C", "phone"), cam("D", "proximity"),
                     cam("E", "invigilator", lt="RTSP"), cam("A", "phone"), {"ch_no": "F", "script_code": "intruder"}])
    assert sorted(got) == ["A", "B"]


def test_job_without_those_scripts_does_not_record(monkeypatch):
    monkeypatch.setattr(cr, "enabled", lambda: True)
    monkeypatch.setattr(cr.shutil, "which", lambda x: "/usr/bin/ffmpeg")
    assert cr.start_recorder([cam("A", "phone"), cam("B", "furniture")], 57, 197) is None


def test_enable_by_on_file(tmp_path, monkeypatch):
    monkeypatch.setattr(cr, "ENV_ENABLED", False)
    monkeypatch.setattr(clip_store, "ROOT", str(tmp_path))
    assert not cr.enabled()
    (tmp_path / ".on").write_text("")
    assert cr.enabled()


def test_category_filter(monkeypatch):
    monkeypatch.setattr(cr, "ALL_CATEGORIES", False)
    monkeypatch.setattr(cr, "CATEGORIES", ["inside lab"])
    monkeypatch.setattr(cr, "_lookup_categories", lambda pks: {1: "inside lab", 2: "outside"})
    r = cr.ClipRecorder(57, 197)
    assert sorted(r._wanted([cam("A", pk=1), cam("B", pk=2)])) == ["A"]


def test_in_window():
    b = ("09:00:00", "11:00:00")
    d = datetime(2026, 12, 21)
    assert not cr.in_window(b, d.replace(hour=8, minute=59))
    assert cr.in_window(b, d.replace(hour=9))
    assert cr.in_window(b, d.replace(hour=11, minute=2))             # + CLIP_AFTER_S + 60
    assert not cr.in_window(b, d.replace(hour=11, minute=3))
    assert cr.in_window(None, d)                                     # unknown shift: record
    assert cr.in_window(("23:00:00", "01:00:00"), d.replace(hour=0, minute=30))


class FakeProc:
    started = []

    def __init__(self, cmd, **kw):
        self.cmd, self.rc = cmd, None
        FakeProc.started.append(self)

    def poll(self):
        return self.rc

    @property
    def returncode(self):
        return self.rc

    def send_signal(self, s):
        self.rc = 0

    def wait(self, timeout=None):
        return self.rc

    def kill(self):
        self.rc = -9


@pytest.fixture
def fake_ffmpeg(tmp_path, monkeypatch):
    FakeProc.started = []
    monkeypatch.setattr(clip_store, "ROOT", str(tmp_path))
    monkeypatch.setattr(cr.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(cr, "RETRY_S", 0.1)
    monkeypatch.setattr(cr, "RESOLVE_GAP_S", 0.01)
    monkeypatch.setitem(sys.modules, "tcs_hls_utils", types.SimpleNamespace(extract_hls_streaming_url=lambda u: u + ".m3u8"))
    return tmp_path


def _live(procs):
    return [p for p in procs if p.rc is None]


def _wait_for(cond, t=5):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_one_recorder_per_camera_per_host(fake_ffmpeg):
    r1, r2 = cr.ClipRecorder(57, 197), cr.ClipRecorder(57, 197)
    r1.start([cam("A"), cam("B")])
    assert _wait_for(lambda: len(_live(FakeProc.started)) == 2)
    r2.start([cam("A"), cam("C")])                                   # A is already recorded by r1
    assert _wait_for(lambda: len(_live(FakeProc.started)) == 3)
    time.sleep(0.5)
    urls = sorted(p.cmd[p.cmd.index("-i") + 1] for p in _live(FakeProc.started))
    assert urls == ["http://x/A.m3u8", "http://x/B.m3u8", "http://x/C.m3u8"]
    r1.stop()                                                        # r2 takes A over within ~5 s
    assert _wait_for(lambda: sorted(p.cmd[p.cmd.index("-i") + 1] for p in _live(FakeProc.started))
                     == ["http://x/A.m3u8", "http://x/C.m3u8"], t=10)
    r2.stop()
    assert _wait_for(lambda: not _live(FakeProc.started))


def test_moved_camera_stops_after_two_refreshes(fake_ffmpeg):
    r = cr.ClipRecorder(57, 197)
    r.start([cam("A"), cam("B")])
    assert _wait_for(lambda: len(_live(FakeProc.started)) == 2)
    r.refresh([cam("A")])                                            # B missing once: keeps recording
    time.sleep(0.3)
    assert len(_live(FakeProc.started)) == 2
    r.refresh([cam("A"), cam("B"), cam("D")])                        # B back; D new
    assert _wait_for(lambda: len(_live(FakeProc.started)) == 3)
    r.refresh([cam("A")])
    r.refresh([cam("A")])                                            # B and D gone twice -> stopped
    assert _wait_for(lambda: [p.cmd[p.cmd.index("-i") + 1] for p in _live(FakeProc.started)] == ["http://x/A.m3u8"])
    assert sorted(r.threads) == ["A"]
    r.stop()


def test_off_file_pauses(fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(cr, "_pause_cache", {"t": 0.0, "why": None})
    (fake_ffmpeg / ".off").write_text("")
    r = cr.ClipRecorder(57, 197)
    r.start([cam("A")])
    time.sleep(0.5)
    assert not FakeProc.started
    r.stop()


def test_shift_window_mode_waits(fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(cr, "WINDOW_MODE", "shift")
    monkeypatch.setattr(cr, "_lookup_shift", lambda sid: ("00:00:00", "00:00:01"))   # long over
    monkeypatch.setattr(cr, "POST_S", 0)
    r = cr.ClipRecorder(57, 197)
    r.start([cam("A")])
    time.sleep(0.5)
    assert not FakeProc.started
    r.stop()


def test_output_layout(fake_ffmpeg):
    r = cr.ClipRecorder(57, 197)
    r.start([cam("CH-7")])
    assert _wait_for(lambda: FakeProc.started)
    out = FakeProc.started[0].cmd[-1]
    date = datetime.now().strftime("%Y-%m-%d")
    assert out == os.path.join(str(fake_ffmpeg), clip_store.camera_rel(57, date, 197, "TC1", "CH-7"), "%H-%M-%S.ts")
    r.stop()


# ── login check on /detection-clip ───────────────────────────────────────────

def _jwt(secret, payload):
    enc = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()
    h = enc(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    p = enc(json.dumps(payload).encode())
    s = enc(hmac.new(secret.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest())
    return f"{h}.{p}.{s}"


def test_verify_login(monkeypatch):
    from fastapi import HTTPException
    from app import fleet_api
    monkeypatch.setenv("FLEET_JWT_SECRET", "s3cret")
    ok = _jwt("s3cret", {"id": 5, "exp": time.time() + 60})
    assert fleet_api.verify_login(f"Bearer {ok}")["id"] == 5
    for bad in (None, "Bearer x.y.z", f"Bearer {_jwt('other', {'id': 5})}",
                f"Bearer {_jwt('s3cret', {'id': 5, 'exp': time.time() - 5})}"):
        with pytest.raises(HTTPException) as e:
            fleet_api.verify_login(bad)
        assert e.value.status_code == 401


def test_portal_lookups_one_at_a_time_with_gap(fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(cr, "RESOLVE_GAP_S", 0.3)
    stamps = []
    monkeypatch.setitem(sys.modules, "tcs_hls_utils", types.SimpleNamespace(
        extract_hls_streaming_url=lambda u: (stamps.append(time.time()), u + ".m3u8")[1]))
    r = cr.ClipRecorder(57, 197)
    r.start([cam(c) for c in "ABCD"])
    assert _wait_for(lambda: len(stamps) == 4, t=5)
    gaps = [b - a for a, b in zip(sorted(stamps), sorted(stamps)[1:])]
    assert min(gaps) >= 0.28                                         # never two lookups together
    r.stop()


def test_failed_lookup_backs_off(fake_ffmpeg, monkeypatch):
    monkeypatch.setattr(cr, "FAIL_BACKOFF_S", 0.5)
    calls = []
    monkeypatch.setitem(sys.modules, "tcs_hls_utils", types.SimpleNamespace(
        extract_hls_streaming_url=lambda u: calls.append(time.time())))  # always None = portal refused
    r = cr.ClipRecorder(57, 197)
    r.start([cam("A")])
    time.sleep(2.2)
    r.stop()
    assert 2 <= len(calls) <= 3                                      # 0, +0.5, +1.0(+jitter) ... not every 0.1 s
    assert not FakeProc.started


# ── segment flow: reader -> SegmentSink -> minute files -> 3-minute clip ─────

class _Resp:
    def __init__(self, status, text="", content=b"", url=""):
        self.status_code, self.text, self.content, self.url = status, text, content, url


class _FakeHTTP:
    def __init__(self, playlist, segs):
        self.playlist, self.segs = playlist, segs

    def get(self, url, timeout=None):
        if url.endswith(".m3u8"):
            return _Resp(200, self.playlist, url=url)
        return _Resp(200, content=self.segs[url.rsplit("/", 1)[1]], url=url)


def test_segment_reader_hands_over_every_segment(monkeypatch):
    from workers import hls_segment_reader as hsr
    monkeypatch.setattr(hsr, "decode_segment", lambda data, pos, dur, ns, fps: ([], ns))
    pl = "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXT-X-MEDIA-SEQUENCE:5\n" + "".join(
        f"#EXTINF:10.0,\ns{i}.ts\n" for i in (5, 6, 7))
    got = []
    r = hsr.SegmentReader(lambda: "http://h/x.m3u8", lambda f, s: None, clock=lambda: 1000.0,
                          http=_FakeHTTP(pl, {f"s{i}.ts": f"D{i}".encode() for i in (5, 6, 7)}),
                          on_segment=lambda seq, ws, dur, data: got.append((seq, ws, dur, data)))
    r.url = "http://h/x.m3u8"
    r.poll()                                   # start: last 2 segments
    assert [(g[0], g[3]) for g in got] == [(6, b"D6"), (7, b"D7")]
    assert got[1][1] - got[0][1] == 10.0       # wall starts follow the stream timeline


def _sink_root(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_store, "ROOT", str(tmp_path))
    monkeypatch.setattr(cr, "_pause_cache", {"t": 0.0, "why": None})


def _drain():
    t = time.time()
    while not cr._seg_q.empty() and time.time() - t < 5:
        time.sleep(0.02)
    time.sleep(0.1)


def test_segment_sink_minute_files_and_gaps(tmp_path, monkeypatch):
    _sink_root(tmp_path, monkeypatch)
    base = datetime(2026, 12, 21, 9, 30, 4).timestamp()
    s = cr.SegmentSink(57, 197, "TC1", "C1")
    for i, seq in enumerate([1, 2, 3, 4, 5, 6, 7]):                # 09:30:04 .. 09:31:04, 10 s each
        s.on_segment(seq, base + 10 * i, 10, f"<{seq}>".encode())
    s.on_segment(9, base + 80, 10, b"<9>")                         # seq 8 lost -> new file
    s.close()
    _drain()
    d = tmp_path / clip_store.camera_rel(57, "2026-12-21", 197, "TC1", "C1")
    files = sorted(os.listdir(d))
    assert files == ["09-30-04.ts", "09-31-04.ts", "09-31-24.ts"]
    assert (d / "09-30-04.ts").read_bytes() == b"<1><2><3><4><5><6>"
    assert (d / "09-31-04.ts").read_bytes() == b"<7>"
    assert (d / "09-31-24.ts").read_bytes() == b"<9>"


def test_segment_sink_one_writer_per_camera(tmp_path, monkeypatch):
    _sink_root(tmp_path, monkeypatch)
    base = datetime(2026, 12, 21, 9, 30, 0).timestamp()
    a, b = cr.SegmentSink(57, 197, "TC1", "C2"), cr.SegmentSink(57, 197, "TC1", "C2")
    a.on_segment(1, base, 10, b"A")
    _drain()
    b.on_segment(1, base, 10, b"B")                                 # second job, same camera: not written
    a.on_segment(2, base + 10, 10, b"A")
    a.close(); b.close()
    _drain()
    d = tmp_path / clip_store.camera_rel(57, "2026-12-21", 197, "TC1", "C2")
    assert (d / "09-30-00.ts").read_bytes() == b"AA"


def test_segment_sink_off_file(tmp_path, monkeypatch):
    _sink_root(tmp_path, monkeypatch)
    (tmp_path / ".off").write_text("")
    s = cr.SegmentSink(57, 197, "TC1", "C3")
    s.on_segment(1, datetime(2026, 12, 21, 9, 0).timestamp(), 10, b"x")
    s.close()
    _drain()
    assert not os.path.exists(tmp_path / "57")


def test_records_camera_rules(monkeypatch):
    monkeypatch.setattr(cr, "enabled", lambda: True)
    assert cr.records_camera({"enabled_scripts": ["phone", "invigilator"], "link_type": "HLS"})
    assert cr.records_camera({"enabled_scripts": ["intruder"]})
    assert not cr.records_camera({"enabled_scripts": ["phone", "proximity"]})
    assert not cr.records_camera({"enabled_scripts": ["invigilator"], "link_type": "RTSP"})
    monkeypatch.setattr(cr, "enabled", lambda: False)
    assert not cr.records_camera({"enabled_scripts": ["invigilator"]})


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg missing")
def test_segment_flow_end_to_end_three_minute_clip(tmp_path, monkeypatch):
    """Real 10 s MPEG-TS segments (continuous timestamps, like an HLS stream) -> sink -> 3-minute clip."""
    _sink_root(tmp_path, monkeypatch)
    src = tmp_path / "src"
    os.makedirs(src)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "testsrc=size=160x120:rate=5:duration=300", "-c:v", "libx264", "-preset", "ultrafast",
                    "-g", "10", "-f", "segment", "-segment_time", "10", "-segment_format", "mpegts",
                    str(src / "s%03d.ts")], check=True)
    segs = sorted(os.listdir(src))
    base = datetime(2026, 12, 21, 9, 28, 0).timestamp()
    s = cr.SegmentSink(57, 197, "TC1", "CAM")
    for i, n in enumerate(segs):
        s.on_segment(i + 1, base + 10 * i, 10, (src / n).read_bytes())
    s.close()
    _drain()
    out = tmp_path / "clip.mp4"
    st, en = clip_store.window(datetime(2026, 12, 21, 9, 30, 30))
    assert clip_store.clip_from_local(str(tmp_path), 57, "2026-12-21", 197, "CAM", st, en, str(out))
    assert abs(_duration(out) - 180) < 3


# ── 23 Dec 2026: length per detection type, 20 s wait, cut at Accept (app/clip_server.py) ─────────────────────

def test_only_invigilator_has_its_own_length():
    c = datetime(2026, 12, 22, 9, 50, 36)
    assert clip_store.window_for("invigilator_detection", c) == (datetime(2026, 12, 22, 9, 45, 36),
                                                                 datetime(2026, 12, 22, 9, 50, 46))
    for t in ("intruder_detection", "phone_detection", "crowd_five_invigilator_detection", "", None):
        assert clip_store.window_for(t, c) == clip_store.window(c)


def test_cache_name_tells_lengths_apart(monkeypatch):
    assert clip_store.cache_name("u", "phone_detection") == "u.mp4"
    assert clip_store.cache_name("u", "invigilator_detection") == "u_b300a10.mp4"
    monkeypatch.setattr(clip_store, "CLIP_BEFORE_INVIGILATOR_S", 90)      # rollback setting: old clips again
    monkeypatch.setattr(clip_store, "CLIP_AFTER_INVIGILATOR_S", 90)
    assert clip_store.cache_name("u", "invigilator_detection") == "u.mp4"


@pytest.fixture
def srv(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import clip_server as cs, fleet_api
    st = types.SimpleNamespace(cs=cs, now=datetime(2026, 12, 22, 10, 0, 0), length=310.0, cuts=[], cache=tmp_path,
                               row={"exam_id": 57, "shift_id": 197, "tc_code": "1", "ch_code": "C", "gpu_id": 5,
                                    "date_time": "22/12/2026 09:50:36", "accepted_by_client": 1,
                                    "detection_type": "invigilator_detection"}, source="hls")

    def cut(root, exam, date, shift, ch, start, end, out):
        if st.length is None:
            return False
        st.cuts.append((start, end))
        with open(out, "wb") as f:
            f.write(b"video")
        return True
    monkeypatch.setattr(cs, "CLIP_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cs, "_now", lambda: st.now)
    monkeypatch.setattr(cs, "_clip_detection_row", lambda uid: (st.source, st.row))
    monkeypatch.setattr(cs, "_clip_from_worker", lambda *a: False)
    monkeypatch.setattr(cs.clip_store, "clip_from_local", cut)
    monkeypatch.setattr(cs.clip_store, "clip_from_echs", lambda *a: False)
    monkeypatch.setattr(cs.clip_store, "duration_s", lambda p: st.length)
    monkeypatch.setattr(fleet_api, "verify_login", lambda a: {"id": 1})
    st.http = TestClient(cs.app)
    st.files = lambda: sorted(p.name for p in tmp_path.glob("*.mp4"))
    return st


def test_play_invigilator_length_and_cache(srv):
    (srv.cache / "uid-1.mp4").write_bytes(b"old 3-minute clip")
    r = srv.http.get("/detection-clip/uid-1")
    assert r.status_code == 200 and r.content == b"video"
    assert srv.cuts == [(datetime(2026, 12, 22, 9, 45, 36), datetime(2026, 12, 22, 9, 50, 46))]
    assert srv.http.get("/detection-clip/uid-1").content == b"video" and len(srv.cuts) == 1
    assert srv.files() == ["uid-1.mp4", "uid-1_b300a10.mp4"]


def test_play_other_type_unchanged(srv):
    srv.row["detection_type"], srv.length = "phone_detection", 180.0
    assert srv.http.get("/detection-clip/uid-2").status_code == 200
    assert srv.cuts == [(datetime(2026, 12, 22, 9, 49, 6), datetime(2026, 12, 22, 9, 52, 6))]
    assert srv.files() == ["uid-2.mp4"]


def test_not_ready_says_how_long(srv):
    srv.now = datetime(2026, 12, 22, 9, 50, 56)                            # ready at 09:51:06
    r = srv.http.get("/detection-clip/uid-3")
    assert r.status_code == 425 and r.headers["retry-after"] == "11" and not srv.cuts
    srv.now = datetime(2026, 12, 22, 9, 51, 6)
    assert srv.http.get("/detection-clip/uid-3").status_code == 200


def test_short_early_clip_is_played_but_not_kept(srv):
    srv.now, srv.length = datetime(2026, 12, 22, 9, 51, 10), 300.0
    assert srv.http.get("/detection-clip/uid-4").content == b"video"
    assert srv.files() == []
    srv.now = datetime(2026, 12, 22, 9, 53, 0)                             # settled: a short clip is final
    assert srv.http.get("/detection-clip/uid-4").status_code == 200
    assert srv.files() == ["uid-4_b300a10.mp4"] and len(srv.cuts) == 2


def test_refusals_unchanged(srv):
    srv.length = None
    assert srv.http.get("/detection-clip/uid-5").json()["code"] == "CLIP_NOT_FOUND"
    srv.row["accepted_by_client"] = 0
    assert srv.http.get("/detection-clip/uid-5").json()["code"] == "CLIP_NOT_ACCEPTED"
    assert srv.http.post("/detection-clip/uid-5/prepare").status_code == 403
    srv.row["accepted_by_client"], srv.source = 1, "rtsp"
    assert srv.http.get("/detection-clip/uid-5").json()["code"] == "CLIP_SOURCE_UNSUPPORTED"


def _until(cond, s=8):
    end = time.time() + s
    while time.time() < end and not cond():
        time.sleep(0.05)
    return cond()


def test_prepare_waits_then_cuts_once(srv):
    srv.now = datetime(2026, 12, 22, 9, 50, 56)
    for _ in range(3):
        r = srv.http.post("/detection-clip/uid-6/prepare")
        assert r.status_code == 202 and r.json()["queued"] is True
    time.sleep(1.3)
    assert not srv.cuts
    srv.now = datetime(2026, 12, 22, 9, 51, 7)
    assert _until(lambda: srv.files() == ["uid-6_b300a10.mp4"]) and len(srv.cuts) == 1
    assert _until(lambda: "uid-6" not in srv.cs._prep_uids)
    assert srv.http.post("/detection-clip/uid-6/prepare").json()["queued"] is False


def test_prepare_cuts_a_short_clip_again_when_settled(srv):
    srv.now, srv.length = datetime(2026, 12, 22, 9, 51, 10), 300.0
    srv.http.post("/detection-clip/uid-7/prepare")
    assert _until(lambda: len(srv.cuts) == 1) and srv.files() == []
    srv.now = datetime(2026, 12, 22, 9, 52, 50)
    assert _until(lambda: srv.files() == ["uid-7_b300a10.mp4"]) and len(srv.cuts) == 2


def test_prepare_failure_does_not_stop_the_queue(srv):
    srv.length = None
    srv.http.post("/detection-clip/uid-8/prepare")
    assert _until(lambda: "uid-8" not in srv.cs._prep_uids)
    srv.length = 310.0
    srv.http.post("/detection-clip/uid-9/prepare")
    assert _until(lambda: srv.files() == ["uid-9_b300a10.mp4"])


def test_prepare_switched_off(srv, monkeypatch):
    monkeypatch.setattr(srv.cs, "CLIP_PREPARE", False)
    assert srv.http.post("/detection-clip/uid-10/prepare").json()["queued"] is False
