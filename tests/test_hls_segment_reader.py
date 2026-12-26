"""workers/hls_segment_reader.py: even, video-timed frames from a live HLS stream (20 Dec 2026).

A fake TCS-like origin (10 s segments, 3-segment live window, relative segment names) serves real .ts bytes made by
ffmpeg; a simulated clock drives the reader, so a 2-minute stream runs in a few seconds. Covered: the even 1 s
spacing whatever the download timing (bursts), a lost segment and a stream restart as honest stamp jumps, playlist
errors -> URL resolved again, master playlists, and the seat-camera packet split in master_pipeline.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET = os.path.join(ROOT, "scripts", "detection")
sys.path.insert(0, DET)

from workers import hls_segment_reader as R  # noqa: E402

SEG_S = 10.0


@pytest.fixture(scope="module")
def ts_bytes():
    ff = shutil.which("ffmpeg")
    if not ff:
        pytest.skip("ffmpeg not installed")
    d = tempfile.mkdtemp()
    p = os.path.join(d, "seg.ts")
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=176x144:rate=25:duration={SEG_S}",
                    "-c:v", "libx264", "-g", "25", "-f", "mpegts", p], check=True)
    with open(p, "rb") as f:
        data = f.read()
    shutil.rmtree(d, ignore_errors=True)
    return data


class Clock:
    def __init__(self, t=1_000.0):
        self.t = t

    def __call__(self):
        return self.t


class Resp:
    def __init__(self, status, text="", content=b"", url=""):
        self.status_code, self.text, self.content, self.url = status, text, content, url


class Origin:
    """Live stream: segment k (seq base+k) is complete at start + (k+1)*SEG_S; the playlist lists the last 3."""

    def __init__(self, clock, data, start=None, base=5000, fetch_delay=0.0):
        self.clock, self.data, self.base, self.fetch_delay = clock, data, base, fetch_delay
        self.start = clock() - 3 * SEG_S if start is None else start
        self.lost = set()            # seqs that 404
        self.late = {}               # seq -> wall time it starts being served (404 before)
        self.pl_errors = 0           # next N playlist requests fail with 403
        self.restart_at = None       # wall time when the numbering starts again at 0
        self.gets = []

    def _seq_range(self):
        t = self.clock()
        if self.restart_at is not None and t >= self.restart_at:
            done = int((t - self.restart_at) // SEG_S)
            return 0, done          # numbering restarted at 0
        done = int((t - self.start) // SEG_S)
        return self.base, done

    def get(self, url, timeout=None):
        self.gets.append(url)
        if url.endswith("master.m3u8"):
            return Resp(200, "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=100000\nlive/media.m3u8\n", url=url)
        if url.endswith(".m3u8"):
            if self.pl_errors:
                self.pl_errors -= 1
                return Resp(403, url=url)
            base, done = self._seq_range()
            first = max(0, done - 3)
            lines = ["#EXTM3U", "#EXT-X-VERSION:3", f"#EXT-X-TARGETDURATION:{int(SEG_S)}",
                     f"#EXT-X-MEDIA-SEQUENCE:{base + first}"]
            for k in range(first, done):
                lines += [f"#EXTINF:{SEG_S - 0.0002:.6f},", f"cam_{base + k}.ts"]
            return Resp(200, "\n".join(lines) + "\n", url=url)
        seq = int(url.rsplit("_", 1)[1].split(".")[0])
        self.clock.t += self.fetch_delay
        if seq in self.lost or self.clock() < self.late.get(seq, 0):
            return Resp(404, url=url)
        return Resp(200, content=self.data, url=url)


def run_reader(clock, origin, seconds, resolve=None, url="https://cctv.example/app/27/x/live.m3u8"):
    out, resolves = [], []
    stop = threading.Event()
    end = clock() + seconds

    def _resolve():
        resolves.append(clock())
        return resolve() if resolve else url

    def sleep(s):
        clock.t += max(s, 0.01)
        if clock.t >= end:
            stop.set()

    rd = R.SegmentReader(_resolve, lambda f, st: out.append((st, clock(), f.shape)), label="test",
                         fps=1.0, clock=clock, sleep=sleep, http=origin)
    rd.run(stop)
    return out, resolves


def spacings(out):
    return [b[0] - a[0] for a, b in zip(out, out[1:])]


# --------------------------------------------------------------------------------------------- playlist parsing
def test_parse_media_playlist():
    pl = R.parse_playlist("#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXT-X-MEDIA-SEQUENCE:1537\n#EXTINF:9.999778,\n"
                          "cam_1.ts\n#EXTINF:9.9998,\ncam_2.ts\n", "https://h/a/b/V3.m3u8")
    assert pl["target"] == 10 and pl["seq0"] == 1537 and not pl["variant"]
    assert [(s, round(d, 3), u) for s, d, u in pl["segments"]] == [
        (1537, 10.0, "https://h/a/b/cam_1.ts"), (1538, 10.0, "https://h/a/b/cam_2.ts")]


def test_parse_master_playlist():
    pl = R.parse_playlist("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nlow/index.m3u8\n", "https://h/a/master.m3u8")
    assert pl["variant"] == "https://h/a/low/index.m3u8"


def test_parse_rejects_html():
    with pytest.raises(ValueError):
        R.parse_playlist("<html>403</html>")


def test_decode_keeps_one_frame_per_video_second(ts_bytes):
    frames, nxt = R.decode_segment(ts_bytes, 100.0, SEG_S, 100.0, 1.0)
    pos = [p for p, _ in frames]
    assert len(pos) == 10 and pos[0] == pytest.approx(100.0) and nxt == pytest.approx(110.0)
    assert all(b - a == pytest.approx(1.0, abs=0.05) for a, b in zip(pos, pos[1:]))
    # the sampling phase carries over the segment boundary: a 0.5 s phase gives 100.5, 101.5 ...
    frames, _ = R.decode_segment(ts_bytes, 100.0, SEG_S, 100.5, 1.0)
    assert frames[0][0] == pytest.approx(100.52, abs=0.03)


# --------------------------------------------------------------------------------------------- live behaviour
def test_steady_stream_even_spacing(ts_bytes):
    clock = Clock()
    out, resolves = run_reader(clock, Origin(clock, ts_bytes), 120)
    sp = spacings(out)
    assert len(out) >= 100
    assert max(sp) < 1.1 and min(sp) > 0.9                     # 1 s apart on the video clock, no holes
    assert all(wall >= st - 1e-6 for st, wall, _ in out)       # never released before its time
    assert max(wall - st for st, wall, _ in out) < 4.0         # at most a poll interval late
    assert len(resolves) == 1


def test_slow_downloads_are_not_gaps(ts_bytes):
    """Each segment takes 4 s to download (bursty, late arrival): the stamps stay 1 s apart."""
    clock = Clock()
    out, _ = run_reader(clock, Origin(clock, ts_bytes, fetch_delay=4.0), 120)
    sp = spacings(out)
    assert len(out) >= 95 and max(sp) < 1.1


def test_lost_segment_is_one_honest_gap(ts_bytes):
    clock = Clock()
    origin = Origin(clock, ts_bytes)
    origin.lost = {origin.base + 6}
    out, _ = run_reader(clock, origin, 120)
    sp = spacings(out)
    big = [d for d in sp if d > 1.1]
    assert len(big) == 1 and big[0] == pytest.approx(SEG_S + 1.0, abs=0.2)   # 10 s of video missing


def test_start_when_newest_segment_is_not_served_yet(ts_bytes):
    """Live 20 Dec (ch 75908): the newest listed segment is 404 for ~5 s; the reader must still start."""
    clock = Clock()
    origin = Origin(clock, ts_bytes)

    real_get = origin.get

    def get(url, timeout=None):
        if url.endswith(".ts"):
            seq = int(url.rsplit("_", 1)[1].split(".")[0])
            listed_at = origin.start + (seq - origin.base + 1) * SEG_S
            if clock() < listed_at + 5.0:
                return Resp(404, url=url)
        return real_get(url, timeout)
    origin.get = get
    out, _ = run_reader(clock, origin, 120)
    assert len(out) >= 100 and max(spacings(out)) < 1.1


def test_late_segment_is_waited_for_not_a_gap(ts_bytes):
    """TCS lists a segment ~seconds before serving it (live 20 Dec: seq 92 404 then 200): retried, no hole."""
    clock = Clock()
    origin = Origin(clock, ts_bytes)
    seq = origin.base + 6
    origin.late = {seq: origin.start + (seq - origin.base + 1) * SEG_S + 8.0}    # 8 s after it is listed
    out, _ = run_reader(clock, origin, 120)
    sp = spacings(out)
    assert len(out) >= 100 and max(sp) < 1.1


def test_stream_restart_jumps_forward_and_stays_monotonic(ts_bytes):
    clock = Clock()
    origin = Origin(clock, ts_bytes)
    origin.restart_at = clock() + 60
    out, _ = run_reader(clock, origin, 150)
    st = [s for s, _, _ in out]
    assert all(b > a for a, b in zip(st, st[1:]))
    sp = spacings(out)
    assert any(d > 6.0 for d in sp)                             # a gap the seat tracker sees (MAX_STEP 6 s)
    assert sum(1 for d in sp if d < 1.1) > 90                  # and even frames again after it


def test_playlist_errors_resolve_again(ts_bytes):
    clock = Clock()
    origin = Origin(clock, ts_bytes)
    calls = []

    def resolve():
        calls.append(1)
        if len(calls) == 1:
            origin.pl_errors = R.SEG_PLAYLIST_FAILS          # the first URL goes stale after its first use
        return "https://cctv.example/app/27/x/live.m3u8"

    out, resolves = run_reader(clock, origin, 120, resolve=resolve)
    assert len(resolves) == 2 and len(out) >= 80


def test_master_playlist_followed(ts_bytes):
    clock = Clock()
    origin = Origin(clock, ts_bytes)
    out, _ = run_reader(clock, origin, 60, url="https://cctv.example/app/master.m3u8")
    assert len(out) >= 40 and any(u.endswith("live/media.m3u8") for u in origin.gets)


def test_unresolvable_link_backs_off():
    clock = Clock()
    out, resolves = run_reader(clock, Origin(clock, b""), 60, resolve=lambda: None)
    assert out == [] and 4 <= len(resolves) <= 7                # every SEG_RESOLVE_BACKOFF (10 s), no hot loop


# --------------------------------------------------------------------------------------------- pipeline packets
def test_seat_camera_packet_split(monkeypatch):
    """master_pipeline._hls_unified_segments: every frame to the seat analytics, one per HLS_PERSIST_PUSH_INTERVAL
    of video also to the camera's other analytics and side queues."""
    mp = pytest.importorskip("pipeline.master_pipeline")
    sent = []

    class FakeReader:
        def __init__(self, resolve, on_frame, label=""):
            self.on_frame = on_frame

        def run(self, stop_event):
            for i in range(10):
                self.on_frame(f"frame{i}", 1000.0 + i)

    monkeypatch.setattr(R, "SegmentReader", FakeReader)
    import types
    monkeypatch.setitem(sys.modules, "tcs_hls_utils",          # stub: leaves the real module uncached
                        types.SimpleNamespace(extract_hls_streaming_url=lambda u: u))
    monkeypatch.setattr(mp, "_hls_push", lambda pkt, cfg, uq, sq, timeout: sent.append((pkt, cfg)) or True)
    monkeypatch.setattr(mp, "HLS_PERSIST_PUSH_INTERVAL", 3.0)
    cfg = {"cctv_url": "https://x/live.m3u8", "ch_no": "100739", "camera_id": "100739",
           "enabled_scripts": ["proximity", "chair_seat", "missing_candidate"], "side_scripts": ["tamper"]}
    assert mp._hls_seat_camera(cfg) and not mp._hls_seat_camera(dict(cfg, enabled_scripts=["proximity"]))
    mp._hls_unified_segments(cfg, threading.Event(), object(), {})
    full = [p["captured_at"] for p, c in sent if "proximity" in p["enabled_scripts"]]
    assert full == [1000.0, 1003.0, 1006.0, 1009.0]
    assert all(set(p["enabled_scripts"]) == {"chair_seat", "missing_candidate"} and c["side_scripts"] == []
               for p, c in sent if p["captured_at"] not in full)
    assert all(c["side_scripts"] == ["tamper"] for p, c in sent if p["captured_at"] in full)
    assert len(sent) == 10
