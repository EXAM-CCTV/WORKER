"""HLS segment reader (20 Dec 2026): even, video-timed frames from a live HLS stream.

Why: cv2/FFmpeg on a live HLS URL hands frames over in bursts - a whole segment (TCS: 10 s) decodes in a fraction
of a second, then nothing until the next segment. A wall-clock push throttle (`now - last_push >= 3 s`) therefore
keeps ~1 frame per segment, so each camera reached the models once every ~10-15 s. The seat analytics
(chair_seat / missing_candidate) need a frame every 1-2 s and treat a longer step as lost video, so they never
decided anything (CCE exam 57, 20 Dec shift 1: 0 alerts).

What this does, per camera:
  - polls the media playlist and downloads every new .ts segment, in media-sequence order;
  - decodes the segment and keeps `fps` frames per second of VIDEO time (a global sampling phase, so the spacing is
    even across segment boundaries);
  - stamps each frame on the stream's own timeline: position = sum of the EXTINF durations of the segments before it,
    anchored once to wall-clock time. A segment that was never fetched (sequence jump) or a stream restart becomes a
    real jump in the stamps - the analytics see an honest gap, and bursts / slow downloads are no gap at all;
  - releases each frame when wall-clock time reaches its stamp (even feed, no growing lag; a frame that is late is
    released at once with its own stamp).

The reader never decides which analytic gets a frame: on_frame(frame, stamp) is the caller's.
"""
import collections
import logging
import os
import re
import tempfile
import threading
import time
from urllib.parse import urljoin

import cv2
import requests

logger = logging.getLogger(__name__)

SEG_FPS          = float(os.environ.get("SEAT_HLS_FPS", "1"))           # frames kept per second of video
SEG_HTTP_TIMEOUT = float(os.environ.get("SEAT_HLS_HTTP_TIMEOUT", "10"))
SEG_RESOLVE_BACKOFF = float(os.environ.get("SEAT_HLS_RESOLVE_BACKOFF", "10"))
SEG_MAX_LAG_S    = float(os.environ.get("SEAT_HLS_MAX_LAG_S", "30"))    # further behind wall time -> jump forward
SEG_RESTART_GAP_S = float(os.environ.get("SEAT_HLS_RESTART_GAP_S", "10"))  # stamp jump at a stream restart
SEG_RETRY_S      = float(os.environ.get("SEAT_HLS_SEGMENT_RETRY_S", "15"))  # a 404 segment is retried this long
SEG_PLAYLIST_FAILS = int(os.environ.get("SEAT_HLS_PLAYLIST_FAILS", "3"))   # in a row -> resolve the URL again
SEG_STATS_EVERY  = float(os.environ.get("SEAT_HLS_STATS_EVERY", "300"))
_TMP_DIR = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()

# ------------------------------------------------------------------------------------------------ process-wide stats
_stats_lock = threading.Lock()
_stats = collections.Counter()
_spacing = {"sum": 0.0, "n": 0, "max": 0.0}
_stats_t = [time.time()]
_live = set()


def _stat(**kw):
    with _stats_lock:
        _stats.update(kw)


def _maybe_log_stats():
    now = time.time()
    with _stats_lock:
        if now - _stats_t[0] < SEG_STATS_EVERY:
            return
        el, _stats_t[0] = now - _stats_t[0], now
        s, sp = dict(_stats), dict(_spacing)
        _stats.clear()
        _spacing.update(sum=0.0, n=0, max=0.0)
        live = len(_live)
    avg = sp["sum"] / sp["n"] if sp["n"] else 0.0
    logger.info("[SegHLS] last %.0fs: %d cameras live, %d frames (%.1f/s), spacing avg %.2f s max %.1f s, "
                "%d segments (%d failed), %d sequence gaps (%d segments lost), %d restarts, %d lag jumps, "
                "%d playlist errors, %d URL resolves",
                el, live, s.get("frames", 0), s.get("frames", 0) / el if el else 0, avg, sp["max"],
                s.get("segments", 0), s.get("seg_fail", 0), s.get("gaps", 0), s.get("lost", 0),
                s.get("restarts", 0), s.get("lag_jumps", 0), s.get("pl_err", 0), s.get("resolves", 0))


# ------------------------------------------------------------------------------------------------ playlist / decode
def parse_playlist(text, base_url=""):
    """Media playlist -> dict(seq0, target, segments=[(seq, dur, url)], end, variant=None).
    A master playlist -> dict(variant=<first variant url>)."""
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if not lines or not lines[0].startswith("#EXTM3U"):
        raise ValueError("not an m3u8 playlist")
    for i, l in enumerate(lines):
        if l.startswith("#EXT-X-STREAM-INF"):
            for nxt in lines[i + 1:]:
                if not nxt.startswith("#"):
                    return dict(variant=urljoin(base_url, nxt))
    seq0, target, end, segs, dur = 0, 10.0, False, [], None
    for l in lines:
        if l.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            seq0 = int(l.split(":", 1)[1])
        elif l.startswith("#EXT-X-TARGETDURATION:"):
            target = float(l.split(":", 1)[1])
        elif l.startswith("#EXTINF:"):
            m = re.match(r"#EXTINF:\s*([0-9.]+)", l)
            dur = float(m.group(1)) if m else None
        elif l.startswith("#EXT-X-ENDLIST"):
            end = True
        elif not l.startswith("#"):
            segs.append((seq0 + len(segs), dur if dur and dur > 0 else target, urljoin(base_url, l)))
            dur = None
    return dict(seq0=seq0, target=target, segments=segs, end=end, variant=None)


def decode_segment(data, seg_pos, dur, next_sample, fps):
    """Decode one .ts segment (bytes) and keep the frames at video times next_sample, +1/fps, ...
    seg_pos: this segment's start on the stream timeline. Returns ([(pos, frame)], next_sample)."""
    step = 1.0 / fps
    out = []
    fd, path = tempfile.mkstemp(suffix=".ts", dir=_TMP_DIR)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
        try:
            if not cap.isOpened():
                return out, max(next_sample, seg_pos + dur)
            sfps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            sfps = sfps if 1.0 <= sfps <= 120.0 else 25.0
            i = 0
            while True:
                if not cap.grab():
                    break
                pos = seg_pos + min(i / sfps, dur)
                i += 1
                if pos + 1e-6 < next_sample:
                    continue
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    continue
                out.append((pos, frame))
                next_sample += step
                while next_sample <= pos:      # very low stream fps: never queue samples in the past
                    next_sample += step
        finally:
            cap.release()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return out, next_sample


# ------------------------------------------------------------------------------------------------ the reader
class SegmentReader:
    """One camera. resolve() -> media/master playlist URL (or None); on_frame(frame, stamp) -> None.
    run(stop_event) blocks until stop_event is set."""

    def __init__(self, resolve, on_frame, label="", fps=SEG_FPS, clock=time.time, sleep=None, http=None,
                 on_segment=None):
        self.resolve, self.on_frame, self.label, self.fps = resolve, on_frame, label, fps
        # 21 Dec 2026: on_segment(seq, wall_start, dur, data) gets every downloaded segment's bytes (detection
        # video clips record from these: no second connection). wall_start is on the frames' stamp clock.
        self.on_segment = on_segment
        self.clock = clock
        self._sleep = sleep
        self.http = http or requests.Session()
        self.url = None
        self.last_seq = None        # last segment handled (fetched or given up)
        self.last_end = 0.0         # its end on the stream timeline
        self.next_sample = 0.0
        self.anchor = None          # stamp = anchor + position
        self.last_stamp = None
        self.buf = collections.deque()
        self.pl_fails = 0
        self.pending = None         # (seq, first failure time) of a segment being retried
        self.waiting = False        # the last poll stopped at a segment to retry

    # -- timeline ---------------------------------------------------------------------------------
    def _place(self, seq, dur, target):
        """Stream position of segment `seq`; counts gaps and restarts."""
        if self.last_seq is None:
            return 0.0
        if seq == self.last_seq + 1:
            return self.last_end
        if seq > self.last_seq + 1:
            lost = seq - self.last_seq - 1
            _stat(gaps=1, lost=lost)
            logger.info("[SegHLS] %s: %d segment(s) lost (seq %d -> %d)", self.label, lost, self.last_seq, seq)
            return self.last_end + lost * target
        _stat(restarts=1)           # sequence went back: the stream restarted
        logger.info("[SegHLS] %s: stream restarted (seq %d -> %d)", self.label, self.last_seq, seq)
        return self.last_end + SEG_RESTART_GAP_S

    def _stamp_segment(self, frames, seg_pos):
        now = self.clock()
        if self.anchor is None:
            self.anchor = now - seg_pos
        elif frames and self.anchor + frames[-1][0] < now - SEG_MAX_LAG_S:
            # fell far behind (stalled downloads): jump forward - the lost wall time is a gap, not old video
            _stat(lag_jumps=1)
            self.anchor = now - frames[0][0]
        for pos, frame in frames:
            st = self.anchor + pos
            if self.last_stamp is not None and st <= self.last_stamp:
                st = self.last_stamp + 1e-3
            self.last_stamp = st
            self.buf.append((st, frame))

    # -- network ----------------------------------------------------------------------------------
    def _get(self, url):
        r = self.http.get(url, timeout=SEG_HTTP_TIMEOUT)
        if r.status_code != 200:
            raise IOError(f"HTTP {r.status_code}")
        return r

    def _playlist(self):
        for _ in range(3):          # master -> variant at most a couple of times
            r = self._get(self.url)
            pl = parse_playlist(r.text, r.url or self.url)
            if not pl.get("variant"):
                return pl
            self.url = pl["variant"]
        raise IOError("playlist variants nest too deep")

    def poll(self):
        """One playlist poll; fetches and decodes every new segment. Returns (got_new, target)."""
        self.waiting = False
        pl = self._playlist()
        segs, target = pl["segments"], pl["target"]
        if not segs:
            return False, target
        if self.last_seq is None or segs[-1][0] < self.last_seq:
            # start (or a restart: numbering went back) one segment before the live edge: TCS lists the newest
            # segment seconds before it serves it, so starting AT the edge would chase a 404 for ever
            segs = segs[-2:]
            if self.pending is not None and self.pending[0] in [s[0] for s in segs]:
                segs = [s for s in segs if s[0] >= self.pending[0]]
        else:
            segs = [s for s in segs if s[0] > self.last_seq]
        got = False
        for seq, dur, url in segs:
            try:
                data = self._get(url).content
            except Exception as e:
                # TCS lists a segment before its origin serves it (404 for a few seconds, sometimes for good):
                # retry it on the next polls, the later segments wait behind it; give up after SEG_RETRY_S.
                if self.pending is None or self.pending[0] != seq:
                    self.pending = (seq, self.clock())
                if self.clock() - self.pending[1] < SEG_RETRY_S:
                    self.waiting = True
                    break
                _stat(seg_fail=1)
                logger.debug("[SegHLS] %s: segment %d given up: %s", self.label, seq, e)
                data = None
            self.pending = None
            pos = self._place(seq, dur, target)
            if data is not None and self.on_segment is not None:
                if self.anchor is None:
                    self.anchor = self.clock() - pos          # the same anchor _stamp_segment would set
                try:
                    self.on_segment(seq, self.anchor + pos, dur, data)
                except Exception as e:
                    logger.debug("[SegHLS] %s: on_segment failed: %s", self.label, e)
            if pos > self.next_sample + 1.0 / self.fps or self.last_seq is None or pos < self.next_sample - dur:
                self.next_sample = pos                     # gap / start / restart: sample phase starts here
            frames = []
            if data is not None:
                try:
                    frames, self.next_sample = decode_segment(data, pos, dur, self.next_sample, self.fps)
                    _stat(segments=1)
                except Exception as e:
                    _stat(seg_fail=1)
                    logger.debug("[SegHLS] %s: segment %d undecodable: %s", self.label, seq, e)
            self.last_seq, self.last_end = seq, pos + dur
            if frames:
                self._stamp_segment(frames, pos)
                got = True
        return got, target

    def _wait(self, stop_event, s):
        if s <= 0:
            return stop_event.is_set()
        if self._sleep:
            self._sleep(s)
            return stop_event.is_set()
        return stop_event.wait(s)

    def run(self, stop_event):
        next_poll, prev_out = 0.0, None
        try:
            while not stop_event.is_set():
                if self.url is None:
                    self.url = self.resolve()
                    _stat(resolves=1)
                    if not self.url:
                        _live.discard(self)
                        if self._wait(stop_event, SEG_RESOLVE_BACKOFF):
                            break
                        continue
                    self.pl_fails = 0
                now = self.clock()
                if now >= next_poll:
                    try:
                        got, target = self.poll()
                        self.pl_fails = 0
                        _live.add(self)
                        # a new segment is due ~target after the last one: poll again a bit before that,
                        # then every target/4 until it shows up
                        if self.waiting:
                            next_poll = self.clock() + 2.0            # retry the missing segment soon
                        else:
                            next_poll = self.clock() + (0.6 * target if got else max(min(target / 4.0, 3.0), 0.5))
                    except Exception as e:
                        _stat(pl_err=1)
                        self.pl_fails += 1
                        logger.debug("[SegHLS] %s: playlist error: %s", self.label, e)
                        if self.pl_fails >= SEG_PLAYLIST_FAILS:
                            self.url = None                   # stale link/token: resolve again
                            _live.discard(self)
                        next_poll = self.clock() + 2.0
                for frame_st in self._released():
                    if prev_out is not None:
                        d = frame_st - prev_out
                        with _stats_lock:
                            _spacing["sum"] += d
                            _spacing["n"] += 1
                            _spacing["max"] = max(_spacing["max"], d)
                    prev_out = frame_st
                _maybe_log_stats()
                nxt = min(next_poll, self.buf[0][0]) if self.buf else next_poll
                self._wait(stop_event, min(max(nxt - self.clock(), 0.0), 0.25))
        finally:
            _live.discard(self)

    def _released(self):
        now = self.clock()
        out = []
        while self.buf and self.buf[0][0] <= now:
            st, frame = self.buf.popleft()
            try:
                self.on_frame(frame, st)
            except Exception as e:
                logger.debug("[SegHLS] %s: on_frame failed: %s", self.label, e)
            _stat(frames=1)
            out.append(st)
        return out
