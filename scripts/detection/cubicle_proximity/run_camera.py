#!/usr/bin/env python3
"""Run the proximity system on one camera: RTSP / HLS / HTTP stream, or a video file.

    python run_camera.py --source rtsp://user:pass@host/stream --camera-id 60117_ch10
    python run_camera.py --source exam_recording.mp4 --camera-id test --start 600 --end 900

Writes to --out (default ./output/<camera-id>/):
    alerts.jsonl          one JSON object per alert
    <time>_<kind>.jpg     evidence image: frame at the start of the event | frame when it was raised
    status.log            a line every 30 s (fps, people, seats learned)
    record_*.pkl          with --record: what the system saw, replayable with tools/evaluate_cache.py

Live sources use wall-clock time. Files use the video's own timestamps (note: many DVR recordings
do not play at real speed, so durations on files are approximate; frozen/repeated frames are
detected and removed by the rules).
"""
import argparse
import collections
import json
import os
import pickle
import sys
import threading
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from perception import Perception, is_damaged, resize_frame          # noqa: E402
from monitor import CameraMonitor                          # noqa: E402

COL = {"staff_at_cubicle": (0, 0, 255), "staff_group": (255, 0, 255), "staff_sitting_long": (255, 0, 128),
       "student_intrusion": (0, 165, 255)}


def is_live(src):
    return src.split(":", 1)[0].lower() in ("rtsp", "rtsps", "rtmp", "http", "https", "udp", "tcp")


class LiveReader:
    """Reads a live stream in a background thread and hands out frames sampled at `fps` by the STREAM's
    own timestamps, each stamped with wall-clock time. HLS delivers video in multi-second bursts, so
    "take the newest frame" would see one frame per segment; sampling by stream time spreads each
    burst correctly. A bounded queue (max_lag_s) drops the oldest frames if the GPU falls behind.
    Reconnects with back-off when the stream drops; timestamps are re-anchored after a reconnect."""

    def __init__(self, src, fps=5.0, max_lag_s=10.0):
        self.src, self.step, self.ok = src, 1.0 / fps, True
        self.q = collections.deque(maxlen=max(2, int(max_lag_s * fps)))
        self.cv = threading.Condition()
        self._t_out = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        backoff = 2.0
        while self.ok:
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                print(f"[reader] cannot open stream, retrying in {backoff:.0f}s", flush=True)
                time.sleep(backoff); backoff = min(60.0, backoff * 2); continue
            backoff, fails = 2.0, 0
            anchor = None                          # (stream pts, wall time) of the first frame after (re)connect
            last = None
            while self.ok:
                ok, fr = cap.read()
                if not ok or fr is None:
                    fails += 1
                    if fails > 50:
                        print("[reader] stream lost, reconnecting", flush=True)
                        break
                    time.sleep(0.02); continue
                fails = 0
                now = time.time()
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if pts <= 0 or (last is not None and (pts < last - 1.0 or pts > last + 30.0)):
                    anchor = None                  # no / broken stream clock -> re-anchor
                if anchor is None:
                    anchor, last = (pts if pts > 0 else 0.0, now), None
                t = anchor[1] + ((pts - anchor[0]) if pts > 0 else (now - anchor[1]))
                if last is not None and (pts if pts > 0 else t) - last < self.step * 0.95:
                    continue
                last = pts if pts > 0 else t
                t = max(t, self._t_out + 1e-3)     # time must never go backwards (reconnects, clock jumps)
                self._t_out = t
                with self.cv:
                    self.q.append((t, fr)); self.cv.notify()
            cap.release()

    def get(self, timeout=30.0):
        """Next (wall-clock time, frame); waits for it. Returns (None, None) on timeout."""
        with self.cv:
            if not self.q:
                self.cv.wait(timeout)
            return self.q.popleft() if self.q else (None, None)


def file_frames(path, fps, start, end):
    """(t, frame) at ~fps from [start, end] of a file, using the container clock."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    sf = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * sf))
    fi, nxt, fails = int(start * sf), start, 0
    while True:
        if not cap.grab():
            fails += 1; fi += 1
            if fails > 200:
                break
            continue
        fails = 0
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        t = ms / 1000.0 if ms and ms > 0 else fi / sf
        fi += 1
        if end and t > end:
            break
        if t + 1e-6 < nxt:
            continue
        ok, fr = cap.retrieve()
        if not ok or fr is None:
            continue
        nxt = t + 1.0 / fps
        yield t, fr
    cap.release()


def ffmpeg_frames(path, fps, start, end):
    """(t, frame) at a fixed fps, decoded by the ffmpeg binary. Preferred for DVR recordings: ffmpeg conceals
    corrupt HEVC references, where OpenCV silently drops those frames (whole seconds on bad files).
    Where the recording has a gap, ffmpeg repeats the last frame; the rules detect repeated frames and
    treat them as not observed, so a gap can never count as time someone spent at a desk."""
    import subprocess
    import numpy as np
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                      "stream=width,height", "-of", "json", path], capture_output=True, text=True).stdout)
    w0, h0 = info["streams"][0]["width"], info["streams"][0]["height"]
    W = min(1280, w0); H = int(round(h0 * W / w0 / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", path] + (["-t", f"{end - start:.3f}"] if end else []) + \
          ["-vf", f"fps={fps},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=W * H * 3 * 4)
    i, n = 0, W * H * 3
    while True:
        buf = pr.stdout.read(n)
        if len(buf) < n:
            break
        yield start + i / fps, np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        i += 1
    pr.stdout.close(); pr.wait()


def draw(frame, present, alert):
    img = frame.copy()
    c = COL.get(alert["kind"], (0, 0, 255))
    for tid, o in present.items():
        x1, y1, x2, y2 = (int(v) for v in o["box"])
        hit = tid in alert["ids"]
        cv2.rectangle(img, (x1, y1), (x2, y2), c if hit else (200, 200, 200), 3 if hit else 1)
        if hit:
            cv2.putText(img, f"{tid}:{alert['roles'].get(tid)}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="rtsp://... | http(s)://...m3u8 | video file")
    ap.add_argument("--camera-id", default="camera")
    ap.add_argument("--out", default=None, help="output folder (default ./output/<camera-id>)")
    ap.add_argument("--fps", type=float, default=5.0, help="frames analysed per second (tuned at 5)")
    ap.add_argument("--start", type=float, default=0.0, help="files only: start second")
    ap.add_argument("--end", type=float, default=0.0, help="files only: end second (0 = to the end)")
    ap.add_argument("--decoder", choices=("ffmpeg", "opencv"), default="ffmpeg", help="files only (default ffmpeg)")
    ap.add_argument("--params", default=None, help='JSON overrides of cubicle_system.P, e.g. \'{"T_STAFF_AT": 25}\'')
    ap.add_argument("--no-classifier", action="store_true", help="behavioural roles only (no CLIP; not recommended)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--record", action="store_true",
                    help="also save what the system saw (observations + 1 crop/s per person) to <out>/record_*.pkl "
                         "every 15 min, in the tools/ cache format, to replay or debug a session offline")
    a = ap.parse_args()
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))   # clean stop under systemd/docker

    out = a.out or os.path.join("output", a.camera_id)
    os.makedirs(out, exist_ok=True)
    print("loading models ...", flush=True)
    perc = Perception(device=a.device)
    rc = None
    if not a.no_classifier:
        from role_classifier import RoleClassifier
        rc = RoleClassifier(device=a.device)
    mon = CameraMonitor(params=json.loads(a.params) if a.params else None, role_classifier=rc)
    keep = collections.deque(maxlen=int(400 * a.fps))       # recent (t, frame, present) for evidence images
    live = is_live(a.source)
    print(f"running on {'live stream' if live else 'file'}: {a.source}", flush=True)

    def frames():
        if not live:
            yield from (ffmpeg_frames if a.decoder == "ffmpeg" else file_frames)(a.source, a.fps, a.start, a.end)
            return
        rd = LiveReader(a.source, a.fps)
        while True:
            t, fr = rd.get()
            if fr is None:
                print("[reader] no frames for 30 s", flush=True)
                continue
            yield t, fr

    n_alerts, n, n_bad, t_stat, t_wall = 0, 0, 0, None, time.time()
    log = open(os.path.join(out, "status.log"), "a")
    rec = dict(times=[], per_frame=[], crops={}, t_next=None)

    def flush_record(final=False):
        if not rec["times"]:
            return
        from role_classifier import crop_jpeg  # noqa: F401  (crops already JPEG)
        name = os.path.join(out, f"record_{rec['times'][0]:.0f}-{rec['times'][-1]:.0f}.pkl")
        with open(name, "wb") as fh:
            pickle.dump(dict(src=a.source, t0=rec["times"][0], t1=rec["times"][-1], times=rec["times"],
                             per_frame=rec["per_frame"], frame_hw=rec["hw"], crops=rec["crops"], decoder="live"), fh)
        print(f"recorded {len(rec['times'])} frames -> {name}", flush=True)
        rec.update(times=[], per_frame=[], crops={})
    try:
        for t, fr in frames():
            fr = resize_frame(fr)
            if is_damaged(fr):
                n_bad += 1                       # skipped entirely: the rules see it as "not observed"
                continue
            present = perc.process(fr)
            keep.append((t, fr, present))
            if a.record:
                from role_classifier import crop_jpeg
                fi = len(rec["times"]); rec["hw"] = fr.shape[:2]
                if rec["t_next"] is None or t >= rec["t_next"]:
                    rec["t_next"] = t + 1.0
                    for tid, o in present.items():
                        j = crop_jpeg(fr, o["box"])
                        if j is not None:
                            rec["crops"][(fi, tid)] = j
                rec["times"].append(t); rec["per_frame"].append(present)
                if t - rec["times"][0] >= 900:
                    flush_record()
            for al in mon.push(t, present, frame=fr):
                n_alerts += 1
                al.pop("key", None)
                al.update(camera_id=a.camera_id, raised_at=t,
                          raised_at_iso=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) if live else None)
                first = min(keep, key=lambda k: abs(k[0] - al["t0"]))
                img = cv2.hconcat([draw(first[1], first[2], al), draw(fr, present, al)])
                cv2.putText(img, f"{al['kind']}  {al['dur']}s  ids={al['ids']}", (8, img.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                name = f"{t:.0f}_{al['kind']}.jpg"
                cv2.imwrite(os.path.join(out, name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                al["image"] = name
                with open(os.path.join(out, "alerts.jsonl"), "a") as fh:
                    fh.write(json.dumps(al, default=str) + "\n")
                print(f"ALERT {al['kind']} ids={al['ids']} dur={al['dur']}s -> {name}", flush=True)
            n += 1
            if t_stat is None or t - t_stat >= 30:
                el = time.time() - t_wall
                msg = (f"t={t:.0f} frames={n} damaged_skipped={n_bad} proc_fps={n / max(1e-6, el):.1f} people={len(present)} "
                       f"seats={len(mon.seat_map.seats) if mon.seat_map else 'learning'} alerts={n_alerts}")
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
                t_stat = t
    except KeyboardInterrupt:
        pass
    finally:
        if a.record:
            flush_record(final=True)
    print(f"done: {n} frames, {n_alerts} alerts -> {out}")


if __name__ == "__main__":
    main()
