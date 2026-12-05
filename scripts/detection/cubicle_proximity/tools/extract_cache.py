#!/usr/bin/env python3
"""Run perception over recorded video segments once and cache the result, so the rules can be
re-run and tuned in seconds instead of re-decoding video.

    python tools/extract_cache.py jobs.txt cache_dir/
    jobs.txt: one line per segment:   <video path> <start s> <end s>

Cache file <cache_dir>/<video stem>__<start>-<end>.pkl holds: src, t0, t1, times, per_frame,
frame_hw, crops {(frame, track): 48x96 JPEG, one per second}. Uses ffmpeg decoding (5 fps);
damaged (grey) frames are skipped, as in the live runner.
"""
import os, pickle, sys, time
import _path  # noqa: F401
from perception import Perception, is_damaged
from role_classifier import crop_jpeg
from run_camera import ffmpeg_frames

FPS, CROP_EVERY = 5.0, 5


def main():
    jobs = [l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
    out_dir = sys.argv[2]; os.makedirs(out_dir, exist_ok=True)
    perc = Perception()
    for path, a, b in jobs:
        a, b = float(a), float(b)
        out = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(path))[0]}__{a:.0f}-{b:.0f}.pkl")
        if os.path.exists(out):
            continue
        perc.reset(); t_start = time.time()
        times, per_frame, crops, hw = [], [], {}, None
        fi = -1
        for t, fr in ffmpeg_frames(path, FPS, a, b):
            hw = fr.shape[:2]
            if is_damaged(fr):
                continue                          # damaged (grey) frames are skipped, exactly as in run_camera.py
            fi += 1
            pr = perc.process(fr)
            if fi % CROP_EVERY == 0:
                for tid, o in pr.items():
                    j = crop_jpeg(fr, o["box"])
                    if j is not None:
                        crops[(fi, tid)] = j
            times.append(round(t, 3)); per_frame.append(pr)
        with open(out, "wb") as fh:
            pickle.dump(dict(src=os.path.abspath(path), t0=a, t1=b, times=times, per_frame=per_frame,
                             frame_hw=hw, crops=crops, decoder="ffmpeg"), fh)
        print(f"{os.path.basename(out)}: {len(times)} frames in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
