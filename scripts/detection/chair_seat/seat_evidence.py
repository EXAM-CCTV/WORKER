"""Seat-exit evidence picture (Chair-Analytics/seat_occupancy/evidence.py, PDF section 8), vendored unchanged
(the prototype's SQLite writer is not used: the worker saves and reports alerts itself)."""
import cv2
import numpy as np


def jpeg(frame):
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]


PANEL_W = 960      # width of each of the two panels; the finished picture is 1920 wide


def zoom(img, box, colour, width, height, pad=0.55):
    """Large close-up of the seat: the box plus `pad` of its size on every side, enlarged to fill width x height."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cw = max(bw * (1 + 2 * pad), bh * (1 + 2 * pad) * width / height)   # crop with the panel's aspect ratio
    ch = cw * height / width
    H, W = img.shape[:2]
    cw, ch = min(cw, W), min(ch, H)
    left = int(min(max(cx - cw / 2, 0), W - cw)); top = int(min(max(cy - ch / 2, 0), H - ch))
    crop = img[top:top + int(ch), left:left + int(cw)]
    out = cv2.resize(crop, (width, height), interpolation=cv2.INTER_CUBIC)
    k = width / crop.shape[1]
    cv2.rectangle(out, (int((x1 - left) * k), int((y1 - top) * k)), (int((x2 - left) * k), int((y2 - top) * k)), colour, 4)
    return out


def composite(job):
    top, bottom = [], []
    x1, y1, x2, y2 = job["box"]
    labels = job.get("labels") or ("OCCUPIED", "EMPTY")      # integration: other labels for the missing-candidate alert
    for key, label, colour in (("occupied", labels[0], (0, 160, 0)), ("empty", labels[1], (0, 0, 220))):
        t, data = job[key]
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        full = img.copy()
        cv2.rectangle(full, (x1, y1), (x2, y2), colour, max(3, img.shape[1] // 300))
        ph = int(PANEL_W * img.shape[0] / img.shape[1])
        full = cv2.resize(full, (PANEL_W, ph), interpolation=cv2.INTER_CUBIC)
        for pic in (full,):
            cv2.rectangle(pic, (0, 0), (PANEL_W, 52), (0, 0, 0), -1)
            cv2.putText(pic, f"{label} at {clock(t)}", (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        close = zoom(img, (x1, y1, x2, y2), colour, PANEL_W, 720)
        cv2.rectangle(close, (0, 0), (PANEL_W - 1, 719), colour, 5)
        cv2.putText(close, "close-up of the seat", (14, 700), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        cv2.putText(close, "close-up of the seat", (14, 700), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 1)
        top.append(full)
        bottom.append(close)
    h = max(p.shape[0] for p in top)
    top = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT) for p in top]
    body = np.vstack([np.hstack(top), np.hstack(bottom)])
    bar = np.zeros((70, body.shape[1], 3), np.uint8)
    title = job.get("title") or f"camera {job['camera']}   seat {job['seat']}   departure count {job['count']}"
    cv2.putText(bar, title, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, job.get("title_colour") or (255, 255, 255), 3)
    return np.vstack([bar, body])


def clock(t):
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}"
