"""The two helpers chair_lines.py used from Chair-Analytics/chair_deviation.py and common.py, unchanged."""
import cv2

P = dict(CHAIR_CONF=0.30, IMGSZ=1920)        # chair_deviation.P: chair detector confidence and picture size


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def box(img, b, color, text=None, lw=2):
    x1, y1, x2, y2 = (int(v) for v in b[:4])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, lw)
    if text:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y = max(th + 6, y1)
        cv2.rectangle(img, (x1, y - th - 6), (x1 + tw + 4, y), color, -1)
        cv2.putText(img, text, (x1 + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def clock(t):
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}"


# ---- frame preparation of the prototype's readers (common.py), applied to every frame before the models ----
import numpy as np  # noqa: E402

MAX_W = 1920


def is_damaged(img):
    """Grey decoder-loss frames: a large part of the picture is flat mid-grey."""
    s = cv2.resize(img, (160, 90)).astype(np.int16)
    grey = (np.abs(s - 128).max(axis=2) < 8)
    return grey.mean() > 0.25


def fit(img):
    if img.shape[1] < img.shape[0]:
        # half-width DVR streams (960x1080): everything looks squeezed and chairs are not recognised
        img = cv2.resize(img, (img.shape[1] * 2, img.shape[0]))
    if img.shape[1] > MAX_W:
        k = MAX_W / img.shape[1]
        img = cv2.resize(img, (MAX_W, int(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return img
