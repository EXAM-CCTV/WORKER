"""Seat calibration (Chair-Analytics/seat_occupancy/calibrate.py, PDF section 3): the stable seat boxes of a camera
from the sitting boxes of its first minutes. cluster() vendored unchanged."""
import numpy as np

from . import seat_config as K
from .seat_engine import iou


def cluster(frames_boxes):
    """frames_boxes: one list of sitting boxes per calibration frame -> stable seat boxes."""
    groups = []  # each: {frame index: box}
    for n, boxes in enumerate(frames_boxes):
        for b in boxes:
            best, bv = None, K.CALIB_CLUSTER_IOU
            for g in groups:
                v = iou(np.median(list(g.values()), axis=0), b)
                if n not in g and v >= bv:
                    best, bv = g, v
            if best is None:
                groups.append({n: b})
            else:
                best[n] = b
    need = max(2, K.CALIB_MIN_SHARE * len(frames_boxes))
    seats = []
    for g in sorted(groups, key=len, reverse=True):
        box = np.median(list(g.values()), axis=0)
        if len(g) >= need and all(iou(box, s["box"]) < 0.5 for s in seats):
            seats.append(dict(box=[int(round(v)) for v in box], share=round(len(g) / len(frames_boxes), 2)))
    seats.sort(key=lambda s: (s["box"][1] // 120, s["box"][0]))
    for i, s in enumerate(seats, 1):
        s.update(seat_id=f"S{i:02d}", enabled=True)
    return seats
