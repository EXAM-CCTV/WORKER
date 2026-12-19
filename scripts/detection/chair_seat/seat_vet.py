"""Seat vetting after calibration: do not watch seats on which the sitting detector cannot be trusted.

A seat is switched off (and written to seats.json with a reason) when its box
  - touches the picture border: the candidate is cut off by the frame, the detector drops them as they move, or
  - is tiny: far from the camera, so the detector loses them for no reason.
Those seats caused most false exits in the live runs (e.g. a candidate at the right edge of the frame).
"""
from . import seat_config as K


def vet(seats, w, h):
    for s in seats:
        x1, y1, x2, y2 = s["box"]
        why = []
        if x1 <= K.EDGE_FRAC * w or x2 >= w * (1 - K.EDGE_FRAC) or y1 <= K.EDGE_FRAC * h or y2 >= h * (1 - K.EDGE_FRAC):
            why.append("edge")
        if (y2 - y1) < K.MIN_SEAT_H * h:
            why.append("tiny")
        if why:
            s["enabled"], s["reason"] = False, "+".join(why)
    return seats
