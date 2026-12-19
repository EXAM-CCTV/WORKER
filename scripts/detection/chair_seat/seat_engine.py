"""Seat matching (PDF section 4) and the occupancy state machine (sections 5, 6, 11). No models here."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import seat_config as K


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def centre_distance(seat, det):
    """Distance between box centres as a fraction of the seat diagonal."""
    d = np.hypot((seat[0] + seat[2] - det[0] - det[2]) / 2, (seat[1] + seat[3] - det[1] - det[3]) / 2)
    return float(d / max(1.0, np.hypot(seat[2] - seat[0], seat[3] - seat[1])))


def match(seats, dets):
    """One-to-one: {seat index: detection index}. One detection fills one seat at most."""
    if not seats or not dets:
        return {}
    score = np.zeros((len(seats), len(dets)))
    for i, s in enumerate(seats):
        for j, d in enumerate(dets):
            o, c = iou(s, d), centre_distance(s, d)
            if o >= K.MIN_IOU or c <= K.MAX_CENTRE:
                score[i, j] = 1.0 + o + max(0.0, 1.0 - c)
    rows, cols = linear_sum_assignment(-score)
    return {int(i): int(j) for i, j in zip(rows, cols) if score[i, j] > 0}


@dataclass
class Seat:
    seat_id: str
    status: int = 0              # 1 sitting, 0 not sitting
    exit_count: int = 0
    pending_since: float = None  # VACANCY_PENDING
    missed: int = 0
    near: int = 0                # missed frames in which the second detector saw someone at the seat
    alike: int = 0               # missed frames in which the seat picture is still the sitter's
    returning_since: float = None
    returned: int = 0
    last_occupied: object = None  # (t, frame reference) of the last frame with the sitter

    def clear_pending(self):
        self.pending_since, self.missed, self.near, self.alike = None, 0, 0, 0

    def clear_return(self):
        self.returning_since, self.returned = None, 0

    def update(self, t, matched, unsure=False, frame=None, present=False, alike=False):
        """One sampled frame. Returns "departed", "held" (someone is still there), "occupied" (0 -> 1) or None."""
        if not matched and unsure and K.UNSURE_HOLDS:
            self.clear_pending()
            self.clear_return()
            return None
        if self.status == 1:
            if matched:
                self.clear_pending()
                self.last_occupied = (t, frame)
                return None
            if self.pending_since is None:
                self.pending_since = t
            self.missed += 1
            self.near += bool(present)
            self.alike += bool(alike)
            if t - self.pending_since >= K.CONFIRM_EMPTY_S and self.missed >= K.CONFIRM_EMPTY_N:
                if self.near >= K.PRESENT_SHARE * self.missed or (K.ALIKE and self.alike >= K.ALIKE_SHARE * self.missed):
                    self.clear_pending()           # start counting again: a real exit is only delayed
                    return "held"
                self.status = 0
                self.exit_count += 1
                self.clear_pending()
                return "departed"
            return None
        if not matched:
            self.clear_return()
            return None
        if self.returning_since is None:
            self.returning_since = t
        self.returned += 1
        if t - self.returning_since >= K.CONFIRM_RETURN_S and self.returned >= K.CONFIRM_RETURN_N:
            self.status = 1
            self.clear_return()
            self.last_occupied = (t, frame)
            return "occupied"
        return None
