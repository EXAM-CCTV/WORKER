"""Chair rolled out of its place (Chair-Analytics/chair_lines.py, row mode with SlotWatch), vendored for the
Chair-Seat analytic. The logic is unchanged; only the command-line runner, the file-based readers and the imports of
chair_deviation / common were removed (their two helpers are in _shared.py).

Row lines: one line per chair row, two points each (or "points" for a bent row), slanted as the row is:
    {"rows": [{"name": "A", "p1": [x, y], "p2": [x, y], "behind": "down"}]}
"behind" says which side of the line is away from the desks ("down", "up", "left" or "right").
"""
import cv2
import numpy as np

from . import _shared as CD
from . import _shared as C

STEP_S = 5.0
RATIO, HOLD_S = 0.5, 30.0  # share of the chair's width, seconds
HOME_SAMPLES = 6         # occupied samples that fix where a chair started
SAME_STEP_IOU, ROLL_REACH, LOST_S = 0.2, 1.5, 60.0
HOME_TAKEN_IOU = 0.3
LINK_GAP_S = 15.0          # a chair lost this long can still be recognised again at a new place
MIN_SHARE = 0.4          # a chair must be seen at one position in this share of the samples
MIN_ON_LINE = 3
BAND_ROW = 1.2           # row mode: farther from a line than this (in chair heights) is another row
EDGE_PX, MIN_CHAIR_H = 6, 35
SAME_CHAIR_IOU = 0.4
HOME_IOU = 0.25
CHAIR_SIZES = (640, 960, 1920)
GAP_S = 15.0             # a chair unseen (or hidden) this long starts its count again
MIN_HITS = 4
ALERT_MEMORY_S = 600.0   # an alerted chair is not reported again while it stays where it is
OCCUPIED_SHARE = 0.3     # a sitting person covers this share of the chair box -> "occupied"
BAND = 0.5               # chairs closer than this (in chair heights / widths) belong to the same line


def make_lines(values, gap):
    """Positions of straight lines: group sorted coordinates that are within `gap` of the group's median."""
    groups = []
    for v in sorted(values):
        if groups and v - np.median(groups[-1]) <= gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.median(g)) for g in groups if len(g) >= MIN_ON_LINE]


def offset(value, lines, gap):
    """Signed distance to the nearest line, or None if the chair belongs to no line."""
    if not lines:
        return None
    d = min((value - line for line in lines), key=abs)
    return float(d) if abs(d) <= gap else None


def iou(a, b):
    return CD.iou(a, b)


def row_points(row):
    return row.get("points") or [row["p1"], row["p2"]]


def offset_from_row(x, y, row, reach):
    """Pixels from (x, y) to the row line, positive on the "behind" side; None if the line does not reach there.
    The line may bend (several points), and may run `reach` pixels past its two ends."""
    pts, best = row_points(row), None
    want = {"down": (0, 1), "up": (0, -1), "left": (-1, 0), "right": (1, 0)}[row.get("behind", "down")]
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(pts, pts[1:])):
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        along = ((x - x1) * dx + (y - y1) * dy) / length
        if along < (-reach if i == 0 else 0) - 1e-9 or along > length + (reach if i == len(pts) - 2 else 40) + 1e-9:
            continue
        nx, ny = -dy / length, dx / length
        if nx * want[0] + ny * want[1] < 0:
            nx, ny = -nx, -ny
        d = (x - x1) * nx + (y - y1) * ny
        if best is None or abs(d) < abs(best):
            best = d
    return best


def judge(box, rows_cfg, frame_h):
    """(row name, pixels behind the line, share of chair height) against the NEAREST row, or None."""
    x, y = (box[0] + box[2]) / 2, box[3]
    h, w = box[3] - box[1], box[2] - box[0]
    if y >= frame_h - EDGE_PX or h < MIN_CHAIR_H:      # cut off by the picture edge, or too small to judge
        return None
    best = None
    for row in rows_cfg:
        behind = offset_from_row(x, y, row, w)
        if behind is not None and (best is None or abs(behind) < abs(best[1])):
            best = (row["name"], behind, behind / h)
    return best if best is not None and abs(best[2]) <= BAND_ROW else None


def occupied(box, sitters):
    x1, y1, x2, y2 = box
    area = max(1.0, (x2 - x1) * (y2 - y1))
    return any(max(0, min(x2, s[2]) - max(x1, s[0])) * max(0, min(y2, s[3]) - max(y1, s[1])) / area >= OCCUPIED_SHARE
               for s in sitters)


def detect_chairs(model, frame):
    """Chairs at three picture sizes, merged: at one large size alone, chairs close to the camera are missed."""
    found = []
    for size in CHAIR_SIZES:
        r = model.predict(frame, imgsz=size, conf=CD.P["CHAIR_CONF"], classes=[56], verbose=False)[0]
        found += zip(r.boxes.conf.cpu().numpy().tolist(), r.boxes.xyxy.cpu().numpy().tolist())
    keep = []
    for _, box in sorted(found, key=lambda d: -d[0]):
        if all(iou(box, k) < 0.5 for k in keep):
            keep.append(box)
    return keep


def behind_direction(x, y, rows_cfg):
    """(row name, unit vector pointing away from the desk) of the row nearest to (x, y)."""
    best = None
    for row in rows_cfg:
        want = np.array({"down": (0, 1), "up": (0, -1), "left": (-1, 0), "right": (1, 0)}[row.get("behind", "down")])
        pts = np.array(row_points(row), float)
        for p, q in zip(pts, pts[1:]):
            d = q - p
            u = np.clip((np.array((x, y)) - p) @ d / (d @ d), 0, 1)
            dist = np.linalg.norm(np.array((x, y)) - p - u * d)
            n = np.array((-d[1], d[0])) / np.linalg.norm(d)
            if best is None or dist < best[0]:
                best = (dist, row["name"], n if n @ want >= 0 else -n)
    return best[1], best[2]


def vacated(old, new, sitters):
    """Nobody is left at the old place. Without this, a chair the detector misses for a moment would be taken to
    have moved to its neighbour. A sitter who is more on the new chair than on the old one does not count."""
    return not any(occupied(old, [s]) and iou(s, old) >= iou(s, new) for s in sitters)


def vacated_by_owner(old, new, sitters, chairs):
    """Like vacated(), but a sitter only counts as still sitting on the old chair when no detected chair fits that
    sitter better. In a crowded row the neighbour overlaps the old place, yet he sits on his own chair; with
    vacated() every roll-out in a crowded row was taken for a new chair and never judged."""
    for s in sitters:
        if not occupied(old, [s]):
            continue
        mine = max(iou(s, old), 0.0)
        if iou(s, new) > mine:
            continue
        if any(iou(s, c) > mine for c in chairs if c is not old and c is not new):
            continue
        return False
    return True


SHAPE_TOL = (0.75, 1.33)


def same_shape(home_box, box):
    """The box has about the size it had at home (both width and height)."""
    wr = (box[2] - box[0]) / max(1.0, home_box[2] - home_box[0])
    hr = (box[3] - box[1]) / max(1.0, home_box[3] - home_box[1])
    return SHAPE_TOL[0] <= wr <= SHAPE_TOL[1] and SHAPE_TOL[0] <= hr <= SHAPE_TOL[1]


class SeatedWatch:
    """Follows every chair; alerts when an occupied one stays rolled out from its own starting position."""

    def __init__(self, ratio, hold, owner="none", guard_home=True, shape_guard=True):
        # owner: how a chair that lost its place is linked to its old track: "sitter" (old rule) | "owner" | "none"
        # guard_home: no alert while another chair stands where this one started (a neighbour taken for the chair)
        self.ratio, self.hold, self.tracks, self.owner, self.guard_home = ratio, hold, [], owner, guard_home
        self.shape_guard = shape_guard   # a box much taller/shorter/wider than at home is a half-hidden chair: not measured

    def match(self, t, chairs, sitters):
        pairs = sorted(((iou(k["box"], b), a, j) for a, k in enumerate(self.tracks) for j, b in enumerate(chairs)),
                       reverse=True)
        found, used = {}, set()
        for v, a, j in pairs:
            if v >= SAME_STEP_IOU and a not in used and j not in found:
                found[j] = self.tracks[a]
                used.add(a)
        # a chair rolled quickly may no longer overlap itself: take the nearest chair of the same width that lost its place
        for j, b in enumerate(chairs):
            if j in found:
                continue
            w, centre = b[2] - b[0], np.array(((b[0] + b[2]) / 2, b[1]))
            near = [(np.linalg.norm(centre - ((k["box"][0] + k["box"][2]) / 2, k["box"][1])), a)
                    for a, k in enumerate(self.tracks)
                    if a not in used and t - k["last"] <= LINK_GAP_S and 0.7 < (k["box"][2] - k["box"][0]) / w < 1.4
                    and (True if self.owner == "none" else vacated_by_owner(k["box"], b, sitters, chairs)
                         if self.owner == "owner" else vacated(k["box"], b, sitters))]
            if near and min(near)[0] <= ROLL_REACH * w:
                a = min(near)[1]
                found[j] = self.tracks[a]
                used.add(a)
        return found

    def update(self, t, chairs, sitters, rows_cfg):
        self.tracks = [k for k in self.tracks if t - k["last"] <= LOST_S]
        found, new = self.match(t, chairs, sitters), []
        for j, box in enumerate(chairs):
            k = found.get(j)
            if k is None:
                k = dict(home=[], recent=[], hits=0, first=None, seen=0.0, done=False)
                self.tracks.append(k)
            k.update(box=box, last=t)
            if not occupied(box, sitters):
                k.update(first=None, hits=0, recent=[])
                continue
            at = ((box[0] + box[2]) / 2, box[1], box[2] - box[0])
            if len(k["home"]) < HOME_SAMPLES:
                k["home"].append(at)
                k["home_box"] = box
                continue
            home = np.median(k["home"], 0)
            if self.shape_guard and not same_shape(k["home_box"], box):
                continue                                     # box edges of a half-hidden chair say nothing about the chair
            k["recent"] = (k["recent"] + [at])[-3:]
            row, away = behind_direction(home[0], home[1], rows_cfg)
            moved = float((np.median(k["recent"], 0)[:2] - home[:2]) @ away)
            share = moved / home[2]
            if share <= self.ratio:
                k.update(first=None, hits=0)
                if share <= self.ratio / 2:
                    k["done"] = False                        # back at the desk: may be reported again
                continue
            if k["first"] is None or t - k["seen"] > GAP_S:
                k.update(first=t, hits=0)
            k["seen"] = t
            k["hits"] += 1
            if self.guard_home and any(c is not box and iou(c, k["home_box"]) >= HOME_TAKEN_IOU for c in chairs):
                k.update(first=None, hits=0)               # another chair stands at the start place: wrong chair followed
                continue
            if not k["done"] and t - k["first"] >= self.hold and k["hits"] >= MIN_HITS:
                k["done"] = True
                new.append(dict(box=box, home=k["home_box"], since=k["first"], t=t, row=row,
                                behind_px=round(moved), share=round(share, 2), seat="occupied"))
        return new


CAL_S, SLOT_MIN_SHARE, SLOT_MIN_HITS = 180.0, 0.25, 4
SLOT_REACH, SLOT_ALONG = 2.5, 0.5   # a chair belongs to a slot when within 2.5 widths away from the desk and 0.5 along the row


def shape_matches(home_box, box, frame_h):
    """Like same_shape(), but a box cut by the top or bottom edge of the picture may be shorter."""
    wr = (box[2] - box[0]) / max(1.0, home_box[2] - home_box[0])
    hr = (box[3] - box[1]) / max(1.0, home_box[3] - home_box[1])
    lo, hi = SHAPE_TOL
    cut = box[3] >= frame_h - 4 or box[1] <= 3
    return lo <= wr <= hi and ((cut and hr <= hi) or lo <= hr <= hi)


class SlotWatch:
    """Chair rolled out of its place, without following chairs one by one.

    1. Learn the slots: in the first CAL_S seconds every chair with a person on it is noted; chairs that stand at the
       same place (centre and top edge within 0.45 widths) in at least a quarter of the samples form one slot.
    2. Afterwards an occupied chair is compared with the slot it belongs to. It is rolled out when it stands more than
       `ratio` widths farther from the desk than the slot, has the size of the slot's chair, and no chair stands in the
       slot itself. After `hold` seconds (and at least 4 sightings) one alert is raised; the slot is released when the
       chair is back within half the ratio.
    A chair needs no identity, so detector gaps and chairs swapped between neighbours cannot produce a "home".
    """

    def __init__(self, ratio=RATIO, hold=HOLD_S, cal_s=CAL_S):
        self.ratio, self.hold, self.cal_s = ratio, hold, cal_s
        self.obs, self.n_cal, self.slots = [], 0, None

    def _build(self, rows_cfg):
        groups = []
        for b in self.obs:
            c, w = np.array(((b[0] + b[2]) / 2, b[1])), b[2] - b[0]
            for g in groups:
                if np.linalg.norm(c - g["c"]) <= 0.45 * g["w"] and 0.75 < w / g["w"] < 1.33:
                    g["m"].append(b)
                    g["c"] = np.median([[(x[0] + x[2]) / 2, x[1]] for x in g["m"]], 0)
                    g["w"] = float(np.median([x[2] - x[0] for x in g["m"]]))
                    break
            else:
                groups.append(dict(m=[b], c=c, w=w))
        self.slots = []
        for g in groups:
            if len(g["m"]) >= max(SLOT_MIN_HITS, SLOT_MIN_SHARE * self.n_cal):
                row, away = behind_direction(g["c"][0], g["c"][1], rows_cfg)
                self.slots.append(dict(box=np.median(np.array(g["m"]), 0), c=g["c"], w=g["w"], away=away, row=row,
                                       first=None, hits=0, seen=0.0, done=False))

    def update(self, t, chairs, sitters, rows_cfg, frame_h=720):
        if t < 30:                                              # the first seconds of a stream are blurred
            return []
        if t < self.cal_s:
            self.n_cal += 1
            self.obs += [b for b in chairs if occupied(b, sitters)]
            return []
        if self.slots is None:
            self._build(rows_cfg)
        new, out = [], set()
        for box in chairs:
            if not occupied(box, sitters):
                continue
            c, w = np.array(((box[0] + box[2]) / 2, box[1])), box[2] - box[0]
            best = None
            for si, s in enumerate(self.slots):
                if not 0.75 <= w / s["w"] <= 1.33 or not shape_matches(s["box"], box, frame_h):
                    continue
                dv = c - s["c"]
                da, dl = float(dv @ s["away"]), abs(float(dv @ np.array((-s["away"][1], s["away"][0]))))
                if abs(da) <= SLOT_REACH * s["w"] and dl <= SLOT_ALONG * s["w"] and (best is None or abs(da) < abs(best[1])):
                    best = (si, da)
            if best is None:
                continue
            s, share = self.slots[best[0]], best[1] / self.slots[best[0]]["w"]
            if share > self.ratio and not any(iou(x, s["box"]) >= HOME_TAKEN_IOU for x in chairs if x is not box):
                out.add(best[0])
                if s["first"] is None or t - s["seen"] > GAP_S:
                    s["first"], s["hits"] = t, 0
                s["seen"] = t
                s["hits"] += 1
                if not s["done"] and t - s["first"] >= self.hold and s["hits"] >= MIN_HITS:
                    s["done"] = True
                    new.append(dict(box=box, home=[float(v) for v in s["box"]], since=s["first"], t=t, row=s["row"],
                                    behind_px=round(best[1]), share=round(share, 2), seat="occupied"))
            elif share <= self.ratio / 2:
                s["done"] = False
        for si, s in enumerate(self.slots):
            if si not in out and s["first"] is not None and t - s["seen"] > GAP_S:
                s["first"], s["hits"] = None, 0
        return new


def draw(frame, rows_cfg, alert=None):
    img = frame.copy()
    for row in rows_cfg:
        pts = row_points(row)
        cv2.polylines(img, [np.array(pts, np.int32)], False, (0, 255, 255), 2)
        cv2.putText(img, "row " + row["name"], (pts[0][0], pts[0][1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 2)
    if alert:
        C.box(img, alert["home"], (0, 255, 0), "earlier", 1)
        C.box(img, alert["box"], (0, 0, 255), f"{alert['behind_px']:+d}px  seat {alert['seat']}", 3)
        img = enlarge(img, alert)
    return img


def enlarge(img, alert, width=960):
    """Chair alert picture: the whole room on the left, a large close-up of the old and new chair places on the right."""
    H, W = img.shape[:2]
    bx = [alert["home"], alert["box"]]
    x1 = min(b[0] for b in bx); y1 = min(b[1] for b in bx); x2 = max(b[2] for b in bx); y2 = max(b[3] for b in bx)
    pw, ph = (x2 - x1) * 0.2, (y2 - y1) * 0.2
    ar = W / H
    cw = max(x2 - x1 + 2 * pw, (y2 - y1 + 2 * ph) * ar); ch = cw / ar
    cw, ch = min(cw, W), min(ch, H)
    left = int(min(max((x1 + x2) / 2 - cw / 2, 0), W - cw)); top = int(min(max((y1 + y2) / 2 - ch / 2, 0), H - ch))
    crop = img[top:top + int(ch), left:left + int(cw)]
    hh = int(width / ar)
    close = cv2.resize(crop, (width, hh), interpolation=cv2.INTER_CUBIC)
    full = cv2.resize(img, (width, hh), interpolation=cv2.INTER_CUBIC)
    for pic, txt in ((full, "whole room"), (close, "close-up: green = earlier place, red = now")):
        cv2.rectangle(pic, (0, 0), (width, 46), (0, 0, 0), -1)
        cv2.putText(pic, txt, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return np.hstack([full, close])
