"""Rules of the frisking analytics: the frisk_detect.py prototype's logic, unchanged, as functions over one YOLOE result.

YOLOE (yoloe-11l-seg.pt) runs with the text prompts in NAMES; the text embeddings are pre-computed in
models/frisk_yoloe_pe.pt, so the worker needs no text encoder. Each prompt maps to a class (PROMPT_CLASS); several
prompts per class because YOLOE scores each wording differently (the blue podium scores as "step stool").

  podium   person standing ON a podium: feet centred on its top surface, the podium low (< 0.3 x the person) and about
           one person wide, the same person standing still for PODIUM_HOLD looks. The podium's place is remembered
           (PODIUM_MEMORY_S), so a person hiding it still counts.
  hhmd     a wand in a person's hand area (chest to just above the feet, small next to them); a box YOLOE is unsure
           of (< WAND_SURE) must show the yellow of the yellow-and-black wands. A wand in 2 of the last 3 looks.
  gate     (hidden, FRISK_GATE_ALARM) a walk-through gate whose red/orange alarm lamp, beside its green pass lamp on the
           top panel, is lit.
"""
import os

import cv2
import numpy as np

NAMES = [
    "walk through metal detector gate", "door frame metal detector", "security archway",
    "handheld metal detector wand", "yellow and black wand", "yellow handheld metal detector",
    "frisking podium", "step stool", "wooden platform box",
    "person",
]
PROMPT_CLASS = {
    "walk through metal detector gate": "gate", "door frame metal detector": "gate", "security archway": "gate",
    "handheld metal detector wand": "hhmd", "yellow and black wand": "hhmd", "yellow handheld metal detector": "hhmd",
    "frisking podium": "podium", "step stool": "podium", "wooden platform box": "podium",
    "person": "person",
}
CONF = {"gate": 0.15, "hhmd": 0.12, "podium": 0.25, "person": 0.30}
MIN_CONF = min(CONF.values())
IMGSZ = int(os.environ.get("FRISK_IMGSZ", "960"))
WAND_SURE = 0.35            # a wand box this confident needs no yellow check

PODIUM_NEED = 3             # sightings before a podium is trusted
PODIUM_MEMORY_S = float(os.environ.get("FRISK_PODIUM_MEMORY_S", "120"))
PODIUM_HOLD = int(os.environ.get("FRISK_PODIUM_HOLD", "3"))
PODIUM_COOLDOWN_S = float(os.environ.get("FRISK_PODIUM_COOLDOWN_S", "20"))
HHMD_COOLDOWN_S = float(os.environ.get("FRISK_HHMD_COOLDOWN_S", "20"))

COLORS = {"gate": (255, 80, 0), "hhmd": (0, 0, 255), "podium": (0, 200, 255), "person": (0, 160, 0)}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def overlap_frac(small, big):
    """Fraction of `small` box that lies inside `big`."""
    x1, y1 = max(small[0], big[0]), max(small[1], big[1])
    x2, y2 = min(small[2], big[2]), min(small[3], big[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (small[2] - small[0]) * (small[3] - small[1])
    return inter / area if area > 0 else 0.0


def in_hand(box, persons):
    """Box sits where a held wand would be: mostly inside a person, between their chest and just above their feet,
    and small next to them (a queue-barrier pole or a wall fixture is not)."""
    x1, y1, x2, y2 = box
    cy = (y1 + y2) / 2
    for p in persons:
        ph, pw = p[3] - p[1], p[2] - p[0]
        if (overlap_frac(box, p) > 0.5 and (y2 - y1) < 0.45 * ph and (x2 - x1) < 0.6 * pw
                and p[1] + 0.2 * ph <= cy <= p[3] - 0.1 * ph and y2 < p[3] - 0.05 * ph):
            return True
    return False


def yellow_px(frame, box):
    """Bright yellow pixels in a box: handheld detectors here are yellow-and-black."""
    x1, y1, x2, y2 = [max(0, int(v)) for v in box]
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return 0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return int(((hsv[..., 0] >= 18) & (hsv[..., 0] <= 35) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 110)).sum())


def shape_ok(cls, box, W, H, persons):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    area = w * h / (W * H)
    if cls == "gate":
        # tall frame, not a sliver, not the whole image, and fully in view (a box cut by the image edge was a door)
        return h > 1.3 * w and h > 0.15 * H and area < 0.35 and x1 > 2 and x2 < W - 3
    if cls == "podium":
        # low box on the floor: not tall, not huge, bottom in lower 2/3 of image
        return h < 1.6 * w and area < 0.08 and y2 > H * 0.33
    if cls == "hhmd":
        return area < 0.02 and in_hand(box, persons)
    return True


def model_dets(result):
    """YOLOE ultralytics Result -> [(class, [x1, y1, x2, y2], conf)] above each class's threshold."""
    out = []
    b = result.boxes
    for c, sc, box in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist()):
        cls = PROMPT_CLASS[NAMES[int(c)]]
        if sc >= CONF[cls]:
            out.append((cls, [float(v) for v in box], float(sc)))
    return out


def filter_dets(raw, frame):
    """The prototype's detect(): shape rules, one box per object, the wand's yellow check.
    Returns (dets [(class, box, conf)] without persons, persons [box])."""
    H, W = frame.shape[:2]
    persons = [b for cls, b, sc in raw if cls == "person"]
    dets = []
    for cls, b, sc in sorted(raw, key=lambda d: -d[2]):
        if cls == "person" or not shape_ok(cls, b, W, H, persons):
            continue
        if any(d[0] == cls and iou(d[1], b) > 0.5 for d in dets):   # same object, weaker prompt
            continue
        if cls == "hhmd" and sc < WAND_SURE and yellow_px(frame, b) < 3:
            continue                                                  # unsure box without the wand's yellow
        dets.append((cls, b, sc))
    return dets, persons


# ── podium ────────────────────────────────────────────────────────────────────────────────────────────────────────
def on_podium(person, pod):
    """Person's feet (bottom-centre of their box) are on the podium's top surface."""
    px1, py1, px2, py2 = person
    x1, y1, x2, y2 = pod
    w, h = x2 - x1, y2 - y1
    fx = (px1 + px2) / 2
    ph, pw = py2 - py1, px2 - px1
    cx = (x1 + x2) / 2
    return (abs(fx - cx) <= 0.3 * w                    # feet centred on it, not standing beside it
            and y1 + 0.2 * h <= py2 <= y1 + 0.85 * h   # on the top surface: not behind it, not on the floor in front
            and h <= 0.3 * ph                          # a low platform, not a chair, table or bench
            and w <= 1.6 * pw)                         # about one person wide


class Podiums:
    """Remembers where podiums are, so a person standing on (and hiding) one still counts. A podium is trusted after
    `need` sightings and forgotten `memory` s after it was last seen."""

    def __init__(self, need=PODIUM_NEED, memory=PODIUM_MEMORY_S, hold=PODIUM_HOLD, cooldown=PODIUM_COOLDOWN_S):
        self.need, self.memory, self.hold, self.cooldown = need, memory, hold, cooldown
        self.items = []

    def update(self, boxes, persons, t):
        """boxes: [(box, conf)] podiums seen in this frame. Returns [(podium, person box)] to report."""
        for b, conf in boxes:
            m = max(self.items, key=lambda p: iou(p["box"], b), default=None)
            if m is not None and iou(m["box"], b) > 0.3:
                m.update(box=b, last=t, seen=m["seen"] + 1, conf=max(m["conf"], conf))
            else:
                self.items.append({"box": b, "last": t, "seen": 1, "conf": conf, "run": 0, "saved": -1e9})
        self.items = [p for p in self.items if t - p["last"] <= self.memory]
        fired = []
        for p in self.items:
            if p["seen"] < self.need:
                continue
            who = next((q for q in persons if on_podium(q, p["box"])), None)
            # same person standing still (a frisk takes seconds; walkers pass in one look or two)
            still = who is not None and p.get("who") is not None and iou(who, p["who"]) > 0.5
            p["run"] = (p["run"] + 1 if still else 1) if who else 0
            p["who"] = who
            if who and p["run"] >= self.hold and t - p["saved"] >= self.cooldown:
                p["saved"] = t
                fired.append((p, who))
        return fired


# ── hhmd ──────────────────────────────────────────────────────────────────────────────────────────────────────────
class Wands:
    """A wand moves while it is waved: a wand anywhere in 2 of the last 3 looks; one report per `cooldown` s."""

    def __init__(self, cooldown=HHMD_COOLDOWN_S):
        self.cooldown, self.hist, self.last = cooldown, [], -1e9

    def update(self, wands, t):
        self.hist = (self.hist + [bool(wands)])[-3:]
        if wands and sum(self.hist) >= 2 and t - self.last >= self.cooldown:
            self.last = t
            return max(wands, key=lambda d: d[2])
        return None


# ── gate red light (hidden: FRISK_GATE_ALARM) ─────────────────────────────────────────────────────────────────────
class GateTracker:
    """Confirms a gate only after it is seen at the same spot in `need` of the last `window` looks."""

    def __init__(self, need=3, window=5):
        self.need, self.window = need, window
        self.tracks = []

    def update(self, boxes):
        matched = set()
        for b, conf in boxes:
            best = max(self.tracks, key=lambda tr: iou(tr["box"], b), default=None)
            if best is not None and iou(best["box"], b) > 0.3 and id(best) not in matched:
                tr = best
                tr["box"] = b
            else:
                tr = {"box": b, "hits": []}
                self.tracks.append(tr)
            matched.add(id(tr))
            tr["hit_now"], tr["conf"] = True, conf
        for tr in self.tracks:
            tr["hits"] = (tr["hits"] + [tr.pop("hit_now", False)])[-self.window:]
        self.tracks = [tr for tr in self.tracks if any(tr["hits"])]
        return [tr for tr in self.tracks if sum(tr["hits"]) >= self.need]


def panel_lamps(frame, box):
    """Small lit lamps on the dark display panel of a gate's crossbar -> (orange, green): [(x, y, area)].
    A lit lamp on camera is a tiny, very bright blob whose colour is washed out by glare (16674 gate, 20-Dec-2026:
    alarm hue 5-30 / sat 35-85, pass hue 35-100 / sat 8-40). LED-sized blobs on a dark panel only."""
    x1, y1, x2, y2 = [max(0, int(v)) for v in box]
    h, w = y2 - y1, x2 - x1
    by1, by2 = y1 + int(h * 0.02), y1 + max(3, int(h * 0.10))
    bx1, bx2 = x1 + int(w * 0.1), x2 - int(w * 0.1)
    band = frame[by1:by2, bx1:bx2]
    if band.size == 0:
        return [], []
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    hue, sat, val = [hsv[..., k].astype(np.int32) for k in range(3)]
    bright = val >= 190
    masks = {
        "orange": ((((hue >= 5) & (hue <= 30)) | (hue >= 170)) & (sat >= 35) & bright),
        "green": ((hue >= 35) & (hue <= 100) & (sat >= 8) & bright),
    }
    max_side = max(3, int(w * 0.09))
    out = {}
    for name, m in masks.items():
        n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        blobs = []
        for k in range(1, n):
            if st[k, cv2.CC_STAT_WIDTH] > max_side or st[k, cv2.CC_STAT_HEIGHT] > max_side:
                continue
            blob = (lab == k).astype(np.uint8)
            ring = cv2.dilate(blob, np.ones((7, 7), np.uint8)) - cv2.dilate(blob, np.ones((3, 3), np.uint8))
            if ring.sum() and val[ring > 0].mean() < 140:
                blobs.append((cen[k][0] + bx1, cen[k][1] + by1, int(st[k, cv2.CC_STAT_AREA])))
        out[name] = blobs
    return out["orange"], out["green"]


class RedLight:
    """Per gate: learns its green pass lamp, then reports an orange alarm lamp beside it lit for `hold` checks."""

    def __init__(self, abs_min=4, hold=2, cooldown=10, learn=25, min_green=0.3):
        self.abs_min, self.hold, self.cooldown = abs_min, hold, cooldown
        self.learn, self.min_green = learn, min_green
        self.checks, self.greens, self.run, self.last = 0, [], 0, -1e9

    def update(self, orange, green, box, t):
        self.checks += 1
        if green:
            self.greens.append(max(green, key=lambda b: b[2])[:2])
            self.greens = self.greens[-200:]
        if self.checks < self.learn or len(self.greens) < self.min_green * min(self.checks, 200):
            self.run = 0
            return 0
        gx, gy = np.median(np.array(self.greens), axis=0)
        w, h = box[2] - box[0], box[3] - box[1]
        px = sum(a for x, y, a in orange if abs(x - gx) <= 0.3 * w and abs(y - gy) <= 0.04 * h)
        self.run = self.run + 1 if px >= self.abs_min else 0
        if self.run >= self.hold and t - self.last >= self.cooldown:
            self.last = t
            return px
        return 0


# ── evidence image ────────────────────────────────────────────────────────────────────────────────────────────────
def draw(frame, boxes, title):
    """boxes: [(label, box, colour key)]. Only the alert's own objects are drawn."""
    im = frame.copy()
    for label, box, key in boxes:
        x1, y1, x2, y2 = [int(v) for v in box]
        c = COLORS[key]
        cv2.rectangle(im, (x1, y1), (x2, y2), c, 2)
        cv2.putText(im, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
    cv2.putText(im, title, (8, im.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return im

