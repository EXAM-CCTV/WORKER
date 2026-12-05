#!/usr/bin/env python3
"""Cubicle-aware proximity rules: seat map -> elevation -> roles -> timed events.

Input: per_frame[i] = {track_id: observation} from perception.Perception (one entry per sampled frame,
~5 fps) and times[i] in seconds. Optionally a per-crop staff probability (role_classifier) and a
per-crop green fraction (armband / vest).

  1. SeatMap    Learned from where people sit still. A seat is a seated-shoulder anchor with its own
                image scale and seat pitch, so perspective is handled per seat.
  2. Elevation  How far a person's shoulders are above the seated level of the seat they are over
                (in that seat's body-widths). Works when desks and partitions hide the legs.
  3. Roles      staff / student / unknown: the appearance classifier when available, with behavioural
                guards (seated in one cubicle for long, still for minutes, hi-vis vest, ...).
  4. Events     (all need an exam in progress: >= EXAM_MIN_SEATED students seated)
        staff_at_cubicle    staff STANDING STILL at a seated student, inside the cubicle or in the
                            row beside it, for >= T_STAFF_AT s (walking past / taking rounds never fires)
        staff_group         >= 2 staff standing still together for >= T_GROUP s
        staff_sitting_long  two staff seated together for >= T_SIT_LONG s
        student_intrusion   a neighbour leaning into the adjacent occupied cubicle (>= T_INTRUDE s), or a
                            candidate who walked over standing inside another occupied cubicle (>= T_VISIT s)

Damaged video: frames marked invalid are dropped (not treated as "nobody there"); frozen frames
(the DVR repeating a frame) are dropped AND their time is taken out, so durations are real time.
All thresholds live in P and can be overridden per call: CubicleProximitySystem(params={...}).
"""
import math
from collections import defaultdict

import numpy as np

KM = 0.35
L_SHO, R_SHO = 5, 6

P = dict(
    # seat map
    SETTLE_WIN_S=8.0,        # settled = barely moves over a window of this length
    SETTLE_MOVE=0.7,         # ... anchor range (10-90 pct) < this many body-widths (writing/typing is fine)
    SEAT_MERGE=0.7,          # settled positions closer than this (body-widths) = same seat
    SEAT_SCALE_TOL=1.35,
    SEAT_MIN_FRAC=0.2,       # seat needs settled occupancy >= min(SEAT_MIN_S, frac * footage): students
    SEAT_MIN_S=120.0,        # sit for the whole exam, staff rarely stand still in one spot for minutes
    PITCH_MIN=1.4, PITCH_MAX=3.5, PITCH_DEFAULT=2.2,
    # cell
    CELL_HALF_W=0.5,         # half cell width = this x seat pitch
    CELL_UP=2.2,             # cell extends this far above the seated shoulder (standing people)
    CELL_DOWN=0.9,
    CELL_SCALE_TOL=1.5,
    CELL_BOTTOM=0.2,         # the person's box must reach >= this (body-widths) below the seat's shoulder
                             # level: someone in the row behind is cut off by the partition above it
    STAND_BOTTOM=1.0,        # 'standing over a seat' also needs the body to continue this far below it
    DEPTH_GATE=1.0,          # |depth diff| / frame depth spread
    # posture / roles
    SEATED_ELEV=0.55,        # elevation below this = seated level
    STAND_ELEV=0.9,          # elevation above this = standing
    STAND_FRAC=0.5,
    MOVE_BW=3.0,             # robust travel > this => walked
    DUP_OVERLAP=0.6,         # two boxes overlapping this much (of the smaller) ...
    DUP_ANCHOR=0.3,          # ... with shoulders this close (body-widths) = one person detected twice
    LATE_SIT_PRIOR_S=30.0,   # walked in during the exam and sat in a seat that was empty for the
    LATE_SIT_EMPTY=0.7,      # preceding >= this many seconds (>= this fraction empty) => staff, not student
    VEST_FRAC=0.15,
    GREEN_FRAC=0.05,         # green armband/vest: upper-body crop green share (75th pct over the track);
                             # 0/406 settled students reach it on the long-video sample
    STUDENT_SETTLED=0.5,
    SEATED_ANY=0.6,          # seated level in some cubicle for >= this share of the track ...
    NEVER_STOOD=0.1,         # ... and standing in < this share => student
    MIN_TRACK_S=3.0,
    # events
    GAP_S=1.2,
    GAP_S_STAFF_AT=6.0,      # v4: a stop is often split by a step back / occlusion
    MIN_IN_ZONE=0.6,         # ... but the staff must be at the student for >= this share of the bridged span
    MAX_UNOBSERVED_S=15.0,   # damaged-video gaps up to this long can be bridged ...
    GAP_CHECK_S=2.0,         # ... but across any gap > this, each flagged person must reappear where they were
    GAP_JUMP_BW=1.5,         # (<= this many body-widths): otherwise it is a different person (ID drift) / a passer
    DROP_FROZEN=True,
    FROZEN_RETIME=False,     # False: repeated frames are simply NOT OBSERVED (dropped). True: also remove their time
                             # from the timeline (only if you know the recorder stretched the file)
    OBS_STEP_MAX=15.0,       # a step between two observed frames counts at most this many seconds towards a stop /
                             # group duration. Damaged gaps up to MAX_UNOBSERVED_S count as real time, guarded by the
                             # continuity check (GAP_JUMP_BW) and MIN_OBSERVED; repeated (frozen) frames are dropped
    STOP_STATIONARY_ONLY=True,  # a stop's duration counts only frames where the staff is standing still (not arriving/leaving)
    STAFF_STAT_SHARE=0.7,    # a stop: the staff member is stationary (not walking) in >= this share of its frames
    SIT_KNEE=0.55,           # keypoints: knee below hip by < this x torso length = seated (standing ~0.7-0.85)
    GROUP_STANDING=True,     # a staff CROWD = people standing together; seated/mixed pairs only via staff_sitting_long
    #  # damaged-video gaps up to this long can be bridged if nothing observed changed
    MIN_OBSERVED=0.5,        # an event must be actually observed for >= this share of its duration
    T_STAFF_AT=20.0,         # user: only flag an invigilator actually standing in a cubicle for long (18 s stop = passing)
    T_INTRUDE=5.0,           # 2 Dec 2026: 3 s let neighbours sitting normally through at sparse feeds
    T_VISIT=5.0,             # v4 rule (c), 2nd form: a candidate who walked over and STANDS at another occupied
    VISIT_HR=1.2,            # cubicle (taller than the seated owner) for >= T_VISIT s
    TH_VISITOR=0.3,          # ... and clearly looks like a candidate (p_staff < this over the event)
    T_GROUP=10.0,
    T_SIT_LONG=60.0,
    STAFF_STILL=2.5,         # v4: standing+shifting/bending = 1-2 bw over 20 s; a patrol (>=1 bw/s) crosses the zone in seconds
    MIN_BODY_FRAC=0.6,       # flagged person must show both shoulders in >= 60% of the event
    GROUP_DIST=2.4,
    GROUP_SCALE_TOL_SAME_DEPTH=2.0,
    GAP_S_GROUP=4.0,         # bridge short breaks in a group (occlusion / one steps aside) ...
    MIN_TOGETHER=0.6,        # ... but together for >= this share of the frames where both are seen
    MIXED_HR=1.4,            # one standing next to one seated (box-height ratio >= this) = a stop at a seated
                             # person, not a crowd -> needs the staff-at duration T_STAFF_AT
    GROUP_STILL=2.5,         # sanity check over the whole run (per-frame stationarity is the main test)
    STAT_WIN_S=1.0,          # per-frame stationary: anchor moves <= STAT_BW body-widths within +-STAT_WIN_S
    STAT_BW=1.2,
    MIN_COND_SHARE=0.15,     # 2 Dec 2026: an event's condition must be SEEN (distinct, non-frozen, non-broken frames)
                             # for >= this share of its duration. Labelled SICPO candidates: real events 0.25-1.0,
                             # events glued together across frozen/broken video 0.08-0.20 (0.6 lost real events:
                             # these DVRs freeze so much that real stops are often only 25-40% observable)
    MIN_COND_FRAMES=3,       # ... and in at least this many frames
    MIN_PERSON_H=0.15,       # 2 Dec 2026: the TALLER person >= this share of the frame height (median over the
                             # event). 91 labelled SICPO candidates: real events >= 0.19, tiny far pairs <= 0.134
    STOP_STILL_FRAMES=4,     # staff_at_cubicle: staff seen at ONE spot (within STOP_SPOT_BW of the stop's median spot)
    STOP_STILL_SPAN=9.0,     # on >= this many unfrozen frames spanning >= this many seconds of CONTENT time (frozen
    STOP_SPOT_BW=1.0,        # video removed). Labelled SICPO: passers stitched across freezes 0-7 s, real stops 9-61 s
    STOP_MOVE_BW=0.5,        # ... and moving (> this bw between consecutive unfrozen frames) on at most
    STOP_MOVING_SHARE=0.5,   # this share of them (a passer moves on nearly every frame; real stops <= 0.5)
    STOP_FEET_RANGE=0.35,    # ... and the feet stay put: 10-90 pct range of box bottom <= this x body height
    STAFF_SEATED_KNEE=0.45,  # staff_at_cubicle: staff knee-below-hip / torso median < this on >= 5 frames = SITTING
                             # (a seated neighbour, not an invigilator stopped at the desk; real stops 0.6-0.8)
    PAIR_BEST_ONLY=True,     # 3 Dec 2026 (user review): per frame a stopped staff member is paired with ONE student,
                             # the one he is actually at (feet level with the chair, nearest sideways, on the side
                             # he faces), not with whoever else falls in the zone (row behind / in front)
    STU_FOOT_MAX=0.4,        # staff_at: student's box bottom may sit at most this x staff height ABOVE the staff's feet
    STU_FOOT_MIN=-0.35,      # ... or this far below (median over the stop). Row-behind students: 0.54-0.85;
                             # students the staff stands at: -0.16..0.33 (labelled SICPO + 3 Dec user review)
    FACE_AWAY_MIN=4,         # staff_at: staff clearly facing AWAY from the student (nose/ear direction) on >= this
    FACE_AWAY_RATIO=3.0,     # many frames and >= this x the frames facing toward him = attending someone else
    FACE_AWAY_SHARE=0.25,    # ... and on >= this share of the frames with the student beside him
    FACE_MIN_DX=0.75,        # ... judged only when the student is beside him (>= this x staff box width sideways);
                             # standing over / behind the student the head direction says nothing
    GROUP_BEHIND_FEET=0.4,   # staff_group: feet levels differ by > this x the taller height AND head tops by
    GROUP_BEHIND_HEAD=0.12,  # > this = one behind the other (labelled: real groups feet<=0.36 or heads<=0.11)
    GROUP_HEAD_MAX=0.3,      # standing group: head tops within this x the taller height (labelled real <= 0.26)
    GROUP_FOOT_DIFF=0.6,     # staff_group: feet level differ by > this x the taller body height, or heights differ
    GROUP_H_RATIO=3.0,       # by > this ratio (BOTH) = one standing far BEHIND the other. 2 Dec: real groups reach
                             # feet 0.74 / ratio 2.58 (170302, user-confirmed), so only the extreme case is cut
    GAP_MISSED_OBS=2,        # run bridging tolerates this many more missed observations (x frame interval)
    SPARSE_DT_MAX=3.0,       # ... with the frame interval counted at most this long
    STAT_MAX_GAP_S=6.0,      # sparse feed: compare with the neighbouring frame up to this far away (walking ~1-3 bw/s)
    INTRUDE_HEAD=0.35,
    ATTEND_DIST=0.0,         # (legacy radial zone; superseded by ATTEND_DX_PITCH)
    ATTEND_DX_PITCH=1.35,    # client rule (v4): staff STOPPED beside a seated student in the row = flag (2 Dec: a
                             # narrower 0.8 was tried and lost real stops beside the cubicle -> kept). Zone =
                             # sideways within 1.15 seat pitches (reaches the neighbouring seat position / aisle)
    TALL_HR=1.6,             # clearly standing tall next to the seated student at the same depth (|dd| <= TALL_DD):
    TALL_DD=0.5,             # legs may be hidden by the partition (standing behind the row) and the side-view
    TALL_BOTTOM=0.5,         # shoulder scale is noisy -> relaxed bottom gate and scale tolerance
    TALL_SCALE_TOL=1.8,
    EDGE_PX=8,               # a box whose bottom touches the frame edge passes the body-bottom gate
    BODY_OK_PSTAFF=0.7,      # skip the shoulders gate when the appearance model is this sure it is staff         # aisle "attending zone" DISABLED (user: aisle stops are passing by); was 1.6
    ATTEND_SCALE_TOL=1.35,   # ... at the same scale (same depth) => at the cubicle opening
    STAFF_H_RATIO=1.05,      # staff box must be taller than the seated student's (row-behind people are
                             # cut off by the partition and look SHORTER; reviewed: 11/12 real >=1.1, 13/14 FP <1)
    INTRUDE_H_RATIO=0.9,     # an intruder physically in the cell shows a full seated body ...
    INTRUDE_BOTTOM=1.2,      # ... reaching >= this (body-widths) below the seat's shoulder level
    TELEPORT=1.2,            # per-frame jump > this (body-widths) = tracker ID switch, not walking
    EXAM_MIN_SEATED=3,
    EXAM_MAX_WALK_MIN=4,     # room settled = at most max(this, EXAM_MAX_WALK_FRAC x people present) walking
    EXAM_MAX_WALK_FRAC=0.25, # (start / end / break of a session: many move at once -> no alerts)
    UNKNOWN_AS_STAFF=False,
    UNKNOWN_OWNER=True,
    UNKNOWN_STANDING_IN_CELL=True,
    UNKNOWN_H_RATIO=1.2,
    # appearance role classifier (CLIP head trained on the user's staff/candidate labels; v4)
    ROLE_MIN_CROPS=2,        # track needs >= this many classified crops to use the classifier
    TH_STAFF=0.5,            # track mean p_staff >= this -> staff
    TH_STAFF_SETTLED=0.6,    # ... but a person settled in one cubicle seat needs p_staff >= this to be staff
    STILL_LONG_S=60.0,       # ... same for a person who barely moves (< STILL_MOVE bw) for >= this long
    STILL_MOVE=1.0,
    ATTEND_UNSEATED=False,   # also check stops at still candidates with NO learned seat (off: it adds false alarms on
                             # tiny far-away people and recovered no real event in the evaluation)
    TH_CAND=0.5,             # track mean p_staff <  this -> candidate (student)
    TH_STAFF_EVENT=0.35,     # the flagged staff must also look like staff DURING the event (ID drift)
    TH_STAFF_AT_TRACK=0.6,   # alerting needs a clearer staff score than role assignment: the staff in a
    TH_GROUP_TRACK=0.65,     # staff_at alert / BOTH members of a staff group (no candidate context to lean on)
    TH_CAND_EVENT=0.5,       # the cubicle owner / intruder must look like a candidate during the event  # unknown-role person standing inside an occupied cubicle counts      # a still, seated-level unknown-role person can be the cubicle occupant  # recall audit only: treat unknown-role people as staff       # events only while an exam is running: >= this many students seated in cubicles       # intruder's head must be within this x pitch of the owner's seat centre
)


FACE_KM = 0.5


def facing_dir(k):
    """Horizontal facing of a person in the image from pose keypoints: +1 right, -1 left, 0 unknown.
    Nose offset from the shoulder midpoint >= 0.3 x shoulder width."""
    if k is None:
        return 0
    k = np.asarray(k)
    if k.shape[0] < 7 or k[5, 2] < FACE_KM or k[6, 2] < FACE_KM or k[0, 2] < FACE_KM:
        return 0
    mid, sw = (k[5, 0] + k[6, 0]) / 2, abs(k[5, 0] - k[6, 0])
    off = (k[0, 0] - mid) / max(sw, 1.0)
    return int(np.sign(off)) if abs(off) >= 0.3 else 0     # (a single visible ear is too weak a cue: not used)


def anchor(o):
    """Shoulder midpoint (visible from front, back and side; legs/desk do not matter)."""
    k = o.get("kps")
    if k is not None and k[L_SHO, 2] >= KM and k[R_SHO, 2] >= KM:
        return (float(k[L_SHO, 0] + k[R_SHO, 0]) / 2.0, float(k[L_SHO, 1] + k[R_SHO, 1]) / 2.0)
    hx, hy = o["head"]
    return (hx, hy + 0.55 * scale(o))


def scale(o):
    """Body ruler in px: shoulder width, but never below half the box width (side views collapse it)."""
    return max(float(o["size"]), 0.5 * (o["box"][2] - o["box"][0]))


def tracks_of(per_frame):
    tr = defaultdict(list)
    for fi, pr in enumerate(per_frame):
        for tid, o in pr.items():
            tr[tid].append((fi, o))
    return tr


def _box_h(o):
    return o["box"][3] - o["box"][1]


def _fps(times):
    return (len(times) - 1) / max(1e-6, times[-1] - times[0]) if len(times) > 1 else 5.0


class SeatMap:
    """Cubicles of one camera. seats: list of dict(x, y, s, depth, pitch, support_s)."""

    def __init__(self, seats, hw=None, p=None):
        self.seats, self.hw, self.p = seats, hw, p or P
        self._arr()

    def _arr(self):
        S = self.seats
        self.X = np.array([s["x"] for s in S], float)
        self.Y = np.array([s["y"] for s in S], float)
        self.S = np.array([s["s"] for s in S], float)
        self.D = np.array([np.nan if s["depth"] is None else s["depth"] for s in S], float)
        self.PI = np.array([s.get("pitch", P["PITCH_DEFAULT"]) for s in S], float)

    # ---------------------------------------------------------------- learning
    @classmethod
    def learn(cls, per_frame, times, hw=None, p=None):
        return cls.learn_multi([(per_frame, times)], hw, p)

    @classmethod
    def learn_multi(cls, segments, hw=None, p=None):
        """Learn from several recordings of the same (fixed) camera."""
        p = p or P
        samples = []
        span = 0.0
        for per_frame, times in segments:
            if len(times) > 1:
                span += times[-1] - times[0]
            samples += cls._settled_samples(per_frame, times, p)
        return cls._from_samples(samples, max(span, 1.0), hw, p)

    @staticmethod
    def _settled_samples(per_frame, times, p):
        fps = _fps(times)
        seg = times[-1] - times[0] if len(times) > 1 else 0.0
        win_s = min(p["SETTLE_WIN_S"], max(2.5, 0.3 * seg))      # short recordings: shorter window
        win = max(3, int(round(win_s * fps)))
        samples = []
        for tid, hist in tracks_of(per_frame).items():
            if len(hist) < win:
                continue
            pts = np.array([anchor(o) for _, o in hist])
            sc = np.array([scale(o) for _, o in hist])
            fis = np.array([fi for fi, _ in hist])
            for s in range(0, len(hist) - win + 1, max(1, win // 2)):
                e = s + win
                if fis[e - 1] - fis[s] > 1.4 * win:
                    continue
                ms = float(np.median(sc[s:e]))
                rng = np.percentile(pts[s:e], 90, axis=0) - np.percentile(pts[s:e], 10, axis=0)
                if math.hypot(*rng) / max(1.0, ms) > p["SETTLE_MOVE"]:
                    continue
                dep = [o["depth"] for _, o in hist[s:e] if o.get("depth") is not None]
                samples.append(dict(x=float(np.median(pts[s:e, 0])), y=float(np.median(pts[s:e, 1])), s=ms,
                                    depth=float(np.median(dep)) if dep else None, dur=(win // 2) / fps, tid=tid))
        return samples

    @classmethod
    def _from_samples(cls, samples, span, hw, p):
        samples.sort(key=lambda s: -s["s"])
        clusters = []
        for s in samples:
            best, bd = None, 1e9
            for c in clusters:
                if max(c["s"], s["s"]) / max(1e-6, min(c["s"], s["s"])) > p["SEAT_SCALE_TOL"]:
                    continue
                d = math.hypot(s["x"] - c["x"], s["y"] - c["y"]) / c["s"]
                if d < p["SEAT_MERGE"] and d < bd:
                    best, bd = c, d
            if best is None:
                clusters.append(dict(xs=[s["x"]], ys=[s["y"]], ss=[s["s"]], ds=[] if s["depth"] is None else [s["depth"]],
                                     dur=s["dur"], x=s["x"], y=s["y"], s=s["s"], tids={id(s)}))
            else:
                c = best
                c["xs"].append(s["x"]); c["ys"].append(s["y"]); c["ss"].append(s["s"]); c["dur"] += s["dur"]
                c["tids"].add(id(s))
                if s["depth"] is not None:
                    c["ds"].append(s["depth"])
                c["x"], c["y"], c["s"] = float(np.median(c["xs"])), float(np.median(c["ys"])), float(np.median(c["ss"]))
        need = min(p["SEAT_MIN_S"], p["SEAT_MIN_FRAC"] * span)
        seats = sorted([dict(x=c["x"], y=c["y"], s=c["s"], depth=float(np.median(c["ds"])) if c["ds"] else None,
                             support_s=round(c["dur"], 1), n_tracks=len(c["tids"]))
                        for c in clusters if c["dur"] >= need], key=lambda s: -s["support_s"])
        keep = []
        for s in seats:
            if all(math.hypot(s["x"] - k["x"], s["y"] - k["y"]) / min(s["s"], k["s"]) >= p["SEAT_MERGE"]
                   or max(s["s"], k["s"]) / min(s["s"], k["s"]) > p["SEAT_SCALE_TOL"] for k in keep):
                keep.append(s)
        keep.sort(key=lambda s: (s["y"], s["x"]))
        m = cls(keep, hw, p)
        m._pitches()
        return m

    def _pitches(self):
        p = self.p
        found = []
        for i, s in enumerate(self.seats):
            best = None
            for j, t in enumerate(self.seats):
                if i == j or max(s["s"], t["s"]) / min(s["s"], t["s"]) > 1.3:
                    continue
                dx, dy = (t["x"] - s["x"]) / s["s"], (t["y"] - s["y"]) / s["s"]
                if abs(dy) > 0.6 * abs(dx) + 0.4:            # same row = mostly sideways
                    continue
                d = math.hypot(dx, dy)
                if d >= p["PITCH_MIN"] and (best is None or d < best):
                    best = d
            s["pitch"] = best
            if best is not None and best <= p["PITCH_MAX"]:
                found.append(best)
        cam = float(np.median(found)) if found else p["PITCH_DEFAULT"]
        for s in self.seats:                                  # neighbour missing/empty -> camera pitch
            if s["pitch"] is None or s["pitch"] > 1.3 * cam:
                s["pitch"] = cam
            s["pitch"] = float(min(max(s["pitch"], p["PITCH_MIN"]), p["PITCH_MAX"]))
        self.cam_pitch = cam
        self._arr()

    # ---------------------------------------------------------------- per-observation geometry
    def locate(self, o, spread=None):
        """-> (seat index or None, elevation). Elevation = shoulder height above that seat's seated
        shoulder level, in the seat's body-widths (positive = higher)."""
        if not len(self.seats):
            return None, None
        ax, ay = anchor(o)
        sc = scale(o)
        p = self.p
        sr = np.maximum(sc, self.S) / np.maximum(1e-6, np.minimum(sc, self.S))
        dx = (ax - self.X) / self.S
        dy = (ay - self.Y) / self.S
        hw = p["CELL_HALF_W"] * self.PI
        bot = (o["box"][3] - self.Y) / self.S
        ok = (sr <= p["CELL_SCALE_TOL"]) & (np.abs(dx) <= hw) & (dy >= -p["CELL_UP"]) & (dy <= p["CELL_DOWN"]) \
            & (bot >= p["CELL_BOTTOM"])
        if spread and o.get("depth") is not None:
            dd = np.abs(o["depth"] - self.D) / spread
            ok &= ~(dd > p["DEPTH_GATE"])                    # NaN depth -> no gate
        if not ok.any():
            return None, None
        # prefer the seat with matching scale, centred horizontally, at or just below the shoulders
        cost = (dx / hw) ** 2 + 0.6 * (sr - 1.0) + 0.15 * np.abs(dy)
        cost[~ok] = np.inf
        i = int(np.argmin(cost))
        elev = float(-dy[i])
        if elev >= p["STAND_ELEV"] and bot[i] < p["STAND_BOTTOM"]:
            elev = min(elev, p["SEATED_ELEV"] + 0.2)          # elevated but body cut off: not standing here
        return i, elev


class CubicleProximitySystem:
    _frozen_min_run = 3          # consecutive repeated frames (0.6 s at 5 fps) before it counts as a DVR freeze
    def __init__(self, seat_map=None, params=None):
        self.p = dict(P, **(params or {}))
        self.seat_map = seat_map

    # ---------------------------------------------------------------- roles
    def roles(self, per_frame, times, loc):
        p = self.p
        fps = _fps(times)
        out = {}
        for tid, hist in tracks_of(per_frame).items():
            n = len(hist)
            pts = np.array([anchor(o) for _, o in hist])
            sc = float(np.median([scale(o) for _, o in hist]))
            move = self._robust_move(hist, pts, sc)
            vest = float(np.median([o.get("vest", 0.0) or 0.0 for _, o in hist]))
            gv = [self._app[(fi, tid)] for fi, _ in hist if (fi, tid) in getattr(self, "_app", {})]
            green = float(np.percentile(gv, 75)) if len(gv) >= 3 else 0.0
            L = [loc.get((fi, tid), (None, None)) for fi, _ in hist]
            seated = [c for (c, e), (_, o) in zip(L, hist)
                      if c is not None and e < p["SEATED_ELEV"]]
            ev = [e for c, e in L if c is not None]
            st_frames = [e is not None and e >= p["STAND_ELEV"] for c, e in L]
            stand = float(np.mean(st_frames)) if st_frames else 0.0
            seated_any = len(seated) / max(1, n)                 # at seated level in ANY cubicle
            home, settled = None, 0.0
            if seated:
                vals, cnt = np.unique(seated, return_counts=True)
                home = int(vals[np.argmax(cnt)])
                settled = float(cnt.max()) / n
            late_sitter = False
            if settled >= p["STUDENT_SETTLED"] and move > p["MOVE_BW"] and home is not None:
                late_sitter = self._seat_was_empty(home, hist[0][0], tid, loc, fps, len(per_frame))
            if vest >= p["VEST_FRAC"]:
                role = "staff"
            elif (settled >= p["STUDENT_SETTLED"] or (seated_any >= p["SEATED_ANY"] and stand < p["NEVER_STOOD"])) \
                    and not late_sitter:
                role = "student"                              # (2nd test: a drifting track id across seated students)
            elif late_sitter or green >= p["GREEN_FRAC"]:
                role = "staff"
            elif n / fps < p["MIN_TRACK_S"]:
                role = "unknown"
            elif move > p["MOVE_BW"] or stand >= p["STAND_FRAC"]:
                role = "staff"
            elif settled >= 0.3:
                role = "student"
            else:
                role = "unknown"
            sp = getattr(self, "_sp_track", {}).get(tid, [])
            pst = float(np.mean(sp)) if len(sp) >= p["ROLE_MIN_CROPS"] else None
            if pst is not None and vest < p["VEST_FRAC"]:
                still_long = move < p["STILL_MOVE"] and n / fps >= p["STILL_LONG_S"]
                if pst >= p["TH_STAFF"] and not ((settled >= p["STUDENT_SETTLED"] or still_long) and pst < p["TH_STAFF_SETTLED"]):
                    role = "staff"                    # (a settled cubicle occupant needs a confident staff score)
                elif pst < p["TH_CAND"]:
                    role = "student"
            out[tid] = dict(role=role, p_staff=None if pst is None else round(pst, 3), settled_frac=round(settled, 2), move_bw=round(move, 2), late_sitter=late_sitter, green=round(green, 3), seated_any=round(seated_any, 2),
                            stand_frac=round(stand, 2), vest=round(vest, 3), home=home, n=n)
        return out

    def _robust_move(self, hist, pts, sc):
        """Travel within continuous segments of the track; a jump between consecutive frames larger
        than TELEPORT body-widths is an ID switch between two people, so the track is cut there."""
        if len(pts) < 3:
            return 0.0
        fis = np.array([f for f, _ in hist])
        step = np.hypot(*(np.diff(pts, axis=0).T)) / max(1.0, sc)
        # an ID switch = a jump faster than anyone walks (TELEPORT bw in one 5 fps step = 6 bw/s); timed, so a
        # sparse feed (seconds between frames) does not cut every walker into pieces
        dts = np.diff([self._times[f] for f in fis]) if getattr(self, "_times", None) is not None else np.diff(fis) * 0.2
        cut = np.where((step > np.maximum(self.p["TELEPORT"], self.p["TELEPORT"] / 0.2 * dts))
                       & (dts <= max(0.6, 3.0 * getattr(self, "_dt", 0.2))))[0]
        best, start = 0.0, 0
        for c in list(cut) + [len(pts) - 1]:
            seg = pts[start:c + 1]
            if len(seg) >= 3:
                rng = np.percentile(seg, 95, axis=0) - np.percentile(seg, 5, axis=0)
                best = max(best, float(np.hypot(*rng)) / max(1.0, sc))
            start = c + 1
        return best

    def _seat_was_empty(self, seat, f_first, tid, loc, fps, nfr):
        """Was `seat` mostly unoccupied (at seated level) in the LATE_SIT_PRIOR_S before frame f_first?"""
        if not hasattr(self, "_occ"):
            self._occ = defaultdict(set)
            for (fi, t), (c, e) in loc.items():
                if e < self.p["SEATED_ELEV"]:
                    self._occ[c].add(fi)
        n = int(self.p["LATE_SIT_PRIOR_S"] * fps)
        if f_first < n:
            return False                                      # not enough history: assume student
        prior = range(f_first - n, f_first)
        occ = sum(1 for f in prior if f in self._occ[seat])
        return 1.0 - occ / n >= self.p["LATE_SIT_EMPTY"]

    # ---------------------------------------------------------------- main decision
    def decide(self, per_frame, times, appearance=None, valid=None, staff_p=None, _frozen_done=False):
        """appearance: optional {(frame, tid): upper-body green fraction} from person crops.
        valid: optional per-frame bool; False = damaged frame (grey / lost keyframe). Damaged frames are
        treated as NOT OBSERVED (dropped), never as 'nobody there'. Returned frame indices (f0/f1)
        refer to the original per_frame list."""
        frozen = self._frozen(per_frame) if self.p["DROP_FROZEN"] and not _frozen_done else [False] * len(per_frame)
        if any(frozen):
            # A frozen (repeated) frame is the DVR stretching the file: the burnt-in clock does not advance.
            # Remove it AND take its time out of the timeline, so durations are real time.
            keep = [i for i, fz in enumerate(frozen) if not fz]
            shift, tt = 0.0, []
            for i in range(len(times)):
                if not self.p["FROZEN_RETIME"]:
                    pass
                elif i > 0 and frozen[i]:
                    shift += times[i] - times[i - 1]
                elif i > 0 and frozen[i - 1]:
                    shift += times[i] - times[i - 1]      # the step out of a freeze is also no real time
                tt.append(times[i] - shift)
            sub_valid = None if valid is None else [valid[i] for i in keep]
            res = self.decide([per_frame[i] for i in keep], [tt[i] for i in keep], appearance=self._sub(appearance, keep), valid=sub_valid,
                              staff_p=self._sub(staff_p, keep), _frozen_done=True)
            for e in res["events"]:
                e["f0"], e["f1"] = keep[e["f0"]], keep[e["f1"]]
                e["t0"], e["t1"] = times[e["f0"]], times[e["f1"]]    # report file times (for rendering)
            res["frozen_frames"] = int(sum(frozen))
            return res
        if valid is not None and not all(valid):
            keep = [i for i, v in enumerate(valid) if v]
            remap = {i: k for k, i in enumerate(keep)}
            app = {(remap[f], t): v for (f, t), v in (appearance or {}).items() if f in remap}
            spp = {(remap[f], t): v for (f, t), v in (staff_p or {}).items() if f in remap}
            res = self.decide([per_frame[i] for i in keep], [times[i] for i in keep], app, staff_p=spp, _frozen_done=True)
            for e in res["events"]:
                e["f0"], e["f1"] = keep[e["f0"]], keep[e["f1"]]
            res["observed_frac"] = len(keep) / max(1, len(per_frame))
            res["frozen_frames"] = int(sum(frozen))
            return res
        p = self.p
        self._dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.25
        self._times = times
        self._app = appearance or {}
        self._sp = staff_p or {}
        self._sp_track = defaultdict(list)
        self._sp_frames = defaultdict(list)
        for (f, t), v in sorted(self._sp.items()):
            self._sp_track[t].append(v); self._sp_frames[t].append((f, v))
        if self.seat_map is None:
            self.seat_map = SeatMap.learn(per_frame, times, p=p)
        sm = self.seat_map
        ys = [o["box"][3] for pr in per_frame for o in pr.values()]
        self._H = float(max(ys)) if ys else 1e9
        loc = {}
        for fi, pr in enumerate(per_frame):
            for tid, o in pr.items():
                c, e = sm.locate(o, o.get("spread"))
                if c is not None:
                    loc[(fi, tid)] = (c, e)
        if hasattr(self, "_occ"):
            del self._occ
        roles = self.roles(per_frame, times, loc)
        role = {t: r["role"] for t, r in roles.items()}
        if p["UNKNOWN_AS_STAFF"]:
            role = {t: ("staff" if r == "unknown" else r) for t, r in role.items()}
        home = {t: r["home"] for t, r in roles.items()}

        stat = self._stationary(per_frame, times)
        fps = _fps(times)
        cond = defaultdict(list)
        dup = self._dup
        for fi, pr in enumerate(per_frame):
            at_opts = defaultdict(list)          # staff -> [(student, seat)] he could be attending this frame
            occ = defaultdict(list)
            for tid in pr:
                if (fi, tid) in loc:
                    occ[loc[(fi, tid)][0]].append(tid)
            for c, ids in occ.items():
                owners = [t for t in ids if role.get(t) == "student" and loc[(fi, t)][1] < p["SEATED_ELEV"] + 0.3
                          and (home.get(t) == c or (home.get(t) is None and roles[t]["move_bw"] < 1.0))]
                if not owners and p["UNKNOWN_OWNER"]:
                    # short footage: a still, seated-level person of unknown role occupies the cubicle
                    owners = [t for t in ids if role.get(t) == "unknown" and roles[t]["move_bw"] < 1.0
                              and loc[(fi, t)][1] < p["SEATED_ELEV"]]
                if not owners:
                    continue
                owner = max(owners, key=lambda t: (roles[t]["settled_frac"], roles[t]["n"]))
                for t in ids:
                    if t == owner or dup(pr[t], pr[owner]):
                        continue
                    hr = _box_h(pr[t]) / max(1.0, _box_h(pr[owner]))
                    # standing inside the cell: clearly taller than the seated owner (row-behind people
                    # are cut off by the partition and are shorter); legs may be hidden by the desk
                    standing_in = hr >= p["UNKNOWN_H_RATIO"]
                    if role.get(t) == "staff" and hr >= p["STAFF_H_RATIO"]:
                        if (fi, t) in stat or not p["STOP_STATIONARY_ONLY"]:
                            at_opts[t].append((owner, c))
                    elif role.get(t) == "unknown" and p["UNKNOWN_STANDING_IN_CELL"] and standing_in:
                        # a second person STANDING inside an occupied cubicle is a violation whatever
                        # their role; reported as staff_at_cubicle with role 'unknown'
                        if (fi, t) in stat or not p["STOP_STATIONARY_ONLY"]:
                            at_opts[t].append((owner, c))
                    elif home.get(t) != c and self._adjacent(home.get(t), c) and self._head_in(pr[t], c) \
                            and hr >= p["INTRUDE_H_RATIO"] \
                            and (pr[t]["box"][3] - sm.seats[c]["y"]) / sm.seats[c]["s"] >= p["INTRUDE_BOTTOM"]:
                        cond[("student_intrusion", t, owner, c)].append(fi)
            staff_ids = [t for t in pr if role.get(t) == "staff"]
            # attending zone: staff standing right at a seated student's cubicle opening (just outside
            # the seat cell). Same height/scale/depth guards as the in-cell rule.
            seated_now = [t for t in pr if (fi, t) in loc and loc[(fi, t)][1] < p["SEATED_ELEV"]
                          and (role.get(t) == "student" or (role.get(t) == "unknown" and p["UNKNOWN_OWNER"]
                                                            and roles[t]["move_bw"] < 1.0))]
            # visitor: a candidate who walked over (track travelled) and now STANDS inside another
            # student's cell (located there at standing elevation; row-behind people are not located)
            visitors = [t for t in pr if role.get(t) == "student" and roles[t]["move_bw"] >= p["MOVE_BW"]
                        and (fi, t) in loc and loc[(fi, t)][1] >= p["STAND_ELEV"]]
            for v in visitors:
                for u in seated_now:
                    if u == v or dup(pr[v], pr[u]) or _box_h(pr[v]) / max(1.0, _box_h(pr[u])) < p["VISIT_HR"]:
                        continue
                    c = loc[(fi, u)][0]
                    if loc[(fi, v)][0] == c:
                        key = ("student_visit", v, u, c)
                        if not cond[key] or cond[key][-1] != fi:
                            cond[key].append(fi)
            # a still candidate whose seat was not learned (e.g. seat hidden / track fragments) still counts
            unseated_still = [] if not p["ATTEND_UNSEATED"] else [t for t in pr if (fi, t) not in loc and role.get(t) == "student"
                              and roles[t]["move_bw"] < p["STILL_MOVE"] and roles[t]["n"] / fps >= p["MIN_TRACK_S"]]
            for st in staff_ids:
                for u in seated_now + unseated_still:
                    if u == st or dup(pr[st], pr[u]):
                        continue
                    c = loc[(fi, u)][0] if (fi, u) in loc else None
                    if ((fi, st) in stat or not p["STOP_STATIONARY_ONLY"]) and \
                            self._attending(pr[st], pr[u], sm.seats[c]["pitch"] if c is not None else sm.cam_pitch):
                        at_opts[st].append((u, c))
            for st, opts in at_opts.items():
                opts = list(dict.fromkeys(opts))
                if p["PAIR_BEST_ONLY"] and len(opts) > 1:
                    opts = [min(opts, key=lambda uc: self._pair_cost(pr[st], pr[uc[0]]))]
                for u, c in opts:
                    key = ("staff_at_cubicle", st, u, c)
                    if not cond[key] or cond[key][-1] != fi:
                        cond[key].append(fi)
            for i in range(len(staff_ids)):
                for j in range(i + 1, len(staff_ids)):
                    if (fi, staff_ids[i]) in stat and (fi, staff_ids[j]) in stat \
                            and self._together(pr[staff_ids[i]], pr[staff_ids[j]]) and not dup(pr[staff_ids[i]], pr[staff_ids[j]]):
                        cond[("staff_group",) + tuple(sorted((staff_ids[i], staff_ids[j])))].append(fi)

        # exam-in-progress gate per frame: enough students seated in their cubicles
        seated_n = defaultdict(int)
        for (fi, tid), (c, e) in loc.items():
            if role.get(tid) == "student" and home.get(tid) == c and e < p["SEATED_ELEV"]:
                seated_n[fi] += 1
        # ... and the room is SETTLED: at most max(EXAM_MAX_WALK_MIN, EXAM_MAX_WALK_FRAC x present) people walking
        # (2 Dec 2026 live test: when the session ended / broke, people milled about and 57 of 90 alerts in 30 min
        # came from those 11 minutes; in a running exam only the invigilators on rounds are walking)
        walking = defaultdict(int)
        for fi, pr in enumerate(per_frame):
            walking[fi] = sum(1 for tid in pr if (fi, tid) not in stat)
        settled = {fi for fi, pr in enumerate(per_frame)
                   if walking[fi] <= max(p["EXAM_MAX_WALK_MIN"], p["EXAM_MAX_WALK_FRAC"] * len(pr))}
        for key in list(cond):
            cond[key] = [f for f in cond[key] if seated_n[f] >= p["EXAM_MIN_SEATED"] and f in settled]
        events = []
        for key, fis in cond.items():
            kind = key[0]
            gap = p["GAP_S_STAFF_AT"] if kind == "staff_at_cubicle" else (p["GAP_S_GROUP"] if kind == "staff_group" else p["GAP_S"])
            # Sparse feed (a busy GPU gives each camera 0.3-2 frames/s instead of 5): a gap of `gap` seconds then
            # holds only 1-3 observations, so a couple of jittery frames split a 50 s stop into 10 s pieces.
            # Bridge GAP_MISSED_OBS more missed observations; and an observed run stands for half a frame interval
            # before and after its first/last frame (else a 21 s stop seen at 0.5 fps measures 19 s).
            # At 5 fps both add <= 0.4 s: the reviewed behaviour is unchanged.
            fdt = min(self._dt, p["SPARSE_DT_MAX"])
            gap = gap + p["GAP_MISSED_OBS"] * fdt
            for run in self._runs(fis, times, gap):
                dur = times[run[-1]] - times[run[0]] + fdt
                if not self._big_enough(per_frame, key[1:3], run):
                    continue                              # 2 Dec: tiny, far-away people: not judged
                if kind in ("staff_at_cubicle", "staff_group"):
                    dur = sum(min(times[k + 1] - times[k], p["OBS_STEP_MAX"]) for k in range(run[0], run[-1])) + fdt
                seen = [f for f in run if not any(per_frame[f].get(k, {}).get("frozen") for k in key[1:3])]
                if len(seen) < p["MIN_COND_FRAMES"] or \
                        len(seen) * min(self._dt, p["SPARSE_DT_MAX"]) / max(dur, 1e-6) < p["MIN_COND_SHARE"]:
                    continue                              # 2 Dec: glued together over frozen / broken video
                if kind == "student_visit":
                    v = [x for f, x in self._sp_frames.get(key[1], []) if run[0] <= f <= run[-1]]
                    if dur < p["T_VISIT"] or len(v) < p["ROLE_MIN_CROPS"] or float(np.mean(v)) >= p["TH_VISITOR"] \
                            or not self._looks(key[2], run, "candidate") or not self._still(per_frame, key[1], run, p["STAFF_STILL"]):
                        continue                              # needs appearance evidence: must clearly look like a candidate
                    events.append(dict(kind="student_intrusion", ids=list(key[1:3]), seat=key[3], t0=times[run[0]],
                                       t1=times[run[-1]], dur=round(dur, 1), f0=run[0], f1=run[-1], form="standing_visit"))
                    continue
                if not self._looks(key[1], run, "staff" if kind != "student_intrusion" else "candidate"):
                    continue                                  # flagged person does not look like staff during it
                if kind in ("staff_at_cubicle", "student_intrusion") and not self._looks(key[2], run, "candidate"):
                    continue                                  # the "owner" is not a candidate during it
                if kind == "staff_group" and not self._looks(key[2], run, "staff"):
                    continue
                need = p["TH_GROUP_TRACK"] if kind == "staff_group" else (p["TH_STAFF_AT_TRACK"] if kind == "staff_at_cubicle" else 0)
                if any(roles[t].get("p_staff") is not None and roles[t]["p_staff"] < need
                       for t in (key[1:3] if kind == "staff_group" else key[1:2])):
                    continue
                if kind in ("staff_at_cubicle", "staff_group") and not all(
                        self._continuous(per_frame, times, k, run) for k in (key[1:3] if kind == "staff_group" else key[1:2])):
                    continue                                  # jumps across a damaged gap: not one person staying
                if kind == "staff_at_cubicle":
                    span = list(range(run[0], run[-1] + 1))      # include bridged gaps: no stepping out
                    if dur > 0 and len(span) * self._dt / dur < p["MIN_OBSERVED"]:
                        continue                              # mostly unobserved (damaged video): no verdict
                    both = [f for f in span if key[1] in per_frame[f] and
                            ((f, key[2]) in loc if key[3] is not None else key[2] in per_frame[f])]
                    if len(run) / max(1, len(both)) < p["MIN_IN_ZONE"]:
                        continue                              # staff observed next to the student but mostly elsewhere
                    if not self._still_spot(per_frame, times, key[1], run):
                        continue                              # 2 Dec: not seen standing at one spot long enough (passer)
                    if self._seated_kps(per_frame, key[1], run):
                        continue                              # 2 Dec: the "staff" is sitting (seated neighbour)
                    if not self._foot_level_ok(per_frame, key[1], key[2], run):
                        continue                              # 3 Dec: the student is in the row behind / in front
                    if self._faces_away(per_frame, key[1], key[2], run):
                        continue                              # 3 Dec: staff turned away from this student
                    if dur < p["T_STAFF_AT"] or not self._still(per_frame, key[1], span, p["STAFF_STILL"]):
                        continue
                    if sum((f, key[1]) in stat for f in run) / max(1, len(run)) < p["STAFF_STAT_SHARE"]:
                        continue                              # mostly walking: passing by, not a stop
                    if self._body_frac(per_frame, key[1], run) < p["MIN_BODY_FRAC"] \
                            and not self._looks_sure_staff(key[1], run):
                        continue                              # track stuck on background (no shoulders)
                elif kind == "student_intrusion":
                    if dur < p["T_INTRUDE"]:
                        continue
                else:
                    if dur < p["T_GROUP"]:
                        continue
                    if not self._same_depth(per_frame, key[1], key[2], run,
                                            standing=not (self._sits(per_frame, key[1], run) and self._sits(per_frame, key[2], run))):
                        continue                              # 2 Dec: one behind the other, not together
                    both = [f for f in range(run[0], run[-1] + 1) if key[1] in per_frame[f] and key[2] in per_frame[f]]
                    if len(run) / max(1, len(both)) < p["MIN_TOGETHER"]:
                        continue
                    seated = [self._sits(per_frame, k, run) for k in key[1:3]]
                    if p["GROUP_STANDING"] and any(seated):
                        if not (all(seated) and dur >= p["T_SIT_LONG"]):
                            continue                          # not a crowd: someone sitting (e.g. on a wall chair)
                    hrs = [_box_h(per_frame[f][key[1]]) / max(1.0, _box_h(per_frame[f][key[2]])) for f in run]
                    hr = float(np.median(hrs))
                    if max(hr, 1.0 / max(1e-6, hr)) >= p["MIXED_HR"] and dur < p["T_STAFF_AT"]:
                        continue                              # standing + seated pair: a stop, needs T_STAFF_AT
                    if not (self._still(per_frame, key[1], run, p["GROUP_STILL"])
                            and self._still(per_frame, key[2], run, p["GROUP_STILL"])):
                        continue
                    if dur >= p["T_SIT_LONG"] and self._seated(loc, key[1], run) and self._seated(loc, key[2], run):
                        kind = "staff_sitting_long"
                events.append(dict(kind=kind, ids=list(key[1:3]), seat=key[3] if len(key) > 3 else None,
                                   t0=times[run[0]], t1=times[run[-1]], dur=round(dur, 1), f0=run[0], f1=run[-1]))
        return dict(events=self._dedupe(self._merge(events)), roles=roles, loc=loc, seats=sm.seats)

    # ---------------------------------------------------------------- helpers
    def _continuous(self, per_frame, times, tid, run):
        obs = [(f, per_frame[f][tid]) for f in range(run[0], run[-1] + 1) if tid in per_frame[f]]
        for (fa, a), (fb, b) in zip(obs, obs[1:]):
            if times[fb] - times[fa] > self.p["GAP_CHECK_S"]:
                (ax, ay), (bx, by) = anchor(a), anchor(b)
                if math.hypot(ax - bx, ay - by) / max(1.0, min(scale(a), scale(b))) > self.p["GAP_JUMP_BW"]:
                    return False
        return True

    @staticmethod
    def _sub(d, keep):
        """Re-index a {(frame, tid): value} dict onto the kept frames."""
        if not d:
            return d
        remap = {i: k for k, i in enumerate(keep)}
        return {(remap[f], t): v for (f, t), v in d.items() if f in remap}

    @staticmethod
    def _frozen(per_frame):
        """Frames that repeat the previous frame (DVR freeze / duplicated frames): every box identical.
        They carry no new observation and must not count as time spent anywhere."""
        rep = [False] * len(per_frame)
        for i in range(1, len(per_frame)):
            a, b = per_frame[i - 1], per_frame[i]
            if a and set(a) == set(b) and all(max(abs(x - y) for x, y in zip(a[t]["box"], b[t]["box"])) < 0.5 for t in a):
                rep[i] = True
        # only runs of >= FROZEN_MIN_RUN repeats are a DVR freeze; a single repeat is usually the decoder
        # padding a slower source to the sampling rate, and real time did pass
        out, i, n = [False] * len(rep), 0, CubicleProximitySystem._frozen_min_run
        while i < len(rep):
            if rep[i]:
                j = i
                while j < len(rep) and rep[j]:
                    j += 1
                if j - i >= n:
                    out[i:j] = [True] * (j - i)
                i = j
            else:
                i += 1
        return out

    def _sits(self, per_frame, tid, run):
        """Seated by keypoints (knees not far below hips) in most of the run; False if unknown."""
        v = []
        for f in run:
            o = per_frame[f].get(tid)
            k = None if o is None else o.get("kps")
            if k is None:
                continue
            hip = [k[i, 1] for i in (11, 12) if k[i, 2] >= KM]; kn = [k[i, 1] for i in (13, 14) if k[i, 2] >= KM]
            sh = [k[i, 1] for i in (5, 6) if k[i, 2] >= KM]
            if hip and kn and sh:
                v.append((np.mean(kn) - np.mean(hip)) / max(1.0, np.mean(hip) - np.mean(sh)))
        return len(v) >= 3 and float(np.median(v)) < self.p["SIT_KNEE"]

    def _stationary(self, per_frame, times):
        """{(frame, tid)} where the person is not walking: anchor within STAT_BW body-widths of where it was
        STAT_WIN_S before and where it will be STAT_WIN_S later (walking ~1-3 bw/s)."""
        out = set()
        w = self.p["STAT_WIN_S"]
        for tid, hist in tracks_of(per_frame).items():
            fis = np.array([f for f, _ in hist]); ts = np.array([times[f] for f in fis])
            pts = np.array([anchor(o) for _, o in hist]); sc = np.array([scale(o) for _, o in hist])
            lo = np.clip(np.searchsorted(ts, ts - w), 0, len(ts) - 1)
            hi = np.clip(np.searchsorted(ts, ts + w, side="right") - 1, 0, len(ts) - 1)
            # sparse feed (frames > STAT_WIN_S apart, e.g. a busy GPU giving a camera 1 frame / 2 s): the window
            # then holds only the frame itself, which made EVERYONE "stationary" (walkers too). Compare with the
            # neighbouring observation instead, if it is close enough in time to still say something.
            idx = np.arange(len(ts))
            prev_ok = (lo == idx) & (idx > 0) & (ts - ts[np.maximum(idx - 1, 0)] <= self.p["STAT_MAX_GAP_S"])
            next_ok = (hi == idx) & (idx < len(ts) - 1) & (ts[np.minimum(idx + 1, len(ts) - 1)] - ts <= self.p["STAT_MAX_GAP_S"])
            lo = np.where(prev_ok, idx - 1, lo)
            hi = np.where(next_ok, idx + 1, hi)
            d = np.maximum(np.hypot(*(pts - pts[lo]).T), np.hypot(*(pts - pts[hi]).T)) / np.maximum(1.0, sc)
            for f, ok in zip(fis, d <= self.p["STAT_BW"]):
                if ok:
                    out.add((int(f), tid))
        return out

    def _looks_sure_staff(self, tid, run):
        v = [x for f, x in self._sp_frames.get(tid, []) if run[0] <= f <= run[-1]]
        return len(v) >= 3 and float(np.mean(v)) >= self.p["BODY_OK_PSTAFF"]

    def _looks(self, tid, run, want):
        """Appearance check over the event's own frames: mean p_staff of the track's crops inside the run.
        No/too few crops -> no veto (fall back to the track-level role)."""
        v = [x for f, x in self._sp_frames.get(tid, []) if run[0] <= f <= run[-1]]
        if len(v) < self.p["ROLE_MIN_CROPS"]:
            return True
        m = float(np.mean(v))
        return m >= self.p["TH_STAFF_EVENT"] if want == "staff" else m < self.p["TH_CAND_EVENT"]

    def _head_in(self, o, c):
        s = self.seat_map.seats[c]
        hx, hy = o["head"]
        # the seated owner's head is ~0.6 body-widths above the seat anchor
        return math.hypot(hx - s["x"], hy - (s["y"] - 0.6 * s["s"])) / s["s"] <= self.p["INTRUDE_HEAD"] * s["pitch"]

    def _runs(self, fis, times, gap=None):
        gap = self.p["GAP_S"] if gap is None else gap
        fis = sorted(fis)
        if not fis:
            return []
        runs, cur = [], [fis[0]]
        dt = getattr(self, "_dt", 0.25)
        obs_gap = max(1, int(round(gap / max(1e-3, dt))))
        for f in fis[1:]:
            dtime = times[f] - times[cur[-1]]
            # bridge short gaps, or longer gaps made only of unobserved (damaged) frames
            if dtime <= gap or (f - cur[-1] <= obs_gap and dtime <= self.p["MAX_UNOBSERVED_S"]):
                cur.append(f)
            else:
                runs.append(cur)
                cur = [f]
        runs.append(cur)
        return runs

    def _still_spot(self, per_frame, times, tid, run):
        """Staff seen standing at one spot: >= STOP_STILL_FRAMES unfrozen frames within STOP_SPOT_BW of the median
        spot, spanning >= STOP_STILL_SPAN s of CONTENT time (frozen video inside the span does not count: DVRs
        stretch playback while the burnt-in clock stops), and not moving on most frames (a passer)."""
        fr = [f for f in run if tid in per_frame[f] and not per_frame[f][tid].get("frozen")]
        if len(fr) < 2:
            return False
        pts = np.array([anchor(per_frame[f][tid]) for f in fr])
        sc = float(np.median([scale(per_frame[f][tid]) for f in fr]))
        med = np.median(pts, axis=0)
        st = [f for f, q in zip(fr, pts) if math.hypot(*(q - med)) / max(1.0, sc) <= self.p["STOP_SPOT_BW"]]
        if len(st) < self.p["STOP_STILL_FRAMES"]:
            return False
        t0, t1 = times[st[0]], times[st[-1]]
        frozen_s = sum(min(times[f] - times[f - 1], self.p["SPARSE_DT_MAX"]) for f in run
                       if f > 0 and t0 < times[f] <= t1 and tid in per_frame[f] and per_frame[f][tid].get("frozen"))
        if (t1 - t0) - frozen_s < self.p["STOP_STILL_SPAN"]:
            return False
        steps = np.hypot(*np.diff(pts, axis=0).T) / max(1.0, sc)
        if float((steps > self.p["STOP_MOVE_BW"]).mean()) > self.p["STOP_MOVING_SHARE"]:
            return False
        # 3 Dec 2026: walking TOWARD / AWAY from the camera barely moves the head sideways, so the spot test above
        # misses it; the feet travel up / down the picture instead (labelled: stops <= 0.26 x height, walkers 0.4-0.67)
        y = np.array([per_frame[f][tid]["box"][3] for f in fr])
        h = float(np.median([per_frame[f][tid]["box"][3] - per_frame[f][tid]["box"][1] for f in fr]))
        return float(np.percentile(y, 90) - np.percentile(y, 10)) / max(1.0, h) <= self.p["STOP_FEET_RANGE"]

    def _seated_kps(self, per_frame, tid, run):
        """Sitting by keypoints: knee-below-hip / torso in the seated range [0.05, STAFF_SEATED_KNEE) on >= 5 frames
        and >= 60% of the frames with legs visible (negative values = knees above hips: keypoint error when bent
        over / cut by the frame, not sitting)."""
        v = self._knee_values(per_frame, tid, run)
        sit = [x for x in v if 0.05 <= x < self.p["STAFF_SEATED_KNEE"]]
        return len(sit) >= 5 and len(sit) >= 0.6 * len(v)

    def _knee_values(self, per_frame, tid, run):
        """(median knee-below-hip / torso, number of frames) from keypoints."""
        v = []
        for f in run:
            o = per_frame[f].get(tid)
            k = None if o is None else o.get("kps")
            if k is None:
                continue
            hip = [k[i, 1] for i in (11, 12) if k[i, 2] >= KM]; kn = [k[i, 1] for i in (13, 14) if k[i, 2] >= KM]
            sh = [k[i, 1] for i in (5, 6) if k[i, 2] >= KM]
            if hip and kn and sh:
                v.append((np.mean(kn) - np.mean(hip)) / max(1.0, np.mean(hip) - np.mean(sh)))
        return v

    def _same_depth(self, per_frame, a, b, run, standing=False):
        """Two people standing TOGETHER: feet at a similar level and similar size (else one is behind the other)."""
        fd, hr, hd = [], [], []
        for f in run:
            oa, ob = per_frame[f].get(a), per_frame[f].get(b)
            if oa is None or ob is None:
                continue
            ha, hb = oa["box"][3] - oa["box"][1], ob["box"][3] - ob["box"][1]
            fd.append(abs(oa["box"][3] - ob["box"][3]) / max(1.0, ha, hb))
            hd.append(abs(oa["box"][1] - ob["box"][1]) / max(1.0, ha, hb))
            hr.append(max(ha, hb) / max(1.0, min(ha, hb)))
        if not fd:
            return True
        if standing and float(np.median(hd)) > self.p["GROUP_HEAD_MAX"]:
            return False          # 3 Dec: heads not level = one standing next to someone seated / far smaller, not
                                  # a crowd of standing people (that is judged by the staff_at rules)
        if float(np.median(fd)) > self.p["GROUP_BEHIND_FEET"] and float(np.median(hd)) > self.p["GROUP_BEHIND_HEAD"]:
            return False          # 3 Dec: feet AND head both shifted = one standing behind the other (a partition
                                  # hiding one person's legs moves only the feet; their heads stay level)
        return not (float(np.median(fd)) > self.p["GROUP_FOOT_DIFF"] and float(np.median(hr)) > self.p["GROUP_H_RATIO"])

    def _pair_cost(self, st, u):
        """How plausibly staff `st` is AT student `u` (lower = more): feet level with the student's chair, sideways
        distance in staff box widths, and a penalty when the staff faces the other way."""
        sb, ub = st["box"], u["box"]
        h, w = max(1.0, sb[3] - sb[1]), max(1.0, sb[2] - sb[0])
        fd = (sb[3] - ub[3]) / h
        dx = ((ub[0] + ub[2]) - (sb[0] + sb[2])) / 2 / w
        cost = 2.0 * abs(fd) + 0.5 * abs(dx)
        d = facing_dir(st.get("kps"))
        if d and abs(dx) >= self.p["FACE_MIN_DX"] and d != np.sign(dx):
            cost += 1.0
        return cost

    def _foot_level_ok(self, per_frame, st, u, run):
        """Student's box bottom (chair / seat) level with the staff's feet: median over the unfrozen frames."""
        v = []
        for f in run:
            a, b = per_frame[f].get(st), per_frame[f].get(u)
            if a is None or b is None or a.get("frozen"):
                continue
            if a["box"][3] >= self._H - self.p["EDGE_PX"]:
                continue                                  # staff cut off by the frame bottom: feet unknown
            v.append((a["box"][3] - b["box"][3]) / max(1.0, a["box"][3] - a["box"][1]))
        if not v:
            return True
        m = float(np.median(v))
        return self.p["STU_FOOT_MIN"] <= m <= self.p["STU_FOOT_MAX"]

    def _faces_away(self, per_frame, st, u, run):
        tw = aw = nb = 0
        dxs = []
        for f in run:
            a, b = per_frame[f].get(st), per_frame[f].get(u)
            if a is None or b is None or a.get("frozen"):
                continue
            w = max(1.0, a["box"][2] - a["box"][0])
            dx = ((b["box"][0] + b["box"][2]) - (a["box"][0] + a["box"][2])) / 2 / w
            dxs.append(abs(dx))
            nb += abs(dx) >= 0.4
            d = facing_dir(a.get("kps"))
            if d and abs(dx) >= 0.4:
                if d == np.sign(dx):
                    tw += 1
                else:
                    aw += 1
        if not dxs or float(np.median(dxs)) < self.p["FACE_MIN_DX"]:
            return False
        return aw >= max(self.p["FACE_AWAY_MIN"], self.p["FACE_AWAY_SHARE"] * nb) and aw >= self.p["FACE_AWAY_RATIO"] * tw

    def _big_enough(self, per_frame, tids, run):
        """The taller of the two at least MIN_PERSON_H of the frame height (median over frames showing both)."""
        lim = self.p["MIN_PERSON_H"]
        if lim <= 0:
            return True
        v = []
        for f in run:
            os_ = [per_frame[f].get(t) for t in tids]
            if all(o is not None for o in os_):
                fh = os_[0].get("fh")
                if not fh:
                    return True                       # frame size unknown (synthetic / old caches): no gate
                v.append(max(o["box"][3] - o["box"][1] for o in os_) / max(1.0, fh))
        return not v or float(np.median(v)) >= lim

    @staticmethod
    def _body_frac(per_frame, tid, run):
        """Share of the run where the person's two shoulders are confidently detected."""
        obs = [per_frame[f][tid] for f in run if tid in per_frame[f]]
        ok = [o.get("kps") is not None and o["kps"][L_SHO, 2] >= KM and o["kps"][R_SHO, 2] >= KM for o in obs]
        return float(np.mean(ok)) if ok else 0.0

    @staticmethod
    def _still(per_frame, tid, run, lim):
        obs = [per_frame[f][tid] for f in run if tid in per_frame[f]]
        if len(obs) < 3:
            return True
        pts = np.array([anchor(o) for o in obs])
        sc = np.median([scale(o) for o in obs])
        rng = np.percentile(pts, 90, axis=0) - np.percentile(pts, 10, axis=0)
        return float(np.hypot(*rng)) / max(1.0, sc) < lim

    def _seated(self, loc, tid, run):
        e = [loc[(f, tid)][1] for f in run if (f, tid) in loc]
        return len(e) >= 0.5 * len(run) and float(np.median(e)) < self.p["SEATED_ELEV"]

    def _dup(self, a, b):
        """Same physical person detected twice (e.g. upper body + legs as separate boxes): heavy box
        overlap AND (the smaller box has no shoulders OR both shoulder points coincide). A staff member
        standing over a student also overlaps heavily, but has their own shoulders elsewhere."""
        ax1, ay1, ax2, ay2 = a["box"]; bx1, by1, bx2, by2 = b["box"]
        iw = max(0.0, min(ax2, bx2) - max(ax1, bx1)); ih = max(0.0, min(ay2, by2) - max(ay1, by1))
        aa, ab = (ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)
        small = min(aa, ab)
        if small <= 0 or iw * ih / small < self.p["DUP_OVERLAP"]:
            return False
        sm_o = a if aa <= ab else b
        k = sm_o.get("kps")
        if k is None or k[L_SHO, 2] < KM or k[R_SHO, 2] < KM:
            return True
        (pxa, pya), (pxb, pyb) = anchor(a), anchor(b)
        return math.hypot(pxa - pxb, pya - pyb) / min(scale(a), scale(b)) < self.p["DUP_ANCHOR"]

    def _adjacent(self, a, c):
        """Intruder's own cubicle must be a same-row neighbour of the invaded one (or unknown)."""
        if a is None:
            return False                      # intruder must be a known student from a neighbouring seat
        A, C = self.seat_map.seats[a], self.seat_map.seats[c]
        if max(A["s"], C["s"]) / min(A["s"], C["s"]) > 1.25:
            return False
        dx, dy = (A["x"] - C["x"]) / C["s"], (A["y"] - C["y"]) / C["s"]
        return abs(dy) <= 0.6 * abs(dx) + 0.4 and abs(dx) <= 1.7 * C["pitch"]

    def _attending(self, st, u, pitch=None):
        p = self.p
        su, ss = scale(u), scale(st)
        hr = _box_h(st) / max(1.0, _box_h(u))
        if hr < p["STAFF_H_RATIO"]:
            return False
        at_edge = st["box"][3] >= self._H - p["EDGE_PX"]     # cut off by the frame: depth unreliable
        dd = None
        if st.get("depth") is not None and u.get("depth") is not None and not at_edge:
            dd = abs(st["depth"] - u["depth"]) / max(st.get("spread", 1.0), u.get("spread", 1.0))
            if dd > p["DEPTH_GATE"]:
                return False
        tall = hr >= p["TALL_HR"] and dd is not None and dd <= p["TALL_DD"]
        if max(su, ss) / max(1e-6, min(su, ss)) > (p["TALL_SCALE_TOL"] if tall else p["ATTEND_SCALE_TOL"]):
            return False
        (sx, sy), (ux, uy) = anchor(st), anchor(u)
        dx, dy = (sx - ux) / su, (sy - uy) / su
        if dy > p["CELL_DOWN"] or dy < -p["CELL_UP"]:
            return False
        if (st["box"][3] - uy) / su < (p["TALL_BOTTOM"] if tall else p["STAND_BOTTOM"]) and not at_edge:
            return False                                      # body must reach the student's floor (or leave the frame)
        if self.p["ATTEND_DX_PITCH"] > 0 and pitch:
            return abs(dx) <= self.p["ATTEND_DX_PITCH"] * pitch
        return math.hypot(dx, max(0.0, -dy - 1.0)) <= self.p["ATTEND_DIST"]

    def _together(self, a, b):
        """Side-on views shrink the shoulder width, so distance is measured in the LARGER person's scale and a
        bigger scale mismatch is accepted when the depths clearly agree."""
        sa, sb = scale(a), scale(b)
        dd = None
        if a.get("depth") is not None and b.get("depth") is not None:
            dd = abs(a["depth"] - b["depth"]) / max(a.get("spread", 1.0), b.get("spread", 1.0))
            if dd > self.p["DEPTH_GATE"]:
                return False
        sr = max(sa, sb) / max(1e-6, min(sa, sb))
        if sr > (self.p["GROUP_SCALE_TOL_SAME_DEPTH"] if dd is not None and dd <= self.p["TALL_DD"] else 1.5):
            return False
        (ax, ay), (bx, by) = anchor(a), anchor(b)
        return math.hypot(ax - bx, ay - by) / max(sa, sb) <= self.p["GROUP_DIST"]

    @staticmethod
    def _dedupe(events):
        """A staff member standing between two students raises one staff_at_cubicle alert, not two."""
        out = []
        for e in sorted(events, key=lambda e: -e["dur"]):
            if e["kind"] == "staff_at_cubicle" and any(
                    o["kind"] == "staff_at_cubicle" and o["ids"][0] == e["ids"][0]
                    and min(o["t1"], e["t1"]) - max(o["t0"], e["t0"]) > 0 for o in out):
                continue
            out.append(e)
        return sorted(out, key=lambda e: (e["kind"], e["ids"], e["t0"]))

    def _merge(self, events):
        """One alert per (kind, ids): merge runs separated by < 10 s."""
        out = []
        for e in sorted(events, key=lambda e: (e["kind"], e["ids"], e["t0"])):
            if out and out[-1]["kind"] == e["kind"] and out[-1]["ids"] == e["ids"] and e["t0"] - out[-1]["t1"] < 10:
                out[-1]["t1"] = e["t1"]; out[-1]["f1"] = e["f1"]; out[-1]["dur"] = round(out[-1]["t1"] - out[-1]["t0"], 1)
            else:
                out.append(dict(e))
        return out
