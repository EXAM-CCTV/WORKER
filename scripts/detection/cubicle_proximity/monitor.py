"""Live, per-camera wrapper around the rules.

    mon = CameraMonitor(role_classifier=RoleClassifier())        # one per camera
    for t, frame, present in stream:                              # present = Perception.process(frame)
        for alert in mon.push(t, present, frame=frame):
            handle(alert)

* t must be the real (wall-clock) time of the frame in seconds; every rule is in seconds.
* Feed ~5 frames per second where the GPU allows; the rules are timed in seconds and were checked down to
  1 frame/s (1 Dec 2026: live cameras on a shared GPU get 0.5-2 fps, see README "Frame rate").
* The seat map is learned from the buffer: no alerts during the first MIN_MAP_S seconds, and it is
  re-learned every RELEARN_S so it follows the room as the exam fills up.
* Every STEP_S the last WINDOW_S seconds are evaluated; each alert is emitted once, when it first
  qualifies (staff_at_cubicle: one alert per staff member at a time).
"""
from collections import deque

from cubicle_system import CubicleProximitySystem, SeatMap, P

CROP_EVERY_S = 1.0       # classify visible people at most once per second

# Per-track classification cadence (1 Dec 2026). CLIP ViT-L costs ~7 ms per crop on an L4 whatever the batch,
# as much as the detector + pose + depth for a frame of 8 people, and most people are seated candidates whose
# role is settled after a few crops. A track is classified on every frame (>= CROP_EVERY_S apart) until it has
# ROLE_FIRST_CROPS scores and while its mean score is in the undecided band (where the role / alert
# thresholds 0.5-0.65 sit), then only every ROLE_SURE_STAFF_S / ROLE_SURE_CAND_S. A 20 s stop still gets >= 5
# crops of the staff member for the ID-drift check over the event (TH_STAFF_EVENT) and the body exemption.
ROLE_FIRST_CROPS = 3
ROLE_SURE_STAFF = 0.8          # mean p_staff >= this: confidently staff
ROLE_SURE_CAND = 0.3           # mean p_staff <  this: confidently a candidate
ROLE_SURE_STAFF_S = 3.0
ROLE_SURE_CAND_S = 6.0


def crop_due(n, mean, since):
    """Classify this track now? n = crops scored (or queued), mean = their mean p_staff (None: not scored
    yet), since = seconds since its last crop (None: never)."""
    if since is None or n < ROLE_FIRST_CROPS or mean is None:
        return True
    if mean >= ROLE_SURE_STAFF:
        return since >= ROLE_SURE_STAFF_S - 1e-6
    if mean < ROLE_SURE_CAND:
        return since >= ROLE_SURE_CAND_S - 1e-6
    return True


class CameraMonitor:
    def __init__(self, params=None, role_classifier=None, history_s=1800.0, window_s=300.0, step_s=10.0,
                 relearn_s=300.0, min_map_s=120.0):
        self.p = dict(P, **(params or {}))
        self.rc = role_classifier
        self.history_s, self.window_s, self.step_s = history_s, window_s, step_s
        self.relearn_s, self.min_map_s = relearn_s, min_map_s
        self.hist = deque()                   # (t, present, {tid: green}, {tid: p_staff})
        self.seat_map, self._t_map, self._t_eval, self._t_crop = None, None, None, None
        self.sent = []
        self._pending = []                    # (sp dict of a hist entry, tid, crop jpeg): classified in one batch
        self._trk = {}                        # tid -> [crops taken, sum of scores, scored, t of last crop]

    def _classify(self, frame, present, sp):
        """Crop everyone now; the crops are scored by the classifier later, in ONE batch per evaluation
        (_flush_crops), instead of one model call per frame: same crops, same scores, far fewer GPU calls."""
        from role_classifier import crop_jpeg, green_fraction
        green = {}
        for tid, o in present.items():
            k = self._trk.get(tid)
            if k is not None and not crop_due(k[0], k[1] / k[2] if k[2] else None, self._now - k[3]):
                continue
            j = crop_jpeg(frame, o["box"])
            if j is not None:
                green[tid] = green_fraction(j)
                if k is None:
                    k = self._trk[tid] = [0, 0.0, 0, None]
                k[0] += 1
                k[3] = self._now
                if self.rc is not None:
                    self._pending.append((sp, tid, j))
        return green

    def _flush_crops(self):
        if not self._pending:
            return
        pend, self._pending = self._pending, []
        for (sp, tid, _), v in zip(pend, self.rc.predict([j for _, _, j in pend])):
            sp.setdefault(tid, float(v))
            k = self._trk.get(tid)
            if k is not None:
                k[1] += float(v); k[2] += 1

    def push(self, t, present, frame=None, staff_p=None, green=None):
        """Add one frame. Returns the list of NEW alerts (dicts). staff_p / green ({tid: value}) can be
        passed directly instead of a frame (replay of cached data)."""
        if self.hist and t <= self.hist[-1][0]:
            return []                         # out-of-order / duplicate timestamp: ignore the frame
        g, sp = dict(green or {}), dict(staff_p or {})
        if frame is not None and (self._t_crop is None or t - self._t_crop >= CROP_EVERY_S):
            self._t_crop = self._now = t
            g.update(self._classify(frame, present, sp))
        self.hist.append((t, present, g, sp))
        while self.hist and t - self.hist[0][0] > self.history_s:
            self.hist.popleft()
        if t - self.hist[0][0] < self.min_map_s:
            if len(self._pending) >= 512:
                self._flush_crops()
            return []                         # still learning the room
        if self.seat_map is None or t - self._t_map >= self.relearn_s:
            self.seat_map = SeatMap.learn([h[1] for h in self.hist], [h[0] for h in self.hist], p=self.p)
            self._t_map = t
        if self._t_eval is not None and t - self._t_eval < self.step_s:
            if len(self._pending) >= 512:
                self._flush_crops()
            return []
        self._t_eval = t
        self._flush_crops()
        win = [h for h in self.hist if t - h[0] <= self.window_s]
        app, spp = {}, {}
        for fi, h in enumerate(win):
            for tid, v in h[2].items():
                app[(fi, tid)] = v
            for tid, v in h[3].items():
                spp[(fi, tid)] = v
        res = CubicleProximitySystem(seat_map=self.seat_map, params=self.p).decide(
            [h[1] for h in win], [h[0] for h in win], appearance=app or None, staff_p=spp or None)
        new = []
        for e in res["events"]:
            key = (e["kind"], e["ids"][0]) if e["kind"] == "staff_at_cubicle" else (e["kind"], tuple(sorted(e["ids"])))
            dup = next((s for s in self.sent if s["key"] == key and e["t0"] <= s["t1"] + 10.0), None)
            if dup:
                dup["t1"] = max(dup["t1"], e["t1"])
                continue
            r = res["roles"]
            alert = dict(kind=e["kind"], ids=list(e["ids"]), t0=e["t0"], t1=e["t1"], dur=e["dur"], seat=e.get("seat"),
                         roles={i: r.get(i, {}).get("role") for i in e["ids"]},
                         p_staff={i: r.get(i, {}).get("p_staff") for i in e["ids"]},
                         boxes={i: list(map(float, win[-1][1][i]["box"])) for i in e["ids"] if i in win[-1][1]},
                         key=key)
            self.sent.append(alert)
            out = dict(alert); out.pop("key")
            new.append(out)
        self.sent = [s for s in self.sent if t - s["t1"] < self.history_s]
        self._trk = {k: v for k, v in self._trk.items() if v[3] is not None and t - v[3] < self.history_s}
        return new
