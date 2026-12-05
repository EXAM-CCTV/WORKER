#!/usr/bin/env python3
"""Exam tablet audit: REGISTER the desk tablets at the start of the exam, CHECK them once later. Nothing in between.

  1. REGISTER (exam start .. +reg_min): run the tablet detector on every sample. A spot becomes a registered desk
     tablet only if a tablet is detected at the SAME place in >= reg_frac of the samples. That persistence, plus four
     rejection rules, removes paper / bare desk / camera text / piles:
       * edge  : spot touching the frame border (half-visible objects)
       * osd   : spot on the camera's on-screen text (pixels that stay bright in every frame)
       * pile  : >= pile_n other registered spots packed around it (a stack of spare tablets, not a desk)
       * weak  : median tablet score of its detections below reg_prob (paper / desk / chair look-alikes score low)
       * no_candidate : nobody sat at the spot during registration (charging pile, spare tablet, empty desk)
     Each registered tablet gets a desk id D01.. (sorted top-left -> bottom-right) = its seat.
  2. CHECK (snapshot, default): ONCE, at exam end + check_after_min (10 min; e.g. exam 15:30-17:00 -> registered
     15:30-15:40 -> checked 17:10), or at --check-at HH:MM[:SS]. Frames are
     cut from every camera over a short burst (check_win_s, one every check_step_s). A registered tablet that is on its
     spot in those frames (detector, or a weaker detection on the spot or shifted on the same desk, or the desk patch still matches the
     registered tablet's appearance) is PRESENT; a registered tablet NOT on its spot is MISSING -> alert, with the
     registration frame vs the check frame as evidence. If someone stands over the spot in every check frame the alert
     is marked 'occluded' (look at it, the tablet may be hidden).
     --set mode=window restores the old audit: PRESENT if seen with nobody over it at ANY moment of exam end+audit_min.

Sources
  --rec DIR    recordings DIR/<camera>/<camera>_HHMMSS.ts (runs the detector on the two windows only)
  --cache DIR  cached detections from work/cache_nov29.py (fast re-test of the same logic)

  python tablet_audit.py --rec live_nov29/rec --exam-start 15:30 --exam-end 17:00 --out audit_runs/2026-11-29
  (the first line checks once at 17:10 = exam end + 10 min)
  python tablet_audit.py --rec live_nov29/rec --exam-start 15:30 --check-at 17:05 --out audit_runs/check_1705
"""
import argparse, glob, json, math, os, re, sys, time, pickle, collections
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = dict(
    reg_min=10.0,        # registration window length (minutes from exam start)
    reg_frac=0.15,       # spot must be detected in >= this fraction of the registration samples
    reg_prob=0.80,       # median tablet probability (max of the two scorers) of its detections
    reg_weak=0.35,       # weaker detections (scorer prob >= this) on the same spot also count as 'seen' ...
    reg_min_ok=3,        # ... but the spot needs at least this many full (accepted) tablet detections
    reg_top=5,           # the registered box / appearance = the reg_top STRONGEST detections only (tight on the tablet;
                         # the running box also follows weak hits and the tablet in a hand, and drifts beside it)
    reg_occ=0.20,        # a candidate (person detector) must be at the spot in >= this fraction of the registration
                         # samples = the tablet belongs to a seat (drops charging piles, spare tablets, empty desks)
    empty_desk_frac=0.6, empty_desk_prob=0.9,   # ... except a tablet lying on an absentee's desk: seen there almost
                                                # all the time with a strong score
    match_iou=0.30,      # detection <-> spot
    edge_px=4,
    osd_min_gray=170, osd_frac=0.02, osd_pad=0.5,
    osd_band=0.15,       # camera text (date, camera name) sits in the top / bottom band: only spots centred in the top or
                         # bottom osd_band of the frame can be dropped as text (mid-frame a pale desk stays bright all exam)
    pile_n=4, pile_diag=1.5,
    dup_iou=0.3,         # 1 Dec v4: two registered spots overlapping this much = the same tablet registered twice -> merge
    reg_small=0.5,       # ... a spot smaller than this x the camera's tablet size at its row is not a tablet (phone-sized;
                         #     0.55 rejected 1 real tablet of 314 on 29 Nov, 0.5 none)
    pair_dist=1.2,       # ... 'second smaller object beside a registered spot' rule: OFF (pair_ratio=0). On 29 Nov it
    pair_ratio=0.0,      #     rejected 18 real tablets on neighbouring desks in dense labs and removed no phone.
    weak_size=0.75,      # ... a spot both smaller than this x the camera's tablet size ...
    weak_seen=0.6,       # ... and seen in fewer than this fraction of the registration samples is not registered
                         #     (eye check of 29 Nov: removes cards, small objects, sleeves - 6 of 14 false registrations -
                         #     for 2 rarely-seen small real tablets of 92 checked)
    mode='snapshot',     # snapshot: one check time (below); window: old audit over exam end .. +audit_min
    check_after_min=10.0,  # snapshot check time = exam end + this (when --check-at is not given)
    check_win_s=60.0,    # frames cut at the check time over this many seconds ... (20 s: 19 false-ish MISSING on 29 Nov
                         # 15:50 from tablets held in the hand / under an arm; 60 s: 7)
    check_step_s=5.0,    # ... one every N s (several frames, so one blurred / blocked frame does not decide alone)
    move_pad=0.5,        # snapshot: a tablet shifted on its desk still counts as on its spot = a detection centred within
                         # the registered box padded by this x its diagonal, when this desk is the nearest registered one
    audit_min=30.0,      # window mode: audit window length (minutes from exam end)
    weak_prob=0.35,      # in the audit a weaker detection exactly on the spot also counts as 'seen'
    ncc_thr=0.60,        # desk-patch appearance match with the registered tablet
    ncc_in_thr=0.60,     # snapshot: the appearance match alone must ALSO hold on the tablet area itself (no desk around
                         # it: the padded patch of a bare desk / empty cubicle still matches) ...
    bright_ratio=2.0,    # ... and the tablet area's brightness within 1/x .. x of registration (lights off = can't tell)
    clear_pad=0.3,       # 'nobody over the spot' = no person box touching the spot padded by this x diagonal
    step_s=5.0,          # sample every N s (recordings mode)
    osd_step_s=120.0,    # snapshot: the 1-min check is too short for the on-screen-text rule (a tablet lying still would
                         # pass as text), so it also takes one frame every N s from registration end to the check
)


def iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1])); I = ix * iy
    return I / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I + 1e-9)


def hm(s): v = list(map(int, s.split(':'))) + [0]; return v[0] * 3600 + v[1] * 60 + v[2]
def hms(x): x = int(x) % 86400; return f'{x // 3600:02d}:{x % 3600 // 60:02d}:{x % 60:02d}'


def patch(gray, box, size=24, pad=0.25):
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1; H, W = gray.shape
    X1, Y1, X2, Y2 = int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h)), int(min(W, x2 + pad * w)), int(min(H, y2 + pad * h))
    if X2 - X1 < 4 or Y2 - Y1 < 4: return None
    v = cv2.resize(gray[Y1:Y2, X1:X2], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32); v -= v.mean()
    n = np.linalg.norm(v); return v / n if n > 1e-3 else None


# ------------------------------------------------------------------------------------------------ sample sources
def samples_from_cache(cache_dir, cam, t1, t2):
    """yield (wall_s, dets, persons, gray) from work/cache_nov29/<cam>.pkl within [t1, t2)"""
    D = pickle.load(open(os.path.join(cache_dir, cam + '.pkl'), 'rb'))
    for t, dets, persons, sat, g in D['frames']:
        w = D['t0_wall'] + t
        if t1 <= w < t2: yield w, dets, persons, cv2.imdecode(np.frombuffer(g, np.uint8), cv2.IMREAD_GRAYSCALE)


class RecSource:
    def __init__(self, rec_dir):
        from tablet_monitor import TabletDetector
        from ultralytics import YOLO
        self.rec = rec_dir
        self.det = TabletDetector(scorer=os.path.join(HERE, 'models', 'scorer_v1.pkl'), scorer2=os.path.join(HERE, 'models', 'scorer_emb_v1.pkl'))
        self.pdet = YOLO(os.path.join(HERE, '..', 'yolo11m.pt'))

    def frames(self, cam, t1, t2, step):
        """(wall_s, bgr) every `step` s within [t1, t2) from the 10-min segments named <cam>_HHMMSS.ts"""
        segs = []
        for f in sorted(glob.glob(os.path.join(self.rec, cam, '*.ts'))):
            m = re.search(r'_(\d{2})(\d{2})(\d{2})\.ts$', f)
            if m: segs.append((int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]), f))
        nxt = t1
        for i, (s0, f) in enumerate(segs):
            s1 = segs[i + 1][0] if i + 1 < len(segs) else s0 + 3600
            if s1 <= t1 or s0 >= t2: continue
            cap = cv2.VideoCapture(f); fps = cap.get(cv2.CAP_PROP_FPS); fps = fps if 1 <= fps <= 60 else 25
            if nxt - s0 > 15: cap.set(cv2.CAP_PROP_POS_MSEC, (nxt - s0 - 10) * 1000)
            while True:
                ok = cap.grab()
                if not ok: break
                w = s0 + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if w >= t2: return
                if w + 1e-6 < nxt: continue
                ok, fr = cap.retrieve()
                if not ok or fr is None or fr.std() < 20: continue
                nxt = w + step; yield w, fr

    def samples(self, cam, t1, t2, step, keep=None):
        for w, fr in self.frames(cam, t1, t2, step):
            dets = self.det(fr)
            pr = self.pdet.predict(fr, imgsz=640, conf=0.3, classes=[0], verbose=False, half=True)[0]
            if keep is not None: keep[round(w)] = fr
            yield w, dets, pr.boxes.xyxy.cpu().numpy().tolist(), cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)


# ------------------------------------------------------------------------------------------------ the two phases
def register(samples, p=P):
    spots, n, mg, shape, last_gray = [], 0, None, None, {}
    for w, dets, persons, gray in samples:
        n += 1; shape = gray.shape
        mg = gray.copy() if mg is None else np.minimum(mg, gray)
        seen_now = set()
        for d in sorted(dets, key=lambda d: -max(d['prob'], d.get('prob2') or 0)):
            pr = max(d['prob'], d.get('prob2') or 0)
            weak = not d['ok'] and d.get('reason') == 'scorer' and pr >= p['reg_weak']
            if not d['ok'] and not weak: continue
            best = max(spots, key=lambda s: iou(s['box'], d['box']), default=None)
            if best is not None and iou(best['box'], d['box']) >= p['match_iou']:
                if id(best) in seen_now: continue                       # one hit per spot per sample
                seen_now.add(id(best))
                best['boxes'].append(d['box']); best['probs'].append(pr); best['ok'] += bool(d['ok'])
                if d['ok']: best['strong'].append((pr, w, list(d['box']), patch(gray, d['box']), *_inner(gray, d['box'])))
                best['box'] = list(np.median(np.array(best['boxes']), 0)); best['last_w'] = w
                pt = patch(gray, d['box'])
                if pt is not None: best['tmpl'] = pt if best['tmpl'] is None else best['tmpl'] * 0.8 + pt * 0.2
            elif d['ok']:                                               # a new spot must start with a full detection
                spots.append(dict(box=list(d['box']), boxes=[d['box']], probs=[pr], ok=1,
                                  strong=[(pr, w, list(d['box']), patch(gray, d['box']), *_inner(gray, d['box']))],
                                  first_w=w, last_w=w, tmpl=patch(gray, d['box']), occ=0))
                seen_now.add(id(spots[-1]))
        for s in spots:
            if any(iou(_pad(s['box'], 0.6), pb) > 0 for pb in persons): s['occ'] += 1
    if n == 0: return dict(n_samples=0, tablets=[], rejected=[])
    for s in spots:                                                    # tight box + appearance from the best detections
        top = sorted(s['strong'], key=lambda x: -x[0])[:p['reg_top']]
        s['box'] = list(np.median(np.array([x[2] for x in top]), 0)); s['best_w'] = top[0][1]; s['best_box'] = top[0][2]
        pts = [x[3] for x in top if x[3] is not None]
        if pts:
            m = np.mean(pts, 0); nm = np.linalg.norm(m); s['tmpl'] = m / nm if nm > 1e-6 else None
        pin = [x[4] for x in top if x[4] is not None]; s['tmpl_in'] = None
        if pin:
            m = np.mean(pin, 0); nm = np.linalg.norm(m); s['tmpl_in'] = m / nm if nm > 1e-6 else None
        s['mean_in'] = float(np.median([x[5] for x in top]))
    H, W = shape; keep, rej = [], []
    for s in spots:
        s['hits'] = len(s['boxes']); s['frac'] = s['hits'] / n; s['median_prob'] = float(np.median(s['probs']))
        if s['frac'] < p['reg_frac'] or s['ok'] < p['reg_min_ok']: continue   # not persistent: never a candidate
        x1, y1, x2, y2 = s['box']; why = None
        if x1 <= p['edge_px'] or y1 <= p['edge_px'] or x2 >= W - p['edge_px'] or y2 >= H - p['edge_px']: why = 'edge'
        else:
            if s['median_prob'] < p['reg_prob']: why = 'weak'
            elif s['occ'] / n < p['reg_occ'] and not (s['frac'] >= p['empty_desk_frac'] and s['median_prob'] >= p['empty_desk_prob']):
                why = 'no_candidate'
        (rej if why else keep).append(s); s['why'] = why
    for s in keep:                                                     # piles of spare tablets
        cx, cy = (s['box'][0] + s['box'][2]) / 2, (s['box'][1] + s['box'][3]) / 2; dg = math.hypot(s['box'][2] - s['box'][0], s['box'][3] - s['box'][1])
        s['near'] = sum(1 for o in keep if o is not s and math.hypot((o['box'][0] + o['box'][2]) / 2 - cx, (o['box'][1] + o['box'][3]) / 2 - cy) <= p['pile_diag'] * dg)
    piles = [s for s in keep if s['near'] >= p['pile_n']]
    for s in piles: s['why'] = 'pile'
    keep = [s for s in keep if s['near'] < p['pile_n']]; rej += piles
    keep, extra = seat_rules([dict(box=s['box'], strength=s['hits'] * s['median_prob'], seen=s['frac'], ref=s) for s in keep], p)
    for e in extra: e['ref']['why'] = e['why']; rej.append(e['ref'])
    keep = [e['ref'] for e in keep]
    keep.sort(key=lambda s: (round(((s['box'][1] + s['box'][3]) / 2) / 25), (s['box'][0] + s['box'][2]) / 2))
    out = []
    for k, s in enumerate(keep, 1):
        out.append(dict(desk=f'D{k:02d}', seat='candidate' if s['occ'] / n >= p['reg_occ'] else 'no candidate seen', box=[round(v, 1) for v in s['box']], seen_frac=round(s['frac'], 2),
                        median_prob=round(s['median_prob'], 3), occupied_frac=round(s['occ'] / n, 2),
                        first=hms(s['first_w']), last=hms(s['last_w']), best_seen=hms(s['best_w']), best_seen_s=round(s['best_w'], 1),
                        tmpl=None if s['tmpl'] is None else s['tmpl'].tolist(),
                        tmpl_in=None if s.get('tmpl_in') is None else s['tmpl_in'].tolist(), mean_in=round(s.get('mean_in', 0.0), 1)))
    return dict(n_samples=n, frame_hw=[H, W], tablets=out, _min_gray=mg,
                rejected=[dict(box=[round(v, 1) for v in s['box']], why=s['why'], seen_frac=round(s['frac'], 2),
                               median_prob=round(s['median_prob'], 3)) for s in rej])


def _inner(gray, box):
    """the tablet area itself: normalised 12x12 patch without the desk around it, and its mean brightness"""
    x1, y1, x2, y2 = [int(round(v)) for v in box]; a = gray[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    return patch(gray, box, size=12, pad=0.0), float(a.mean()) if a.size else 0.0


def _sqa(b): return math.sqrt(max(1.0, (b[2] - b[0]) * (b[3] - b[1])))


def fit_scale(boxes):
    """expected tablet size (sqrt area) at image row y over one camera: robust linear fit (same model everywhere)"""
    y = np.array([(b[1] + b[3]) / 2 for b in boxes]); s = np.array([_sqa(b) for b in boxes])
    if len(s) < 4 or np.ptp(y) < 20: return 0.0, float(np.median(s))
    a, b = np.polyfit(y, s, 1); r = s - (a * y + b); k = np.abs(r) <= 2.5 * np.median(np.abs(r)) + 1e-6
    a, b = np.polyfit(y[k], s[k], 1)
    return (0.0, float(np.median(s))) if a < 0 else (float(a), float(b))


def seat_rules(spots, p=P):
    """1 Dec v4 - one tablet per seat, all tablets the same model. spots: [dict(box, strength, ...)].
    Returns (kept, rejected) with rejected[i]['why'] in duplicate / too_small / second_device."""
    spots = sorted(spots, key=lambda s: -s['strength']); kept, rej = [], []
    for s in spots:                                           # same tablet registered twice
        if any(iou(s['box'], k['box']) >= p['dup_iou'] for k in kept): s['why'] = 'duplicate'; rej.append(s)
        else: kept.append(s)
    if len(kept) >= 2:
        a, b0 = fit_scale([k['box'] for k in kept]); out = []
        for s in kept:                                        # phone-sized for this camera
            s['size_ratio'] = _sqa(s['box']) / max(3.0, a * (s['box'][1] + s['box'][3]) / 2 + b0)
            weak = s['size_ratio'] < p['weak_size'] and s.get('seen', 1.0) < p['weak_seen']
            bad = s['size_ratio'] < p['reg_small'] or weak
            (rej if bad else out).append(s)
            if bad: s['why'] = 'too_small' if s['size_ratio'] < p['reg_small'] else 'small_and_rarely_seen'
        kept = out
    out = []
    for s in kept:                                            # second, smaller object right next to a registered spot
        cx, cy = (s['box'][0] + s['box'][2]) / 2, (s['box'][1] + s['box'][3]) / 2
        near = [o for o in kept if o is not s and iou(o['box'], s['box']) < p['dup_iou'] and _sqa(s['box']) < p['pair_ratio'] * _sqa(o['box'])
                and math.hypot(cx - (o['box'][0] + o['box'][2]) / 2, cy - (o['box'][1] + o['box'][3]) / 2) <= p['pair_dist'] * max(o['box'][2] - o['box'][0], o['box'][3] - o['box'][1])]
        if near: s['why'] = 'second_device'; rej.append(s)
        else: out.append(s)
    return out, rej


def _pad(b, f):
    d = math.hypot(b[2] - b[0], b[3] - b[1]) * f; return [b[0] - d, b[1] - d, b[2] + d, b[3] + d]


def audit(reg, samples, p=P):
    st = {t['desk']: dict(seen=0, seen_clear=0, covered=0, last_seen=None, how=collections.Counter()) for t in reg['tablets']}
    n = 0; last_w = None; mg = None
    tm = {t['desk']: (None if t['tmpl'] is None else np.array(t['tmpl'], np.float32)) for t in reg['tablets']}
    ctr = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    cs = {t['desk']: ctr(t['box']) for t in reg['tablets']}
    def nearest(c): return min(cs, key=lambda k: (cs[k][0] - c[0]) ** 2 + (cs[k][1] - c[1]) ** 2)
    def near_spot(d, t):                                             # shifted on the same desk
        if p['mode'] != 'snapshot' or p['move_pad'] <= 0: return False
        c = ctr(d['box']); q = _pad(t['box'], p['move_pad'])
        return q[0] <= c[0] <= q[2] and q[1] <= c[1] <= q[3] and nearest(c) == t['desk']
    for w, dets, persons, gray in samples:
        n += 1; last_w = w; mg = gray.copy() if mg is None else np.minimum(mg, gray)
        for t in reg['tablets']:
            b = t['box']; how = None
            over = any(iou(_pad(b, p['clear_pad']), pb) > 0 for pb in persons)
            if over: st[t['desk']]['covered'] += 1
            for d in dets:
                pr = max(d['prob'], d.get('prob2') or 0)
                if not (d['ok'] or (d.get('reason') == 'scorer' and pr >= p['weak_prob'])): continue
                if iou(d['box'], b) >= p['match_iou']: how = 'det' if d['ok'] else 'weak'; break
                if near_spot(d, t): how = 'moved' if d['ok'] else 'moved_weak'; break
            if how is None and tm[t['desk']] is not None:
                pt = patch(gray, b)
                if pt is not None and float((pt * tm[t['desk']]).sum()) >= p['ncc_thr']:
                    how = 'appearance'
                    if p['mode'] == 'snapshot' and t.get('tmpl_in') is not None:      # the tablet itself, not the desk
                        pi, mi = _inner(gray, b); m0 = max(1.0, t.get('mean_in') or 0.0)
                        if pi is None or float((pi * np.array(t['tmpl_in'], np.float32)).sum()) < p['ncc_in_thr'] \
                                or not (1 / p['bright_ratio'] <= max(1.0, mi) / m0 <= p['bright_ratio']):
                            how = None
            if how:
                s = st[t['desk']]; s['seen'] += 1; s['how'][how] += 1; s['last_seen'] = hms(w)
                if not over: s['seen_clear'] += 1
    res = []
    snap = p['mode'] == 'snapshot'
    for t in reg['tablets']:
        s = st[t['desk']]
        ok = s['seen'] > 0 if snap else s['seen_clear'] > 0          # snapshot: on its spot in the check frames = PRESENT
        verdict = 'NO_VIDEO' if n == 0 else ('PRESENT' if ok else 'MISSING')
        res.append(dict(desk=t['desk'], box=t['box'], verdict=verdict, seen=s['seen'], seen_clear=s['seen_clear'],
                        last_seen=s['last_seen'], how=dict(s['how']),
                        occluded=bool(verdict == 'MISSING' and n > 0 and s['covered'] == n)))
    return dict(n_samples=n, last_sample=None if last_w is None else hms(last_w), tablets=res, _min_gray=mg)


def drop_osd(reg, aud, p=P):
    """camera on-screen text = pixels bright in EVERY frame of BOTH windows (start and end, incl. night mode);
    a white desk or window changes between the two windows, the overlay text does not"""
    a, b = reg.pop('_min_gray', None), aud.pop('_min_gray', None)
    if a is None: return
    mg = a if b is None or b.shape != a.shape else np.minimum(a, b); H, W = mg.shape; bad = set()
    for t in reg['tablets']:
        x1, y1, x2, y2 = t['box']; w_, h_ = x2 - x1, y2 - y1; q = p['osd_pad']
        if p['osd_band'] < 0.5 and p['osd_band'] * H < (y1 + y2) / 2 < (1 - p['osd_band']) * H: continue
        X1, Y1, X2, Y2 = int(max(0, x1 - q * w_)), int(max(0, y1 - q * h_)), int(min(W, x2 + q * w_)), int(min(H, y2 + q * h_))
        if float((mg[Y1:Y2, X1:X2] >= p['osd_min_gray']).mean()) >= p['osd_frac']: bad.add(t['desk'])
    reg['rejected'] += [dict(box=t['box'], why='osd', seen_frac=t['seen_frac'], median_prob=t['median_prob']) for t in reg['tablets'] if t['desk'] in bad]
    reg['tablets'] = [t for t in reg['tablets'] if t['desk'] not in bad]
    aud['tablets'] = [t for t in aud['tablets'] if t['desk'] not in bad]


# ------------------------------------------------------------------------------------------------ pictures
def draw_registry(fr, reg, aud=None):
    im = fr.copy()
    for r in reg['rejected']:
        b = [int(v) for v in r['box']]; cv2.rectangle(im, b[:2], b[2:], (128, 128, 128), 1)
        cv2.putText(im, r['why'], (b[0], max(9, b[1] - 2)), 0, 0.3, (160, 160, 160), 1, cv2.LINE_AA)
    verd = {} if aud is None else {a['desk']: a['verdict'] for a in aud['tablets']}
    for t in reg['tablets']:
        v = verd.get(t['desk']); col = (0, 0, 255) if v == 'MISSING' else (0, 200, 255) if v == 'NO_VIDEO' else (0, 220, 0)
        b = [int(v_) for v_ in t['box']]; cv2.rectangle(im, b[:2], b[2:], col, 2 if v == 'MISSING' else 1)
        cv2.putText(im, t['desk'] + ('' if v in (None, 'PRESENT') else ' ' + v), (b[0], max(9, b[1] - 2)), 0, 0.35, col, 1, cv2.LINE_AA)
    return im


def crop(fr, b, col, side=300):
    H, W = fr.shape[:2]; x1, y1, x2, y2 = map(int, b); m = int(max(x2 - x1, y2 - y1) * 2.5) + 10
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2; X1, Y1, X2, Y2 = max(0, cx - m), max(0, cy - m), min(W, cx + m), min(H, cy + m)
    c = fr[Y1:Y2, X1:X2].copy(); cv2.rectangle(c, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), col, 1)
    return cv2.resize(c, (side, int(side * c.shape[0] / max(1, c.shape[1]))), interpolation=cv2.INTER_CUBIC)


def alert_sheet(cam, t, a, fr_reg, w_reg, fr_end, w_end, snap=True):
    """client layout: START (registered, green) | END (missing, red) full frames + zoomed desk crops"""
    b = t['box']; tiles = []
    for fr, col, lab in ((fr_reg, (0, 200, 0), f'BEFORE {w_reg}  tablet on desk {t["desk"]}'),
                         (fr_end, (0, 0, 255), f'AFTER {w_end}  tablet NOT on desk')):
        im = fr.copy(); cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
        im = cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1])))
        bar = np.zeros((26, 640, 3), np.uint8); cv2.putText(bar, lab, (6, 19), 0, 0.55, col, 2); tiles.append(np.vstack([bar, im]))
    top = np.hstack(tiles)
    cr = [crop(fr_reg, b, (0, 200, 0), 320), crop(fr_end, b, (0, 0, 255), 320)]; h = max(c.shape[0] for c in cr)
    cr = [cv2.copyMakeBorder(c, 0, h - c.shape[0], 0, 0, 0) for c in cr]
    bot = np.hstack(cr + [np.zeros((h, top.shape[1] - 640, 3), np.uint8)])
    head = np.zeros((34, top.shape[1], 3), np.uint8)
    note = (f'check {w_end}' + ('  person over desk: verify' if a.get('occluded') else '')) if snap \
        else f'(last seen on desk {a["last_seen"] or "-"})'
    cv2.putText(head, f'TABLET MISSING  {cam.split("_")[1]}  desk {t["desk"]}  {note}',
                (8, 24), 0, 0.6, (0, 255, 255), 2)
    return np.vstack([head, top, bot])


def desk_pairs(reg, aud, get_start, fr_end, w_end):
    """proof sheet: every registered desk as START crop | END crop, with the verdict"""
    verd = {a['desk']: a for a in aud['tablets']}; tiles = []
    for t in reg['tablets']:
        v = verd.get(t['desk'], {}).get('verdict', '?'); col = (0, 0, 255) if v == 'MISSING' else (0, 200, 0)
        fs = get_start(t)
        if fs is None: continue
        a = crop(fs, t['box'], (0, 200, 0), 160); b = crop(fr_end, t['box'], col, 160)
        h = max(a.shape[0], b.shape[0]); a = cv2.copyMakeBorder(a, 0, h - a.shape[0], 0, 0, 0); b = cv2.copyMakeBorder(b, 0, h - b.shape[0], 0, 0, 0)
        bar = np.zeros((22, 322, 3), np.uint8); cv2.putText(bar, f"{t['desk']}  {v}", (4, 16), 0, 0.5, col, 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, np.hstack([a, np.zeros((h, 2, 3), np.uint8), b])]))
    if not tiles: return None
    H = max(x.shape[0] for x in tiles); tiles = [cv2.copyMakeBorder(x, 0, H - x.shape[0], 0, 4, 0) for x in tiles]
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    g = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    head = np.zeros((30, g.shape[1], 3), np.uint8)
    cv2.putText(head, f'each desk: START = its clearest registration frame (left) | END {w_end} (right)', (6, 21), 0, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([head, g])


def timeline(frames_by_t, box, label):
    """the desk every 5 min after the exam end: proof the tablet does not come back"""
    tiles = []
    for w, fr in frames_by_t:
        c = crop(fr, box, (0, 0, 255), 200); bar = np.zeros((20, c.shape[1], 3), np.uint8)
        cv2.putText(bar, hms(w), (4, 15), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(np.vstack([bar, c]))
    if not tiles: return None
    H = max(x.shape[0] for x in tiles); tiles = [cv2.copyMakeBorder(x, 0, H - x.shape[0], 0, 3, 0) for x in tiles]
    row = np.hstack(tiles); head = np.zeros((26, row.shape[1], 3), np.uint8)
    cv2.putText(head, label, (6, 18), 0, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([head, row])


def grab_rec(rec, cam, wall_s):
    best = None
    for f in sorted(glob.glob(os.path.join(rec, cam, '*.ts'))):
        m = re.search(r'_(\d{2})(\d{2})(\d{2})\.ts$', f)
        if m and int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) <= wall_s: best = (f, wall_s - (int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])))
    if not best: return None
    cap = cv2.VideoCapture(best[0]); cap.set(cv2.CAP_PROP_POS_MSEC, best[1] * 1000); ok, fr = cap.read()
    return fr if ok else None


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rec', help='recordings dir (also used for evidence pictures)')
    ap.add_argument('--cache', help='cached detections dir (fast test)')
    ap.add_argument('--exam-start', required=True); ap.add_argument('--exam-end', help='needed unless --check-at is given')
    ap.add_argument('--check-at', help='snapshot check time HH:MM[:SS] (default: exam end + check_after_min)')
    ap.add_argument('--out', required=True); ap.add_argument('--cams', default='', help='only cameras containing this text')
    ap.add_argument('--set', nargs='*', default=[], help='override a parameter, e.g. reg_min=15')
    ap.add_argument('--phase', default='both', choices=['register', 'audit', 'both'],
                    help='register: only the start window (run right after it, e.g. 15:41); audit: only the end, using '
                         'the registry saved in --out by the register phase; both: everything')
    a = ap.parse_args()
    p = dict(P)
    for kv in a.set: k, v = kv.split('='); p[k] = type(P[k])(v)
    os.makedirs(os.path.join(a.out, 'alerts'), exist_ok=True); os.makedirs(os.path.join(a.out, 'cameras'), exist_ok=True)
    snap = p['mode'] == 'snapshot'
    if not a.exam_end and not (snap and a.check_at): ap.error('--exam-end is required (or --check-at)')
    S = hm(a.exam_start); E = hm(a.exam_end) if a.exam_end else None
    if snap:
        C = hm(a.check_at) if a.check_at else E + p['check_after_min'] * 60
        if C <= S + 60: ap.error('the check time must be after the exam start')
        A = (C, C + p['check_win_s']); step_a = p['check_step_s']
        R = (S, min(S + p['reg_min'] * 60, C))                    # registration never overlaps the check
    else:
        A = (E, E + p['audit_min'] * 60); step_a = p['step_s']; R = (S, S + p['reg_min'] * 60)
    src = None if a.cache else RecSource(a.rec)
    if a.cache: cams = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(a.cache, '*.pkl')))
    else: cams = sorted(d for d in os.listdir(a.rec) if os.path.isdir(os.path.join(a.rec, d)) and not d.startswith('_'))
    cams = [c for c in cams if a.cams in c]
    summary = []
    for cam in cams:
        t0 = time.time(); kept = {}
        smp = (lambda t1, t2, st=p['step_s']: samples_from_cache(a.cache, cam, t1, t2)) if a.cache else \
              (lambda t1, t2, st=p['step_s']: src.samples(cam, t1, t2, st, kept))
        regf = os.path.join(a.out, 'cameras', cam + '_registry.json')
        if a.phase == 'audit':
            if not os.path.exists(regf): print('no registry for', cam); continue
            reg = json.load(open(regf)); mgf = regf.replace('_registry.json', '_mingray.npy')
            reg['_min_gray'] = np.load(mgf) if os.path.exists(mgf) else None
        else:
            reg = register(smp(*R), p)
        if a.phase == 'register':
            if reg.get('_min_gray') is not None: np.save(regf.replace('_registry.json', '_mingray.npy'), reg['_min_gray'])
            json.dump(dict(camera=cam, window=[hms(R[0]), hms(R[1])], **{k: v for k, v in reg.items() if not k.startswith('_') and k not in ('camera', 'window')}), open(regf, 'w'), indent=1)
            fr = next(iter(kept.values()), None) if kept else grab_rec(a.rec or os.path.join(HERE, 'live_nov29', 'rec'), cam, R[0] + (R[1] - R[0]) / 2)
            if fr is not None: cv2.imwrite(os.path.join(a.out, 'cameras', cam + '_1_registered.jpg'), draw_registry(fr, reg))
            print(json.dumps(dict(camera=cam, registered=len(reg['tablets']), rejected=dict(collections.Counter(r['why'] for r in reg['rejected'])))), flush=True)
            continue
        aud = audit(reg, smp(*A, st=step_a), p)
        if snap and a.rec and aud.get('_min_gray') is not None:         # on-screen text = bright through the whole exam
            for w in np.arange(R[1], A[0], p['osd_step_s']):
                fr = grab_rec(a.rec, cam, float(w))
                if fr is None or fr.std() < 20: continue
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                if g.shape == aud['_min_gray'].shape: aud['_min_gray'] = np.minimum(aud['_min_gray'], g)
        drop_osd(reg, aud, p)
        json.dump(dict(camera=cam, window=[hms(R[0]), hms(R[1])], **{k: v for k, v in reg.items() if not k.startswith('_') and k not in ('camera', 'window')}), open(os.path.join(a.out, 'cameras', cam + '_registry.json'), 'w'), indent=1)
        json.dump(dict(camera=cam, window=[hms(A[0]), hms(A[1])], **aud), open(os.path.join(a.out, 'cameras', cam + '_audit.json'), 'w'), indent=1)
        # pictures: registration frame with desk ids, end frame with verdicts, one sheet per missing tablet
        rec = a.rec or os.path.join(HERE, 'live_nov29', 'rec')
        w_reg = R[0] + (R[1] - R[0]) / 2; w_end = hm(aud['last_sample'][:5]) + int(aud['last_sample'][6:]) if aud['last_sample'] else A[0]
        fr_reg = kept.get(min(kept, key=lambda k: abs(k - w_reg))) if kept else grab_rec(rec, cam, w_reg)
        fr_end = kept.get(min(kept, key=lambda k: abs(k - w_end))) if kept else grab_rec(rec, cam, w_end)
        if fr_reg is not None: cv2.imwrite(os.path.join(a.out, 'cameras', cam + '_1_registered.jpg'), draw_registry(fr_reg, reg))
        if fr_end is not None: cv2.imwrite(os.path.join(a.out, 'cameras', cam + '_2_end_audit.jpg'), draw_registry(fr_end, reg, aud))
        miss = [x for x in aud['tablets'] if x['verdict'] == 'MISSING']
        def getfr(w):
            if kept:
                k = min(kept, key=lambda k: abs(k - w)); return kept[k] if abs(k - w) < 30 else grab_rec(rec, cam, w)
            return grab_rec(rec, cam, w)
        start_of = lambda t: getfr(t.get('best_seen_s', w_reg))
        if fr_end is not None:
            pr = desk_pairs(reg, aud, start_of, fr_end, hms(w_end))
            if pr is not None: cv2.imwrite(os.path.join(a.out, 'cameras', cam + '_3_every_desk_start_end.jpg'), pr)
        tl_t = [] if snap else [A[0] + k * 300 for k in range(int(p['audit_min'] // 5) + 1)]
        tl = []
        for w in tl_t:
            fr = kept.get(min(kept, key=lambda k: abs(k - w))) if kept else grab_rec(rec, cam, w)
            if fr is not None and (not kept or abs(min(kept, key=lambda k: abs(k - w)) - w) < 60): tl.append((w, fr))
        for x in miss:
            t = next(t for t in reg['tablets'] if t['desk'] == x['desk'])
            ws = t.get('best_seen_s', w_reg); fs = getfr(ws)
            wa = w_end if snap else (min(w_end, hm(x['last_seen'][:5]) + int(x['last_seen'][6:]) + 300) if x['last_seen'] else A[0] + 300)
            fa = getfr(wa)
            if fs is not None and fa is not None:
                sh = alert_sheet(cam, t, x, fs, hms(ws), fa, hms(wa), snap)
                st = timeline(tl, t['box'], f"desk {x['desk']} after the exam end, every 5 min")
                if st is not None:
                    st = cv2.resize(st, (sh.shape[1], int(st.shape[0] * sh.shape[1] / st.shape[1])))
                    sh = np.vstack([sh, st])
                cv2.imwrite(os.path.join(a.out, 'alerts', f"{cam}_{x['desk']}.jpg"), sh)
        row = dict(camera=cam, centre=cam[:5], registered=len(reg['tablets']), rejected=collections.Counter(r['why'] for r in reg['rejected']),
                   present=sum(x['verdict'] == 'PRESENT' for x in aud['tablets']), missing=len(miss),
                   missing_occluded=sum(x.get('occluded', False) for x in miss),
                   no_video=sum(x['verdict'] == 'NO_VIDEO' for x in aud['tablets']), audit_last_sample=aud['last_sample'])
        summary.append(row)
        print(json.dumps(dict(row, rejected=dict(row['rejected']), s=round(time.time() - t0))), flush=True)
    if a.phase == 'register': return
    json.dump(dict(exam_start=a.exam_start, exam_end=a.exam_end, check=[hms(A[0]), hms(A[1])], params=p, cameras=summary), open(os.path.join(a.out, 'summary.json'), 'w'), indent=1, default=dict)
    by = collections.defaultdict(collections.Counter)
    for r in summary: by[r['centre']].update(dict(cameras=1, registered=r['registered'], present=r['present'], missing=r['missing'],
                                                  occl=r['missing_occluded'], no_video=r['no_video']))
    tot = collections.Counter()
    when = 'check' if snap else 'end'
    lines = [f'| centre | cameras | tablets registered | PRESENT at {when} | MISSING (alerts) | of which person over desk | no video at {when} |',
             '|---|---|---|---|---|---|---|']
    for c in sorted(by):
        x = by[c]; tot.update(x)
        lines.append(f"| {c} | {x['cameras']} | {x['registered']} | {x['present']} | {x['missing']} | {x['occl']} | {x['no_video']} |")
    lines.append(f"| **total** | {tot['cameras']} | {tot['registered']} | {tot['present']} | {tot['missing']} | {tot['occl']} | {tot['no_video']} |")
    open(os.path.join(a.out, 'summary.md'), 'w').write(
        f'# Tablet audit  exam {a.exam_start}-{a.exam_end or "?"}\n\nregistration {hms(R[0])}-{hms(R[1])}, '
        + (f'check {hms(A[0])} (frames {hms(A[0])}-{hms(A[1])}, one every {step_a:g} s)' if snap else f'audit {hms(A[0])}-{hms(A[1])}')
        + '\n\n' + '\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.path.insert(0, HERE); main()
