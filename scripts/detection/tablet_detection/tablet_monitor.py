#!/usr/bin/env python3
"""Rule/script-based tablet detection + tracking for exam-room CCTV (no trained detector).

Pipeline per sampled frame
  1. OWLv2 open-vocabulary detector (pretrained, zero-shot) proposes "tablet" candidates.
  2. Exemplar matching + scorer: each candidate's OWLv2 embedding is compared with a bank of
     labelled crops (tablets vs look-alikes: monitor backs, keyboards, chair backs, bags,
     armbands, paper, phones) taken from the *learn* cameras. kNN margin = how much closer
     it is to tablets than to look-alikes. A 13-feature logistic scorer (OWL query scores,
     kNN similarities, size, aspect) fitted on the learn cameras turns this into P(tablet).
  3. Geometry rules: plausible size relative to the frame, aspect ratio, not a COCO-style
     monitor (OWL 'monitor' score dominates).
  4. Temporal slot tracker: a tablet must be seen K of the last W samples before it is
     drawn (kills one-off false positives); once confirmed it is a *slot* that persists
     through occlusion, and raises MISSING if unseen for too long.

Usage
  python tablet_monitor.py --source <file|rtsp://..|https://..m3u8> [--fps 2] [--out out.mp4]
         [--events events.jsonl] [--evidence-dir DIR] [--max-seconds 600] [--start 0]

Alerts: every event is printed and appended to --events at once (one JSON line). TABLET_MISSING /
TABLET_RETURNED / SLOT_ESTABLISHED carry an "evidence" dict of image paths (see save_evidence).
"""
import argparse, json, math, os, re, sys, time
from collections import deque
import cv2, numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OWL_ID = 'google/owlv2-base-patch16-ensemble'
QUERIES = ['a tablet computer', 'a mobile phone', 'a computer monitor', 'a keyboard', 'a sheet of paper', 'a person']
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

# ---------------- tunable rules (values derived from the learn-camera labels) ----------------
CFG = dict(
    cand_score=0.12,      # OWL 'tablet' score to become a candidate (high recall)
    knn_k=5,              # neighbours per class in exemplar bank
    accept_prob=None,     # None -> threshold stored with the scorer (chosen on learn-camera LOCO at precision>=0.97)
    rel_size=(0.012, 0.13),  # sqrt(box area / frame area)
    max_aspect=3.2,
    nms_iou=0.4,
    # tracker
    confirm_hits=3, confirm_window=5,   # K of W samples
    match_iou=0.2, match_center=0.8,    # centre distance in units of box diagonal
    tentative_ttl=5,                    # samples a tentative track may go unseen
    slot_dwell_s=60.0,                  # visible seconds at one spot before a tablet becomes a desk SLOT
    home_iou=0.3, home_ema=0.05,        # "same spot" test and slow drift of the slot position
    transient_ttl_s=20.0,               # a non-slot (moving) tablet is forgotten after this long unseen
    missing_after_s=120.0,              # slot tablet absent this long ...
    person_grace_s=60.0,                # ... AND nobody at the seat for this long -> TABLET_MISSING
    slot_keep_prob=0.35,  # an ALREADY-registered desk tablet counts as present if a candidate sits on its exact spot
    slot_keep_iou=0.5,    # (IoU>=slot_keep_iou) with scorer prob >= slot_keep_prob (hysteresis: strict to start, lenient to keep)
    ncc_thr=0.55,                       # template match at slot home => tablet still there (detector-independent)
    slot_freeze=False,                  # Dec 2026 (pipeline track mode): a desk tablet's spot and appearance are fixed
                                        # once it is registered - later detections near it (the tablet in a hand above
                                        # the desk) no longer move or re-learn them; the bare desk then stops matching
                                        # (HALL-04 D07, 29 Nov: the learned appearance drifted to the empty desk)
    tmpl_inner=False,                   # Dec 2026 (pipeline track mode): the template match also has to hold on the
    ncc_in_thr=0.60,                    # tablet area ALONE (12x12, no desk around it; NCC >= ncc_in_thr) with its
    bright_ratio=2.0,                   # brightness within 1/x .. x of the registered tablet, as tablet_audit's check -
                                        # the padded patch of a bare desk still matches (HALL-04, 29 Nov: 4 desks)
    tmpl_size=24, tmpl_pad=0.25,
    near_diag=2.0,                      # a tablet picked up from this desk, seen within this many diagonals = in use
    origin_diag=0.6,                    # ... "picked up from this desk" = its track started this close to the slot
    move_diag=1.0,                      # a non-slot track only "moved" if its centre shifts > this many diagonals
    seat_pad=1.2,                       # seat region = slot box padded by this many diagonals (person presence)
    motion_px=18, motion_frac=0.03,     # seat counts as occupied if >3% of its pixels changed by >18 grey levels
                                        # since the previous sample (catches people the person detector misses)
    ema=0.3,
    # ---- alert_mode 'v2' (30 Nov): alert ONLY when the candidate left the desk AND the tablet left with them ----
    alert_mode='v1',
    arm_occ_s=300.0,          # a desk can alert only after a person (YOLO) sat at it this long: empty desks, paper on
                              # unused desks, camera text, partitions, collection piles never alert
    v2_missing_after_s=900.0, # tablet unseen this long ...
    v2_person_gone_s=60.0,    # ... and nobody at the seat this long
    left_together_s=180.0,    # tablet must have vanished no later than this after the candidate was last at the seat;
                              # if it stayed on the desk after the candidate left, its later removal = staff collection
    hold_s=300.0,             # a candidate alert waits this long: if many desks of the room empty meanwhile, it is the
    room_window_s=1800.0,     # organised return/collection -> ONE ROOM_COLLECTION note instead of per-desk alerts
    room_frac=0.1, room_min=2,
    night_sat=12.0,           # mean HSV saturation below this = camera in black-and-white night mode -> no alerts
    edge_px=4,                # a desk spot touching the frame border never alerts (half-visible objects)
    osd_min_gray=170, osd_frac=0.02, osd_pad=0.5,   # camera on-screen text: pixels that stayed this bright in EVERY
                                                     # daylight frame, around the spot (padded by osd_pad x box size)
    pile_n=4, pile_diag=1.5,  # >= pile_n other desk spots within pile_diag diagonals = a pile of tablets, not a desk
    seen_before_leave_s=1e9,  # tablet must have been seen within this long before the candidate left; OFF (1e9):
                              # neighbours / passers-by make the seat look occupied and it suppressed real cases (#38/#39)
    cancel_on_person=False,   # (on: cancel a pending alert when someone is back at the seat; off - passers-by cancelled real ones)
    v2_use_motion=True,       # seat motion (not only the person detector) counts as 'someone at the seat'
    strong_prob=0.97, strong_hits=60,   # a desk nobody sat at (absentee's tablet) can still alert if it was a clear,
                                        # repeatedly confirmed tablet (paper / bare desk rarely are)
)


class TabletDetector:
    def __init__(self, bank=os.path.join(HERE, 'models', 'exemplar_bank_v3.npz'),
                 scorer=os.path.join(HERE, 'models', 'scorer_v1.pkl'), device='cuda', cfg=CFG, scorer2=None):
        from transformers import Owlv2Processor, Owlv2ForObjectDetection
        self.cfg, self.dev = cfg, device
        # Pipeline: weights from the local Hugging Face cache only (a ~620 MB download would stall a detector during an
        # exam); TABLET_ALLOW_DOWNLOAD=1 allows it. TABLET_OWL=<path> loads a local copy.
        owl = os.environ.get('TABLET_OWL', OWL_ID); local = os.environ.get('TABLET_ALLOW_DOWNLOAD', '0') != '1'
        proc = Owlv2Processor.from_pretrained(owl, local_files_only=local)
        self.model = Owlv2ForObjectDetection.from_pretrained(owl, local_files_only=local).to(device).eval().half()
        self.size = proc.image_processor.size['height']  # 960
        tok = proc(text=[QUERIES], return_tensors='pt')
        self.input_ids = tok['input_ids'].to(device); self.attn = tok['attention_mask'].to(device)
        b = np.load(bank)
        e = torch.tensor(b['emb'], device=device); y = torch.tensor(b['label'], device=device)
        self.bank_pos, self.bank_neg = e[y == 1], e[y == 0]
        import pickle
        sc = pickle.load(open(scorer, 'rb'))
        self.coef, self.icpt = np.asarray(sc['coef'], np.float64), float(sc['intercept'])
        self.emb_clf = sc.get('type') == 'emb'          # scorer_emb_v1: logistic on [OWL embedding, query logits, size, aspect]
        self.emb_scale = float(sc.get('emb_scale', 1.0))
        self.thr = cfg.get('accept_prob') or sc['thr']
        self.sc2 = None                                  # optional 2nd scorer: accept if EITHER accepts (union)
        if scorer2:
            s2 = pickle.load(open(scorer2, 'rb'))
            self.sc2 = (np.asarray(s2['coef'], np.float64), float(s2['intercept']), float(s2['thr']), float(s2.get('emb_scale', 1.0)))

    @torch.no_grad()
    def _prep(self, bgr):
        H, W = bgr.shape[:2]; S = max(H, W)
        x = torch.from_numpy(bgr[:, :, ::-1].copy()).to(self.dev).permute(2, 0, 1)[None].float() / 255.
        pad = torch.full((1, 3, S, S), 0.5, device=self.dev); pad[:, :, :H, :W] = x
        x = F.interpolate(pad, size=(self.size, self.size), mode='bilinear', antialias=True, align_corners=False)
        x = (x - CLIP_MEAN.to(self.dev)) / CLIP_STD.to(self.dev)
        return x.half(), S

    @torch.no_grad()
    def __call__(self, bgr):
        c = self.cfg; H, W = bgr.shape[:2]
        px, S = self._prep(bgr)
        o = self.model(input_ids=self.input_ids, attention_mask=self.attn, pixel_values=px)
        sc = o.logits[0].float().sigmoid()                      # (N, Q)
        bx = o.pred_boxes[0].float()
        xyxy = torch.stack([bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2,
                            bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2], 1) * S
        keep = torch.where(sc[:, 0] >= c['cand_score'])[0]
        if len(keep) == 0: return []
        import torchvision
        keep = keep[torchvision.ops.nms(xyxy[keep], sc[keep, 0], c['nms_iou'])]
        emb = F.normalize(o.class_embeds[0][keep].float(), dim=-1)
        k = c['knn_k']
        sp = (emb @ self.bank_pos.T).topk(k, dim=1).values.mean(1)
        sn = (emb @ self.bank_neg.T).topk(k, dim=1).values.mean(1)
        sp, sn = sp.cpu().numpy(), sn.cpu().numpy()
        boxes = xyxy[keep].cpu().numpy(); s = np.clip(sc[keep].cpu().numpy(), 1e-6, 1 - 1e-6)
        dets = []
        emb_np = emb.cpu().numpy()
        for b, q, p_, n_, e_np in zip(boxes, s, sp, sn, emb_np):
            # features exactly as in work/fit_scorer.py (unclipped OWL box)
            w0, h0 = max(1., b[2] - b[0]), max(1., b[3] - b[1])
            rel = math.sqrt(w0 * h0 / (W * H)); ar = max(w0, h0) / min(w0, h0)
            lq = np.log(q / (1 - q))
            f = np.array([*lq, p_, n_, p_ - n_, rel * 10, ar, lq[0] - lq[2], lq[0] - lq[4]])
            if self.emb_clf:
                z = np.r_[e_np * self.emb_scale, lq, rel * 10, ar]
                prob = 1 / (1 + math.exp(-float(np.clip(z @ self.coef + self.icpt, -50, 50))))
            else:
                prob = 1 / (1 + math.exp(-(f @ self.coef + self.icpt)))
            prob2 = None
            if self.sc2 is not None:                     # embedding classifier (scorer_emb_v1)
                c2, i2, t2, es = self.sc2
                prob2 = 1 / (1 + math.exp(-float(np.clip(np.r_[e_np * es, lq, rel * 10, ar] @ c2 + i2, -50, 50))))
            x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
            if x2 - x1 <= 2 or y2 - y1 <= 2: continue
            reason = None
            if not (c['rel_size'][0] <= rel <= c['rel_size'][1]): reason = 'size'
            elif ar > c['max_aspect']: reason = 'aspect'
            elif prob < self.thr and (prob2 is None or prob2 < self.sc2[2]): reason = 'scorer'
            dets.append(dict(box=[float(x1), float(y1), float(x2), float(y2)], score=float(q[0]),
                             prob=float(prob), prob2=None if prob2 is None else float(prob2),
                             margin=float(p_ - n_), ok=reason is None, reason=reason,
                             qs=[round(float(v), 3) for v in q]))   # all prompt scores (tablet, phone, monitor, ...)
        return dets


def _iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1])); I = ix * iy
    return I / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - I + 1e-9)


class Track:
    _next = 1
    def __init__(self, det, t, W):
        self.id = None; self.box = list(det['box']); self.home = list(det['box']); self.origin = list(det['box'])
        self.hist = deque([1], maxlen=W); self.hits = 1; self.first = t; self.last = t
        self.confirmed = False; self.slot = False; self.state = 'tentative'
        self.best = det['prob']; self.score = det['score']; self.misses = 0
        self.dwell = 0.0          # seconds seen at (near) its home position
        self.slot_since = None
        self.tmpl = None           # reference appearance of the tablet at its slot
        self.tmpl_in = None        # ... of the tablet area alone (tmpl_inner) and its mean brightness
        self.mean_in = None
        self.last_person = t       # last time a person was at the seat
        self.how = 'det'           # how the slot was last confirmed present: det / tmpl / near
        self.seen_crop = None      # (t, frame, box) the last time the tablet was seen AT its desk
        self.occ_s = 0.0           # v2: seconds a person (YOLO) was at the seat
        self.seated_last = None    # v2: last time a person (YOLO) was at the seat
        self.miss_t = 0.0; self.alerted = False       # v2: TABLET_MISSING actually raised (so RETURNED is only reported after a real alert)

    def center(self, b=None):
        b = b or self.box; return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


class TabletTracker:
    """Two-tier tracker.

    * track  : a confirmed tablet detection (K of W samples). Drawn immediately. Can move (in hand, carried).
    * slot   : a track that stayed at one place for >= slot_dwell_s of *visible* time -> a desk tablet.
               Slots are permanent for the session; only slots can go MISSING. This is what the
               end-of-exam audit checks ("is every desk tablet still where it was?").
    """
    def __init__(self, cfg=CFG):
        self.cfg = cfg; self.tracks = []; self.events = []; self.t_prev = None; self.prev_gray = None
        self.new_events = []       # events raised by the last update() -> main loop attaches evidence
        self.night = False; self.pending = {}; self.gone_log = []; self.room_note_t = -1e9; self.room_until = -1e9   # v2 state

    def _cost(self, tr, d):
        iou = max(_iou(tr.box, d['box']), _iou(tr.home, d['box']))
        (cx, cy), (dx, dy) = tr.center(tr.home if tr.slot else tr.box), ((d['box'][0] + d['box'][2]) / 2, (d['box'][1] + d['box'][3]) / 2)
        diag = math.hypot(tr.box[2] - tr.box[0], tr.box[3] - tr.box[1])
        return iou, math.hypot(cx - dx, cy - dy) / max(diag, 1)

    def _patch(self, gray, box):
        c = self.cfg; x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1; p = c['tmpl_pad']
        H, W = gray.shape
        X1, Y1, X2, Y2 = int(max(0, x1 - p * w)), int(max(0, y1 - p * h)), int(min(W, x2 + p * w)), int(min(H, y2 + p * h))
        if X2 - X1 < 4 or Y2 - Y1 < 4: return None
        v = cv2.resize(gray[Y1:Y2, X1:X2], (c['tmpl_size'], c['tmpl_size']), interpolation=cv2.INTER_AREA).astype(np.float32)
        v -= v.mean(); n = np.linalg.norm(v)
        return v / n if n > 1e-3 else None

    @staticmethod
    def _inner(gray, box, size=12):
        """the tablet area itself: normalised size x size patch without the desk around it, and its mean brightness"""
        x1, y1, x2, y2 = [int(round(v)) for v in box]; H, W = gray.shape
        a = gray[max(0, y1):min(H, max(0, y2)), max(0, x1):min(W, max(0, x2))]
        if a.shape[0] < 2 or a.shape[1] < 2: return None, 0.0
        v = cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32); v -= v.mean()
        n = np.linalg.norm(v)
        return (v / n if n > 1e-3 else None), float(a.mean())

    def _inner_ok(self, gray, tr):
        """tmpl_inner: the tablet area alone still looks like this desk's tablet (True when the check is off)"""
        c = self.cfg
        if not c.get('tmpl_inner') or tr.tmpl_in is None: return True
        pi, mi = self._inner(gray, tr.home)
        if pi is None or float((pi * tr.tmpl_in).sum()) < c['ncc_in_thr']: return False
        r = max(1.0, mi) / max(1.0, tr.mean_in or 1.0)
        return 1 / c['bright_ratio'] <= r <= c['bright_ratio']

    def update(self, dets, t, frame=None, persons=(), sat=None):
        c = self.cfg
        weak = [d for d in dets if not d['ok'] and d.get('reason') == 'scorer'
                and max(d['prob'], d.get('prob2') or 0.0) >= c['slot_keep_prob']]
        dets = [d for d in dets if d['ok']]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame is not None else None
        dt = 0.0 if self.t_prev is None else min(t - self.t_prev, 5.0); self.t_prev = t
        v2 = c.get('alert_mode') == 'v2'
        if v2 and frame is not None:
            if sat is None: sat = float(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1].mean()) if frame.ndim == 3 else 0.0
            night = sat < c['night_sat'] if not self.night else sat < c['night_sat'] + 6   # hysteresis (dusk flicker)
            if night != self.night:
                self.night = night
                self._note(t, 'CAMERA_NIGHT_MODE' if night else 'CAMERA_DAY_MODE')
        pairs = []
        for ti, tr in enumerate(self.tracks):
            for di, d in enumerate(dets):
                iou, dist = self._cost(tr, d)
                lim = c['match_center'] * (0.6 if tr.slot else 1.0)       # slots don't wander
                if iou >= c['match_iou'] or dist <= lim:
                    pairs.append((-(iou - 0.3 * dist) - (1.0 if tr.slot else 0.5 if tr.confirmed else 0), ti, di))
        pairs.sort(); used_t, used_d = set(), set(); owner = {}   # det index -> track it was matched to
        for _, ti, di in pairs:
            if ti in used_t or di in used_d: continue
            used_t.add(ti); used_d.add(di); tr = self.tracks[ti]; d = dets[di]; owner[di] = tr
            al = c['ema']; tr.box = [(1 - al) * p + al * q for p, q in zip(tr.box, d['box'])]
            tr.hist.append(1); tr.hits += 1; tr.last = t; tr.misses = 0
            tr.best = max(tr.best, d['prob']); tr.score = d['score']
            hd = math.hypot(tr.home[2] - tr.home[0], tr.home[3] - tr.home[1])
            moved = math.hypot(*(a_ - b_ for a_, b_ in zip(tr.center(tr.home), tr.center(d['box'])))) > c['move_diag'] * hd
            if _iou(d['box'], tr.home) >= c['home_iou'] or not moved:
                tr.dwell += dt; tr.how = 'det'
                if tr.slot and c.get('slot_freeze'):
                    continue                        # registered: spot and appearance stay as they were
                tr.home = [(1 - c['home_ema']) * p + c['home_ema'] * q for p, q in zip(tr.home, d['box'])]
                if gray is not None:
                    pt = self._patch(gray, tr.home)
                    if pt is not None:
                        tr.tmpl = pt if tr.tmpl is None else 0.9 * tr.tmpl + 0.1 * pt
                        tr.tmpl /= max(np.linalg.norm(tr.tmpl), 1e-6)
                    if c.get('tmpl_inner'):
                        pi, mi = self._inner(gray, tr.home)
                        if pi is not None:
                            tr.tmpl_in = pi if tr.tmpl_in is None else 0.9 * tr.tmpl_in + 0.1 * pi
                            tr.tmpl_in /= max(np.linalg.norm(tr.tmpl_in), 1e-6)
                            tr.mean_in = mi if tr.mean_in is None else 0.9 * tr.mean_in + 0.1 * mi
            elif not tr.slot:                       # it really moved: restart dwell at the new place
                tr.home = list(d['box']); tr.dwell = 0.0; tr.origin = list(d['box'])
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t: tr.hist.append(0); tr.misses += 1
        # ---- detector-independent evidence for desk slots ----
        for tr in self.tracks:
            if not tr.slot: continue
            hx, hy = tr.center(tr.home); diag = math.hypot(tr.home[2] - tr.home[0], tr.home[3] - tr.home[1])
            sp = c['seat_pad'] * diag; seat = [tr.home[0] - sp, tr.home[1] - sp, tr.home[2] + sp, tr.home[3] + sp]
            if any(_iou(seat, pb) > 0 for pb in persons):
                tr.last_person = t; tr.seated_last = t; tr.occ_s += dt
            elif gray is not None and self.prev_gray is not None and self.prev_gray.shape == gray.shape \
                    and not (v2 and not c['v2_use_motion']):
                H_, W_ = gray.shape
                X1, Y1 = int(max(0, seat[0])), int(max(0, seat[1])); X2, Y2 = int(min(W_, seat[2])), int(min(H_, seat[3]))
                if X2 - X1 > 3 and Y2 - Y1 > 3:
                    dif = cv2.absdiff(gray[Y1:Y2, X1:X2], self.prev_gray[Y1:Y2, X1:X2])
                    if float((dif > c['motion_px']).mean()) > c['motion_frac']: tr.last_person = t
            if tr.misses == 0: continue
            if gray is not None and tr.tmpl is not None:
                pt = self._patch(gray, tr.home)
                if pt is not None and float((pt * tr.tmpl).sum()) >= c['ncc_thr'] and self._inner_ok(gray, tr):
                    tr.misses = 0; tr.last = t; tr.how = 'tmpl'; continue
            if any(_iou(d['box'], tr.home) >= c['slot_keep_iou'] and
                   max(_iou(d['box'], s2.home) for s2 in self.tracks if s2.slot) <= _iou(d['box'], tr.home) for d in weak):
                tr.misses = 0; tr.last = t; tr.how = 'weak'; continue
            for di, d in enumerate(dets):   # this desk's tablet picked up and in use at the seat
                o = owner.get(di)
                if any(s2 is not tr and s2.slot and _iou(d['box'], s2.home) > 0.1 for s2 in self.tracks): continue
                dx, dy = (d['box'][0] + d['box'][2]) / 2, (d['box'][1] + d['box'][3]) / 2
                if math.hypot(dx - hx, dy - hy) > c['near_diag'] * diag: continue
                if o is None: ok = _iou(d['box'], tr.home) > 0.05          # new, unassigned: must touch the desk spot
                elif o.slot or o is tr: ok = False
                else:                                                      # a moving track: must have started HERE
                    ox, oy = o.center(o.origin); ok = math.hypot(ox - hx, oy - hy) <= c['origin_diag'] * diag
                if ok:
                    tr.misses = 0; tr.last = t; tr.how = 'near'
                    tr.near_by = (round(d['prob'], 2), [round(v) for v in d['box']], None if o is None else o.id)
                    break
        for di, d in enumerate(dets):
            if di not in used_d: self.tracks.append(Track(d, t, c['confirm_window']))
        alive = []
        for tr in self.tracks:
            if not tr.confirmed:
                if sum(tr.hist) >= c['confirm_hits']:
                    tr.confirmed = True; tr.id = Track._next; Track._next += 1
                elif tr.misses > c['tentative_ttl']:
                    continue
            if tr.confirmed and not tr.slot and tr.dwell >= c['slot_dwell_s'] and not (v2 and self.night):
                tr.slot = True; tr.slot_since = t; tr.box = list(tr.home)
                self._event(t, 'SLOT_ESTABLISHED', tr)
            if tr.confirmed and v2 and tr.slot:
                self._state_v2(tr, t)
            elif tr.confirmed:
                prev = tr.state; unseen = t - tr.last
                if tr.misses == 0: tr.state = 'visible'
                elif tr.slot and prev == 'missing': tr.state = 'missing'      # latched until the tablet is seen again
                elif not tr.slot:
                    if unseen > c['transient_ttl_s']: continue          # transient tablet gone: forget quietly
                    tr.state = 'occluded'
                elif unseen < c['missing_after_s'] or t - tr.last_person < c['person_grace_s']: tr.state = 'occluded'
                else: tr.state = 'missing'
                if tr.slot and prev != 'missing' and tr.state == 'missing': self._event(t, 'TABLET_MISSING', tr)
                if tr.slot and prev == 'missing' and tr.state == 'visible': self._event(t, 'TABLET_RETURNED', tr)
            alive.append(tr)
        # duplicates: a non-slot track overlapping a slot is the same tablet -> keep the slot
        conf = [tr for tr in alive if tr.confirmed]; drop = set()
        for i, x in enumerate(conf):
            for y in conf[i + 1:]:
                if id(x) in drop or id(y) in drop: continue
                if _iou(x.box, y.box) > 0.4 or _iou(x.home, y.home) > 0.4:
                    keep = x if (x.slot, x.dwell, x.hits) >= (y.slot, y.dwell, y.hits) else y
                    lose = y if keep is x else x
                    if lose.slot and keep.slot: continue
                    if lose.misses == 0:
                        keep.last = t; keep.misses = 0
                        if v2 and keep.slot: self._seen_again_v2(keep, t)
                        elif keep.slot and keep.state == 'missing': self._event(t, 'TABLET_RETURNED', keep)
                        keep.state = 'visible'
                    drop.add(id(lose))
        self.tracks = [tr for tr in alive if id(tr) not in drop]
        if v2:
            if gray is not None and not self.night:
                self.min_gray = gray.copy() if getattr(self, 'min_gray', None) is None or self.min_gray.shape != gray.shape \
                    else np.minimum(self.min_gray, gray)
                self.n_day = getattr(self, 'n_day', 0) + 1
            self._resolve_pending_v2(t)
        if gray is not None: self.prev_gray = gray
        if frame is not None:      # remember what each desk tablet looked like when last seen in place
            for tr in self.tracks:
                if tr.slot and tr.misses == 0 and tr.how in ('det', 'tmpl'):
                    tr.seen_crop = (t, frame, list(tr.home))   # crop is cut only if an alert needs it
        return [tr for tr in self.tracks if tr.confirmed]

    # ------------------------------------------------------------------ alert_mode v2
    def _armed(self, tr):
        c = self.cfg
        return tr.occ_s >= c['arm_occ_s'] or (tr.best >= c['strong_prob'] and tr.hits >= c['strong_hits'])

    def _excluded(self, tr):
        """spots that can never be a 'tablet left the desk' alert: frame border, camera text, pile of tablets"""
        c = self.cfg; x1, y1, x2, y2 = tr.home; mg = getattr(self, 'min_gray', None)
        if mg is not None:
            H, W = mg.shape
            if x1 <= c['edge_px'] or y1 <= c['edge_px'] or x2 >= W - c['edge_px'] or y2 >= H - c['edge_px']: return 'edge'
            if getattr(self, 'n_day', 0) >= 50:
                w, h = x2 - x1, y2 - y1
                p = c['osd_pad']; X1, Y1, X2, Y2 = int(max(0, x1 - p * w)), int(max(0, y1 - p * h)), int(min(W, x2 + p * w)), int(min(H, y2 + p * h))
                if X2 > X1 and Y2 > Y1 and float((mg[Y1:Y2, X1:X2] >= c['osd_min_gray']).mean()) >= c['osd_frac']: return 'osd'
        cx, cy = tr.center(tr.home); d = math.hypot(x2 - x1, y2 - y1)
        near = sum(1 for o in self.tracks if o is not tr and o.slot and math.hypot(*(a - b for a, b in zip(o.center(o.home), (cx, cy)))) <= c['pile_diag'] * d)
        if near >= c['pile_n']: return 'pile'
        return None

    def _seen_again_v2(self, tr, t):
        self.pending.pop(id(tr), None)
        if tr.alerted: self._event(t, 'TABLET_RETURNED', tr); tr.alerted = False

    def _state_v2(self, tr, t):
        """States: visible / occluded / missing (alert raised or pending) / gone (removed after the candidate left = collection)."""
        c = self.cfg; prev = tr.state
        if tr.misses == 0:
            if prev in ('missing', 'gone'): self._seen_again_v2(tr, t)
            tr.state = 'visible'; return
        if prev == 'missing' and not tr.alerted and c['cancel_on_person'] and tr.last_person > tr.miss_t:
            self.pending.pop(id(tr), None); tr.state = 'occluded'; return   # candidate came back before the alert fired
        if prev in ('missing', 'gone'): return                         # latched until seen again
        if self.night or not self._armed(tr) or self._excluded(tr):
            tr.state = 'occluded'; return
        if t - tr.last < c['v2_missing_after_s'] or t - tr.last_person < c['v2_person_gone_s']:
            tr.state = 'occluded'; return
        if tr.seated_last is not None and tr.seated_last - tr.last > c['seen_before_leave_s']:
            tr.state = 'occluded'; return                              # not seen for long while the candidate sat there
        self.gone_log.append((t, id(tr)))
        if t < self.room_until: self.room_until = t + c['room_window_s']  # room is being emptied: keep the latch
        tr.miss_t = t
        if tr.seated_last is not None and tr.last > tr.seated_last + c['left_together_s']:
            tr.state = 'gone'                                          # stayed on the desk after the candidate left
            self._note(t, 'TABLET_COLLECTED', id=tr.id, box=[round(v, 1) for v in tr.home])
            return
        tr.state = 'missing'; self.pending[id(tr)] = (t + c['hold_s'], tr)

    def _resolve_pending_v2(self, t):
        c = self.cfg
        self.gone_log = [(tt, i) for tt, i in self.gone_log if t - tt <= c['room_window_s']]
        due = [(k, tr) for k, (td, tr) in self.pending.items() if td <= t]
        if not due or self.night: return                               # night mode: wait (no alert from a b/w frame)
        armed = sum(1 for tr in self.tracks if tr.slot and self._armed(tr))
        recent = len({i for _, i in self.gone_log})
        room = recent >= max(c['room_min'], c['room_frac'] * armed) or t < self.room_until
        if room: self.room_until = max(self.room_until, t + c['room_window_s'])
        for k, tr in due:
            del self.pending[k]
            if tr.state != 'missing': continue
            if c['cancel_on_person'] and tr.last_person > tr.miss_t: tr.state = 'occluded'; continue
            if room:
                if t - self.room_note_t > c['room_window_s']:
                    self.room_note_t = t
                    self._note(t, 'ROOM_COLLECTION', desks_emptied=recent, desks=armed)
                tr.state = 'gone'
            else:
                tr.alerted = True; self._event(t, 'TABLET_MISSING', tr)

    def slots(self):
        return [tr for tr in self.tracks if tr.slot]

    def _note(self, t, kind, **kw):
        """informational event (no alert, no evidence images)"""
        e = dict(t=round(t, 2), event=kind, **kw); self.events.append(e); self.new_events.append((e, None))

    def _event(self, t, kind, tr):
        e = dict(t=round(t, 2), event=kind, id=tr.id, box=[round(v, 1) for v in (tr.home if tr.slot else tr.box)],
                 last_seen=round(tr.last, 1), last_person=round(tr.last_person, 1))
        self.events.append(e); self.new_events.append((e, tr))


COL = dict(visible=(0, 255, 0), occluded=(0, 200, 255), missing=(0, 0, 255), gone=(150, 150, 150))


def context_crop(frame, box, color, ctx=3.0, min_side=240):
    """Crop around box with ctx box-diagonals of context, box drawn, upscaled so small CCTV crops stay readable."""
    H, W = frame.shape[:2]; x1, y1, x2, y2 = box
    m = math.hypot(x2 - x1, y2 - y1) * ctx + 10; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1, Y1, X2, Y2 = int(max(0, cx - m)), int(max(0, cy - m)), int(min(W, cx + m)), int(min(H, cy + m))
    cr = frame[Y1:Y2, X1:X2].copy()
    cv2.rectangle(cr, (int(x1) - X1, int(y1) - Y1), (int(x2) - X1, int(y2) - Y1), color, 1)
    sc = max(1.0, min_side / max(1, min(cr.shape[:2])))
    return cv2.resize(cr, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) if sc > 1 else cr


def _stamp(im, text):
    im = im.copy(); cv2.rectangle(im, (0, 0), (im.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(im, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def save_evidence(evdir, cam, e, tr, frame, annotated):
    """Write evidence images for one event; returns {name: path} to store in the event record.

    TABLET_MISSING : full annotated frame now + crop of the desk now + crop of the tablet when last seen there
    TABLET_RETURNED: full annotated frame now + crop of the desk now
    SLOT_ESTABLISHED: crop of the tablet at its desk (the reference for later audits)
    """
    os.makedirs(evdir, exist_ok=True)
    stem = f"{cam}_t{int(e['t']):05d}_{e['event']}_S{e['id']}"; out = {}
    def put(name, im):
        path = os.path.join(evdir, f'{stem}_{name}.jpg'); cv2.imwrite(path, im, [cv2.IMWRITE_JPEG_QUALITY, 90]); out[name] = path
    col = (0, 0, 255) if e['event'] == 'TABLET_MISSING' else (0, 255, 0)
    if e['event'] in ('TABLET_MISSING', 'TABLET_RETURNED'):
        put('frame', _stamp(annotated, f"{e['event']} S{e['id']}  t={e['t']:.0f}s"))
    put('desk_now', _stamp(context_crop(frame, tr.home, col), f"S{e['id']} now t={e['t']:.0f}s"))
    if e['event'] == 'TABLET_MISSING' and tr.seen_crop is not None:
        ts, fr0, b0 = tr.seen_crop
        put('desk_last_seen', _stamp(context_crop(fr0, b0, (0, 255, 0)), f"S{e['id']} last seen t={ts:.0f}s"))
    return out


def handle_events(trk, frame, conf, t, cam, evdir, events_fh=None, dets=None):
    """Attach evidence to the events the last update() raised; print + append them immediately (crash-safe)."""
    if not trk.new_events: return
    annotated = draw(frame, conf, t, dets)
    for e, tr in trk.new_events:
        if evdir and tr is not None: e['evidence'] = save_evidence(evdir, cam, e, tr, frame, annotated)
        line = json.dumps(e); print(line, flush=True)
        if events_fh: events_fh.write(line + '\n'); events_fh.flush()
    trk.new_events = []

def draw(frame, confirmed, t, dets=None, show_rejects=False):
    im = frame.copy()
    if show_rejects and dets:
        for d in dets:
            if not d['ok']:
                b = [int(v) for v in d['box']]; cv2.rectangle(im, b[:2], b[2:], (128, 128, 128), 1)
    for tr in confirmed:
        b = [int(v) for v in tr.box]; col = COL[tr.state] if tr.slot else (255, 200, 0)
        cv2.rectangle(im, b[:2], b[2:], col, 2 if tr.state == 'visible' else 1)
        lab = (f'S{tr.id}' if tr.slot else f'T{tr.id}') + ('' if tr.state == 'visible' else f' {tr.state[:4]}')
        cv2.putText(im, lab, (b[0], max(10, b[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    n = dict(visible=0, occluded=0, missing=0, gone=0)
    for tr in confirmed:
        if tr.slot: n[tr.state] += 1
    ntr = sum(1 for tr in confirmed if not tr.slot and tr.state == 'visible')
    cv2.putText(im, f't={t:7.1f}s desk-tablets={sum(n.values())} vis={n["visible"]} occ={n["occluded"]} MISSING={n["missing"]}' + (f' collected={n["gone"]}' if n['gone'] else '') + f' | moving={ntr}',
                (5, im.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return im


def frames(source, fps, start=0.0, max_seconds=None):
    """Yield (t_seconds, frame) at ~fps. Files: by timestamp; live (rtsp/http): wall clock, with reconnect."""
    live = source.startswith(('rtsp://', 'rtmp://', 'http://', 'https://'))
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not live and start > 0:
        # HEVC open-GOP: seek a little earlier and decode forward so the first frame is valid
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, start - 10) * 1000)
        # some DVR exports have broken timing metadata (e.g. "90000 fps") and the seek silently fails:
        # verify where we landed; if wrong, decode from the beginning (frames before `start` are skipped below)
        ok = cap.grab(); pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not ok or abs(pos - max(0, start - 10)) > 20:
            cap.release(); cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    step, nxt, t0 = 1.0 / fps, start, time.time()
    fails = 0
    while True:
        ok = cap.grab()
        if not ok:
            if not live: return
            fails += 1; time.sleep(min(30, 2 ** min(fails, 5))); cap.release()
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG); continue
        fails = 0
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if not live else time.time() - t0
        if t + 1e-6 < nxt: continue
        ok, fr = cap.retrieve()
        if not ok or fr is None: continue
        if fr.std() < 20: continue   # broken/grey decode (missing reference frame)
        nxt = t + step
        if max_seconds and t - start > max_seconds: return
        yield t, fr


def session_sources(sources):
    """[(offset_s, source)]: recording segments ordered by the HHMMSS start time in their names."""
    def hms(p):
        m = re.search(r'_(\d{2})(\d{2})(\d{2})\.\w+$', p)
        return None if not m else int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
    if len(sources) == 1: return [(0.0, sources[0])]
    timed = sorted((hms(s), s) for s in sources if hms(s) is not None)
    if len(timed) != len(sources): raise SystemExit('multi-segment session needs HHMMSS in every file name (no part01 files)')
    t0 = timed[0][0]; return [(float(h - t0), s) for h, s in timed]


def session_frames(srcs, fps, start=0.0, max_seconds=None):
    """Frames of all segments on one clock (seconds since the first segment's start); overlap is skipped."""
    last = -1.0
    for off, src in srcs:
        if max_seconds and last - start > max_seconds: return
        if off + 1e-6 < last and len(srcs) > 1:
            print(json.dumps(dict(event='SEGMENT', source=os.path.basename(src), offset=off, note='overlaps; skipping covered part')), flush=True)
        else:
            print(json.dumps(dict(event='SEGMENT', source=os.path.basename(src), offset=off)), flush=True)
        seg_start = max(0.0, max(start, last + 1.0 / fps) - off)
        for t, fr in frames(src, fps, seg_start, None):
            g = off + t
            if g < last + 0.5 / fps: continue
            if max_seconds and g - start > max_seconds: return
            last = g; yield g, fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, nargs='+',
                    help='stream URL, or one/more recording segments of ONE camera (processed as one continuous session, '
                         'ordered by the HHMMSS in the file name; overlapping footage is skipped)')
    ap.add_argument('--fps', type=float, default=2.0)
    ap.add_argument('--start', type=float, default=0.0); ap.add_argument('--max-seconds', type=float)
    ap.add_argument('--out'); ap.add_argument('--events'); ap.add_argument('--show-rejects', action='store_true')
    ap.add_argument('--snap-every', type=float, default=0, help='save annotated jpg every N s (to <out>_snaps/)')
    ap.add_argument('--person-model', default=os.path.join(HERE, '..', 'yolo11m.pt'))
    ap.add_argument('--track-crops', help='dir: save a context crop of every confirmed track (for review)')
    ap.add_argument('--evidence-dir', help='where alert evidence images go (default: <events>_evidence/ next to --events)')
    ap.add_argument('--no-evidence', action='store_true')
    ap.add_argument('--scorer', default=os.path.join(HERE, 'models', 'scorer_v1.pkl'),
                    help='scorer pickle; models/scorer_emb_v1.pkl = embedding classifier (29 Nov calibration)')
    ap.add_argument('--scorer2', help='optional 2nd scorer, union (e.g. models/scorer_emb_v1.pkl)')
    ap.add_argument('--bank', default=os.path.join(HERE, 'models', 'exemplar_bank_v3.npz'))
    ap.add_argument('--camera', help='camera name used in evidence file names (default: from --source)')
    a = ap.parse_args()
    det = TabletDetector(bank=a.bank, scorer=a.scorer, scorer2=a.scorer2); trk = TabletTracker(); vw = None; nfr = 0; tsum = 0
    from ultralytics import YOLO
    pdet = YOLO(a.person_model)
    srcs = session_sources(a.source)
    cam = a.camera or re.sub(r'_(\d{6}|part\d+)$', '', os.path.splitext(os.path.basename(srcs[0][1].split('?')[0]))[0]) or 'camera'
    evdir = None if a.no_evidence else (a.evidence_dir or (os.path.splitext(a.events)[0] + '_evidence' if a.events else 'evidence'))
    efh = open(a.events, 'w') if a.events else None
    snapdir = (os.path.splitext(a.out)[0] + '_snaps') if (a.out and a.snap_every) else None
    if snapdir: os.makedirs(snapdir, exist_ok=True)
    nsnap = -1
    for t, fr in session_frames(srcs, a.fps, a.start, a.max_seconds):
        t1 = time.time(); dets = det(fr)
        pr = pdet.predict(fr, imgsz=640, conf=0.3, classes=[0], verbose=False, half=True)[0]
        persons = pr.boxes.xyxy.cpu().numpy().tolist()
        conf = trk.update(dets, t, fr, persons); tsum += time.time() - t1; nfr += 1
        handle_events(trk, fr, conf, t, cam, evdir, efh, dets)
        if a.track_crops:
            os.makedirs(a.track_crops, exist_ok=True)
            for tr in conf:
                if tr.slot and tr.misses == 0 and not getattr(tr, 'saved', False):
                    tr.saved = True; b = [int(v) for v in tr.box]; m = max(b[2] - b[0], b[3] - b[1]) * 2 + 10
                    cx, cy = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2; H, W = fr.shape[:2]
                    X1, Y1, X2, Y2 = max(0, cx - m), max(0, cy - m), min(W, cx + m), min(H, cy + m)
                    cr = fr[Y1:Y2, X1:X2].copy(); cv2.rectangle(cr, (b[0] - X1, b[1] - Y1), (b[2] - X1, b[3] - Y1), (0, 255, 0), 1)
                    cv2.imwrite(f'{a.track_crops}/T{tr.id:03d}_t{int(t)}.png', cr)
        if a.out or snapdir:
            im = draw(fr, conf, t, dets, a.show_rejects)
            if a.out:
                if vw is None: vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (im.shape[1], im.shape[0]))
                vw.write(im)
            if snapdir and int(t // a.snap_every) != nsnap:
                nsnap = int(t // a.snap_every); cv2.imwrite(f'{snapdir}/t{int(t):05d}.jpg', im)
    if vw: vw.release()
    summary = dict(frames=nfr, ms_per_frame=round(1000 * tsum / max(nfr, 1), 1),
                   tablets=[dict(id=tr.id, state=tr.state, box=[round(v) for v in tr.home], hits=tr.hits,
                                 dwell=round(tr.dwell), first=round(tr.first, 1), last=round(tr.last, 1)) for tr in trk.slots()])
    if efh:
        efh.write(json.dumps(dict(event='SUMMARY', **summary)) + '\n'); efh.close()
    print(json.dumps(dict(frames=nfr, ms_per_frame=summary['ms_per_frame'], n_tablets=len(summary['tablets']),
                          states={s: sum(1 for x in summary['tablets'] if x['state'] == s) for s in ('visible', 'occluded', 'missing')})))


if __name__ == '__main__':
    main()
