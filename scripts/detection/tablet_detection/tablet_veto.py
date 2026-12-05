"""Tablet veto for the phone detector (tablet exams): drop a "phone" box that is really an exam tablet.

Used by phone_det_complete.py when PHONE_TABLET_VETO=1. Runs ONLY on frames where the phone model already
fired (a few % of frames), so the extra GPU cost is small.

How: OWLv2 (zero-shot, pretrained) proposes tablet-like objects; each is scored by the Tablet-Detection
scorers (logistic on OWL prompt scores + exemplar-bank similarity, and logistic on the OWL embedding).
A phone box is vetoed when it overlaps (IoU >= VETO_IOU) or lies mostly inside (>= VETO_INSIDE of its area)
a candidate whose tablet probability >= VETO_PROB. Anything that fails to load -> no veto (phone script
behaves exactly as before) and one warning in the log.

Files (MODELS_DIR, default <this dir>/models): exemplar_bank_v3.npz, scorer_v1.pkl,
scorer_emb_v1.pkl. OWLv2 weights: HF id google/owlv2-base-patch16-ensemble (or TABLET_VETO_OWL=<path>).
"""
import logging, math, os, pickle, threading
import numpy as np
import cv2

logger = logging.getLogger(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("TABLET_VETO_MODELS", os.path.join(BASE_DIR, "models"))
OWL_ID = os.environ.get("TABLET_VETO_OWL", "google/owlv2-base-patch16-ensemble")
VETO_PROB = float(os.environ.get("TABLET_VETO_PROB", "0.35"))
VETO_IOU = float(os.environ.get("TABLET_VETO_IOU", "0.3"))
VETO_INSIDE = float(os.environ.get("TABLET_VETO_INSIDE", "0.6"))
# Memory per camera: a spot confirmed as a tablet (prob >= MEM_PROB) keeps vetoing phone boxes on it (IoU >= MEM_IOU)
# for MEM_TTL s. The tablet score of one object flickers frame to frame (e.g. 0.07-0.84 for a tablet cut by the
# frame edge); without memory one low frame pair lets a phone alert through.
MEM_PROB = float(os.environ.get("TABLET_VETO_MEM_PROB", "0.5"))
MEM_IOU = float(os.environ.get("TABLET_VETO_MEM_IOU", "0.5"))
MEM_TTL = float(os.environ.get("TABLET_VETO_MEM_TTL", "600"))
STRONG_PROB = float(os.environ.get("TABLET_VETO_STRONG_PROB", "0.8"))
# 30 Nov: small phone boxes (<= ZOOM_REL x frame width) that pass the full-frame check are re-checked on a zoomed crop
# (ZOOM_CTX x the box, upscaled to ZOOM_OUT px): at 352x288 a desk tablet is only ~10-30 px and OWLv2 misses it.
ZOOM_REL = float(os.environ.get("TABLET_VETO_ZOOM_REL", "0.1"))
ZOOM_CTX = float(os.environ.get("TABLET_VETO_ZOOM_CTX", "3.0"))
ZOOM_OUT = int(os.environ.get("TABLET_VETO_ZOOM_OUT", "768"))
ZOOM_PROB = float(os.environ.get("TABLET_VETO_ZOOM_PROB", "0.5"))
ZOOM_IOU = float(os.environ.get("TABLET_VETO_ZOOM_IOU", "0.3"))
_memory = {}           # camera key -> list of [box, last_confirmed_time]
QUERIES = ['a tablet computer', 'a mobile phone', 'a computer monitor', 'a keyboard', 'a sheet of paper', 'a person']
_lock = threading.Lock()
_last = {}            # OWL candidates of the last frame tablet_boxes() ran on (for phone_like)
_model = None          # None = not loaded yet, False = disabled


def _load():
    global _model
    if _model is not None: return _model
    with _lock:
        if _model is not None: return _model
        try:
            import torch
            from transformers import Owlv2Processor, Owlv2ForObjectDetection
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            # Disk only by default: a ~620 MB hub download would block the detector during an exam.
            local = os.environ.get("TABLET_VETO_ALLOW_DOWNLOAD", "0") != "1"
            proc = Owlv2Processor.from_pretrained(OWL_ID, local_files_only=local)
            net = Owlv2ForObjectDetection.from_pretrained(OWL_ID, local_files_only=local).to(dev).eval()
            if dev == 'cuda': net = net.half()
            tok = proc(text=[QUERIES], return_tensors='pt')
            b = np.load(os.path.join(MODELS_DIR, 'exemplar_bank_v3.npz'))
            e = torch.tensor(b['emb'], device=dev); y = torch.tensor(b['label'], device=dev)
            s1 = pickle.load(open(os.path.join(MODELS_DIR, 'scorer_v1.pkl'), 'rb'))
            s2 = pickle.load(open(os.path.join(MODELS_DIR, 'scorer_emb_v1.pkl'), 'rb'))
            _model = dict(torch=torch, dev=dev, net=net, size=proc.image_processor.size['height'],
                          ids=tok['input_ids'].to(dev), attn=tok['attention_mask'].to(dev),
                          pos=e[y == 1], neg=e[y == 0],
                          c1=np.asarray(s1['coef'], np.float64), i1=float(s1['intercept']),
                          c2=np.asarray(s2['coef'], np.float64), i2=float(s2['intercept']), es=float(s2.get('emb_scale', 1.0)),
                          mean=torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1),
                          std=torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1))
            logger.info(f"[tablet_veto] loaded ({dev}), prob>={VETO_PROB} iou>={VETO_IOU}")
        except Exception as ex:
            logger.warning(f"[tablet_veto] disabled, could not load: {ex}")
            _model = False
    return _model


def tablet_boxes(frame_bgr):
    """Tablet-like boxes [(x1,y1,x2,y2,prob)] in one BGR frame (prob = max of the two tablet scorers)."""
    m = _load()
    if not m: return []
    torch = m['torch']; F = torch.nn.functional
    H, W = frame_bgr.shape[:2]; S = max(H, W)
    with torch.no_grad():
        x = torch.from_numpy(frame_bgr[:, :, ::-1].copy()).to(m['dev']).permute(2, 0, 1)[None].float() / 255.
        pad = torch.full((1, 3, S, S), 0.5, device=m['dev']); pad[:, :, :H, :W] = x
        x = F.interpolate(pad, size=(m['size'], m['size']), mode='bilinear', antialias=True, align_corners=False)
        x = ((x - m['mean']) / m['std']).to(next(m['net'].parameters()).dtype)
        o = m['net'](input_ids=m['ids'], attention_mask=m['attn'], pixel_values=x)
        sc = o.logits[0].float().sigmoid(); bx = o.pred_boxes[0].float()
        xyxy = torch.stack([bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2, bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2], 1) * S
        _last['key'] = (id(frame_bgr), frame_bgr.shape); _last['xyxy'] = xyxy.cpu().numpy(); _last['sc'] = sc.cpu().numpy()
        keep = torch.where(sc[:, 0] >= 0.12)[0]
        if len(keep) == 0: return []
        import torchvision
        keep = keep[torchvision.ops.nms(xyxy[keep], sc[keep, 0], 0.4)]
        emb = F.normalize(o.class_embeds[0][keep].float(), dim=-1)
        sp = (emb @ m['pos'].T).topk(5, dim=1).values.mean(1).cpu().numpy()
        sn = (emb @ m['neg'].T).topk(5, dim=1).values.mean(1).cpu().numpy()
        boxes = xyxy[keep].cpu().numpy(); q = np.clip(sc[keep].cpu().numpy(), 1e-6, 1 - 1e-6); emb = emb.cpu().numpy()
    out = []
    for b, qq, p_, n_, e in zip(boxes, q, sp, sn, emb):
        w0, h0 = max(1., b[2] - b[0]), max(1., b[3] - b[1])
        rel = math.sqrt(w0 * h0 / (W * H)); ar = max(w0, h0) / min(w0, h0); lq = np.log(qq / (1 - qq))
        f = np.array([*lq, p_, n_, p_ - n_, rel * 10, ar, lq[0] - lq[2], lq[0] - lq[4]])
        p1 = 1 / (1 + math.exp(-float(np.clip(f @ m['c1'] + m['i1'], -50, 50))))
        p2 = 1 / (1 + math.exp(-float(np.clip(np.r_[e * m['es'], lq, rel * 10, ar] @ m['c2'] + m['i2'], -50, 50))))
        out.append((max(0., b[0]), max(0., b[1]), min(W, b[2]), min(H, b[3]), max(p1, p2)))
    return out


def _overlap(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1])); I = ix * iy
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1])); ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return I / (aa + ab - I), I / aa            # IoU, fraction of a inside b


def veto(frame_bgr, phone_xyxy, key=None):
    """phone_xyxy: list of [x1,y1,x2,y2]. key: camera id (enables the per-camera tablet memory).
    Returns (keep_mask, info) - keep_mask[i] False = it is a tablet."""
    if not phone_xyxy: return [], []
    import time
    now = time.time(); allt = tablet_boxes(frame_bgr); tabs = [t for t in allt if t[4] >= VETO_PROB]
    mem = None
    if key is not None:
        mem = [m for m in _memory.get(key, []) if now - m[1] <= MEM_TTL]
        for t in allt:
            if t[4] < MEM_PROB: continue
            for m in mem:
                if _overlap(t[:4], m[0])[0] >= MEM_IOU: m[0], m[1] = list(t[:4]), now; break
            else: mem.append([list(t[:4]), now])
        _memory[key] = mem
    keep, info = [], []
    for p in phone_xyxy:
        best = (0., 0., 0.)
        for t in tabs:
            iou, inside = _overlap(p, t)
            if iou > best[0] or inside > best[1]: best = (max(best[0], iou), max(best[1], inside), max(best[2], t[4]))
        is_tab = best[0] >= VETO_IOU or best[1] >= VETO_INSIDE
        # 30 Nov: a very confident tablet that half-covers the box is the same object (box drawn on part of it)
        is_tab = is_tab or any(t[4] >= STRONG_PROB and (lambda o: o[0] >= 0.25 or o[1] >= 0.5)(_overlap(p, t)) for t in tabs)
        # 30 Nov: also when the phone box lies mostly inside a remembered tablet (phone box drawn on part of it)
        by_mem = (not is_tab) and mem is not None and any((lambda o: o[0] >= MEM_IOU or o[1] >= VETO_INSIDE)(_overlap(p, m[0])) for m in mem)
        keep.append(not (is_tab or by_mem))
        info.append(dict(iou=round(best[0], 2), inside=round(best[1], 2), tablet_prob=round(best[2], 2), memory=by_mem))
    return keep, info


# ================= other phone false-positive filters (29 Nov review) =================
# A reviewer checked the 7 phone alerts left after the tablet veto: none was a phone -
# a fixed black patch on a desk (fired for 20 min), a square sun shadow, and a tablet seen edge-on in a hand.
#
# 1) EDGE-ON: a box thinner than EDGE_ASPECT (long side / short side) is an object seen edge-on; a phone is ~2:1
#    even in perspective. Such a box cannot be told apart from a tablet/card/pen edge -> not reported.
# 2) STATIC BACKGROUND: every frame of every camera updates a slow background (time constant BG_TAU s). A phone box
#    whose patch matches that background (part of the scene for minutes: stains, fixed objects, slow sun shadows)
#    is not a phone brought in by someone -> not reported. Needs BG_WARM s of history first, so a phone that is
#    put down raises its alert before it can become background.
EDGE_ASPECT = float(os.environ.get("PHONE_EDGE_ASPECT", "3.2"))
BG_TAU = float(os.environ.get("PHONE_BG_TAU", "600"))
BG_WARM = float(os.environ.get("PHONE_BG_WARM", "300"))
BG_MAD = float(os.environ.get("PHONE_BG_MAD", "10"))       # mean |frame - background| in the box (grey levels)
BG_NCC = float(os.environ.get("PHONE_BG_NCC", "0.7"))
_bg = {}               # camera key -> dict(img=float32 gray, t0, t)


def _gray_small(frame_bgr):
    import cv2
    H, W = frame_bgr.shape[:2]; s = min(1.0, 640.0 / W)
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if s < 1: g = cv2.resize(g, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    return g.astype(np.float32), s


BG_MIN_AGE = float(os.environ.get("PHONE_BG_MIN_AGE", "10"))   # s of camera history before the start frame is a reference
BG_NCC_SHIFT = float(os.environ.get("PHONE_BG_NCC_SHIFT", "0.95"))   # pattern match above which a uniform brightness
                                                                    # shift (dusk, IR/night mode) is ignored
STATIC_TTL = float(os.environ.get("PHONE_STATIC_TTL", "600"))       # a spot confirmed as background stays background
STATIC_IOU = float(os.environ.get("PHONE_STATIC_IOU", "0.5"))       # this long (a passing shadow cannot re-trigger it)
_static = {}           # camera key -> list of [box, last_confirmed_time]


def update_background(key, frame_bgr, now=None):
    """Call for EVERY frame of a camera (cheap: one grey EMA at <=640 px). Also keeps the camera's first frame (img0):
    until the slow background has warmed up, an object unchanged since the camera started is part of the scene."""
    import time
    now = time.time() if now is None else now
    g, _ = _gray_small(frame_bgr); b = _bg.get(key)
    if b is None or b['img'].shape != g.shape or now - b['t'] > 3 * BG_TAU:
        _bg[key] = dict(img=g, img0=g.copy(), t0=now, t=now); return
    a = 1.0 - math.exp(-max(0.0, now - b['t']) / BG_TAU)
    b['img'] += a * (g - b['img']); b['t'] = now


def _match(p, q):
    mad = float(np.abs(p - q).mean())
    d = p - q; madc = float(np.abs(d - d.mean()).mean())          # brightness-offset corrected
    pc, qc = p - p.mean(), q - q.mean(); ncc = float((pc * qc).sum() / (np.linalg.norm(pc) * np.linalg.norm(qc) + 1e-6))
    ok = ncc >= BG_NCC and (mad <= BG_MAD or (ncc >= BG_NCC_SHIFT and madc <= BG_MAD))
    return ok, dict(mad=round(mad, 1), madc=round(madc, 1), ncc=round(ncc, 2))


def is_background(key, frame_bgr, box, now=None):
    import time
    now = time.time() if now is None else now
    b = _bg.get(key)
    if b is None: return False, None
    age = now - b['t0']
    mem = [m for m in _static.get(key, []) if now - m[1] <= STATIC_TTL]; _static[key] = mem
    if age < BG_MIN_AGE: return False, None
    g, s = _gray_small(frame_bgr)
    if g.shape != b['img'].shape: return False, None
    x1, y1, x2, y2 = [v * s for v in box]; w, h = x2 - x1, y2 - y1
    X1, Y1 = int(max(0, x1 - 0.5 * w)), int(max(0, y1 - 0.5 * h)); X2, Y2 = int(min(g.shape[1], x2 + 0.5 * w + 1)), int(min(g.shape[0], y2 + 0.5 * h + 1))
    if X2 - X1 < 3 or Y2 - Y1 < 3: return False, None
    ref = 'bg' if age >= BG_WARM else 'start'
    ok, info = _match(g[Y1:Y2, X1:X2], (b['img'] if ref == 'bg' else b['img0'])[Y1:Y2, X1:X2]); info['ref'] = ref
    if ok:
        for m in mem:
            if _overlap(box, m[0])[0] >= STATIC_IOU: m[0], m[1] = list(box), now; break
        else: mem.append([list(box), now])
        return True, info
    if any(_overlap(box, m[0])[0] >= STATIC_IOU for m in mem):
        info['ref'] = 'static spot memory'; return True, info
    return False, info


def zoom_veto(frame_bgr, box):
    """Re-check one small phone box on a zoomed crop. Returns (is_tablet, info)."""
    import cv2
    H, W = frame_bgr.shape[:2]
    if max(box[2] - box[0], box[3] - box[1]) > ZOOM_REL * W: return False, None
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2; s = max(48.0, max(box[2] - box[0], box[3] - box[1]) * ZOOM_CTX)
    x1, y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)); x2, y2 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0: return False, None
    f = ZOOM_OUT / max(crop.shape[:2]); crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    q = ((box[0] - x1) * f, (box[1] - y1) * f, (box[2] - x1) * f, (box[3] - y1) * f)
    best = (0., 0.)
    for t in tablet_boxes(crop):
        iou = _overlap(q, t)[0]
        if t[4] >= ZOOM_PROB and iou > best[0]: best = (iou, t[4])
    return best[0] >= ZOOM_IOU, dict(zoom_iou=round(best[0], 2), zoom_prob=round(best[1], 2))


BORDER_PX = float(os.environ.get("PHONE_BORDER_PX", "3"))


def at_border(box, frame_shape):
    """box touches the frame border: a half-visible object (on 29 Nov these were tablets cut off by the frame edge,
    which the tablet check cannot recognise from a fragment)"""
    H, W = frame_shape[:2]
    return box[0] <= BORDER_PX or box[1] <= BORDER_PX or box[2] >= W - BORDER_PX or box[3] >= H - BORDER_PX


def edge_on(box):
    w, h = max(1e-6, box[2] - box[0]), max(1e-6, box[3] - box[1])
    return max(w, h) / min(w, h) > EDGE_ASPECT


# ================= desk tablets known to the tablet system (30 Nov) =================
# When the phone script runs next to the Tablet-Detection system, the tablet system already knows every desk tablet
# (tablet_audit.py <cam>_registry.json: desk id + box). A phone box lying on a known desk tablet (>= DESK_INSIDE of the
# phone box inside the desk box padded by DESK_PAD) is that tablet, e.g. its dark screen half covered by a paper or a hand,
# where the tablet check above cannot see the whole tablet. A registry is used only after its registration window ended.
# TABLET_DESK_REGISTRY = one or more dirs (comma separated) holding *_registry.json (tablet_audit --out .../cameras).
# Pipeline (Tablet-Integration, Dec 2026): the `tablet` detection writes <results>/tablet_detection/registry/ while the
# exam runs, so that directory is the default and the registries are re-read every REGISTRY_RELOAD_S (they appear
# reg_min minutes after the exam starts). TABLET_DESK_REGISTRY="" keeps the default; "none" turns the registry off.
REGISTRY_DIR = os.path.join(os.path.dirname(BASE_DIR), "results", "tablet_detection", "registry")
_dirs_env = os.environ.get("TABLET_DESK_REGISTRY", "").strip()
DESK_DIRS = ([] if _dirs_env.lower() == "none" else
             [d for d in _dirs_env.split(",") if d.strip()] or [REGISTRY_DIR])
REGISTRY_RELOAD_S = float(os.environ.get("TABLET_REGISTRY_RELOAD_S", "30"))
_loaded_at = {"desk": 0.0, "seat": 0.0}


def _reg_key_t0(r):
    """(camera key, registration end as seconds of the day, registration end as epoch or None) of one registry file.
    Pipeline registries carry 'key' (= the phone script's "<device>_<camera no>") and 'ready_at' (epoch); the
    research tool's files only 'camera' (<tc>_..._<ch>) and 'window' [start, end] as HH:MM:SS."""
    cam = r['camera']
    key = r.get('key') or f"{cam.split('_')[0]}_{cam.rsplit('_', 1)[1]}"
    h, m, s = map(int, r['window'][1].split(':'))
    return key, h * 3600 + m * 60 + s, r.get('ready_at')


def _is_ready(t0, ready_at, now):
    """True once the camera's registration window is over."""
    import time, datetime
    now = time.time() if now is None else now
    if ready_at:
        return now >= float(ready_at)
    lt = datetime.datetime.fromtimestamp(now)
    return lt.hour * 3600 + lt.minute * 60 + lt.second >= t0
DESK_INSIDE = float(os.environ.get("TABLET_DESK_INSIDE", "0.6"))
DESK_PAD = float(os.environ.get("TABLET_DESK_PAD", "0.15"))
_desk = None           # camera key -> list of (valid_from_seconds_of_day, desk, box)


def _desk_load():
    global _desk
    import time
    if _desk is not None and time.time() - _loaded_at["desk"] < REGISTRY_RELOAD_S: return _desk
    import glob, json
    desk = {}
    for d in DESK_DIRS:
        for f in glob.glob(os.path.join(d.strip(), '*_registry.json')):
            try:
                r = json.load(open(f)); key, t0, ready_at = _reg_key_t0(r)
                desk.setdefault(key, []).extend((t0, ready_at, t['desk'], t['box']) for t in r['tablets'])
            except Exception as ex:
                logger.warning(f"[tablet_veto] bad desk registry {f}: {ex}")
    if DESK_DIRS and _desk is None: logger.info(f"[tablet_veto] desk registry: {sum(len(v) for v in desk.values())} desk tablets, {len(desk)} cameras")
    _desk = desk; _loaded_at["desk"] = time.time()
    return _desk


def known_desk_tablet(key, box, now=None):
    """Desk id of a known desk tablet the phone box lies on, else None."""
    if not DESK_DIRS or key is None: return None
    import time, datetime
    now = time.time() if now is None else now
    for t0, ready_at, desk, b in _desk_load().get(key, []):
        if not _is_ready(t0, ready_at, now): continue
        w, h = b[2] - b[0], b[3] - b[1]
        pb = (b[0] - DESK_PAD * w, b[1] - DESK_PAD * h, b[2] + DESK_PAD * w, b[3] + DESK_PAD * h)
        if _overlap(box, pb)[1] >= DESK_INSIDE: return desk
    return None


# ================= phone-like rescue (30 Nov) =================
# At CCTV resolution the tablet scorers also call a REAL phone in a hand a tablet (SSC 30 Nov: a man using a phone,
# tablet prob 0.94-1.0). OWLv2's own text queries still tell them apart fairly well: on the OWL candidate covering the
# box, real phones score 'a mobile phone' >> 'a tablet computer' (median ratio 5.1), exam tablets do not (median 0.5).
# A box the tablet rules would drop is KEPT as a phone when ratio >= RESCUE_RATIO and the phone score >= RESCUE_Q.
# OFF by default (30 Nov full replay): at ratio 3.0 it brought back 8 tablet-exam alerts (5 of them the registered desk
# tablet D07 at 42757 LAB-1-CAM07, held upright) and gained no new real-phone event on SSC (only a 2nd alert for the
# C103 phone that is already caught). The ratio is still logged in the drop reason. Set PHONE_RESCUE_RATIO to enable.
RESCUE_RATIO = float(os.environ.get("PHONE_RESCUE_RATIO", "inf"))
RESCUE_Q = float(os.environ.get("PHONE_RESCUE_Q", "0.03"))


def phone_like(frame_bgr, box):
    """(q_phone, q_tablet, ratio) of the OWL candidate that best covers the box; None if no candidate covers it."""
    if _last.get('key') != (id(frame_bgr), frame_bgr.shape):
        tablet_boxes(frame_bgr)
    if 'xyxy' not in _last or _last.get('key') != (id(frame_bgr), frame_bgr.shape): return None
    best = None
    for b, s in zip(_last['xyxy'], _last['sc']):
        iou, ins = _overlap(box, b)
        if (iou >= 0.3 or ins >= 0.6) and (best is None or iou > best[0]): best = (iou, s)
    if best is None: return None
    qp, qt = float(best[1][1]), float(best[1][0])
    return qp, qt, qp / (qt + 1e-6)


# ================= seat logic (1 Dec 2026, v4) =================
# Why: at exam-camera resolution a phone and a tablet are both a dark rectangle of ~10-25 px. Tested on 658 labelled
# real objects (client-accepted phones, SSC phone, 29 Nov exam tablets, staged videos): appearance alone separates them
# no better than chance on footage it was not trained on (AUC 0.50-0.63), and the old tablet check + its memory dropped
# 59 % of real phones. What IS reliable in a tablet exam is its structure: every candidate has ONE tablet, registered at
# the start of the exam at his desk (tablet_audit.py), all tablets are the same model (same size at the same image row).
#   * camera without a registry (no tablet exam)          -> no tablet logic at all (production behaviour)
#   * object clearly smaller than a tablet at that row    -> PHONE
#   * object on a registered tablet's spot                -> TABLET (that desk's tablet)
#   * object near a seat whose tablet IS still on its spot -> PHONE (a second device: the seat's tablet is on the desk)
#   * object near a seat whose tablet has left its spot    -> TABLET (the seat's tablet, held / moved)
#   * object away from every seat (staff, spares)          -> appearance check (no memory)
SEAT_SMALL = float(os.environ.get("TABLET_SEAT_SMALL", "0.4"))      # size ratio below which it cannot be a tablet
                                                                    # (0.5 let half-covered tablets through on 29 Nov)
SEAT_TABLET_SIZED = float(os.environ.get("TABLET_SEAT_TABLET_SIZED", "0.8"))  # a second object this big near a seat whose
                                                                    # tablet is on its desk is another tablet (staff/spare)
SEAT_IN_NCC = float(os.environ.get("TABLET_SEAT_IN_NCC", "0.6"))    # presence also needs the tablet area itself to match ...
SEAT_BRIGHT = float(os.environ.get("TABLET_SEAT_BRIGHT", "2.0"))    # ... and its brightness within 1/x .. x (a bare desk
                                                                    # matches the padded template but not these)
SEAT_RADIUS = float(os.environ.get("TABLET_SEAT_RADIUS", "2.5"))    # 'near a seat' = within this many tablet long sides
SEAT_ON_IOU = float(os.environ.get("TABLET_SEAT_ON_IOU", "0.3"))    # on the registered spot
SEAT_PRESENT_NCC = float(os.environ.get("TABLET_SEAT_PRESENT_NCC", "0.6"))   # registered tablet still on its spot
_seat = None           # camera key -> dict(t0, desks=[(desk, box, tmpl)], scale=(a, b))


def _patch(gray, box, size=24, pad=0.25):
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1; H, W = gray.shape
    X1, Y1 = int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h)); X2, Y2 = int(min(W, x2 + pad * w)), int(min(H, y2 + pad * h))
    if X2 - X1 < 4 or Y2 - Y1 < 4: return None
    v = cv2.resize(gray[Y1:Y2, X1:X2], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32); v -= v.mean()
    n = np.linalg.norm(v); return v / n if n > 1e-3 else None


def _fit_scale(boxes):
    """expected tablet size (sqrt area) at image row y: robust linear fit over the registered tablets of one camera"""
    y = np.array([(b[1] + b[3]) / 2 for b in boxes]); s = np.array([math.sqrt(max(1, (b[2] - b[0]) * (b[3] - b[1]))) for b in boxes])
    if len(s) < 4 or np.ptp(y) < 20: return 0.0, float(np.median(s))
    a, b = np.polyfit(y, s, 1); r = s - (a * y + b); k = np.abs(r) <= 2.5 * np.median(np.abs(r)) + 1e-6
    a, b = np.polyfit(y[k], s[k], 1)
    return (0.0, float(np.median(s))) if a < 0 else (float(a), float(b))


def _seat_load():
    global _seat
    import time
    if _seat is not None and time.time() - _loaded_at["seat"] < REGISTRY_RELOAD_S: return _seat
    import glob, json
    seat = {}
    for d in DESK_DIRS:
        for f in glob.glob(os.path.join(d.strip(), '*_registry.json')):
            try:
                r = json.load(open(f)); key, t0, ready_at = _reg_key_t0(r)
                if not r['tablets']:        # a camera of a tablet exam with no desk tablet in view: still a tablet exam
                    seat[key] = dict(t0=t0, ready_at=ready_at, desks=[], scale=None); continue
                desks = [(t['desk'], t['box'], None if t.get('tmpl') is None else np.array(t['tmpl'], np.float32),
                          None if t.get('tmpl_in') is None else np.array(t['tmpl_in'], np.float32), t.get('mean_in')) for t in r['tablets']]
                seat[key] = dict(t0=t0, ready_at=ready_at, desks=desks, scale=_fit_scale([t['box'] for t in r['tablets']]))
            except Exception as ex:
                logger.warning(f"[tablet_veto] bad registry {f}: {ex}")
    _seat = seat; _loaded_at["seat"] = time.time()
    return _seat


def has_registry(key, now=None):
    """True when this camera has registered exam tablets (= a tablet exam) and its registration window is over"""
    if not DESK_DIRS or key is None: return False
    s = _seat_load().get(key)
    if not s: return False
    return _is_ready(s['t0'], s.get('ready_at'), now)


def seat_decision(key, frame_bgr, box, gray=None):
    """('phone' | 'tablet' | None, reason).  None = not decided by the seats (away from every seat)."""
    s = _seat_load().get(key)
    if not s: return None, 'no registry'
    if not s['desks']: return None, 'no desk tablet registered on this camera'
    a, b0 = s['scale']; exp = max(3.0, a * (box[1] + box[3]) / 2 + b0)
    ratio = math.sqrt(max(1.0, (box[2] - box[0]) * (box[3] - box[1]))) / exp
    if ratio < SEAT_SMALL: return 'phone', f'smaller than a tablet (size {ratio:.2f} of a tablet here)'
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2; best = None
    for desk, rb, tm, tmi, mi in s['desks']:
        iou, inside = _overlap(box, rb)
        if iou >= SEAT_ON_IOU or inside >= DESK_INSIDE: return 'tablet', f'on the registered spot of {desk}'
        L = max(rb[2] - rb[0], rb[3] - rb[1]); d = math.hypot(cx - (rb[0] + rb[2]) / 2, cy - (rb[1] + rb[3]) / 2) / max(1.0, L)
        if d <= SEAT_RADIUS and (best is None or d < best[0]): best = (d, desk, rb, tm, tmi, mi)
    if best is None: return None, 'away from every seat'
    d, desk, rb, tm, tmi, mi = best
    if tm is None: return None, f'near {desk} (no template)'
    if gray is None: gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    p = _patch(gray, rb); ncc = float((p * tm).sum()) if p is not None else 0.0
    present = ncc >= SEAT_PRESENT_NCC
    if present and tmi is not None:                       # the tablet itself, not the desk around it
        pi = _patch(gray, rb, size=12, pad=0.0); x1, y1, x2, y2 = [int(round(v)) for v in rb]; a = gray[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        nin = float((pi * tmi).sum()) if pi is not None else 0.0; br = (max(1.0, float(a.mean())) / max(1.0, mi or 1.0)) if a.size else 0.0
        present = nin >= SEAT_IN_NCC and 1 / SEAT_BRIGHT <= br <= SEAT_BRIGHT
        ncc_txt = f'match {ncc:.2f}/{nin:.2f}, brightness x{br:.2f}'
    else: ncc_txt = f'match {ncc:.2f}'
    if not present: return 'tablet', f'near {desk}, whose tablet has left its desk ({ncc_txt})'
    if ratio >= SEAT_TABLET_SIZED: return 'tablet', f'tablet-sized ({ratio:.2f}) next to {desk}, whose own tablet is on its desk: another tablet'
    return 'phone', f'near {desk}, whose tablet is still on its desk ({ncc_txt}); size {ratio:.2f} of a tablet'


def registry_state(key, now=None):
    """'ready' (tablet exam, registration over) | 'pending' (tablet exam, still registering) | None (no tablet exam)"""
    if not DESK_DIRS or key is None: return None
    s = _seat_load().get(key)
    if not s: return None
    return 'ready' if _is_ready(s['t0'], s.get('ready_at'), now) else 'pending'


def freeze_reference(key):
    """At the end of registration: the scene as it was then (desks, registered tablets, fixtures) is the reference."""
    b = _bg.get(key)
    if b is not None and 'ref' not in b: b['ref'] = b['img'].copy()


def is_fixture(key, frame_bgr, box):
    """True when the box looks as it did at the end of registration: something already on the desk then (a registered
    tablet, a stain, a fixed object) - not something brought in or put down later. Unlike is_background it never
    absorbs a phone that lies still for minutes."""
    b = _bg.get(key)
    if b is None or 'ref' not in b: return False, None
    g, s = _gray_small(frame_bgr)
    if g.shape != b['ref'].shape: return False, None
    x1, y1, x2, y2 = [v * s for v in box]; w, h = x2 - x1, y2 - y1
    X1, Y1 = int(max(0, x1 - 0.5 * w)), int(max(0, y1 - 0.5 * h)); X2, Y2 = int(min(g.shape[1], x2 + 0.5 * w + 1)), int(min(g.shape[0], y2 + 0.5 * h + 1))
    if X2 - X1 < 3 or Y2 - Y1 < 3: return False, None
    ok, info = _match(g[Y1:Y2, X1:X2], b['ref'][Y1:Y2, X1:X2]); info['ref'] = 'registration end'
    return ok, info
