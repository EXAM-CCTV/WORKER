"""
Phone detection for TABLET exams (script code `phone_tablet`, Tablet-Integration, Dec 2026).

The same phone model, threshold, cooldown and annotation as phone_det_complete.py (script `phone`, which is left
unchanged and is still what exams without tablets should run), plus the tablet logic from
/root/Proximity-script/Tablet-Detection/phone_integration (v4 "seat logic", 1 Dec 2026):
  * the `tablet` detection registers each desk's exam tablet at the start of the exam and writes
    results/tablet_detection/registry/<device>_<camera no>_registry.json;
  * a phone box on a registered tablet's spot, or near a seat whose tablet has left its desk, is that tablet -> dropped;
  * a phone box near a seat whose tablet is still on its desk, or clearly smaller than a tablet -> kept (a real phone);
  * a camera without a registry (no tablet exam, or `tablet` not assigned) -> every phone box is kept, exactly `phone`.
Alerts are saved and reported as phone detections (results/phone_detection, filename prefix "phone"), so they appear
on every page as Phone Detection. Choose `phone` or `phone_tablet` per exam in the assignment.

Settings: PHONE_TABLET_VETO (default 1 here), PHONE_TABLET_LOGIC (seat | legacy), TABLET_DESK_REGISTRY (registry dirs,
default the pipeline's; "none" = off), TABLET_VETO_* (see tablet_detection/tablet_veto.py).
"""
import cv2
import time
import os
_DET_GPU_ID = int(os.environ["WORKER_INDEX"]) if os.environ.get("WORKER_INDEX", "").strip().isdigit() else int("".join(c for c in os.environ.get("WORKER_ID", "main").split("-")[-1] if c.isdigit()) or "0")
try:                                         # Fleet servers: their server number (same rule as db_client, 28 Oct 2026)
    from utils.db_client import _get_gpu_id as _fleet_gpu_id
    _DET_GPU_ID = _fleet_gpu_id()
except Exception:
    pass
import logging
import threading
import torch
import torchvision.transforms as transforms
import sys
import numpy as np
from torchvision import models
from ultralytics import YOLO
from PIL import Image
from datetime import datetime

# ================= LOGGING =================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ================= CONFIG ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Dedicated fine-tuned phone model (YOLO26m, single class 0 = "mobile", trained at 960).
# It is NOT the shared COCO yolov10m, so phone always runs its own inference.
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_mobile_model.pt")
MODEL_IMGSZ = 960
PHONE_CLASS_NAMES = {"mobile"}
SAVE_FOLDER = os.path.join(BASE_DIR, "results/phone_detection")

# CAMERA CLASSIFICATION: Inside Lab, Inside Server Room
# This detection runs on cameras classified as:
# - Computer Lab / Inside Lab / Exam Lab / Inside Classroom
# - Server Room / Inside Server Room

COOLDOWN_TIME = int(os.environ.get("COOLDOWN_TIME", 90))        # Seconds between saves (1.5 min — per detection frequency spec)
CONF_THRESHOLD = 0.78     # Confidence for phone detection (raised from 0.25 on 2026-10-01).
# 12 Oct 2026: with the RF-DETR phone model (UNIFIED_PHONE_BACKEND=rfdetr) its own scale applies:
# 0.5 found 31/40 operator-accepted phones with 2/40 false on no-phone frames (old YOLO @0.78: 1/40);
# 13 Oct: new phone model (mobile_best.pth), threshold set to 0.6.
if os.environ.get("UNIFIED_PHONE_BACKEND", "").strip().lower() == "rfdetr":
    CONF_THRESHOLD = float(os.environ.get("PHONE_RFDETR_CONF", "0.6"))
                          # Keep in step with the 'mobile' backend conf in detection_models.py: the
                          # model drops boxes below ITS conf first, so both must carry the same value.

os.makedirs(SAVE_FOLDER, exist_ok=True)

# tablet_veto lives in tablet_detection/ (with its exemplar bank and scorers)
_TABLET_PKG = os.path.join(BASE_DIR, "tablet_detection")
if _TABLET_PKG not in sys.path:
    sys.path.insert(0, _TABLET_PKG)

# ================= TABLET VETO (tablet exams) =================
# 29 Nov 2026: on tablet-exam footage ~7 in 10 phone boxes were exam tablets (in hand / on desk / upright
# beside the monitor). PHONE_TABLET_VETO=1 drops a phone box that sits on a tablet found by tablet_veto.py
# (OWLv2 + Tablet-Detection scorers). Runs only on frames where the phone model fired. Default ON in this module.
PHONE_TABLET_VETO = os.environ.get("PHONE_TABLET_VETO", "1").strip().lower() in ("1", "true", "yes", "on")
veto_stats = {"frames_checked": 0, "boxes_in": 0, "boxes_vetoed": 0}
if PHONE_TABLET_VETO:
    # Load OWLv2 + tablet scorers now (one-time, a few s), not on the first phone hit inside the detector loop.
    try:
        import tablet_veto as _tv
        logger.info(f"[phone] PHONE_TABLET_VETO on; tablet check {'ready' if _tv._load() else 'NOT available (tablet veto off, other filters on)'}")
    except Exception as _e:
        logger.warning(f"[phone] tablet_veto import failed: {_e}")


PHONE_TABLET_LOGIC = os.environ.get("PHONE_TABLET_LOGIC", "seat").strip().lower()   # 'seat' (v4, 1 Dec) | 'legacy'


def _apply_tablet_veto(frame, phone_boxes, key=None, now=None):
    if PHONE_TABLET_LOGIC != 'legacy':
        return _apply_seat_logic(frame, phone_boxes, key=key, now=now)
    return _apply_tablet_veto_legacy(frame, phone_boxes, key=key, now=now)


def _apply_seat_logic(frame, phone_boxes, key=None, now=None):
    """1 Dec 2026 (v4): phone vs tablet decided by the exam's structure, not by looks (see tablet_veto.seat_decision).
    Cameras without a tablet registry (no tablet exam): every phone box is kept - exactly the production behaviour.
    Registry cameras: edge-on slivers / frame-border boxes / static background are dropped as before; then
      seat decision 'phone' -> kept, 'tablet' -> dropped; away from every seat -> appearance check (no memory)."""
    if not PHONE_TABLET_VETO:
        return phone_boxes
    try:
        import tablet_veto
        state = tablet_veto.registry_state(key, now)
        if state is None:                               # not a tablet exam: production behaviour
            return phone_boxes
        tablet_veto.update_background(key, frame, now)
        if state == 'ready': tablet_veto.freeze_reference(key)
        if not phone_boxes:
            return phone_boxes
        xy = [[float(v) for v in b.xyxy[0]] for b in phone_boxes]; gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keep = [True] * len(xy); why = [None] * len(xy); undecided = []
        for i, bx in enumerate(xy):
            if tablet_veto.edge_on(bx): keep[i], why[i] = False, 'edge-on sliver'; continue
            if tablet_veto.at_border(bx, frame.shape): keep[i], why[i] = False, 'frame border (half-visible object)'; continue
            if state == 'pending':                      # tablet exam, registry not ready yet: appearance + background
                bg, info = tablet_veto.is_background(key, frame, bx, now)
                if bg: keep[i], why[i] = False, f'static background {info}'
                else: undecided.append(i)
                continue
            fx, info = tablet_veto.is_fixture(key, frame, bx)
            if fx: keep[i], why[i] = False, f'static background {info}'; continue
            dec, reason = tablet_veto.seat_decision(key, frame, bx, gray)
            if dec == 'tablet': keep[i], why[i] = False, f'exam tablet (seat: {reason})'
            elif dec == 'phone': logger.info(f"[phone] seat-kept conf={float(phone_boxes[i].conf[0]):.2f}: {reason}")
            else:                                       # away from every seat: also the slow background (fixed objects
                bg, info = tablet_veto.is_background(key, frame, bx, now)   # survive night-mode / light changes there)
                if bg: keep[i], why[i] = False, f'static background {info}'
                else: undecided.append(i)
        if undecided:                                   # away from every seat: appearance only, no per-camera memory
            k2, info = tablet_veto.veto(frame, [xy[i] for i in undecided], key=None)
            for i, k, inf in zip(undecided, k2, info):
                if not k: keep[i], why[i] = False, f'exam tablet {inf}'
                else:
                    zt, zinf = tablet_veto.zoom_veto(frame, xy[i])
                    if zt: keep[i], why[i] = False, f'exam tablet {zinf}'
    except Exception as e:
        logger.warning(f"Phone false-positive filter failed, keeping phone boxes: {e}")
        return phone_boxes
    veto_stats["frames_checked"] += 1; veto_stats["boxes_in"] += len(phone_boxes)
    veto_stats["boxes_vetoed"] += sum(1 for k in keep if not k)
    for b, k, w in zip(phone_boxes, keep, why):
        if not k:
            cat = 'seat_tablet' if 'seat:' in w else w.split(' ')[0] + ('_' + w.split(' ')[1] if w.startswith(('static', 'exam', 'edge', 'frame')) else '')
            veto_stats[cat] = veto_stats.get(cat, 0) + 1
            logger.info(f"[phone] box conf={float(b.conf[0]):.2f} dropped: {w}")
    return [b for b, k in zip(phone_boxes, keep) if k]


def _apply_tablet_veto_legacy(frame, phone_boxes, key=None, now=None):
    """Return the phone boxes that are NOT false positives (all of them if the filter is off or fails).
    Drops: exam tablets (tablet_veto.veto), edge-on slivers, boxes cut by the frame border, and static background.
    Must be called for EVERY frame (also without phone boxes): it keeps the per-camera background up to date."""
    if not PHONE_TABLET_VETO:
        return phone_boxes
    try:
        import tablet_veto
        if key is not None:
            tablet_veto.update_background(key, frame, now)
        if not phone_boxes:
            return phone_boxes
        xy = [[float(v) for v in b.xyxy[0]] for b in phone_boxes]
        keep = [True] * len(xy); why = [None] * len(xy)
        for i, bx in enumerate(xy):
            if tablet_veto.edge_on(bx): keep[i], why[i] = False, 'edge-on sliver'
            elif tablet_veto.at_border(bx, frame.shape): keep[i], why[i] = False, 'frame border (half-visible object)'
            elif key is not None:
                bg, info = tablet_veto.is_background(key, frame, bx, now)
                if bg: keep[i], why[i] = False, f'static background {info}'
                else:
                    desk = tablet_veto.known_desk_tablet(key, bx, now)
                    if desk: keep[i], why[i] = False, f'exam tablet {{"known desk tablet": "{desk}"}}'
        rest = [i for i in range(len(xy)) if keep[i]]
        if rest:
            k2, info = tablet_veto.veto(frame, [xy[i] for i in rest], key=key)
            for i, k, inf in zip(rest, k2, info):
                if not k: keep[i], why[i] = False, f'exam tablet {inf}'
            # 30 Nov: small boxes the full-frame check could not resolve -> tablet check on a zoomed crop
            for i in rest:
                if keep[i]:
                    zt, zinf = tablet_veto.zoom_veto(frame, xy[i])
                    if zt: keep[i], why[i] = False, f'exam tablet {zinf}'
        # 30 Nov: phone-like rescue - OWL itself says 'phone' clearly more than 'tablet' -> keep it as a phone
        for i in range(len(xy)):
            if not keep[i] and why[i] and why[i].startswith('exam tablet'):
                pl = tablet_veto.phone_like(frame, xy[i])
                if pl is not None:
                    why[i] = why[i] + f' phone_q={pl[0]:.3f} ratio={pl[2]:.2f}'
                    if pl[2] >= tablet_veto.RESCUE_RATIO and pl[0] >= tablet_veto.RESCUE_Q:
                        keep[i], why[i] = True, None
                        logger.info(f"[phone] rescued box conf={float(phone_boxes[i].conf[0]):.2f}: phone-like (phone_q={pl[0]:.3f}, ratio={pl[2]:.2f})")
    except Exception as e:
        logger.warning(f"Phone false-positive filter failed, keeping phone boxes: {e}")
        return phone_boxes
    veto_stats["frames_checked"] += 1; veto_stats["boxes_in"] += len(phone_boxes)
    veto_stats["boxes_vetoed"] += sum(1 for k in keep if not k)
    for b, k, w in zip(phone_boxes, keep, why):
        if not k:
            veto_stats[w.split(' ')[0] + ('_' + w.split(' ')[1] if w.startswith(('static', 'exam', 'edge', 'frame')) else '')] = \
                veto_stats.get(w.split(' ')[0] + ('_' + w.split(' ')[1] if w.startswith(('static', 'exam', 'edge', 'frame')) else ''), 0) + 1
            logger.info(f"[phone] box conf={float(b.conf[0]):.2f} dropped: {w}")
    return [b for b, k in zip(phone_boxes, keep) if k]

# ================= PLACES365 =================
_places_model = None
_places_classes = []

def load_places365():
    global _places_model, _places_classes
    if _places_model is False:
        return None, []
    if _places_model is not None:
        return _places_model, _places_classes

    logger.info("Loading Places365 model...")
    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, 365)

    # Disk only: a runtime download blocks the whole detector (places2.csail.mit.edu is ~7 KB/s from here).
    cat_path = os.path.join(BASE_DIR, "categories_places365.txt")
    weights = os.environ.get("PLACES365_WEIGHTS", "/app/models/resnet18_places365.pth.tar")
    if not (os.path.exists(weights) and os.path.exists(cat_path)):
        logger.warning(f"Places365 disabled (missing {weights if not os.path.exists(weights) else cat_path})")
        _places_model = False
        return None, []

    try:
        checkpoint = torch.load(weights, map_location=torch.device("cpu"), weights_only=False)
        state_dict = {k.replace("module.", ""): v for k, v in checkpoint["state_dict"].items()}
        model.load_state_dict(state_dict)
        model.eval()
        _places_model = model
        
        # Load categories
        cat_path = os.path.join(BASE_DIR, "categories_places365.txt")
        if os.path.exists(cat_path):
            with open(cat_path) as f:
                _places_classes = [line.strip().split(" ")[0][3:] for line in f]
        
        logger.info("Places365 model loaded successfully")
    except Exception as e:
        logger.warning(f"Places365 load failed: {e}")
        _places_model = False
    
    return _places_model, _places_classes

transform_places = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def classify_scene(frame):
    model, classes = load_places365()
    if model is None or not classes:
        return ["scene_disabled"]

    try:
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tensor = transform_places(img).unsqueeze(0).to(next(model.parameters()).device)

        with torch.no_grad():
            out = model(tensor)
            topk = torch.topk(out, 3)
            return [classes[i] for i in topk.indices[0]]
    except Exception as e:
        logger.error(f"Scene classification error: {e}")
        return ["error"]

# ================= YOLO ====================
yolo_model = None
_model_lock = threading.Lock()

def get_yolo_model():
    """Return the phone model instance (loaded once per process)."""
    global yolo_model
    if yolo_model is None:
        with _model_lock:
            if yolo_model is None:
                logger.info(f"Loading YOLO model from {MODEL_PATH}...")
                yolo_model = YOLO(MODEL_PATH)
                if torch.cuda.is_available():
                    yolo_model.to('cuda')
                    logger.info("YOLO model moved to CUDA")
    return yolo_model

# ================= STATE ===================
last_save_times = {}
_state_lock = threading.Lock()

# =====================================================
# CORE DETECTION LOGIC
# =====================================================
def detect_phone_in_frame(frame, device_id="unknown", camera_no="unknown", script_name="phone"):
    """Standalone detection for a single frame."""
    model = get_yolo_model()
    results = model(frame, conf=CONF_THRESHOLD, imgsz=MODEL_IMGSZ, verbose=False)[0]

    names = results.names
    phone_boxes = [
        box for box in results.boxes
        if names[int(box.cls[0])] in PHONE_CLASS_NAMES and box.conf[0] >= CONF_THRESHOLD
    ]

    phone_boxes = _apply_tablet_veto(frame, phone_boxes, key=f"{device_id}_{camera_no}")
    phone_count = len(phone_boxes)
    phone_detected = phone_count > 0

    for box in phone_boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"Phone {conf:.2f}", (x1, max(y1 - 8, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # Only run expensive CPU scene classification when a phone is actually detected
    scene_labels = classify_scene(frame) if phone_detected else ["--"]

    # Status overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (480, 110), (0, 0, 0), -1)
    cv2.addWeighted(frame, 0.7, overlay, 0.3, 0, frame)
    status_color = (0, 0, 255) if phone_detected else (0, 255, 0)
    status_text = f"PHONE DETECTED! ({phone_count})" if phone_detected else "All Clear"
    cv2.putText(frame, status_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    cv2.putText(frame, f"Scene: {', '.join(scene_labels[:2])}", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, f"{device_id} - Cam {camera_no}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    key = f"{device_id}_{camera_no}"
    now = time.time()

    with _state_lock:
        time_elapsed = now - last_save_times.get(key, 0)
        if phone_detected and time_elapsed >= COOLDOWN_TIME:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            import uuid
            uid = str(uuid.uuid4())
            fname = f"{script_name}_{device_id}_{camera_no}_gpu{_DET_GPU_ID}_{ts}_{uid}.jpg"
            filename = os.path.join(SAVE_FOLDER, fname)
            cv2.imwrite(filename, frame)
            last_save_times[key] = now
            logger.warning(f"[{device_id}-{camera_no}] 🚨 Phone detected: {filename}")

    return frame, phone_detected, phone_count

def run_phone_model(frames):
    """Batched inference with the phone model. Used by the unified detector, whose
    shared yolov10m results have no "mobile" class and can't be reused here."""
    return get_yolo_model()(frames, conf=CONF_THRESHOLD, imgsz=MODEL_IMGSZ, verbose=False)


def detect_phone_batch(items, results=None):
    """Run true batch inference. `results` must come from run_phone_model."""
    if results is None:
        results = run_phone_model([item['frame'].copy() for item in items])

    outputs = []
    for item, result in zip(items, results):
        frame = item['frame'].copy()
        names = result.names
        phone_boxes = [
            box for box in result.boxes
            if names[int(box.cls[0])] in PHONE_CLASS_NAMES and float(box.conf[0]) >= CONF_THRESHOLD
        ]
        # Per-camera key must be unique across DVRs: on RTSP ch_no is just "1", "2", ... on every DVR, so ch_no alone
        # would share one tablet memory / background between different cameras (30 Nov fix).
        _dev = item.get('device_id') or item.get('camera_id')
        _ch = item.get('ch_no', item.get('camera_no'))
        _now = item.get('t') or item.get('captured_at')     # unified worker sets captured_at (epoch s)
        phone_boxes = _apply_tablet_veto(frame, phone_boxes, key=f"{_dev}_{_ch}" if _dev else str(_ch), now=_now)
        phone_count = len(phone_boxes)
        phone_detected = phone_count > 0

        for box in phone_boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"Phone {conf:.2f}", (x1, max(y1 - 8, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # Only run expensive CPU scene classification when a phone is actually detected
        scene_labels = classify_scene(frame) if phone_detected else ["--"]
        ch_no = item.get('ch_no', item.get('camera_id', 'unknown'))

        # Status overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (480, 110), (0, 0, 0), -1)
        cv2.addWeighted(frame, 0.7, overlay, 0.3, 0, frame)
        status_color = (0, 0, 255) if phone_detected else (0, 255, 0)
        status_text = f"PHONE DETECTED! ({phone_count})" if phone_detected else "All Clear"
        cv2.putText(frame, status_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.putText(frame, f"Scene: {', '.join(scene_labels[:2])}", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, f"CH: {ch_no}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        outputs.append((frame, phone_detected, phone_count))

    return outputs
