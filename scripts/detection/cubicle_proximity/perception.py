"""Per-frame perception: person detection + ByteTrack + pose + relative depth + hi-vis torso fraction.

This is the same code path that produced every evaluation cache (it was lifted out of the
research ProximityTemporalSystem so this package has no dependency on it). Models:

  detector  YOLO11m            env PROX_DET_WEIGHTS   (default ../models/yolo11m.pt)
  pose      YOLO11m-pose       env PROX_POSE_WEIGHTS  (default ../models/yolo11m-pose.pt)
  depth     Depth-Anything-V2-Small (Hugging Face)    env PROX_DEPTH_MODEL

Two ways to use it:
  * Perception: one object per camera, models and ByteTrack state inside it (run_camera.py, the tools).
  * PerceptionModels + CameraTracker: ONE set of models shared by many cameras (the production unified
    detector), each camera with its own CameraTracker. PerceptionModels.infer is stateless and can batch
    frames of different cameras; CameraTracker.update then gives exactly what Perception.process gives
    (same detector settings, same ByteTrack config, the tracker's boxes, same observations).
"""
import os
import tempfile

import cv2
import numpy as np

# Production keeps the weights in scripts/detection/models (next to this package).
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
DET_WEIGHTS = os.environ.get("PROX_DET_WEIGHTS", os.path.join(_MODELS_DIR, "yolo11m.pt"))
POSE_WEIGHTS = os.environ.get("PROX_POSE_WEIGHTS", os.path.join(_MODELS_DIR, "yolo11m-pose.pt"))
DEPTH_MODEL = os.environ.get("PROX_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Small-hf")

DET_CONF = 0.35          # detection confidence (high recall; noise is absorbed by the timing rules)
DET_IMGSZ = 1280         # large input -> better recall on small / far people
PERSON_CLASS = 0
POSE_MATCH_IOU = 0.5     # IoU needed to attach a skeleton to a tracked box
KP_CONF_MIN = 0.5
MODEL_BATCH = max(1, int(os.environ.get("CUBICLE_MODEL_BATCH", "8")))   # PerceptionModels: frames per model call
MAX_WIDTH = 1280         # frames wider than this are downscaled (all thresholds were tuned at this size)

NOSE, L_SHO, R_SHO, L_HIP, R_HIP, L_ANK, R_ANK = 0, 5, 6, 11, 12, 15, 16

BYTETRACK_YAML = """\
tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.10
new_track_thresh: 0.30
track_buffer: 120
match_thresh: 0.85
fuse_score: true
"""

# hi-vis vest / armband colour band on the torso (HSV)
VEST_H_LO, VEST_H_HI, VEST_S_MIN, VEST_V_MIN = 30, 90, 90, 110


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def vest_fraction(frame, obs, km=KP_CONF_MIN):
    """Share of the torso (shoulders -> hips) that is hi-vis yellow/green."""
    H, W = frame.shape[:2]
    k = obs["kps"]
    x1, y1, x2, y2 = (int(v) for v in obs["box"])
    if k is not None and k[L_SHO, 2] >= km and k[R_SHO, 2] >= km:
        sx = [k[L_SHO, 0], k[R_SHO, 0]]
        sy = (k[L_SHO, 1] + k[R_SHO, 1]) / 2.0
        hy = (k[L_HIP, 1] + k[R_HIP, 1]) / 2.0 if (k[L_HIP, 2] >= km and k[R_HIP, 2] >= km) else sy + 0.4 * (y2 - y1)
        tx1, tx2 = int(min(sx) - 0.15 * (x2 - x1)), int(max(sx) + 0.15 * (x2 - x1))
        ty1, ty2 = int(sy), int(hy)
    else:
        tx1, tx2 = int(x1 + 0.12 * (x2 - x1)), int(x2 - 0.12 * (x2 - x1))
        ty1, ty2 = int(y1 + 0.15 * (y2 - y1)), int(y1 + 0.55 * (y2 - y1))
    tx1, ty1, tx2, ty2 = max(0, tx1), max(0, ty1), min(W, tx2), min(H, ty2)
    if tx2 - tx1 < 4 or ty2 - ty1 < 4:
        return 0.0
    hsv = cv2.cvtColor(frame[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= VEST_H_LO) & (hsv[..., 0] <= VEST_H_HI) & (hsv[..., 1] >= VEST_S_MIN) & (hsv[..., 2] >= VEST_V_MIN)
    return float(m.mean())


GREY_STD_PARTIAL = 25.0   # below this contrast, a frame that is mostly ONE flat grey tone ...
GREY_FLAT_SHARE = 0.75    # (>= this share within +-6 of the median) is damaged too
GREY_STD = 12.0          # damaged frame: the decoder lost its reference and painted the picture ~uniform grey


def is_damaged(bgr):
    """True for a broken (near-uniform grey) frame. Such frames must be SKIPPED, not processed: a detector
    sees nobody in them, which would read as "everyone left" and break every timed rule and the tracker."""
    small = cv2.resize(bgr, (320, max(1, int(bgr.shape[0] * 320 / bgr.shape[1]))), interpolation=cv2.INTER_AREA)
    sd = float(small.std())
    if sd < GREY_STD:
        return True
    if sd < GREY_STD_PARTIAL:
        # 3 Dec 2026: partly decoded frames - flat grey with a faint ghost of people / desks (std 4-25). The detector
        # still finds "people" in the ghost and a passer becomes a still figure for 30 s (SICPO 21009 14:13).
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)
        return float((np.abs(g - np.median(g)) < 6).mean()) >= GREY_FLAT_SHARE
    return False


def resize_frame(bgr):
    if bgr.shape[1] > MAX_WIDTH:
        bgr = cv2.resize(bgr, (MAX_WIDTH, int(bgr.shape[0] * MAX_WIDTH / bgr.shape[1])))
    return bgr


# ---------------------------------------------------------------------- per-person signals
def depth_map(depth_pipe, bgr):
    from PIL import Image
    dm = np.array(depth_pipe(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))["depth"], dtype=np.float32)
    if dm.shape != bgr.shape[:2]:
        dm = cv2.resize(dm, (bgr.shape[1], bgr.shape[0]))
    return dm


class BatchDepth:
    """Depth-Anything over a BATCH of frames on the GPU, giving the same map as depth_map() (the HF pipeline,
    one frame at a time with PIL pre/post-processing on the CPU). Same steps: keep-aspect resize to ~518 (multiple
    of 14, bicubic), ImageNet normalisation, model, bicubic upsampling to the frame size, per-frame min-max to
    0..255 uint8. Measured on live frames: per-person depth (_depth_of) differs from the pipeline's by median 0,
    p95 1, max 2 uint8 levels; ~4x faster (1 Dec 2026: 50 vs 194 ms/frame on a shared L4)."""

    def __init__(self, depth_pipe, batch=None):
        import torch
        self.torch = torch
        self.model = depth_pipe.model.eval()
        self.dev = next(self.model.parameters()).device
        proc = depth_pipe.image_processor
        self.size = int(proc.size.get("height", 518)) if isinstance(proc.size, dict) else 518
        self.mult = int(getattr(proc, "ensure_multiple_of", 14) or 14)
        self.mean = torch.tensor(proc.image_mean, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_std, device=self.dev).view(1, 3, 1, 1)
        self.batch = batch or MODEL_BATCH
        self.half = self.dev.type == "cuda"

    def _target(self, h, w):
        sh, sw = self.size / h, self.size / w
        s = sw if abs(1 - sw) < abs(1 - sh) else sh          # DPT keep_aspect_ratio: the scale closest to 1
        return int(round(s * h / self.mult) * self.mult), int(round(s * w / self.mult) * self.mult)

    def __call__(self, frames):
        """[bgr, ...] (all the same shape) -> [float32 HxW map, ...]."""
        torch, F = self.torch, self.torch.nn.functional
        out = []
        H, W = frames[0].shape[:2]
        th, tw = self._target(H, W)
        for k in range(0, len(frames), self.batch):
            x = torch.from_numpy(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames[k:k + self.batch]]))
            x = x.to(self.dev).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(th, tw), mode="bicubic", align_corners=False, antialias=True)
            x = (x - self.mean) / self.std
            with torch.no_grad(), torch.autocast("cuda", enabled=self.half):
                d = self.model(pixel_values=x).predicted_depth
            d = F.interpolate(d.float().unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False)[:, 0]
            mn, mx = d.amin(dim=(1, 2), keepdim=True), d.amax(dim=(1, 2), keepdim=True)
            d = ((d - mn) / (mx - mn).clamp_min(1e-6) * 255.0).to(torch.uint8)
            out += [m.astype(np.float32) for m in d.cpu().numpy()]
        return out


def _depth_of(dm, b):
    x1, x2 = int(max(0, b[0])), int(min(dm.shape[1], b[2]))
    y1, y2 = int(max(0, b[1])), int(min(dm.shape[0], b[1] + (b[3] - b[1]) * 0.5))
    patch = dm[y1:y2, x1:x2]
    return float(np.median(patch)) if patch.size > 20 else None


def _sw(b, k, km):
    if k is not None and k[L_SHO, 2] >= km and k[R_SHO, 2] >= km:
        w = abs(k[L_SHO, 0] - k[R_SHO, 0])
        if w > 4:
            return float(w)
    return (b[2] - b[0]) * 0.5


def _head(b, k):
    if k is not None and k[NOSE, 2] >= 0.3:
        return (float(k[NOSE, 0]), float(k[NOSE, 1]))
    return ((b[0] + b[2]) / 2.0, b[1] + (b[3] - b[1]) * 0.15)


def _standing(k, km):
    return bool(k is not None and k[L_ANK, 2] >= km and k[R_ANK, 2] >= km)


def observations(bgr, boxes, confs, ids, pose, dm, fi, km=KP_CONF_MIN):
    """{track_id: observation} for the tracked boxes of one frame. pose = (pose boxes, pose keypoints),
    dm = the frame's depth map, fi = the camera's frame counter."""
    H, W = bgr.shape[:2]
    pboxes, pkps = pose
    present = {}
    for (x1, y1, x2, y2), cf, tid in zip(boxes, confs, ids):
        b = (float(x1), float(y1), float(x2), float(y2))
        kps, best = None, POSE_MATCH_IOU
        for pb, pk in zip(pboxes, pkps):
            v = _iou(b, pb)
            if v >= best:
                best, kps = v, pk
        o = dict(box=b, head=_head(b, kps), size=_sw(b, kps, km), depth=_depth_of(dm, b),
                 standing=_standing(kps, km), conf=float(cf), area=((b[2] - b[0]) * (b[3] - b[1])) / float(W * H),
                 kps=kps, frame=fi, fh=float(H))
        o["vest"] = vest_fraction(bgr, o, km)
        if o["kps"] is not None:
            o["kps"] = o["kps"].astype("float32")
        present[int(tid)] = o
    if present:
        spread = np.std([o["depth"] for o in present.values() if o["depth"] is not None]) + 1e-6
        for o in present.values():
            o["spread"] = spread
    return present


class Perception:
    def __init__(self, device=None, det_weights=DET_WEIGHTS, pose_weights=POSE_WEIGHTS, depth_model=DEPTH_MODEL):
        import torch
        from transformers import pipeline as hf_pipeline
        from ultralytics import YOLO
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device != "cpu"
        self.det = YOLO(det_weights); self.det.to(self.device)
        self.pose = YOLO(pose_weights); self.pose.to(self.device)
        self.depth = hf_pipeline("depth-estimation", model=depth_model, device=0 if self.device == "cuda" else -1)
        fd, self._tracker_cfg = tempfile.mkstemp(prefix="bytetrack_", suffix=".yaml")
        with os.fdopen(fd, "w") as fh:
            fh.write(BYTETRACK_YAML)
        self.km = KP_CONF_MIN
        self._fi = 0

    def reset(self):
        """Forget all tracks (call when switching to an unrelated video/camera)."""
        try:
            for t in self.det.predictor.trackers:
                t.reset()
        except Exception:
            pass
        self._fi = 0

    # ------------------------------------------------------------------ per-person signals
    def _depth_map(self, bgr):
        return depth_map(self.depth, bgr)

    # ------------------------------------------------------------------ one frame
    def process(self, bgr):
        """bgr: frame (already resized with resize_frame). Returns {track_id: observation}.
        Observation keys: box, head, size, depth, spread, standing, conf, area, kps (17x3 float32), vest."""
        res = self.det.track(bgr, persist=True, conf=DET_CONF, imgsz=DET_IMGSZ, classes=[PERSON_CLASS],
                             device=self.device, half=self.half, verbose=False, tracker=self._tracker_cfg)[0]
        present = {}
        if res.boxes is not None and res.boxes.id is not None:
            boxes = res.boxes.xyxy.cpu().numpy(); confs = res.boxes.conf.cpu().numpy()
            ids = res.boxes.id.cpu().numpy().astype(int)
            pose = self.pose.predict(bgr, conf=max(0.15, DET_CONF - 0.15), imgsz=DET_IMGSZ, classes=[PERSON_CLASS],
                                     device=self.device, half=self.half, verbose=False)[0]
            pboxes = pose.boxes.xyxy.cpu().numpy() if pose.boxes is not None else np.empty((0, 4))
            pkps = pose.keypoints.data.cpu().numpy() if (pose.keypoints is not None and len(pboxes)) else []
            present = observations(bgr, boxes, confs, ids, (pboxes, pkps), self._depth_map(bgr), self._fi, self.km)
        self._fi += 1
        return present


# ---------------------------------------------------------------------- shared models, per-camera tracking
class FrameInference:
    """Stateless model output for one frame: person boxes/confidences, pose and depth (None when nobody)."""

    __slots__ = ("shape", "boxes", "confs", "pose", "depth")

    def __init__(self, shape, boxes, confs, pose, depth):
        self.shape, self.boxes, self.confs, self.pose, self.depth = shape, boxes, confs, pose, depth


class PerceptionModels:
    """Detector + pose + depth, loaded once and shared by every camera of a process. infer() is stateless;
    feed its output to that camera's CameraTracker. Settings are Perception's (DET_CONF, DET_IMGSZ, ...)."""

    def __init__(self, device=None, det_weights=DET_WEIGHTS, pose_weights=POSE_WEIGHTS, depth_model=DEPTH_MODEL):
        import torch
        from transformers import pipeline as hf_pipeline
        from ultralytics import YOLO
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device != "cpu"
        self.det = YOLO(det_weights); self.det.to(self.device)
        self.pose = YOLO(pose_weights); self.pose.to(self.device)
        self.depth = hf_pipeline("depth-estimation", model=depth_model, device=0 if self.device == "cuda" else -1)
        # batched GPU depth (same maps, ~4x faster); CUBICLE_BATCH_DEPTH=0 -> the pipeline, one frame at a time
        self.batch_depth = (BatchDepth(self.depth) if self.device == "cuda"
                            and os.environ.get("CUBICLE_BATCH_DEPTH", "1") != "0" else None)

    def _by_shape(self, model, frames, idx, **kw):
        """model.predict over frames[idx], batched per frame shape (a batch of one shape is letterboxed exactly
        like a single frame) in chunks of MODEL_BATCH. Returns {i: result}. MODEL_BATCH=1 gives bit-identical
        results to Perception; larger batches differ only by fp16 rounding (< 2 px on boxes)."""
        out, groups = {}, {}
        for i in idx:
            groups.setdefault(frames[i].shape, []).append(i)
        for ids in groups.values():
            for k in range(0, len(ids), MODEL_BATCH):
                part = ids[k:k + MODEL_BATCH]
                res = model.predict([frames[i] for i in part], imgsz=DET_IMGSZ, classes=[PERSON_CLASS],
                                    device=self.device, half=self.half, verbose=False, **kw)
                out.update(zip(part, res))
        return out

    def infer(self, frames):
        """[bgr, ...] (already resize_frame'd) -> [FrameInference, ...]. Pose and depth run only on frames
        with at least one detection (with nobody there no observation is ever built from them)."""
        det = self._by_shape(self.det, frames, range(len(frames)), conf=DET_CONF)
        out = [None] * len(frames)
        busy = []
        for i, fr in enumerate(frames):
            r = det[i]
            if r.boxes is None or len(r.boxes) == 0:
                out[i] = FrameInference(fr.shape, np.empty((0, 4), np.float32), np.empty(0, np.float32), None, None)
            else:
                out[i] = FrameInference(fr.shape, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), None, None)
                busy.append(i)
        if busy:
            pose = self._by_shape(self.pose, frames, busy, conf=max(0.15, DET_CONF - 0.15))
            for i in busy:
                p = pose[i]
                pboxes = p.boxes.xyxy.cpu().numpy() if p.boxes is not None else np.empty((0, 4))
                pkps = p.keypoints.data.cpu().numpy() if (p.keypoints is not None and len(pboxes)) else []
                out[i].pose = (pboxes, pkps)
            if self.batch_depth is None:
                for i in busy:
                    out[i].depth = depth_map(self.depth, frames[i])
            else:
                groups = {}
                for i in busy:
                    groups.setdefault(frames[i].shape, []).append(i)
                for ids in groups.values():
                    for i, dm in zip(ids, self.batch_depth([frames[i] for i in ids])):
                        out[i].depth = dm
        return out


class _TrackerInput:
    """The part of an ultralytics Boxes object that BYTETracker.update reads."""

    def __init__(self, boxes, confs):
        self.conf = np.asarray(confs, dtype=np.float32).reshape(-1)
        self.xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)

    @property
    def xywh(self):
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, sel):
        out = _TrackerInput.__new__(_TrackerInput)
        out.conf, out.xyxy, out.cls = self.conf[sel], self.xyxy[sel], self.cls[sel]
        return out


TRACK_LOST_S = float(os.environ.get("CUBICLE_TRACK_LOST_S", "24"))   # 120 frames at the 5 fps it was tuned at


def time_lost_frames(dt):
    """ByteTrack forgets a lost track after max_time_lost FRAMES. Keep that a fixed TIME (TRACK_LOST_S) whatever
    the feed rate: at 0.5 frames/s the frame-counted 120 would keep a track for 4 minutes and let it re-attach
    to whoever later stands where it was."""
    return max(4, int(round(TRACK_LOST_S / max(0.05, dt))))


class CameraTracker:
    """One camera's ByteTrack (same config as Perception). update() does what det.track(persist=True) does
    after the model pass (the tracker's boxes, scores and ids), then builds the observations. With the frame
    time t, the lost-track buffer is kept a fixed TRACK_LOST_S seconds at any feed rate."""

    def __init__(self, km=KP_CONF_MIN):
        from types import SimpleNamespace
        import yaml
        from ultralytics.trackers.byte_tracker import BYTETracker
        self.tracker = BYTETracker(SimpleNamespace(**yaml.safe_load(BYTETRACK_YAML)), frame_rate=30)
        self.km = km
        self._fi = 0
        self._t, self._dt = None, None

    def update(self, bgr, inf, t=None):
        """bgr: the frame inf was computed on, t: its time in seconds (optional: keeps ByteTrack's lost-track
        buffer a fixed time at any feed rate). Returns {track_id: observation}, as Perception.process."""
        if t is not None:
            if self._t is not None and t > self._t:
                step = min(t - self._t, 10.0)
                self._dt = step if self._dt is None else 0.9 * self._dt + 0.1 * step
                self.tracker.max_time_lost = time_lost_frames(self._dt)
            self._t = t
        present = {}
        tracks = self.tracker.update(_TrackerInput(inf.boxes, inf.confs), bgr)
        if len(tracks) and inf.pose is not None:
            # columns: x1, y1, x2, y2, track id, score, class, detection index. ultralytics clips the
            # tracker's (Kalman) boxes to the frame when it writes them back into its results: same here.
            H, W = bgr.shape[:2]
            boxes = tracks[:, :4].copy()
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
            present = observations(bgr, boxes, tracks[:, 5], tracks[:, 4].astype(int), inf.pose,
                                   inf.depth, self._fi, self.km)
        self._fi += 1
        return present
