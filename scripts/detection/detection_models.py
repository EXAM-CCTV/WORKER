"""
Detection models used by the unified detector — one wrapper per model file.

Each analytic reads the boxes of exactly one model (see unified_detector.model_for).
There is no fallback between models: an analytic whose model isn't loaded doesn't run.

  yolov10m                COCO, 80 classes      qp_box, furniture (and person analytics when
                                                UNIFIED_PERSON_MODEL=yolov10m)
  person_monitor_yolo26m  0 person, 1 monitor   person analytics (UNIFIED_PERSON_MODEL=finetuned),
                                                monitor_tamper (UNIFIED_MONITOR_MODEL=yolo26m)
  person_monitor_rfdetr   0 person, 1 monitor   monitor_tamper (UNIFIED_MONITOR_MODEL=rfdetr, default;
                                                monitor_alerts_deploy_v2/rfdetr_model/checkpoint_best_total.pth)
  mobile                  0 mobile              phone
  proximity_cubicle       yolo11m + pose + depth + CLIP role head   proximity_cubicle (and proximity with
                                                PROXIMITY_ENGINE=cubicle)
  tablet                  OWLv2 tablet detector + yolo11m persons   tablet
  frisk                   YOLOE yoloe-11l-seg (text prompts, frisk_yoloe_pe.pt)   podium, hhmd
  chair_seat              posture RF-DETR + yolov10x chairs + yolo26m persons   chair_seat

Exam-safety rules every wrapper follows:
  * The unified worker loads the models its run needs before the first frame
    (load_now). A model that is not ready later reports unavailable and reloads on
    a background thread, so the frame loop never stalls on it.
  * A failed load (missing file, missing package, CUDA error) is logged once and
    retried after LOAD_RETRY_SECONDS, not on every batch.
  * One model instance is only ever used by one thread at a time (the unified
    worker runs each model's pass on its own thread, one batch at a time).
"""

import logging
import os
import threading
import time

import torch

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOAD_RETRY_SECONDS = float(os.environ.get("UNIFIED_MODEL_LOAD_RETRY_S", "300"))
GPU_BATCH_SIZE = int(os.environ.get("UNIFIED_GPU_BATCH_SIZE", "24"))


class _Backend:
    """Background-loaded model with a retry backoff. Subclasses implement _load / _predict."""

    def __init__(self, name: str, path: str):
        self.name = name
        self.path = path
        self._model = None
        self._loading = False
        self._failed_at = None
        self._lock = threading.Lock()

    def ready(self) -> bool:
        """True once loaded. Starts (or retries) the background load otherwise."""
        if self._model is not None:
            return True
        with self._lock:
            if self._model is None and not self._loading and (
                    self._failed_at is None or time.time() - self._failed_at >= LOAD_RETRY_SECONDS):
                self._loading = True
                threading.Thread(target=self._load_bg, name=f"load-{self.name}", daemon=True).start()
        return False

    def load_now(self) -> bool:
        """Blocking load, used by the unified worker at start for the models its run needs."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._load_bg()
        return self._model is not None

    def _load_bg(self):
        try:
            if not os.path.exists(self.path):
                raise FileNotFoundError(self.path)
            t = time.time()
            model = self._load()
            self._model = model
            logger.info(f"[Models] {self.name} ready ({time.time() - t:.1f}s) <- {self.path}")
        except Exception as e:
            self._failed_at = time.time()
            logger.error(f"[Models] {self.name} unavailable, retry in {LOAD_RETRY_SECONDS:.0f}s: {e}")
        finally:
            self._loading = False

    def predict(self, frames):
        return self._predict(self._model, frames)

    def _load(self):
        raise NotImplementedError

    def _predict(self, model, frames):
        raise NotImplementedError


class YoloBackend(_Backend):
    def __init__(self, name, path, conf, imgsz=None):
        super().__init__(name, path)
        self.conf, self.imgsz = conf, imgsz

    def _load(self):
        from ultralytics import YOLO
        model = YOLO(self.path)
        if torch.cuda.is_available():
            model.to("cuda")
        return model

    def _predict(self, model, frames):
        kw = {"imgsz": self.imgsz} if self.imgsz else {}
        return model(frames, conf=self.conf, verbose=False, **kw)


class ProximityPeopleBackend(_Backend):
    """yolo11m person boxes + yolo11m-pose skeletons (Proximity_New_Script.PersonDetector), for the proximity
    analytic. predict() returns one list of Person objects per frame."""

    def __init__(self, name, path):
        super().__init__(name, path)
        self.pose_path = os.path.join(os.path.dirname(path), "yolo11m-pose.pt")

    def _load(self):
        if not os.path.exists(self.pose_path):
            raise FileNotFoundError(self.pose_path)
        import proximity_new_det
        return proximity_new_det.P.PersonDetector(proximity_new_det.make_config(MODELS_DIR))

    def _predict(self, model, frames):
        return [model.detect(f) for f in frames]


class ProximityTemporalBackend(_Backend):
    """yolo11m + yolo11m-pose + Depth-Anything-V2 (proximity_temporal_system), for the proximity analytic.
    predict() returns one stateless FrameInference per frame; each camera's tracking and decisions run in
    proximity_temporal_det. The loaded model is a ProximityTemporalSystem that every camera shares."""

    def __init__(self, name, path):
        super().__init__(name, path)
        self.pose_path = os.path.join(os.path.dirname(path), "yolo11m-pose.pt")

    def _load(self):
        if not os.path.exists(self.pose_path):
            raise FileNotFoundError(self.pose_path)
        import proximity_temporal_system
        return proximity_temporal_system.ProximityTemporalSystem(det_weights=self.path, pose_weights=self.pose_path)

    def _predict(self, model, frames):
        return [model.infer(f) for f in frames]


class CubicleProximityBackend(_Backend):
    """The cubicle proximity system's models (cubicle_proximity/perception.PerceptionModels: yolo11m +
    yolo11m-pose + Depth-Anything-V2) and its staff/candidate classifier (CLIP ViT-L/14 + role_head.npz), for
    the proximity analytic with PROXIMITY_ENGINE=cubicle. predict() returns one stateless FrameInference per
    frame, computed on the frame as the package sizes it (perception.resize_frame); each camera's tracking and
    rules run in proximity_cubicle_det. Loaded as one object with .models and .rc, shared by every camera."""

    def __init__(self, name, path):
        super().__init__(name, path)
        self.pose_path = os.path.join(os.path.dirname(path), "yolo11m-pose.pt")

    def _load(self):
        if not os.path.exists(self.pose_path):
            raise FileNotFoundError(self.pose_path)
        import types
        import proximity_cubicle_det  # noqa: F401  (puts the package on sys.path)
        from perception import PerceptionModels
        from role_classifier import RoleClassifier
        return types.SimpleNamespace(models=PerceptionModels(det_weights=self.path, pose_weights=self.pose_path),
                                     rc=RoleClassifier())

    def _predict(self, model, frames):
        from perception import resize_frame
        return model.models.infer([resize_frame(f) for f in frames])


class TabletBackend(_Backend):
    """The tablet detection's models (Tablet-Integration, Dec 2026): the tablet detector of
    tablet_detection/tablet_monitor.TabletDetector (OWLv2 + exemplar bank + the two scorers, exactly as tablet_audit.py
    runs it) and YOLO11m for the people at the desks (conf 0.3, 640 px, as tablet_audit.RecSource). predict() returns
    one dict(dets=[...], persons=[[x1, y1, x2, y2], ...]) per frame; each camera's registration / check runs in
    tablet_det. OWLv2 comes from the local Hugging Face cache (google/owlv2-base-patch16-ensemble)."""

    def _load(self):
        import types
        import tablet_det  # noqa: F401  (puts tablet_detection/ on sys.path)
        from tablet_monitor import TabletDetector
        from ultralytics import YOLO
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = os.path.join(BASE_DIR, "tablet_detection", "models")
        det = TabletDetector(bank=os.path.join(m, "exemplar_bank_v3.npz"), scorer=os.path.join(m, "scorer_v1.pkl"),
                             scorer2=os.path.join(m, "scorer_emb_v1.pkl"), device=dev)
        return types.SimpleNamespace(det=det, persons=YOLO(self.path), half=dev == "cuda")

    def _predict(self, model, frames):
        people = model.persons.predict(frames, imgsz=640, conf=0.3, classes=[0], verbose=False, half=model.half)
        return [dict(dets=model.det(f), persons=r.boxes.xyxy.cpu().numpy().tolist()) for f, r in zip(frames, people)]


class FriskBackend(_Backend):
    """The frisking analytics' model (scripts `podium` and `hhmd`, Dec 2026): YOLOE yoloe-11l-seg, open vocabulary,
    with the text prompts of frisk/core.NAMES. Their text embeddings are pre-computed in frisk_yoloe_pe.pt (next to
    the weights, saved with the prompt list), so no text encoder is loaded or downloaded. predict() returns one
    dict(dets=[(class, [x1, y1, x2, y2], conf)]) per frame (podium / hhmd / gate / person, frisk/core.model_dets);
    the podium and HHMD rules run in frisk_det."""

    def __init__(self, name, path, batch_size=8):
        super().__init__(name, path)
        self.batch_size = batch_size
        self.pe_path = os.path.join(os.path.dirname(path), "frisk_yoloe_pe.pt")

    def _load(self):
        import types
        from ultralytics import YOLOE
        from frisk import core as C
        if not os.path.exists(self.pe_path):
            raise FileNotFoundError(self.pe_path)
        saved = torch.load(self.pe_path, map_location="cpu")
        if list(saved["names"]) != list(C.NAMES):
            raise ValueError(f"{self.pe_path} holds other prompts than frisk/core.NAMES - re-make it")
        model = YOLOE(self.path)
        model.set_classes(C.NAMES, saved["pe"])
        return types.SimpleNamespace(model=model, half=torch.cuda.is_available(), core=C)

    def _predict(self, model, frames):
        C = model.core
        out = []
        for start in range(0, len(frames), self.batch_size):
            part = frames[start:start + self.batch_size]
            res = model.model.predict(part, imgsz=C.IMGSZ, conf=C.MIN_CONF, verbose=False, half=model.half)
            out.extend(dict(dets=C.model_dets(r)) for r in res)
        return out


class ChairSeatBackend(_Backend):
    """The Chair-Seat analytic's models (script `chair_seat`, Dec 2026), as the Chair-Analytics prototype ran them:
      posture_rfdetr  sitting / standing / unsure, RF-DETR Medium 768 px, conf 0.25 (New-System/posture.Posture) - run
                      here on every frame chair_seat_det.wants();
      yolov10x        chairs (COCO class 56) at 640, 960 and 1920 px, merged (chair_lines.detect_chairs) - and
      monitor_person_yolo26m  persons at 1920 px, conf 0.15 (seat_occupancy/presence.Presence) - both run by
                      chair_seat_det itself, only when a camera needs them (a chair sample every 5 s on cameras with row
                      lines; persons only while a seat is about to be reported empty).
    Frames are prepared as the prototype's readers did (half-width DVR frames widened, wider than 1920 scaled down;
    grey decoder-loss frames marked damaged). predict() returns one dict(frame, sitting, unsure, models, damaged) per
    frame. The path is posture_rfdetr.pth; the two YOLO files sit next to it."""

    def __init__(self, name, path, batch_size=4):
        super().__init__(name, path)
        self.batch_size = batch_size
        d = os.path.dirname(path)
        self.chair_path = os.path.join(d, "yolov10x.pt")
        self.person_path = os.path.join(d, "monitor_person_yolo26m.pt")

    def _load(self):
        import types
        from rfdetr import RFDETRMedium
        from ultralytics import YOLO
        for p in (self.chair_path, self.person_path):
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        from chair_seat import chair_lines as L
        from chair_seat import seat_config as K
        posture = RFDETRMedium(pretrain_weights=self.path, resolution=768, num_classes=3)
        if torch.cuda.is_available():
            optimize = getattr(posture, "optimize_for_inference", None) or posture.inference
            optimize(dtype=torch.float16, batch_size=self.batch_size)
        person_model = YOLO(self.person_path)
        chair_model = []                             # yolov10x only when the (default off) chair check first needs it

        def chairs(frame):
            if not chair_model:
                chair_model.append(YOLO(self.chair_path))
            return L.detect_chairs(chair_model[0], frame)

        return types.SimpleNamespace(
            posture=posture,
            chairs=chairs,
            persons=lambda frame: [[float(v) for v in b] for b in person_model.predict(
                frame, imgsz=1920, conf=K.PERSON_CONF, classes=[0], verbose=False)[0].boxes.xyxy.cpu().numpy()])

    def _predict(self, model, frames):
        import cv2
        from chair_seat import _shared as S
        from chair_seat import seat_config as K
        out = [None] * len(frames)
        ready = []                                   # (index, fitted frame) of the frames that are not damaged
        for i, f in enumerate(frames):
            if S.is_damaged(f):
                out[i] = dict(damaged=True)
            else:
                ready.append((i, S.fit(f)))
        for start in range(0, len(ready), self.batch_size):
            part = ready[start:start + self.batch_size]
            chunk = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for _, f in part]
            padded = chunk + [chunk[-1]] * (self.batch_size - len(chunk))
            dets = model.posture.predict(padded, threshold=0.25, include_source_image=False)
            dets = dets if isinstance(dets, list) else [dets]
            for (i, f), d in zip(part, dets[:len(part)]):
                boxes = [(list(map(float, b)), int(c), float(p)) for b, c, p in zip(d.xyxy, d.class_id, d.confidence)]
                out[i] = dict(frame=f, models=model, damaged=False,
                              sitting=[b for b, c, p in boxes if c == 0 and p >= K.SIT_CONF],
                              unsure=[b for b, c, p in boxes if c == 2])
        return out


class RFDetrBackend(_Backend):
    """RF-DETR Medium. Returns supervision.Detections (xyxy, confidence, class_id).
    On CUDA it is traced in FP16 for a fixed batch size, so smaller batches are
    padded with a copy of their last frame and the extra outputs dropped."""

    def __init__(self, name, path, conf, resolution=768, batch_size=GPU_BATCH_SIZE, num_classes=2):
        super().__init__(name, path)
        self.conf, self.resolution, self.batch_size = conf, resolution, batch_size
        self.num_classes = num_classes

    def _load(self):
        from rfdetr import RFDETRMedium
        model = RFDETRMedium(pretrain_weights=self.path, resolution=self.resolution, num_classes=self.num_classes)
        if torch.cuda.is_available():
            optimize = getattr(model, "optimize_for_inference", None) or model.inference
            optimize(dtype=torch.float16, batch_size=self.batch_size)
        return model

    def _predict(self, model, frames):
        import cv2
        out = []
        for start in range(0, len(frames), self.batch_size):
            chunk = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames[start:start + self.batch_size]]
            padded = chunk + [chunk[-1]] * (self.batch_size - len(chunk))
            dets = model.predict(padded, threshold=self.conf, include_source_image=False)
            dets = dets if isinstance(dets, list) else [dets]
            out += dets[:len(chunk)]
        return out


def person_model_path(default_path):
    """Model file for the per-script person analytics (UNIFIED_DETECTOR=0 / standalone).
    Follows the same UNIFIED_PERSON_MODEL switch as the unified detector, so both paths
    count people with the same model. The fine-tuned model's person is class 0 like
    COCO's, and it predicts at its trained 960 px by default."""
    if os.environ.get("UNIFIED_PERSON_MODEL", "yolov10m").strip().lower() == "finetuned":
        return os.path.join(MODELS_DIR, "monitor_person_yolo26m.pt")
    return default_path


BACKENDS = {
    "yolov10m": YoloBackend("yolov10m", os.path.join(MODELS_DIR, "yolov10m.pt"), conf=0.45),
    # conf 0.35 = the lowest any consumer needs (monitor); person analytics get a >= 0.45 view.
    "person_monitor_yolo26m": YoloBackend("person_monitor_yolo26m",
                                          os.path.join(MODELS_DIR, "monitor_person_yolo26m.pt"), conf=0.35, imgsz=960),
    # conf 0.15: monitor_tamper's rules still apply their own 0.45 cut
    # (THRESHOLDS_RFDETR); the weaker boxes only feed its held-monitor fallback.
    "person_monitor_rfdetr": RFDetrBackend("person_monitor_rfdetr",
                                           os.path.join(MODELS_DIR, "monitor_person_rfdetr.pth"), conf=0.15),
    "mobile": YoloBackend("mobile", os.path.join(MODELS_DIR, "best_mobile_model.pt"), conf=0.78, imgsz=960),
    # 12 Oct 2026: RF-DETR phone model (single class 0 = "mobile"); used when
    # UNIFIED_PHONE_BACKEND=rfdetr. conf = PHONE_RFDETR_CONF, same value phone_det_complete applies.
    # 14 Oct 2026: posture model (RF-DETR, classes 0 sitting / 1 standing / 2 unsure). Gates the
    # invigilator STATIC alert: it fires only on a person this model calls standing.
    # 15 Oct 2026: proximity runs the Proximity_New_Script logic (PROXIMITY_ENGINE=new).
    "proximity_people": ProximityPeopleBackend("proximity_people", os.path.join(MODELS_DIR, "yolo11m.pt")),
    # 21 Oct 2026: the temporal proximity system (PROXIMITY_ENGINE=temporal, the default).
    "proximity_temporal": ProximityTemporalBackend("proximity_temporal", os.path.join(MODELS_DIR, "yolo11m.pt")),
    # 27 Nov 2026: the cubicle proximity system (PROXIMITY_ENGINE=cubicle, opt-in).
    "proximity_cubicle": CubicleProximityBackend("proximity_cubicle", os.path.join(MODELS_DIR, "yolo11m.pt")),
    # Dec 2026: the tablet detection (script `tablet`): OWLv2 tablet detector + YOLO11m persons.
    "tablet": TabletBackend("tablet", os.path.join(MODELS_DIR, "yolo11m.pt")),
    # Dec 2026: the frisking analytics (scripts `podium`, `hhmd`): YOLOE with the frisk/core prompts.
    "frisk": FriskBackend("frisk", os.path.join(MODELS_DIR, "yoloe-11l-seg.pt"),
                          batch_size=int(os.environ.get("FRISK_BATCH", "8"))),
    # Dec 2026: the Chair-Seat analytic (script `chair_seat`): posture RF-DETR + yolov10x chairs + yolo26m persons.
    # missing_candidate (Missing Candidate) reads the same models through the same seat tracker (model_for).
    "chair_seat": ChairSeatBackend("chair_seat", os.path.join(MODELS_DIR, "posture_rfdetr.pth"),
                                   batch_size=int(os.environ.get("CHAIR_SEAT_BATCH", "4"))),
    "posture_rfdetr": RFDetrBackend("posture_rfdetr", os.path.join(MODELS_DIR, "posture_rfdetr.pth"),
                                    conf=0.25, num_classes=3),
    "mobile_rfdetr": RFDetrBackend("mobile_rfdetr", os.path.join(MODELS_DIR, "mobile_rfdetr.pth"),
                                   conf=float(os.environ.get("PHONE_RFDETR_CONF", "0.6")), num_classes=1),
}
