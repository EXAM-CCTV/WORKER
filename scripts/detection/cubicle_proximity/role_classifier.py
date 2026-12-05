"""Staff vs candidate, from appearance.

Each tracked person is cropped once per second (box -> 48x96 JPEG, exactly as in the evaluation
caches), embedded with OpenAI CLIP ViT-L/14 and scored by a logistic-regression head
(models/role_head.npz). The output is p_staff per crop; cubicle_system averages it per track and
also checks it over each event's own frames (catches tracker ID swaps).

Accuracy, 5-fold cross-validation grouped by exam centre (no centre in both train and test):
track-level AUC 0.965; at p >= 0.5: staff recall 0.93, precision 0.86.

The same crop is used for the green armband / vest cue (green_fraction).

CLIP weights (~890 MB): looked up in $CLIP_DOWNLOAD_ROOT (default ~/.cache/clip); downloaded
there on first use if missing (needs internet once).
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLIP_MODEL = "ViT-L/14"
CLIP_ROOT = os.environ.get("CLIP_DOWNLOAD_ROOT", os.path.expanduser("~/.cache/clip"))
MEAN = np.array([.48145466, .4578275, .40821073], np.float32).reshape(1, 3, 1, 1)
STD = np.array([.26862954, .26130258, .27577711], np.float32).reshape(1, 3, 1, 1)


def crop_jpeg(frame, box):
    """48x96 JPEG (quality 85) of the person box, or None if the box is empty."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = (int(max(0, v)) for v in box)
    c = frame[y1:min(H, y2), x1:min(W, x2)]
    if c.size == 0:
        return None
    c = cv2.resize(c, (48, 96))
    return cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def green_fraction(jpg):
    """Share of the upper body (top 60 px of the 48x96 crop) that is saturated green (armband / vest)."""
    c = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[:60]
    return float(((hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 70)).mean())


def _prep(jpg):
    """48x96 crop -> 224x224 RGB, letterboxed on grey (keeps the body's aspect ratio)."""
    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    im = cv2.resize(im, (112, 224), interpolation=cv2.INTER_CUBIC)
    can = np.full((224, 224, 3), 124, np.uint8)
    can[:, 56:168] = im
    return can[:, :, ::-1]


class RoleClassifier:
    def __init__(self, head=os.path.join(HERE, "models", "role_head.npz"), device=None):
        import torch
        import clip
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _ = clip.load(CLIP_MODEL, device=self.device, download_root=CLIP_ROOT)
        self.model.eval()
        z = np.load(head)
        self.coef, self.intercept = z["coef"].astype(np.float64), float(z["intercept"])

    def embed(self, jpgs, batch=256):
        """L2-normalised CLIP embeddings (N x 768, float32) of 48x96 JPEG crops."""
        torch, out = self.torch, []
        for i in range(0, len(jpgs), batch):
            x = np.stack([_prep(j) for j in jpgs[i:i + batch]]).transpose(0, 3, 1, 2).astype(np.float32) / 255
            x = torch.from_numpy((x - MEAN) / STD).to(self.device)
            with torch.no_grad(), torch.autocast(self.device, enabled=self.device == "cuda"):
                e = self.model.encode_image(x)
            e = e / e.norm(dim=-1, keepdim=True)
            out.append(e.float().cpu().numpy().astype(np.float16))
        return np.vstack(out).astype(np.float32) if out else np.zeros((0, 768), np.float32)

    def score_embeddings(self, emb):
        return 1.0 / (1.0 + np.exp(-(np.asarray(emb, np.float64) @ self.coef + self.intercept)))

    def predict(self, jpgs):
        """p_staff for each crop (None crops are skipped by the caller)."""
        return self.score_embeddings(self.embed(jpgs)) if len(jpgs) else np.zeros(0)
