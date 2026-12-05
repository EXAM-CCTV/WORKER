#!/usr/bin/env python3
"""GPU smoke test: all models load, perception runs on a frame, and the role classifier separates a
known invigilator (track 45) from a known candidate (track 8) on real 48x96 crops from camera 60117.
Needs the YOLO weights, Depth-Anything (HF cache) and CLIP ViT-L/14 (see README). Run: python tests/test_models.py
"""
import gzip, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from perception import Perception
from role_classifier import RoleClassifier

t = time.time(); perc = Perception(); rc = RoleClassifier(); print(f"models loaded in {time.time() - t:.0f}s")
frame = np.full((720, 1280, 3), 128, np.uint8)
print("perception on an empty frame ->", perc.process(frame), "(expected {})")
cr = pickle.load(gzip.open(os.path.join(HERE, "data", "crops_60117.pkl.gz"), "rb"))
ps, pc = rc.predict(cr["staff_45"]).mean(), rc.predict(cr["student_8"]).mean()
print(f"p_staff invigilator={ps:.3f} candidate={pc:.3f}")
ok = ps >= 0.5 > pc
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
