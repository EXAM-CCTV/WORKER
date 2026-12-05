#!/usr/bin/env python3
"""Retrain the staff-vs-candidate head from person labels.

    python tools/train_role_head.py labels.csv emb_dir/ [models/role_head.npz]

labels.csv columns (one row per crop is fine, rows are collapsed per person):
    cam      cache name the person comes from (e.g. 60117_1000793_ch10__600-900)
    track    track id inside that cache
    role     staff | candidate        (anything else is ignored)
    confirmed  true                   (rows not confirmed are ignored)
The centre id is the part of `cam` before the first underscore. Every cached crop of a labelled
track gets the track's label. Reports 5-fold cross-validation grouped by centre, then fits the
final head on everything and writes it as plain coefficients (no pickle).
"""
import csv, glob, os, sys
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

K, C = 5, 2.0


def main():
    lab_file, emb_dir = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "role_head.npz")
    lab = {}
    for r in csv.DictReader(open(lab_file)):
        if r.get("confirmed", "true").lower() == "true" and r["role"] in ("staff", "candidate"):
            lab[(r["cam"], int(r["track"]))] = int(r["role"] == "staff")
    X, y, g, key = [], [], [], []
    for p in sorted(glob.glob(os.path.join(emb_dir, "*.npz"))):
        cam = os.path.basename(p)[:-4]; z = np.load(p)
        for t, e in zip(z["tid"], z["emb"]):
            if (cam, int(t)) in lab:
                X.append(e.astype(np.float32)); y.append(lab[(cam, int(t))]); g.append(cam.split("_")[0]); key.append((cam, int(t)))
    X, y = np.array(X), np.array(y)
    centres = sorted(set(g)); rng = np.random.RandomState(0); rng.shuffle(centres)
    fold = {c: i % K for i, c in enumerate(centres)}; gf = np.array([fold[c] for c in g])
    print(f"crops {len(y)} (staff {int(y.sum())}), people {len(set(key))}, centres {len(centres)}")
    oof = np.zeros(len(y))
    for k in range(K):
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X[gf != k], y[gf != k])
        oof[gf == k] = m.predict_proba(X[gf == k])[:, 1]
    per = defaultdict(list)
    for kk, pp, yy in zip(key, oof, y):
        per[kk].append((pp, yy))
    tp = np.array([np.mean([a for a, _ in v]) for v in per.values()]); ty = np.array([v[0][1] for v in per.values()])
    print(f"held-out-centre AUC: crop {roc_auc_score(y, oof):.3f}, track {roc_auc_score(ty, tp):.3f}")
    for th in (0.5, 0.6):
        pr = tp >= th; hit = int((pr & (ty == 1)).sum())
        print(f"  p>={th}: staff recall {hit / max(1, ty.sum()):.3f}, precision {hit / max(1, pr.sum()):.3f}")
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)
    np.savez(out, coef=m.coef_[0].astype(np.float64), intercept=np.float64(m.intercept_[0]),
             info=np.array(f"retrained on {len(set(key))} people / {len(centres)} centres"))
    print("saved", out)


if __name__ == "__main__":
    main()
