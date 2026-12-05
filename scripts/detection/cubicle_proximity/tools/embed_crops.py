#!/usr/bin/env python3
"""CLIP embeddings of every cached crop (needed for training the role head, and makes evaluation fast).

    python tools/embed_crops.py cache_dir/ [emb_dir/]      (default emb_dir = cache_dir)
Writes <emb_dir>/<cache name>.npz with fi, tid (int arrays) and emb (N x 768 float16).
"""
import glob, os, pickle, sys
import numpy as np
import _path  # noqa: F401
from role_classifier import RoleClassifier


def main():
    src = sys.argv[1]; dst = sys.argv[2] if len(sys.argv) > 2 else src
    os.makedirs(dst, exist_ok=True)
    rc = RoleClassifier()
    for p in sorted(glob.glob(os.path.join(src, "*.pkl"))):
        o = os.path.join(dst, os.path.basename(p)[:-4] + ".npz")
        if os.path.exists(o):
            continue
        c = pickle.load(open(p, "rb")).get("crops", {})
        keys = sorted(c)
        e = rc.embed([c[k] for k in keys]).astype(np.float16)
        np.savez(o, fi=np.array([k[0] for k in keys], int), tid=np.array([k[1] for k in keys], int), emb=e)
        print(os.path.basename(p), len(keys), flush=True)


if __name__ == "__main__":
    main()
