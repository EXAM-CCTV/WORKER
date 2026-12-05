#!/usr/bin/env python3
"""Run the rules over cached segments and render every alert for review.

    python tools/evaluate_cache.py cache_dir/ out_dir/ [--emb emb_dir/] [--no-render] [--params '{json}']
                                   [--video-root /folder/the/cached/video/paths/are/relative/to]

Per segment the seat map is learned from the segment itself, roles come from the classifier
(embeddings from --emb, default cache_dir; computed on the fly if missing), damaged-frame masks
<cache>.valid.npy are used when present. Writes out_dir/events.csv and one image per event
(start / middle / end frame, full view + zoom). Frames are re-read from the original video.
"""
import argparse, csv, glob, json, os, pickle
import cv2, numpy as np
import _path  # noqa: F401
import cubicle_system as CS
from role_classifier import green_fraction
from run_camera import ffmpeg_frames

COL = {"staff_at_cubicle": (0, 0, 255), "student_intrusion": (0, 165, 255), "staff_group": (255, 0, 255),
       "staff_sitting_long": (255, 0, 128)}
_RC = {}


def staff_probs(cache_path, d, emb_dir):
    z = os.path.join(emb_dir, os.path.basename(cache_path)[:-4] + ".npz")
    if "rc" not in _RC:
        from role_classifier import RoleClassifier
        _RC["rc"] = RoleClassifier()
    rc = _RC["rc"]
    if os.path.exists(z):
        z = np.load(z); fi, tid, emb = z["fi"], z["tid"], z["emb"].astype(np.float32)
    else:
        keys = sorted(d.get("crops", {})); fi = [k[0] for k in keys]; tid = [k[1] for k in keys]
        emb = rc.embed([d["crops"][k] for k in keys])
    p = rc.score_embeddings(emb) if len(fi) else []
    return {(int(a), int(b)): float(v) for a, b, v in zip(fi, tid, p)}


def frames_at(src, want):
    want = sorted(set(want)); out = {}
    for t in want:                                        # one short ffmpeg read per wanted time
        for _, fr in ffmpeg_frames(src, 5.0, max(0.0, t), t + 3.0):   # short windows can come back empty on damaged HEVC
            out[t] = fr; break
    return out


def render(d, res, e, path, video_root=None):
    pf, tt = d["per_frame"], d["times"]
    src = d["src"] if os.path.isabs(d["src"]) else os.path.join(video_root or os.getcwd(), d["src"])
    if not os.path.exists(src):
        print(f"  (not rendered: video not found {src}; pass --video-root)")
        return
    picks = [e["f0"], (e["f0"] + e["f1"]) // 2, e["f1"]]
    fr = frames_at(src, [tt[f] for f in picks])
    H, W = d["frame_hw"]; tiles = []
    for f in picks:
        img = fr.get(tt[f])
        if img is None:
            continue
        img = cv2.resize(img, (W, H)); bx = []
        for tid, o in pf[f].items():
            x1, y1, x2, y2 = (int(v) for v in o["box"]); hit = tid in e["ids"]
            cv2.rectangle(img, (x1, y1), (x2, y2), COL[e["kind"]] if hit else (200, 200, 200), 3 if hit else 1)
            if hit:
                bx.append((x1, y1, x2, y2))
                cv2.putText(img, f"{tid}:{res['roles'].get(tid, {}).get('role')}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[e["kind"]], 2)
        if bx:
            xs = [v for b in bx for v in (b[0], b[2])]; ys = [v for b in bx for v in (b[1], b[3])]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            side = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.6 + 40
            x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            x2, y2 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
            zoom = cv2.resize(img[y1:y2, x1:x2], (360, 360))
        else:
            zoom = np.zeros((360, 360, 3), np.uint8)
        small = cv2.resize(img, (int(W * 360 / H), 360))
        cv2.putText(small, f"t={tt[f]:.1f}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(np.hstack([small, zoom]))
    if tiles:
        sheet = np.vstack(tiles)
        cv2.putText(sheet, f"{e['kind']} dur={e['dur']}s ids={e['ids']}", (5, sheet.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir"); ap.add_argument("out_dir")
    ap.add_argument("--emb", default=None); ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--params", default=None)
    ap.add_argument("--video-root", default=None, help="base folder for relative video paths stored in the caches")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    params = json.loads(a.params) if a.params else None
    rows = []
    for p in sorted(glob.glob(os.path.join(a.cache_dir, "*.pkl"))):
        d = pickle.load(open(p, "rb")); pf, tt = d["per_frame"], d["times"]
        if len(tt) < 10:
            continue
        cam = os.path.basename(p)[:-4]
        vf = p[:-4] + ".valid.npy"
        valid = list(np.load(vf)) if os.path.exists(vf) else None
        app = {k: green_fraction(v) for k, v in d.get("crops", {}).items()}
        res = CS.CubicleProximitySystem(params=params).decide(pf, tt, appearance=app, valid=valid,
                                                              staff_p=staff_probs(p, d, a.emb or a.cache_dir))
        evs = sorted(res["events"], key=lambda e: e["t0"])
        print(f"{cam}: seats={len(res['seats'])} events={len(evs)}", flush=True)
        for n, e in enumerate(evs):
            eid = f"{cam}__{n:02d}"
            rr = [res["roles"].get(i, {}) for i in e["ids"]]
            rows.append(dict(event_id=eid, cam=cam, kind=e["kind"], ids=" ".join(map(str, e["ids"])), seat=e["seat"],
                             t0=round(e["t0"], 1), t1=round(e["t1"], 1), dur=e["dur"],
                             roles=" ".join(str(r.get("role")) for r in rr),
                             p_staff=" ".join(str(r.get("p_staff")) for r in rr)))
            if not a.no_render:
                render(d, res, e, os.path.join(a.out_dir, eid + ".jpg"), a.video_root)
    with open(os.path.join(a.out_dir, "events.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["event_id"]); w.writeheader(); w.writerows(rows)
    print("events", len(rows))


if __name__ == "__main__":
    main()
