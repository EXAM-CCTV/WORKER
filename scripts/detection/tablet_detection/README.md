# Tablet detection in the pipeline (Tablet-Integration, Dec 2026)

This folder is the Tablet-Detection system (/root/Proximity-script/Tablet-Detection) as the worker runs it. The sections
after this one are the original research README.

| Script code (choose per exam) | Module | What it reports |
|---|---|---|
| `tablet` | `../tablet_det.py` | `TABLET_MISSING` per desk at the end of the exam (folder `tablet_detection`) |
| `phone_tablet` | `../phone_tablet_det.py` + `tablet_veto.py` | phone alerts like `phone`, minus exam tablets (folder `phone_detection`) |

* **Models:** `TabletDetector` (OWLv2 from the local Hugging Face cache + `models/exemplar_bank_v3.npz`,
  `scorer_v1.pkl`, `scorer_emb_v1.pkl`) and YOLO11m persons, loaded once per process
  (`detection_models.TabletBackend`).
* **Logic, `TABLET_MODE=track` (default, client SOP Dec 2026):** assign Tablet from 1 h 30 min before the exam start
  to 15 min after it (exam 08:30 → 07:00–08:45). The tablets are already on the desks. `TabletTracker` (alert mode
  v1) registers each desk tablet after 60 s at one spot and tracks it at 1 frame/s. `TABLET_MISSING` fires when a
  tablet has been off its desk for 120 s with nobody at the seat for 60 s, whoever took it. New desk tablets are
  accepted for the first 90 min. Frame-border, on-screen-text and pile spots never alert, and night-mode frames are
  skipped.
* **Logic, `TABLET_MODE=audit`:** `tablet_audit.register()` / `audit()` / `drop_osd()` / `alert_sheet()` unchanged:
  registration from the start of the assignment, one check just before its end.
* **Registry:** `results/tablet_detection/registry/<device>_<camera no>_registry.json`. `phone_tablet` re-reads it
  every 30 s, and a pipeline restart in the same shift re-uses it.
* **Feeds:** RTSP (continuous producer, shift session) and HLS (held-open stream). `tablet_det.wants()` keeps one
  frame per second in track mode. In audit mode it keeps one every 5 s while registering and checking, and one every
  2 min in between. On HLS, the held-open stream hands on a frame every `HLS_PERSIST_PUSH_INTERVAL` (3 s).
* **Changes to the copied files:** `tablet_monitor.py` loads OWLv2 from the local cache only
  (`TABLET_ALLOW_DOWNLOAD=1` allows a download). `tablet_veto.py` reads the pipeline registry with `key` /
  `ready_at`, reloads it, and uses the model file names above.

---

# Tablet detection & tracking for exam-room CCTV — rule/script approach (no trained detector)

Goal: find every exam tablet in a classroom camera, box it as soon as it appears, keep tracking it for the
whole exam, and raise an alert if a desk's tablet leaves (e.g. a candidate walks out with it).

Main script: `tablet_monitor.py` (one camera per process; file, multi-segment recording, RTSP or HLS).

```bash
P=/root/cctv/script-server/venv/bin/python      # torch + ultralytics + transformers
# live stream
$P tablet_monitor.py --source rtsp://... --fps 1 --events cam.jsonl --evidence-dir ev/cam
# a recorded session (all segments of ONE camera, ordered by the HHMMSS in their names)
$P tablet_monitor.py --source data/CAM_120326.ts data/CAM_130230.ts --fps 1 --camera CAM \
   --events out/CAM.jsonl --evidence-dir out/ev/CAM --out out/CAM.mp4 --snap-every 300
```

## 1. The data and how it was split

`data/` holds 151 `.ts` recordings from 27 cameras at two centres on 2026-11-27 (≈12:03–13:30):

| centre | resolution | classroom cameras | other cameras |
|---|---|---|---|
| 42718 (cubicle lab, desks only) | 352×288 (very low) | LAB1 C02, C05, C07, C11, C13, C14, C15, C16 | observer room, 2 corridors, frisk, entrance, server room, store, UPS room |
| 42729 (lab1 = monitors + keyboards; lab2/3 = open desks) | 640×360 / 640×480 | lab1 cam1–4, lab2 cam1, lab3 cam1–2 | entry 1, entry 2, main entry, pathway |

Split **by camera**, so the test cameras were never seen while building the rules (`work/split.json`):

* **learn** (8 classroom cams): lab2_cam1, lab3_cam1, lab1_cam3, lab1_cam1 (42729); C02, C11, C16, C07 (42718)
* **test** (7 classroom cams): lab3_cam2, lab1_cam2, lab1_cam4 (42729); C13, C15, C14, C05 (42718)
* **other** (12 non-classroom cams): negatives — nothing there should become a desk tablet.

What tablets look like here: a dark (black case) rectangle lying flat on the desk, ~1.7–11 % of the frame
side; sometimes screen-lit (white/pink exam screen), sometimes propped up portrait, often held in hands or
partly under a candidate's head/arms. Look-alikes that matter: **monitor backs** and keyboards (lab1), chair
backs, school bags, orange invigilator **armbands**, white paper, ID cards, and phones.

## 2. Method

Per sampled frame (1 fps is enough; ~45 ms/frame on an NVIDIA L4 incl. the person detector):

1. **Candidates — OWLv2** (`google/owlv2-base-patch16-ensemble`, pretrained, zero-shot, prompt
   "a tablet computer" + 5 contrast prompts). Chosen after a head-to-head on probe frames: COCO YOLO11 has no
   tablet class (calls monitors "tv", some tablets "laptop"); YOLOE text prompt barely fires at 352×288;
   OWLv2 had high recall. Candidate threshold 0.12 (recall first).
2. **Exemplar matching** — each candidate's OWLv2 embedding is compared to a bank of hand-labelled crops from
   the *learn* cameras only (`models/exemplar_bank_v3.npz`: tablets vs the look-alikes above, incl. mined hard
   negatives). kNN similarity to tablets minus similarity to look-alikes.
3. **Scorer + geometry rules** — a 13-feature logistic combination (OWL prompt scores, kNN similarities, size,
   aspect; `models/scorer_v1.pkl`, threshold chosen on leave-one-camera-out at precision ≥ 0.97) plus hard
   gates: size 1.2–13 % of the frame side, aspect ≤ 3.2.
4. **Tracker (two tiers)**
   * *track*: K=3 hits in the last 5 samples → drawn immediately (≈3 s after a tablet appears). Can move.
   * *slot*: a track that stays at one spot for 60 s of visible time = **a desk tablet**. Slots are permanent.
5. **Is the desk tablet still there?** (works when the detector can't see it) — a slot is *present* if any of:
   detected at its spot; **template match** (NCC ≥ 0.55) of the desk patch against its own stored appearance;
   its own tablet seen nearby in use (a moving track that started at this desk).
6. **TABLET_MISSING** fires only when the slot has been absent ≥ 120 s **and** the seat has been empty ≥ 60 s
   (no person box and no pixel motion around the desk). A missing slot stays MISSING until the tablet is
   actually seen there again (→ TABLET_RETURNED). Every alert writes evidence images: full frame, the desk now,
   and the desk when the tablet was last seen.

Events are JSON lines (`SLOT_ESTABLISHED`, `TABLET_MISSING`, `TABLET_RETURNED`, final `SUMMARY` = the
end-of-exam audit: every desk tablet and its state).

## 3. Results

All numbers from footage of 27 Nov 2026; camera split as in section 1.

**Frame level (single frames, held-out test cameras, hand-labelled):** the raw OWLv2 score alone separates tablets from
look-alikes with AUC 0.86 on the learn cameras; exemplar matching raises leave-one-camera-out AUC to 0.99 there. On the 7
unseen test cameras the scorer reaches AUC 0.92; at the operating threshold a single frame finds **~46 % of visible tablet
instances at ~93 % precision** (`work/fit_scorer.py`). Recall per frame is low on purpose: tracking over time fills it in.

**Full exam sessions (`runs_session_v2/`, all 15 classroom cameras, every segment on one clock, 1 fps):**

| | |
|---|---|
| footage | 18.3 h (66,037 frames), 15 cameras |
| desk tablets registered | **107** (identical in the v1 and v2 runs) |
| registered tablets that are real | ~9 in 10 (spot check, 3 busiest cameras: ~40 of 44) |
| false TABLET_MISSING alerts | v1: 2 → **v2: 0** |
| speed | ~45 ms/frame for one stream on an L4 (OWLv2 + YOLO person); 4 streams in parallel ≈ 150 ms/frame each |

**End-of-exam simulation (`work/test_walkaway.py`, real footage, seat frozen at minute 10):** 6/6 correct.

| scenario | lab1_cam4 (640×360) | C02 (352×288) |
|---|---|---|
| student leaves **with** the tablet | MISSING after 2.0 min | MISSING after 4.8 min |
| leaves **without** it | no alert | no alert |
| control (no edit) | no alert | no alert |

**Phone vs tablet (`work/phone_test/RESULTS.md`, 19 frames from the production phone detector):** the phone was **not** called
a tablet in 16/19 (84 %); 3 were (one phone lying on a staff desk, two in hand). In computer-based-test labs (no tablets),
4–11 dark desk objects per frame were accepted as tablets.

**Showcase:** `showcase/index.html` (also `showcase.tar.gz`): 242 full annotated frames from all 15 classroom cameras.

## 4. Known limitations (honest list)

* **~1 in 10 registered tablets is something else** that stays still: white paper, an ID card, a staff armband.
* **Phones:** 3 of 19 phones called tablets; dark desk objects in rooms without tablets are accepted. Fixes: phone crops as
  look-alike negatives, size relative to the nearest person, production phone box as a veto, learn the empty room.
* **Staff are not recognised.** A seated invigilator holding a device became a "desk tablet" in v1; the v2 seat-motion rule
  removed that alert only because the seat is beside a busy aisle. Reuse the armband/vest role logic from `cubicle/`.
* **One frame sees only about half the visible tablets** on an unseen camera; a tablet that is covered all the time can be missed.
* **352×288 cameras (centre 42718):** a tablet is ~15×10 px; MISSING took 4.8 min there in the simulation (vs 2.0 min).
* **Two centres, one day.** A new centre layout needs ~200 labelled crops before it is trusted.
* Burned-in camera text (OSD) is not masked yet.

## 5. Files

| path | what |
|---|---|
| `tablet_monitor.py` | the system (detector, scorer, tracker, alerts, evidence, stream/segment input) |
| `models/` | exemplar banks, logistic scorer |
| `work/split.json` | learn/test/other camera split |
| `work/labels_*.py`, `work/csheets_*` | the hand labels (cluster-level) and the sheets they were made from |
| `work/eval_rules.py`, `work/fit_scorer.py`, `work/loco.py` | frame-level evaluation, scorer fitting, leave-one-camera-out |
| `work/test_walkaway.py` | end-of-exam simulation on real footage (student leaves with / without tablet) |
| `work/review_session.py` | per-camera summary + review sheets of all alerts and slots |
| `runs_session_v2/` | final full-session runs (15 classroom cameras), events, evidence images, annotated videos, review sheets |
| `work/phone_test/` | phone-vs-tablet check |
| `showcase/` | full-frame showcase page (local; shows real candidates, so not published online) |
