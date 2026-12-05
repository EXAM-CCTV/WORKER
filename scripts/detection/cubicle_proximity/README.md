# Cubicle proximity monitoring

This package watches an exam-hall camera and raises an alert when one of the client's three proximity rules is broken. It is self-contained: it doesn't import anything from the current production pipeline or the research tree. It needs only the model weights listed below. Everything in it has been run and checked in the form it's delivered (see "What I tested").

I'd suggest this order: read this file, run the tests, run it on a few live cameras in shadow mode next to the current system, and only then think about merging.

## What it flags

The client gave us three rules. Translated into what the system checks:

1. **An invigilator stopping at a candidate.** If a staff member stands still next to a seated candidate for 20 seconds or more, it raises `staff_at_cubicle`. "Next to" means either inside the candidate's cubicle or in the row beside it (within about one seat-width sideways, at the same depth in the room). Taking rounds is not flagged: someone walking along the rows is never stationary long enough. Glancing at a screen while passing isn't flagged either.
2. **Invigilators forming a crowd.** Two or more staff standing still together (within about 2.4 body-widths) for 10 seconds or more raise `staff_group`. Two staff sitting together count only after 60 seconds (`staff_sitting_long`). A staff member chatting with someone seated on a chair is not a crowd. That came out of review: those pairs were being flagged and they shouldn't be.
3. **A candidate getting into another candidate's cubicle.** `student_intrusion` covers two cases: a candidate leaning into the neighbouring occupied cubicle for 3 seconds or more, or a candidate who has left their own seat standing inside someone else's cubicle for 5 seconds or more. To be honest about this one: we never had a real example of it in the footage, so it is verified only on synthetic scenes.

Nothing is raised unless an exam is actually running: at least three candidates must be seated in cubicles. That keeps registration and the walk-in period quiet.

## How it works, briefly

For every frame (about 5 per second), `perception.py` runs a YOLO11m person detector with ByteTrack tracking, YOLO11m-pose for keypoints, Depth-Anything-V2 for relative depth, and a simple hi-vis colour check on the torso. This is the same detector, tracker and settings that produced all our evaluation data.

`cubicle_system.py` then does the actual reasoning:

- **Seat map.** It learns where the seats are by watching where people sit still. A seat is the point where a seated person's shoulders are, with its own scale and seat spacing. That is what handles perspective: far rows are small, near rows are big, and every distance is measured in that seat's own units. The map settles within the first couple of minutes of an exam.
- **Standing or sitting.** How far someone's shoulders are above the seated level of the seat they're over. This works even when the desk and partitions hide the legs.
- **Who is staff.** `role_classifier.py` crops each person once a second and scores it with a small classifier on top of CLIP image features. The classifier was trained on about 2,900 people that we labelled by hand from 39 exam centres. Evaluated on centres it had never seen, it identifies 93% of staff, and 86% of the people it calls staff really are staff (AUC 0.965). A few behavioural guards sit on top. For example, someone who sits in the same cubicle for minutes needs a confident score to count as staff. During an event, the staff member also has to *look* like staff in that event's own frames, which catches the tracker swapping IDs between people.
- **Rules with timing.** Each rule has to hold continuously for its duration. Short tracking gaps are bridged, but only if the person reappears where they were.

Many of the decisions above came from mistakes on real footage. The comments in `cubicle_system.py` say why each guard exists; it's worth skimming before changing thresholds.

## Damaged video

A lot of the CCTV we get is damaged, and three things are handled explicitly:

- **Grey frames.** The decoder loses its reference and paints the picture grey. These are detected and skipped (`perception.is_damaged`). Before this check, a grey frame looked like "everyone left the room" and broke every rule. On one test stream a third of all frames were grey.
- **Frozen frames.** The recorder repeats the same picture. Three or more identical frames in a row are treated as "not observed". Without this, a frozen picture of someone walking past turned into a 22-second "stop".
- **Gaps.** A damaged stretch of up to 15 seconds can be bridged and counted, but only if each flagged person reappears within 1.5 body-widths of where they were. Otherwise it is a different person or a passer-by, and the run is split. At least half of every event has to actually be observed.

One caveat for anyone testing on *recorded files*: many DVR recordings don't play at real speed. The clock burnt into the picture can run 0.3× to 3× the video's own time, so a "25 s" event in a file can really be 10 s or 60 s. Live streams don't have this problem, because the system uses wall-clock time.

## In production (script-server)

**Dec 2026 (Tablet-Integration):** the engine is also its own script code, `proximity_cubicle`. An exam chooses it in
its assignment instead of `proximity`, and its alerts are reported as Close Proximity. Nothing global needs to change:
the `proximity` code keeps the default engine, so different exams can run different engines at the same time.
`PROXIMITY_ENGINE=cubicle` still works as described below and turns `proximity` into the cubicle engine on that worker.

This package is wired into the unified detector as a fourth proximity engine. It is **off by default**: production keeps `PROXIMITY_ENGINE=temporal` until the shadow run below is done. To turn it on for a worker, set `PROXIMITY_ENGINE=cubicle` in `script-server/.env` and restart the worker.

What changes when it is on:

- `../proximity_cubicle_det.py` runs the rules. Each camera has its own tracker, `CameraMonitor`, evidence buffer and repeat count. Alerts are saved and reported like every other analytic: the image goes to `results/proximity_detection/`, and the alert kind is in the file name (`..._gpu{N}_staff_at_cubicle_<ts>_<uid>.jpg`).
- `detection_models.CubicleProximityBackend` loads the models and the CLIP classifier once per process. All cameras share them: `perception.PerceptionModels` holds the weights and `perception.CameraTracker` holds each camera's tracker. With `CUBICLE_MODEL_BATCH=1` this gives bit-identical tracks to `Perception.process`. The default of 8 differs only by fp16 rounding, under 2 px.
- `pipeline/master_pipeline.py` gives proximity cameras a continuous feed of up to `CUBICLE_FPS` (default 5) frames/s, shared evenly at the rate the GPU sustains (see "Frame rate and capacity"). That feed goes into `CUBICLE_PROCS` (default 2) detector processes that run only proximity. The camera's other analytics keep their usual pace and detector. All three capture paths are covered:
  - RTSP round-robin: proximity cameras get a held-open producer.
  - Shift session: there is a `cubicle` detector group, sampled every 0.2 s and never held after an alert.
  - HLS: one held-open stream per camera, sampled by stream time, outside the 16-slot rotation.
- The assignment's frequency still applies per event: the same staff member, or the same people, are not re-reported within it. Different people still are.
- Tuning: `PROXIMITY_CUBICLE_PARAMS='{"T_STAFF_AT": 25}'` overrides `P`, and `PROXIMITY_CUBICLE_KINDS` limits which alert kinds are reported.
- Not supported with `UNIFIED_DETECTOR=0` or `UNIFIED_HLS=0`. Those runs log a warning and use the old per-script worker.

### Frame rate and capacity (changed 1 Dec 2026)

**What went wrong on the 1 Dec live test (exam 33, 30 cameras on one L4).** The feed asked for 30 x 5 = 150
frames/s; the GPU did about 6. The queue stayed full, producers raced for its slots, and each camera got
0.15-0.5 frames/s, unevenly (45-150 frames per camera per 5 min) and in bursts. The rules were tuned at 5 fps,
and replaying the 88 reviewed cameras at those rates showed that they keep under half their real events at
0.3 fps (7 of 22 vs 15 of 22 at 2-5 fps). Only 5 of 30 cameras raised anything, and one of them raised 13
repeats.

**What changed.**
- Speed. Depth runs batched on the GPU (`perception.BatchDepth`, the same maps as the pipeline to within 2/255),
  and the CLIP role classifier scores crops in one batch per evaluation, on a per-track cadence: every frame
  while a track is new or undecided, then every 3 s (sure staff) or 6 s (sure candidate). End to end, one
  process went from 10.6 to 20.7 frames/s on an L4. `CUBICLE_BATCH_DEPTH=0` restores the per-frame pipeline.
- Even sharing (`master_pipeline`, `CUBICLE_ADAPTIVE=1`, the default). Each producer paces itself on its queue's
  fill (AIMD): every camera gets the same, evenly spaced rate, the highest the GPU sustains, between
  `CUBICLE_MIN_FPS` (0.2) and `CUBICLE_FPS` (5). It starts at `CUBICLE_START_FPS` (1).
- Rules at sparse feeds (`cubicle_system`). A run bridges `GAP_MISSED_OBS` (2) more missed observations, and its
  duration counts half a frame interval at each end. Stillness compares with the neighbouring frame when frames
  are further apart than `STAT_WIN_S`; before, a sparse feed made everyone "stationary". The ID-switch test is
  timed. At 5 fps these add <= 0.4 s, and the reviewed results, tests and scenarios are unchanged.
- Tracking. ByteTrack's lost-track buffer is a fixed 24 s (`CUBICLE_TRACK_LOST_S`) at any rate. It used to be
  120 frames, which is 4 minutes at 0.5 fps.
- Alerts. The same kind at the same place within the frequency is one event, even under a new track id.
  The status line logs each camera's real fps, with a warning below 0.5.

**Sizing.** About 20 frames/s per L4 for the cubicle engine alone. Aim for >= 1 frame/s per camera, and >= 2 for
the full 5 fps recall: roughly 10-20 proximity cameras per L4, less when the main worker shares the GPU. Below
~0.5 fps the timed rules still lose events. The status line warns when a camera is there.


Tested with Python 3.12 on an NVIDIA L4. `pip install -r requirements.txt` installs everything; the pinned versions are the known-good ones. You also need `ffmpeg` and `ffprobe` on the PATH.

Model weights (set through environment variables if your paths differ):

| What | Default location | Variable |
|---|---|---|
| Person detector YOLO11m | `/root/cctv/monitor_script/models/yolo11m.pt` | `PROX_DET_WEIGHTS` |
| Pose YOLO11m-pose | `/root/cctv/monitor_script/models/yolo11m-pose.pt` | `PROX_POSE_WEIGHTS` |
| Depth-Anything-V2-Small | downloaded by Hugging Face on first use | `PROX_DEPTH_MODEL` |
| CLIP ViT-L/14 (~890 MB) | `~/.cache/clip/ViT-L-14.pt`, downloaded on first use | `CLIP_DOWNLOAD_ROOT` |
| Staff/candidate head | `models/role_head.npz` (included) | — |

The YOLO weights are the ones production already uses. On a machine without internet, copy the CLIP file and the Hugging Face cache over first.

## Running it

One process per camera:

```bash
# live camera (RTSP, HLS .m3u8, HTTP)
python run_camera.py --source "rtsp://user:pass@10.0.0.5/stream1" --camera-id 60117_lab1_cam2

# a recorded file (handy for checking a known incident)
python run_camera.py --source exam.mp4 --camera-id test --start 450 --end 900
```

Everything goes to `output/<camera-id>/`:

- `alerts.jsonl`: one JSON object per alert. It has the kind, the track ids involved, their roles and staff scores, start/end time, duration, the seat, the boxes, and the evidence image name.
- An evidence image per alert: the frame when the event started next to the frame when it was raised, with the people involved boxed.
- `status.log`: a line every 30 s with processing fps, number of people, seats learned, damaged frames skipped and alerts so far.
- With `--record`, also `record_*.pkl` every 15 minutes: everything the system saw. If a live session produces a miss or a false alarm, you can replay it offline with `tools/evaluate_cache.py` and see exactly why.

Things to know about live use:

- The first two minutes of every camera produce no alerts, because the system is learning the seats. Start it before the exam does.
- It analyses 5 frames per second. HLS sends video in bursts of a few seconds, so the reader samples by the stream's own timestamps rather than by arrival time. It keeps at most 10 s of backlog, so a slow GPU means dropped frames, never growing lag. Stream drops are retried with back-off.
- Thresholds can be changed without touching code: `--params '{"T_STAFF_AT": 25}'`. Everything tunable is in `P` at the top of `cubicle_system.py`, with a comment on each.

Cost: one camera process uses about 1.8 GB of GPU memory. On one L4 the pipeline runs at about 12 frames per second when decoding as fast as it can, so roughly two cameras per L4 at 5 fps. Busy rooms with many people cost more, because every person is classified once a second.

## Using it from other code

If production already has its own frame loop, skip `run_camera.py` and use the two classes directly:

```python
from perception import Perception, is_damaged, resize_frame
from role_classifier import RoleClassifier
from monitor import CameraMonitor

perc = Perception()                                    # one per camera (holds the tracker state)
mon = CameraMonitor(role_classifier=RoleClassifier())  # the classifier can be shared between cameras

for wall_time, frame in camera:                        # ~5 frames per second, wall-clock seconds
    frame = resize_frame(frame)
    if is_damaged(frame):
        continue
    present = perc.process(frame)
    for alert in mon.push(wall_time, present, frame=frame):
        send(alert)
```

Two requirements matter here. Time must be real seconds, and it must never go backwards. Each camera must have its own `Perception`, because the tracker state lives in it.

## What I tested

All of these pass on the delivered code:

- `python tests/test_scenarios.py`: 14 synthetic scenes, one per rule plus the classic false-alarm situations. These are walking past, a brief lean, taking rounds, two staff walking past together, and someone in the row behind who only *appears* to be in the cubicle. No GPU needed.
- `python tests/test_replay.py`: five minutes of a real camera (60117, lab 1) replayed through the rules and through the live monitor. This is the camera where the client confirmed a violation (an invigilator standing at a candidate's cubicle at about 628 s); both paths must raise it. No GPU needed.
- `python tests/test_models.py`: all models load, perception runs, and the classifier tells a known invigilator (p = 0.85) from a known candidate (p = 0.01) on real crops. Needs the GPU and weights.

Beyond the tests, I ran the whole thing end to end:

- On the raw recording of that camera (450–900 s) from a file: two alerts. One is the client-confirmed violation (about 36 s by the clock in the picture). The other is a second staff member standing beside a candidate at the back for about 29 s, which is also real.
- On the same recording re-streamed in real time as a live HLS feed: it raised the same violation through the live path. This covers the threaded reader, wall-clock timing, damaged-frame skipping, alert, evidence image, recording and clean shutdown.
- The rules and tools in this package reproduce the research system's results on all 88 evaluation cameras.

## How well it works

Every alert was looked at by eye. The images and my verdicts are in `evaluation/` (`verdicts.csv` lists every alert with what is seen in it).

| Footage | Alerts | Real | Borderline or unclear | Wrong |
|---|---|---|---|---|
| 57 cameras, 5 min each, 39 centres (the classifier never saw the camera's own centre) | 12 | 12 | 0 | 0 |
| 31 cameras, 15 min each, centres never used in training | 13 | 11 | 2 | 0 |

The two in question: an invigilator standing right next to a candidate for about 20 s while on the phone (by the rule this is a stop; whether the client wants it is their call), and a staff member *sitting* beside a candidate at the computer for over a minute, apparently helping.

For comparison, the current production system flags 4.3% of the clips our annotators marked as false alarms; this system flags 0.2%.

Please read these numbers with three caveats:

- **I tuned the system on this same footage and judged the alerts myself.** Precision on new footage, judged by someone else, will be lower. That's what the shadow run is for.
- **It misses things.** Searching the 57 cameras with a deliberately loose version of the rules, I estimate it catches about 11 of every 15 real incidents. The misses:
  - a tiny, half-hidden staff member in a far corner;
  - a group near a door where the tracker kept swapping IDs between people;
  - a short two-person group split by a gap;
  - someone standing behind a partition, which can't be told apart from a person in the next row.
- **Durations right at the threshold are fragile on bad video.** The confirmed 60117 incident is about 24 s long against a 20 s threshold. Across four decodes of the same damaged recording, three raised it.

## Before merging into production

What I'd want to see first:

1. **A shadow run.** Run it next to production on a handful of live cameras for a few exam shifts, alerting nobody, with `--record` on. Then have someone other than me review every alert from both systems.
2. **Check the alert volume against what the review team can handle.** If it's too chatty, raise `T_STAFF_AT`. Every 5 seconds of threshold changes a lot on these rooms.
3. **Decide with the client** whether staff seated beside a candidate (helping with the computer) should alert. At the moment it can.
4. **Map `alerts.jsonl` onto production's alert format.**

## Retraining the staff/candidate classifier

Only needed if it starts doing badly on a new kind of venue (different uniforms, lighting and so on).

1. `tools/extract_cache.py` runs perception over recorded segments once and saves the result.
2. `tools/embed_crops.py` adds the CLIP features.
3. Label people as staff or candidate per track. The format is `training/person_labels.csv`, which holds our 3,033 labels. Those labels refer to caches that are not shipped here, because of their size.
4. `tools/train_role_head.py labels.csv emb_dir/` prints the accuracy on held-out centres and writes `models/role_head.npz`.

`tools/evaluate_cache.py` re-runs the rules over any cached segments or live recordings and draws every alert, which is the fastest way to see what a threshold change does.

## Files

```
run_camera.py          command line: one camera, live or file -> alerts + images (+ recording)
monitor.py             CameraMonitor: rolling buffer, seat-map learning, evaluation every 10 s, one alert per event
perception.py          detector + tracker + pose + depth + hi-vis; damaged-frame check
cubicle_system.py      seat map, roles, the rules; every threshold in P
role_classifier.py     staff/candidate classifier (CLIP + models/role_head.npz), green-armband cue
models/role_head.npz   classifier weights (plain numbers, no pickle)
requirements.txt
tests/                 synthetic scenes, real-camera replay, model smoke test (+ small data files)
tools/                 extract_cache, embed_crops, evaluate_cache, train_role_head
evaluation/            every alert from the evaluation runs, with images and verdicts
training/              the person labels the classifier was trained on
```

The research history (earlier versions, the labelling tool and the full caches) lives in `/root/Proximity-script/cubicle/` on GPUInfer02 if anyone needs to dig further.
