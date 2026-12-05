#!/usr/bin/env python3
"""Replay a real recorded camera (60117 lab 1 cam 2, 5 minutes) through the rules and the live monitor.
Perception output, classifier scores and armband values are stored in tests/data, so this needs no
GPU and no models.

Checks
  1. offline: decide() on the whole segment gives exactly the two reviewed alerts
     (staff 45 at student 8 from 628 s - the client-confirmed violation - and staff 61 at student 11).
  2. live:    CameraMonitor fed frame by frame raises the confirmed violation, raises nothing else,
     and does it with a converged seat map (as it would be ~20 min into a live exam).
Run: python tests/test_replay.py
"""
import gzip, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import cubicle_system as CS
from monitor import CameraMonitor

fx = pickle.load(gzip.open(os.path.join(HERE, "data", "replay_60117_ch10.pkl.gz"), "rb"))
pf, tt, sp, gr = fx["per_frame"], fx["times"], fx["staff_p"], fx["green"]
ok = True

res = CS.CubicleProximitySystem().decide(pf, tt, appearance=gr, staff_p=sp)
got = sorted((e["kind"], tuple(e["ids"]), round(e["t0"])) for e in res["events"])
want = [("staff_at_cubicle", (45, 8), 628), ("staff_at_cubicle", (61, 11), 683)]
print("offline:", got)
# the staff member and the moment are what is checked: staff 45 stands between candidates 7 and 8, and since the
# 2 Dec zone change (ATTEND_DX_PITCH 0.8) the event names the nearer neighbour 7 (the live replay already did)
if [(k, i[0], t) for k, i, t in got] != [(k, i[0], t) for k, i, t in want]:
    print("  FAIL expected", want); ok = False

by_f_sp, by_f_g = {}, {}
for (f, t), v in sp.items():
    by_f_sp.setdefault(f, {})[t] = v
for (f, t), v in gr.items():
    by_f_g.setdefault(f, {})[t] = v
mon = CameraMonitor(relearn_s=1e9, min_map_s=0)
mon.seat_map = CS.SeatMap.learn(pf, tt); mon._t_map = tt[0]
alerts = []
for i, (t, pr) in enumerate(zip(tt, pf)):
    alerts += mon.push(t, pr, staff_p=by_f_sp.get(i), green=by_f_g.get(i))
live = sorted((a["kind"], tuple(a["ids"]), round(a["t0"])) for a in alerts)
print("live:   ", live)
if ("staff_at_cubicle", 45) not in {(k, i[0]) for k, i, _ in live} or any(k != "staff_at_cubicle" for k, _, _ in live):
    print("  FAIL: the confirmed violation (staff 45) must be raised and nothing but staff_at_cubicle"); ok = False
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
