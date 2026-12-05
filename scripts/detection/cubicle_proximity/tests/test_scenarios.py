#!/usr/bin/env python3
"""Synthetic scenario tests: every event type must fire on its scenario and stay silent on the
classic false-positive scenarios. A synthetic room = rows of seated students (with keypoints) seen at
a fixed scale per row; extra people are scripted per frame.  Run: python test_scenarios.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cubicle_system as CS  # noqa: E402

FPS = 5.0
SW = 40.0           # body width (px) in row 0
PITCH = 2.4         # seat pitch in body widths


def person(x, y, sw, h_body, jitter=0.0, rng=None):
    """Observation with shoulders at (x, y). h_body = box bottom offset below shoulders (px)."""
    j = (rng.randn(2) * jitter) if rng is not None else np.zeros(2)
    x, y = x + j[0], y + j[1]
    k = np.zeros((17, 3), np.float32)
    k[5] = (x - sw / 2, y, 0.9); k[6] = (x + sw / 2, y, 0.9); k[0] = (x, y - 0.6 * sw, 0.9)
    return dict(box=(x - 0.7 * sw, y - 0.9 * sw, x + 0.7 * sw, y + h_body), head=(x, y - 0.6 * sw), size=sw,
                depth=100.0, spread=10.0, standing=False, conf=0.9, area=0.01, kps=k, vest=0.0)


def room(n_frames, rows=3, cols=6, rng=None):
    """Seated students: tid = 100*row + col. Row r is further away (smaller, higher in image)."""
    seats = {}
    for r in range(rows):
        sw = SW * (0.85 ** r)
        y = 600 - r * 3.0 * SW * (0.85 ** r)
        for c in range(cols):
            seats[100 * r + c] = (200 + c * PITCH * sw + r * 10, y, sw)
    pf = []
    for f in range(n_frames):
        pr = {}
        for tid, (x, y, sw) in seats.items():
            pr[tid] = person(x, y, sw, 1.6 * sw, 0.05 * sw, rng)    # seated: body visible ~1.6 sw below
        pf.append(pr)
    return pf, seats


def staff_p(pf):
    """Appearance-classifier stand-in, one crop per second: tid >= 900 staff, 800-899 candidate visitors,
    others seated candidates (the real classifier: held-out-centre track AUC 0.965)."""
    out = {}
    for f in range(0, len(pf), 5):
        for t in pf[f]:
            out[(f, t)] = 0.95 if t >= 900 else (0.05 if t >= 800 else 0.1)
    return out


def run(pf, use_cls=True):
    times = [i / FPS for i in range(len(pf))]
    return CS.CubicleProximitySystem().decide(pf, times, staff_p=staff_p(pf) if use_cls else None)


def kinds(res):
    return sorted({e["kind"] for e in res["events"]})


def scenario(name, build, expect):
    rng = np.random.RandomState(0)
    pf, seats = room(int(240 * FPS), rng=rng)             # 4 min exam
    build(pf, seats, rng)
    res = run(pf)
    got = kinds(res)
    ok = (set(expect) <= set(got)) if expect else not got
    ok = ok and all(k in expect for k in got)
    print(f"{'PASS' if ok else 'FAIL'}  {name:58s} expect={expect} got={got}")
    return ok


def walk(pf, tid, pts, f0, sw, h_body, rng):
    """Scripted path: list of (x, y) per frame from f0."""
    for i, (x, y) in enumerate(pts):
        if f0 + i < len(pf):
            pf[f0 + i][tid] = person(x, y, sw, h_body, 0.05 * sw, rng)


def lin(a, b, n):
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


# ---------------------------------------------------------------- scenarios
def staff_at_cubicle(pf, seats, rng):
    x, y, sw = seats[2]
    path = lin((x + 8 * sw, y - 1.2 * sw), (x + 0.4 * sw, y - 1.2 * sw), 40) + [(x + 0.4 * sw, y - 1.2 * sw)] * 130 \
        + lin((x + 0.4 * sw, y - 1.2 * sw), (x - 8 * sw, y - 1.2 * sw), 40)
    walk(pf, 900, path, 300, sw, 3.5 * sw, rng)           # standing: body continues far below


def staff_pauses_at_screen(pf, seats, rng):
    """Invigilator walking the aisle stops ~5 s to glance at a student's screen, then moves on."""
    x, y, sw = seats[2]
    path = lin((x + 8 * sw, y - 1.2 * sw), (x + 0.4 * sw, y - 1.2 * sw), 40) + [(x + 0.4 * sw, y - 1.2 * sw)] * 25 \
        + lin((x + 0.4 * sw, y - 1.2 * sw), (x - 8 * sw, y - 1.2 * sw), 40)
    walk(pf, 900, path, 300, sw, 3.5 * sw, rng)


def staff_walks_past(pf, seats, rng):
    x, y, sw = seats[2]
    walk(pf, 900, lin((x + 10 * sw, y - 1.2 * sw), (x - 10 * sw, y - 1.2 * sw), 60), 300, sw, 3.5 * sw, rng)


def staff_group(pf, seats, rng):
    x, y, sw = seats[5]
    ax = x + 4 * sw                                         # aisle beside the last column
    walk(pf, 900, lin((ax, y + 6 * sw), (ax, y - 1.2 * sw), 30) + [(ax, y - 1.2 * sw)] * 120, 200, sw, 3.5 * sw, rng)
    walk(pf, 901, lin((ax + 1.2 * sw, y - 8 * sw), (ax + 1.2 * sw, y - 1.0 * sw), 30) + [(ax + 1.2 * sw, y - 1.0 * sw)] * 120,
         200, sw, 3.5 * sw, rng)


def staff_sitting_long(pf, seats, rng):
    x, y, sw = seats[5]
    ax = x + 4.5 * sw                                       # staff desk beside the rows
    for tid, dx in ((900, 0.0), (901, 1.3 * sw)):
        walk(pf, tid, lin((ax + dx, y + 8 * sw), (ax + dx, y), 30), 300, sw, 3.5 * sw, rng)   # walk in standing
        walk(pf, tid, [(ax + dx, y)] * 600, 330, sw, 1.4 * sw, rng)                               # sit 2 min
        walk(pf, tid, lin((ax + dx, y), (ax + dx, y + 8 * sw), 30), 930, sw, 3.5 * sw, rng)   # leave


def staff_walk_past_together(pf, seats, rng):
    x, y, sw = seats[5]
    ax = x + 4 * sw
    walk(pf, 900, lin((ax, y + 10 * sw), (ax, y - 10 * sw), 50), 200, sw, 3.5 * sw, rng)
    walk(pf, 901, lin((ax + 1.2 * sw, y + 10 * sw), (ax + 1.2 * sw, y - 10 * sw), 50), 200, sw, 3.5 * sw, rng)


def student_moves_into_neighbour(pf, seats, rng):
    x, y, sw = seats[3]
    xn = seats[4][0]
    path = lin((x, y), (xn - 0.25 * PITCH * sw, y), 15) + [(xn - 0.25 * PITCH * sw, y)] * 40 + lin((xn - 0.25 * PITCH * sw, y), (x, y), 15)
    for i, p in enumerate(path):
        pf[600 + i][3] = person(p[0], p[1], sw, 1.6 * sw, 0.05 * sw, rng)


def student_leans_briefly(pf, seats, rng):
    x, y, sw = seats[3]
    xn = seats[4][0]
    path = lin((x, y), (x + 0.45 * (xn - x), y), 5) + lin((x + 0.45 * (xn - x), y), (x, y), 5)
    for i, p in enumerate(path):
        pf[600 + i][3] = person(p[0], p[1], sw, 1.6 * sw, 0.05 * sw, rng)


def row_behind_overlap(pf, seats, rng):
    """Student in the row behind sits up straight / stretches: appears above the front student."""
    x, y, sw = seats[2]
    xb, yb, swb = seats[102]
    for f in range(600, 700):
        pf[f][102] = person(x + 0.1 * sw, y - 1.3 * sw, swb * 1.05, 0.5 * swb, 0.05 * swb, rng)   # cut by partition


def staff_stops_in_row(pf, seats, rng):
    """Client rule: invigilator stops in the row/aisle BESIDE a seated student (not inside the cell) 25 s."""
    x, y, sw = seats[2]
    sx = x + 1.1 * PITCH * sw                              # one seat pitch to the side (next seat position)
    path = lin((x + 9 * sw, y - 1.2 * sw), (sx, y - 1.2 * sw), 30) + [(sx, y - 1.2 * sw)] * 125 \
        + lin((sx, y - 1.2 * sw), (x - 9 * sw, y - 1.2 * sw), 30)
    walk(pf, 900, path, 300, sw, 3.5 * sw, rng)


def staff_patrols_slowly(pf, seats, rng):
    """Client rule: invigilator taking rounds (slow walk along the whole row, ~1 body-width/s) -> no flag."""
    x0, y, sw = seats[0]
    x1 = seats[5][0]
    walk(pf, 900, lin((x0 - 3 * sw, y - 1.2 * sw), (x1 + 3 * sw, y - 1.2 * sw), int(18 * FPS)), 300, sw, 3.5 * sw, rng)


def staff_crowd_three(pf, seats, rng):
    """Client rule: invigilators forming a crowd (3 staff standing together 20 s in the aisle)."""
    x, y, sw = seats[5]
    ax = x + 4 * sw
    for k, tid in enumerate((900, 901, 902)):
        walk(pf, tid, lin((ax + k * sw, y + 8 * sw), (ax + k * 1.1 * sw, y - 1.1 * sw), 30)
             + [(ax + k * 1.1 * sw, y - 1.1 * sw)] * 100, 200, sw, 3.5 * sw, rng)


def student_visits_other_cubicle(pf, seats, rng):
    """Client rule: a candidate leaves their seat, walks to another student's cubicle and stands in it 10 s."""
    xo, yo, swo = seats[0]
    x, y, sw = seats[3]
    for f in range(len(pf)):
        pf[f].pop(0, None)                                 # seat 0's student is the visitor (own track id 800)
        pf[f][800] = person(xo, yo, swo, 1.6 * swo, 0.05 * swo, rng)
    path = lin((xo, yo - 1.2 * sw), (x + 0.3 * sw, y - 1.2 * sw), 25) + [(x + 0.3 * sw, y - 1.2 * sw)] * 50 \
        + lin((x + 0.3 * sw, y - 1.2 * sw), (xo, yo - 1.2 * sw), 25)
    for i, (px, py) in enumerate(path):
        pf[700 + i][800] = person(px, py, sw, 3.5 * sw, 0.05 * sw, rng)   # standing: body continues far below


def nothing(pf, seats, rng):
    pass


if __name__ == "__main__":
    res = [
        scenario("quiet exam (no events)", nothing, []),
        scenario("staff stands in a student's cubicle 26 s", staff_at_cubicle, ["staff_at_cubicle"]),
        scenario("staff pauses 5 s at a screen while passing", staff_pauses_at_screen, []),
        scenario("staff walks past a row (no stop)", staff_walks_past, []),
        scenario("two staff stand together 24 s", staff_group, ["staff_group"]),
        scenario("two staff walk past together", staff_walk_past_together, []),
        scenario("two staff sit together 2 min", staff_sitting_long, ["staff_sitting_long"]),
        scenario("student moves into neighbour's cubicle 8 s", student_moves_into_neighbour, ["student_intrusion"]),
        scenario("student leans toward neighbour 2 s (below persistence)", student_leans_briefly, []),
        scenario("row-behind student appears above front student", row_behind_overlap, []),
        scenario("CLIENT: staff stops in the row beside a student 25 s", staff_stops_in_row, ["staff_at_cubicle"]),
        scenario("CLIENT: staff takes rounds (slow walk along row)", staff_patrols_slowly, []),
        scenario("CLIENT: three staff form a crowd 20 s", staff_crowd_three, ["staff_group"]),
        scenario("CLIENT: candidate walks over, stands in another cubicle 10 s", student_visits_other_cubicle, ["student_intrusion"]),
    ]
    print(f"{sum(res)}/{len(res)} passed")
    sys.exit(0 if all(res) else 1)
