"""Sticky, weighted camera -> detector sharding for HLS jobs with N detector processes (HLS_DETECTORS).

Every packet of one camera must reach the SAME detector process: each detector keeps the per-camera alert state
(consecutive hits, cooldowns, trackers) in its own memory, so spreading one camera over several detectors would
split that state. Cameras are dealt to the least-loaded detector by weight (proximity is the slow model, so a
proximity camera weighs more) and keep their detector until they leave the job.
"""
import queue as queue_module
import threading
import zlib

DEFAULT_WEIGHTS = "proximity:6,chair_seat:3,missing_candidate:0,default:1"


def parse_weights(spec):
    """"proximity:6,default:1" -> {"proximity": 6.0, "default": 1.0}; bad parts are ignored."""
    out = {}
    for part in (spec or "").split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        try:
            out[k.strip()] = float(v)
        except ValueError:
            continue
    out.setdefault("default", 1.0)
    return out


def cam_key(c):
    return str(c.get("ch_no") or c.get("camera_no") or c.get("camera_id"))


class ShardMap:
    """camera key -> detector index. Stable: a known camera never moves while it stays in the job."""

    def __init__(self, n, weights=None):
        self.n = max(int(n), 1)
        self.w = dict(weights or parse_weights(DEFAULT_WEIGHTS))
        self.of = {}            # key -> detector index
        self.wt = {}            # key -> weight it was assigned with (subtracted on remove)
        self.load = [0.0] * self.n
        self._lock = threading.Lock()

    def weight(self, cfg):
        d = self.w.get("default", 1.0)
        return max(sum(self.w.get(s, d) for s in (cfg.get("enabled_scripts") or [])), 0.1)

    def assign(self, cfgs):
        """Place every camera not placed yet (heaviest first) on the least-loaded detector."""
        with self._lock:
            new = [c for c in cfgs if cam_key(c) not in self.of]
            for c in sorted(new, key=lambda c: (-self.weight(c), cam_key(c))):
                k = cam_key(c)
                i = min(range(self.n), key=lambda j: (self.load[j], j))
                w = self.weight(c)
                self.of[k], self.wt[k] = i, w
                self.load[i] += w

    def remove(self, key):
        with self._lock:
            i = self.of.pop(key, None)
            w = self.wt.pop(key, 0.0)
            if i is not None:
                self.load[i] = max(self.load[i] - w, 0.0)

    def queue_index(self, key):
        i = self.of.get(key)
        if i is None:                       # never placed (should not happen): stable hash, still sticky
            i = zlib.crc32(str(key).encode()) % self.n
        return i

    def counts(self):
        c = [0] * self.n
        for i in self.of.values():
            c[i] += 1
        return c


class ShardRouter:
    """Looks like ONE queue to the capture code (put / qsize), sends each packet to its camera's detector queue.
    put() raises queue.Full exactly like a full mp.Queue, so the capture's drop accounting is unchanged."""

    def __init__(self, queues, shards):
        self.queues = list(queues)
        self.shards = shards
        self.pushed = [0] * len(self.queues)
        self.dropped = [0] * len(self.queues)
        self._lock = threading.Lock()

    def put(self, packet, timeout=None):
        i = self.shards.queue_index(cam_key(packet))
        try:
            self.queues[i].put(packet, timeout=timeout)
        except queue_module.Full:
            with self._lock:
                self.dropped[i] += 1
            raise
        with self._lock:
            self.pushed[i] += 1

    def qsize(self):
        total = 0
        for q in self.queues:
            try:
                total += q.qsize()
            except Exception:
                pass
        return total

    def take_stats(self):
        """[(pushed, dropped, backlog)] per detector since the last call."""
        out = []
        with self._lock:
            for i, q in enumerate(self.queues):
                try:
                    b = q.qsize()
                except Exception:
                    b = -1
                out.append((self.pushed[i], self.dropped[i], b))
                self.pushed[i] = self.dropped[i] = 0
        return out
