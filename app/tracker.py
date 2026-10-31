"""Light IoU tracker (numpy-free, no new dependency). Gives every object a
stable id so the UI logs it once, labels stop flickering, and plate reads can
be fused over time.

Swap point: if you later need robustness to fast motion/occlusion, replace
this class with ByteTrack behind the same `update(dets, frame)` contract."""
import dataclasses
from collections import defaultdict

from app.postprocess import iou


class _Track:
    def __init__(self, tid, det, frame):
        self.id = tid
        self.kind = det.kind
        self.bbox = tuple(float(v) for v in det.bbox)
        self.conf = float(det.confidence)
        self.label_mass = defaultdict(float)
        self.label_mass[det.label] += det.confidence
        self.hits = 1
        self.misses = 0
        self.announced = False
        self.last_det = det
        self.best_score = -1.0
        self.best_crop = None
        self._maybe_crop(det, frame)

    @property
    def label(self):
        return max(self.label_mass, key=self.label_mass.get)

    def _maybe_crop(self, det, frame):
        if frame is None:
            return
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return
        score = det.confidence * ((x2 - x1) * (y2 - y1)) ** 0.5
        if score > self.best_score:
            self.best_score = score
            self.best_crop = frame[y1:y2, x1:x2].copy()

    def update(self, det, frame, alpha, conf_alpha):
        self.bbox = tuple(alpha * n + (1 - alpha) * o for n, o in zip(det.bbox, self.bbox))
        self.conf = conf_alpha * det.confidence + (1 - conf_alpha) * self.conf
        self.label_mass[det.label] += det.confidence
        self.hits += 1
        self.misses = 0
        self.last_det = det
        self._maybe_crop(det, frame)


class IoUTracker:
    def __init__(self, iou=0.3, min_hits=3, max_age=8, coast=1, alpha=0.6, conf_alpha=0.5):
        self.iou_thr = iou
        self.min_hits = min_hits
        self.max_age = max_age
        self.coast = coast
        self.alpha = alpha
        self.conf_alpha = conf_alpha
        self._tracks = []
        self._next = 1

    def reset(self):
        self._tracks, self._next = [], 1

    def best_crop(self, track_id):
        for t in self._tracks:
            if t.id == track_id:
                return t.best_crop
        return None

    def update(self, dets, frame=None):
        """-> (confirmed detections with track ids, ids of tracks that just died)."""
        pairs = []
        for ti, t in enumerate(self._tracks):
            for di, d in enumerate(dets):
                if t.kind != d.kind:
                    continue
                v = iou(t.bbox, d.bbox)
                if v >= self.iou_thr:
                    pairs.append((v, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d, matched = set(), set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self._tracks[ti].update(dets[di], frame, self.alpha, self.conf_alpha)
            matched.add(ti)

        for ti, t in enumerate(self._tracks):
            if ti not in matched:
                t.misses += 1
        for di, d in enumerate(dets):
            if di not in used_d:
                self._tracks.append(_Track(self._next, d, frame))
                self._next += 1

        dead = [t.id for t in self._tracks if t.misses > self.max_age]
        self._tracks = [t for t in self._tracks if t.misses <= self.max_age]

        out = []
        for t in self._tracks:
            if t.hits < self.min_hits or t.misses > self.coast:
                continue
            is_new = (not t.announced) and t.misses == 0
            if is_new:
                t.announced = True
            d = dataclasses.replace(
                t.last_det, label=t.label, confidence=t.conf, bbox=t.bbox,
                track_id=t.id, confirmed=True, is_new=is_new)
            d.extra = dict(t.last_det.extra)
            d.extra["hits"] = t.hits
            d.extra["coasting"] = t.misses > 0
            out.append(d)
        return out, dead
