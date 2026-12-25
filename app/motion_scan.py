"""Low-latency moving plate scans, independent of vehicle and face inference."""

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from app.config import default_profile
from app.far_detection import FarLane
from app.motion_ocr import read_line
from app.plate_proposals import border_hits, stacked_hits
from app.plate_rules import PlateRules
from app.quality import crop_box
from app.types import Detection

log = logging.getLogger(__name__)


@dataclass
class Passage:
    detection: Detection
    evidence: np.ndarray
    patch: np.ndarray


class MotionScan:
    """Search changed areas at source resolution and corroborate exact reads by time."""

    def __init__(self, profile, reader, detector=None):
        self.options = {**default_profile()["motion"], **profile.get("motion", {})}
        far = {**default_profile()["far"], **profile.get("far", {})}
        self.lane = FarLane(far, profile["plate"])
        self.rules = PlateRules(profile["plate"]["rules"])
        self.reader, self.detector = reader, detector
        self.reset()

    def reset(self):
        self.previous = self.key = self.last_time = None
        self.cursor = 0
        self.history = {}
        self.stats = {"frames": 0, "regions": 0, "reads": 0, "confirmed_reads": 0}

    def regions(self, frame, zone):
        """Group nearby changed pixels. Padding keeps the current plate intact."""
        h, w = frame.shape[:2]
        left, top, right, bottom = [
            round(n * v) for n, v in zip((w, h, w, h), zone["roi"])
        ]
        roi = frame[top:bottom, left:right]
        if not roi.size:
            return []
        cfg = self.options
        ratio = min(1.0, cfg["motion_width"] / max(roi.shape[:2]))
        small = cv2.resize(
            roi, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_LINEAR
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, gray
        if previous is None:
            return []
        diff = cv2.absdiff(gray, previous)
        changed = cv2.threshold(diff, cfg["min_change"], 255, cv2.THRESH_BINARY)[1]
        if not cv2.countNonZero(changed):
            return []
        radius = max(1, round(self.lane.cfg["min_width"] * ratio / 2))
        mask = cv2.dilate(changed, np.ones((2 * radius + 1,) * 2, np.uint8))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        boxes = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            x, y, a, b = cv2.boundingRect(contour)
            if cv2.countNonZero(changed[y : y + b, x : x + a]) < cfg["min_pixels"]:
                continue
            pad = max(
                self.lane.cfg["min_width"], round(max(a, b) * cfg["padding"] / ratio)
            )
            boxes.append(
                (
                    max(left, left + round(x / ratio) - pad),
                    max(top, top + round(y / ratio) - pad),
                    min(right, left + round((x + a) / ratio) + pad),
                    min(bottom, top + round((y + b) / ratio) + pad),
                )
            )
            if len(boxes) >= cfg["max_regions"]:
                break
        return boxes

    def candidates(self, frame, boxes):
        h, w = frame.shape[:2]
        missing, proposals = [], []
        for x, y, r, b in boxes:
            if frame[y:b:4, x:r:4].std() < self.lane.stacked["min_contrast"]:
                continue
            cfg = {
                **self.lane.cfg,
                "min_strokes": self.options["min_strokes"],
                "bright_borders": self.options["bright_borders"],
                "roi": [x / w, y / h, r / w, b / h],
            }
            hits = list(border_hits(frame, cfg)) + list(stacked_hits(frame, cfg))
            # Reject contours formed by the search window itself.
            hits = [
                d
                for d in hits
                if d.bbox[2] - d.bbox[0] < r - x - 1
                and d.bbox[3] - d.bbox[1] < b - y - 1
            ]
            proposals.extend(hits)
            if not hits:
                missing.append((x, y, r, b))
        # Bound the neural fallback independently of the number of contours.
        if self.detector is not None and not any(
            d.extra.get("layout") != "two_row" for d in proposals
        ):
            search = missing or boxes
            index = self.stats["frames"] % len(search)
            box = (
                (0, 0, w, h)
                if max(w, h) <= self.lane.cfg["imgsz"] * 2
                and self.lane.cfg.get("roi") == [0, 0, 1, 1]
                else search[index]
            )
            cfg = self.lane.cfg
            for hit in self.detector.detect_in_boxes(
                frame,
                [box],
                pad=0,
                imgsz=cfg["imgsz"],
                conf=cfg["confidence"],
            ):
                x, y, r, b = hit.bbox
                if r - x >= cfg["min_width"] and b - y >= cfg["min_height"]:
                    hit.extra = {
                        "zone": "far",
                        "rotated_rect": ((x + r) / 2, (y + b) / 2, r - x, b - y, 0),
                    }
                    proposals.append(hit)
        # Read high-confidence boxes first and prefer larger text at equal scores.
        proposals.sort(key=lambda d: -d.extra["rotated_rect"][2])
        return self.lane._dedup(proposals)

    def observe(self, d, stamp, crop, frame):
        """Use the exact text as identity across jumps larger than box overlap."""
        text = d.extra["plate_text"]
        x, y, r, b = d.bbox
        width = max(r - x, b - y)
        point = ((x + r) / 2, (y + b) / 2)
        votes = self.history.setdefault(
            text, deque(maxlen=max(2, self.lane.cfg["min_reads"]))
        )
        if votes:
            last, center, old_width, *_ = votes[-1]
            if stamp <= last:
                return None
            distance = math.dist(center, point)
            if max(old_width, width) > self.options["max_scale"] * min(
                old_width, width
            ) or distance > max(width, old_width) * (
                1 + self.options["widths_per_second"] * (stamp - last)
            ):
                votes.clear()
        quality = d.extra["quality"]["sharpness"]
        votes.append(
            (
                stamp,
                point,
                width,
                quality,
                crop,
                d.extra.get("recognition_conf"),
                d.extra.get("source_support", True),
            )
        )
        if len(votes) < votes.maxlen or not any(v[-1] for v in votes):
            return None
        shift = math.dist(votes[0][1], point)
        if max(shift, abs(width - votes[0][2])) < width * self.options["min_travel"]:
            return None
        elapsed = stamp - votes[0][0]
        best = max(votes, key=lambda item: item[3])[4]
        scores = [v[5] for v in votes if v[5] is not None]
        d.extra.update(
            text=text,
            plate_reads=len(votes),
            motion=True,
            motion_step=tuple(
                round((a - b) / (len(votes) - 1)) for a, b in zip(point, votes[0][1])
            ),
            read_span_ms=round(elapsed * 1000),
            recognition_conf=round(sum(scores) / len(scores), 4) if scores else None,
        )
        patch = crop_box(frame, d.bbox)
        if not patch.size:
            return None
        self.stats.update(
            confirmed_reads=self.stats["confirmed_reads"] + 1,
            read_span_ms=d.extra["read_span_ms"],
        )
        return Passage(d, best, cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))

    def scan(self, frame, zone, stamp, publish=None):
        key = (frame.shape, tuple(zone["roi"]), zone.get("roll_deg"), zone.get("auto"))
        if key != self.key or (
            self.last_time is not None
            and stamp - self.last_time > self.options["window_s"]
        ):
            self.reset()
            self.key = key
        if self.last_time is not None and stamp <= self.last_time:
            return []
        self.last_time = stamp
        for text, votes in list(self.history.items()):
            while votes and stamp - votes[0][0] > self.options["window_s"]:
                votes.popleft()
            if not votes:
                del self.history[text]
        self.lane.cfg["roi"] = zone["roi"]
        boxes = self.regions(frame, zone)
        self.stats.update(frames=self.stats["frames"] + 1, regions=len(boxes))
        results = []
        if not boxes:
            self.cursor = 0
            return results
        self.lane.best.clear()
        read = self.reader.read_detailed
        started = time.monotonic()
        candidates = self.candidates(frame, boxes)
        # Resume at the first skipped rank on the next capture, so a large
        # foreground vehicle cannot consume every frame's OCR budget.
        start = self.cursor if self.cursor < len(candidates) else 0
        self.cursor = 0
        for i, d in enumerate(candidates[start:] + candidates[:start]):
            if i >= self.options["max_candidates"] or (
                i
                and publish
                and (time.monotonic() - started) * 1000 > self.options["work_budget_ms"]
            ):
                self.cursor = (start + i) % len(candidates)
                break
            _, _, width, height, _ = d.extra["rotated_rect"]
            if width / height > self.lane.stacked["max_aspect"]:
                crop = read_line(
                    frame, d, self.lane.quality, self.rules, self.reader, self.options
                )
                if crop is None:
                    continue
            else:
                d.extra["plate_confirmed"] = False
                # Image mode requires corroboration across crops. These are only
                # per-frame candidates until separate capture times agree.
                self.lane.read(
                    frame,
                    d,
                    None,
                    False,
                    read,
                    self.rules,
                    read,
                    batch_read=self.reader.read_batch,
                )
                if not d.extra["plate_confirmed"]:
                    continue
                crop = self.lane.best[d.extra["far_id"]]
            self.stats["reads"] += 1
            passage = self.observe(d, stamp, crop, frame)
            if passage:
                results.append(passage)
                if publish:
                    publish(passage)
        return results


class MotionWorker(threading.Thread):
    """Keep the latest frame and a short burst only during unconfirmed reads."""

    def __init__(self, pipe, state, reader):
        super().__init__(daemon=True, name="moving-plates")
        self.pipe, self.state, self.reader = pipe, state, reader
        self.options = {**default_profile()["motion"], **pipe.profile.get("motion", {})}
        self.condition = threading.Condition()
        self.pending = {}
        self.burst = deque(maxlen=self.options["burst_frames"])
        self.sampling = False
        self.key = self.slot = None
        self.generation = 0
        self.stats = {}

    def clear(self):
        with self.condition:
            self.generation += 1
            self.key = self.slot = None
            self.pending.clear()
            self.burst.clear()
            self.sampling = False
            self.stats = {}

    def offer(self, frame, seq):
        zone = self.state.zone
        if not zone["enabled"] or getattr(self.state, "enroll", None):
            if self.key is not None:
                self.clear()
            return
        with self.condition:
            key = (self.reader.url, zone, frame.shape)
            if key != self.key:
                self.clear()
                self.key = key
            self.slot = (self.generation, seq, frame, zone, time.monotonic())
            if self.sampling and len(self.burst) < self.burst.maxlen:
                self.burst.append(self.slot)
            self.condition.notify()

    def take(self, now):
        """Bridge OCR gaps for a fast pass. Never let slow inference backlog the stream."""
        while self.burst:
            sample = self.burst.popleft()
            if (now - sample[-1]) * 1000 <= self.options["burst_age_ms"]:
                if sample is self.slot:
                    self.slot = None
                return sample
        sample, self.slot = self.slot, None
        return sample

    def drain(self):
        with self.condition:
            if self.key and (
                self.key[:2] != (self.reader.url, self.state.zone)
                or not self.reader.ok
                or self.reader.sync
                or getattr(self.state, "enroll", None)
            ):
                self.clear()
            results = list(self.pending.values())
            self.pending.clear()
            return results

    def publish(self, version, result):
        with self.condition:
            if version != self.generation:
                return
            text = result.detection.extra["plate_text"]
            if (
                text not in self.pending
                and len(self.pending) >= self.options["max_pending"]
            ):
                self.pending.pop(next(iter(self.pending)))
            self.pending[text] = result

    def run(self):
        # Avoid starting a second model on upload-only and offline sessions.
        with self.condition:
            while self.slot is None and not self.reader.stop:
                self.condition.wait(0.2)
        if self.reader.stop:
            return
        from app.detectors.plate import PlateDetector, PlateReader

        try:
            # Keep OCR and mutable Ultralytics predictors off the main pipeline.
            # ONNX sessions accept concurrent inferences with per-call tensors.
            ocr = PlateReader(self.pipe.cfg.ocr_model)
            detector = None
            if self.options["neural_fallback"]:
                if str(self.pipe.cfg.plate_weights).lower().endswith(".onnx"):
                    detector = self.pipe.plates
                else:
                    detector = PlateDetector(
                        self.pipe.cfg.plate_weights, self.pipe.cfg.conf_plate
                    )
            scanner = MotionScan(self.pipe.profile, ocr, detector)
        except Exception:
            log.exception("Moving-plate worker unavailable")
            self.stats = {"error": "initialization"}
            return
        generation, last_seq = None, None
        while not self.reader.stop:
            with self.condition:
                if self.slot is None:
                    self.condition.wait(0.2)
                    continue
                version, seq, frame, zone, stamp = self.take(time.monotonic())
                self.sampling = True
            if version != generation:
                scanner.reset()
                generation, last_seq = version, None
            if seq == last_seq:
                continue
            last_seq = seq
            try:
                before = scanner.stats["reads"]
                results = scanner.scan(
                    frame,
                    zone,
                    stamp,
                    lambda result, v=version: self.publish(v, result),
                )
            except Exception:
                scanner.reset()
                with self.condition:
                    self.burst.clear()
                    self.sampling = False
                log.exception("Moving-plate scan failed")
                self.stats = {"error": "scan"}
                continue
            elapsed = time.monotonic() - stamp
            with self.condition:
                if version != self.generation:
                    continue
                if scanner.stats["reads"] == before or results:
                    self.burst.clear()
                    self.sampling = False
                self.stats = {
                    **scanner.stats,
                    "processing_ms": round(elapsed * 1000, 1),
                }
