"""Independent small-plate search in a user-selected lane, at source resolution."""

import math
from collections import Counter, deque
from dataclasses import replace

import cv2

from app.lane_scan import LaneScan
from app.plate_enhance import context_view, enhance
from app.plate_proposals import stacked_hits
from app.plate_score import view_score
from app.plate_vote import PlateVoter
from app.postprocess import containment, iou
from app.quality import assess, crop_box
from app.stacked_plate import compact_crop, read_stacked, stacked_options
from app.tiling import tile_grid
from app.tilted_plate import read_tilted, tilted_border, upright


def lane_tiles(shape, cfg):
    h, w = shape[:2]
    x, y, r, b = [round(a * n) for a, n in zip(cfg["roi"], (w, h, w, h))]
    width, height = r - x, b - y
    side, overlap = cfg["tile_px"], cfg["overlap"]
    if side < 32 or not 0 <= overlap < 1 or cfg["max_tiles"] < 1:
        raise ValueError("Invalid far tiling parameters")

    def count(length):
        return max(1, math.ceil((length / side - overlap) / (1 - overlap)))

    cols, rows = count(width), count(height)
    # Cap latency without dropping any part of the lane.
    while rows * cols > cfg["max_tiles"]:
        if rows > 1 and (cols == 1 or height / rows <= width / cols):
            rows -= 1
        else:
            cols -= 1
    return [(x + a, y + c, x + d, y + e) for a, c, d, e in tile_grid(height, width, rows, cols, overlap)]


def same_plate(a, b):
    return iou(a, b) >= 0.35 or max(containment(a, b), containment(b, a)) >= 0.75


class MotionTracker:
    """Plate tracker for the far lane. A distant plate is only ~15 px tall and the
    live engine processes a few frames per second, so a moving vehicle's plate
    jumps further than its own height between processed frames and box-overlap
    matching starts a new track (and a new vote) every frame. Match instead on
    distance to a constant-velocity prediction, scaled by plate width, with a
    size-consistency check. Same contract as IoUTracker(min_hits=1, coast=0, alpha=1).
    Only boxes seen in the current frame are returned: predictions are never read."""

    def __init__(self, gate=2.0, min_iou=0.18, max_age=3, max_scale=1.6):
        self.gate, self.min_iou, self.max_age, self.max_scale = gate, min_iou, max_age, max_scale
        self.reset()

    def reset(self):
        self._tracks, self._next = {}, 1

    @staticmethod
    def _center(b):
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2

    def _cost(self, t, box):
        tw, dw = t["box"][2] - t["box"][0], box[2] - box[0]
        if min(tw, dw) <= 0 or max(tw, dw) / min(tw, dw) > self.max_scale:
            return None
        steps = t["misses"] + 1
        (cx, cy), (vx, vy) = self._center(t["box"]), t["v"]
        dx, dy = self._center(box)
        dist = math.hypot(dx - (cx + vx * steps), dy - (cy + vy * steps)) / max(tw, dw)
        if dist <= self.gate or iou(t["box"], box) >= self.min_iou:
            return dist
        return None

    def update(self, dets, frame=None):
        pairs = []
        for tid, t in self._tracks.items():
            for di, d in enumerate(dets):
                c = self._cost(t, d.bbox)
                if c is not None:
                    pairs.append((c, tid, di))
        pairs.sort()
        used_t, used_d, out = set(), set(), []
        for _, tid, di in pairs:
            if tid in used_t or di in used_d:
                continue
            used_t.add(tid)
            used_d.add(di)
            t, box = self._tracks[tid], tuple(float(v) for v in dets[di].bbox)
            steps = t["misses"] + 1
            (ox, oy), (nx, ny) = self._center(t["box"]), self._center(box)
            v = ((nx - ox) / steps, (ny - oy) / steps)
            t["v"] = v if t["hits"] == 1 else tuple(0.5 * a + 0.5 * b for a, b in zip(v, t["v"]))
            t.update(box=box, misses=0, hits=t["hits"] + 1)
            out.append((tid, dets[di]))
        for tid, t in self._tracks.items():
            if tid not in used_t:
                t["misses"] += 1
        for di, d in enumerate(dets):
            if di not in used_d:
                tid, self._next = self._next, self._next + 1
                self._tracks[tid] = {"box": tuple(float(v) for v in d.bbox), "v": (0.0, 0.0), "misses": 0, "hits": 1}
                out.append((tid, d))
        dead = [tid for tid, t in self._tracks.items() if t["misses"] > self.max_age]
        for tid in dead:
            del self._tracks[tid]
        result = []
        for tid, d in out:
            d = replace(d, track_id=tid, confirmed=True, is_new=False)
            d.extra = dict(d.extra)
            result.append(d)
        return result, dead


class FarLane:
    def __init__(self, config, plate_cfg):
        self.stacked = stacked_options(plate_cfg)
        self.cfg = {**config, "stacked": self.stacked, "two_row_max_aspect": plate_cfg["two_row_max_aspect"]}
        self.pp = plate_cfg
        self.quality = dict(
            plate_cfg["quality"], min_width=config["min_width"], min_height=config["min_height"]
        )
        # Never use predicted boxes as OCR observations.
        self.tracker = MotionTracker(gate=config.get("track_gate", 2.0), min_iou=0.18, max_age=3)
        self.history = {}
        self.best = {}
        self.stats = {}
        self.frame_no = 0

        self.scan = LaneScan(self.cfg) if "roll_deg" in config or config.get("auto") else None

    def detect(self, frame, detector, near=(), tracking=True):
        cfg = self.cfg
        tiles = lane_tiles(frame.shape, cfg)
        if self.scan:
            hits, self.stats = self.scan.scan(frame, detector, tiles, near, tracking)
            return self._dedup(hits)
        self.stats = {"tiles": len(tiles), "raw": 0, "candidates": 0}
        hits = []
        batch = cfg["batch_size"]
        for i in range(0, len(tiles), batch):
            boxes = tiles[i : i + batch]
            for p in detector.detect_in_boxes(
                frame, boxes, pad=0, imgsz=cfg["imgsz"], conf=cfg["confidence"]
            ):
                self.stats["raw"] += 1
                x, y, r, b = p.bbox
                if not (0 <= x < r <= frame.shape[1] and 0 <= y < b <= frame.shape[0]):
                    continue
                if r - x > cfg["max_width"] or not 1 <= (r - x) / (b - y) <= 8:
                    continue
                p.extra = {"zone": "far"}
                hits.append(p)
        # A manually saved ROI may have neither auto nor a roll angle.
        hits.extend(d for d in stacked_hits(frame, cfg) if d.extra["rotated_rect"][2] <= cfg["max_width"])
        return self._dedup(hits)

    def _dedup(self, hits):
        kept = []
        # Compact detections also occur on small fragments of a long plate.
        # Keep the full line in that case and preserve the detector score when
        # both sources describe the same two-row plate.
        for p in sorted(hits, key=lambda a: (bool(a.extra.get("compact")), -a.confidence)):
            match = next((k for k in kept if same_plate(p.bbox, k.bbox)), None)
            if match is None:
                kept.append(p)
            elif (p.extra.get("layout") == "two_row" and "layout" not in match.extra
                  and iou(match.bbox, p.bbox) >= .35):
                # Refine the neural box with the measured plate angle.
                match.bbox = p.bbox
                match.extra.update(layout="two_row", rotated_rect=p.extra["rotated_rect"])
            elif (p.extra.get("compact") and match.extra.get("layout") == "two_row"
                  and iou(match.bbox, p.bbox) >= .35):
                match.confidence = max(match.confidence, p.confidence)
                match.extra.pop("border_only", None)
        self.stats["candidates"] = len(kept)
        return kept

    def analyse(self, frame, detector, near, tracking, ocr, rules, large_plates, single_row=None, batch_read=None):
        self.frame_no += 1
        hits = [
            p
            for p in self.detect(frame, detector, near, tracking)
            if self.scan or not any(same_plate(p.bbox, bbox) for bbox in large_plates)
        ]
        if tracking:
            hits, dead = self.tracker.update(hits)
            for tid in dead:
                self.history.pop(tid, None)
                self.best.pop(-tid, None)
        else:
            self.best.clear()
        out, prepared = [], []
        batch = [] if batch_read and tracking and self.scan and len(hits) >= 8 else None
        for d in hits:
            overlap = next((p for p in near if p.kind == "plate"
                            and not p.extra.get("coasting") and same_plate(d.bbox, p.bbox)), None)
            if overlap and (
                overlap.extra.get("plate_confirmed")
                or (not self.scan and overlap.bbox[2] - overlap.bbox[0] > self.cfg["max_width"])
            ):
                continue
            tid = d.track_id
            d.track_id = -tid if tid is not None else None
            d.is_new = False
            d.extra["plate_confirmed"] = False
            if ocr is None:
                d.extra["plate_status"] = "ocr_unavailable"
            else:
                self.read(frame, d, tid, tracking, ocr, rules, single_row, batch, batch_read)
            prepared.append((d, overlap))

        if batch:
            # The first two context views have identical dimensions and are
            # always read. Retry the original crop only for unresolved plates.
            images = [cv2.cvtColor(v, cv2.COLOR_BGR2RGB) for *_, views in batch for v in views[:2]]
            reads = batch_read(images)
            for i, (d, tid, weight, views) in enumerate(batch):
                self._read_views(d, tid, tracking, ocr, rules, weight, views, reads[2*i:2*i+2])

        for d, overlap in prepared:
            if overlap:
                # Preserve vehicle association and track identity if a small crop was rejected.
                if d.extra["plate_confirmed"] or overlap.extra.get("plate_status") in ("too_small", "blurry"):
                    overlap.extra.update(d.extra)
                    overlap.is_new = d.is_new
                continue
            out.append(d)
        return out

    def read(self, frame, d, tid, tracking, ocr, rules, single_row=None, batch=None, batch_read=None):
        cfg = self.cfg
        rect = d.extra.get("rotated_rect")
        tilted = tilted_border(frame, d.bbox) if rect and (rect[4] or rect[2] < self.pp["two_row_max_aspect"] * rect[3]) else None
        if tilted is None and (stacked := compact_crop(frame, d.bbox, rect, self.stacked)) is not None:
            crop, split = stacked
            d.extra.update(layout="two_row", row_split=round(split, 3), roll_deg=round(rect[4], 1) if rect else 0)
            if tracking and self._reuse_stationary(frame, d, tid, rect, crop):
                return
            text, weight = read_stacked(
                crop, self.quality, single_row or ocr, rules, d.extra, batch_read, self.stacked, split=split
            )
            if weight and (tracking or text):
                status = d.extra.get("plate_status")
                self._vote(d, tid, tracking, text, text, weight, crop)
                if not text and not d.extra["plate_confirmed"]:
                    d.extra["plate_status"] = status
            return
        if tilted or (rect and rect[4]):
            rect = tilted or rect
            # A stationary, already-confirmed plate needs no fresh vote until the
            # periodic reread. Compare the actual characters, not box overlap.
            if tracking and self._reuse_stationary(frame, d, tid, rect):
                return
            text, weight, crop = read_tilted(frame, rect, self.quality, single_row or ocr, rules, d.extra)
            if crop is None or (not tracking and not text):
                return
            self._vote(d, tid, tracking, text, text, weight, crop)
            return
        crop = crop_box(frame, d.bbox, self.pp["ocr_pad"])
        if tracking and self.scan and self._reuse_stationary(frame, d, tid, None, crop):
            return
        ok, weight, info = assess(crop, self.quality)
        d.extra["quality"] = info
        if not ok:
            d.extra["plate_status"] = info["reason"]
            return
        # The standard reader still sees its original crop. Small single-row
        # plates get extra horizontal margin and RGB input for fast-plate-ocr.
        views = [crop]
        if cfg["enhance"] and crop.shape[1] / crop.shape[0] >= self.pp["two_row_max_aspect"]:
            views = [context_view(frame, d.bbox, 0.20, 0.03), context_view(frame, d.bbox, 0.14, 0.15), crop]
            if batch is not None:
                batch.append((d, tid, weight, views))
                return
        if not tracking and len(views) == 1:
            views.insert(0, crop_box(frame, d.bbox, 0.02))
        self._read_views(d, tid, tracking, ocr, rules, weight, views)

    def _read_views(self, d, tid, tracking, ocr, rules, weight, views, reads=()):
        cfg, crop = self.cfg, views[-1]
        candidates = []
        for i, view in enumerate(views):
            raw = reads[i] if i < len(reads) else ocr(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
            m = rules.fit(raw.text, raw.alts)
            if m:
                candidates.append((raw, m))
                if tracking and len(candidates) == 2 and candidates[0][1].text == m.text:
                    break
        exact_texts = {m.text for _, m in candidates if not m.cost}
        if tracking and cfg["enhance"] and len(exact_texts) > 1:
            # Two plausible numbers from one small crop can repeat unchanged
            # while parked. Require the original pixels at another scale and a
            # contrast-normalised view to support the same native reading.
            scale = max(1, round(self.quality["norm_width"] / crop.shape[1]))
            enlarged = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            retries = []
            for view in (cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB), enhance(crop, scale)):
                retry = ocr(view)
                fit = rules.fit(retry.text, retry.alts)
                if fit and not fit.cost and fit.text in exact_texts:
                    retries.append((retry, fit))
            if len(retries) != 2 or retries[0][1].text != retries[1][1].text:
                self._vote(d, tid, tracking, None, None, weight, crop)
                if not d.extra["plate_confirmed"]:
                    d.extra["plate_status"] = "uncertain"
                return
            candidates.extend(retries)
        match = None
        if candidates:
            support = Counter(m.text for _, m in candidates)
            raw, match = max(candidates, key=lambda pair: (support[pair[1].text], pair[1].score))
            if support[match.text] == 1 and len(support) > 1:
                weight *= 0.5
        d.extra["plate_raw"] = raw.text
        # A still cannot provide temporal evidence. Require two exact reads
        # with different padding, and reject any conflicting valid string.
        if not tracking:
            exact = [m.text for _, m in candidates if m.cost == 0]
            if len(exact) < 2 or len({m.text for _, m in candidates}) != 1:
                d.extra["plate_status"] = "uncertain" if candidates else "invalid_format"
                return
        native = match.text if match and match.cost == 0 else None
        if cfg["enhance"] and (not match or match.cost > 0):
            alt = ocr(enhance(crop, 4 if crop.shape[1] < 60 else 2))
            better = rules.fit(alt.text, alt.alts)
            if better and (not match or better.cost < match.cost):
                match = better
                candidates.append((alt, better))
                weight *= 0.65
                d.extra["enhanced"] = True
        text = match.text if match else None
        d.extra["frame_ocr_conf"] = view_score(candidates, text)
        score = weight * (match.score if match else 1)
        self._vote(d, tid, tracking, text, native, score, crop)

    def _reuse_stationary(self, frame, d, tid, rect, current=None):
        previous = self.best.get(d.track_id)
        if previous is None or self.frame_no % self.pp["voting"]["reread_every"] == 0:
            return False
        voter, _ = self.history[tid]
        if not voter.stable:
            return False
        if current is None:
            current = upright(frame, rect, pad=(0, 0))
        if previous.shape != current.shape or cv2.absdiff(current, previous).mean() > 2:
            return False
        result = voter.result()
        d.extra.update(plate_status="confirmed", plate_confirmed=True, plate_text=result.text,
                       plate_reads=result.reads, plate_conf=round(result.share, 3), recognition_conf=result.recognition_conf, far_id=d.track_id,
                       roll_deg=round(rect[4], 1) if rect else 0, reused=True, fresh_read=False)
        return True

    def _vote(self, d, tid, tracking, text, native, score, crop):
        cfg = self.cfg
        window = self.pp["voting"]["window"]
        if not tracking or tid not in self.history:
            voter = PlateVoter(
                min_reads=cfg["min_reads"] if tracking else 1,
                min_share=cfg["min_share"],
                window=window,
                invalid_weight=0.25,
            )
            originals = deque(maxlen=window)
            if tracking:
                self.history[tid] = voter, originals
        else:
            voter, originals = self.history[tid]
        # One vote per real frame. Enhanced-only strings cannot be confirmed.
        voter.add(text, score, d.extra.get("frame_ocr_conf"))
        originals.append((native, score, crop.copy()))
        result = voter.result()
        evidence = [(s, img) for raw_text, s, img in originals if raw_text and raw_text == result.text]
        d.extra.update(
            plate_status="reading" if text else "invalid_format",
            plate_reads=result.reads,
            plate_conf=round(result.share, 3), recognition_conf=result.recognition_conf,
            plate_candidate=result.text,
        )
        if tracking:
            self.best.pop(d.track_id, None)
        if result.confirmed and len(evidence) >= (2 if tracking else 1):
            d.extra["far_id"] = d.track_id if tracking else str(d.bbox)
            self.best[d.extra["far_id"]] = max(evidence, key=lambda pair: pair[0])[1]
            d.extra.update(plate_status="confirmed", plate_confirmed=True, plate_text=result.text, fresh_read=text == result.text)
            d.is_new = not voter.announced
            voter.announced = True
