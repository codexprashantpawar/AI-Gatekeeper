"""detect -> clean-up -> (track) -> plate OCR -> temporal fusion.

Image mode : analyse(frame, tracking=False)  - stateless, each plate read once.
Video mode : analyse(frame, tracking=True)   - ids, one log entry per object,
             plate text confirmed by voting across frames.
Call reset() when the source changes (new video / camera).

Dependencies are injectable so the whole flow is unit-testable with stubs."""
import logging
import time

import cv2

from app.config import default_profile, load_profile, settings
from app.far_detection import FarLane
from app.plate_enhance import context_view
from app.plate_rules import PlateRules
from app.plate_score import view_score
from app.plate_vote import PlateVoter
from app.postprocess import _area, nms, suppress
from app.quality import assess, crop_box
from app.roi import load_zone, validate_zone
from app.stacked_plate import compact_crop, read_stacked, stacked_options
from app.tiling import detect_tiled
from app.tilted_plate import read_tilted, tilted_border
from app.tracker import IoUTracker
from app.types import PlateRead
from app.vehicle_types import vehicle_labels, vehicle_type

log = logging.getLogger("gate_ai.pipeline")
_UNSET = object()


def _center_inside(inner, outer):
    cx = (inner[0] + inner[2]) / 2
    cy = (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


class Pipeline:
    def __init__(self, objects=None, plates=None, reader=_UNSET, profile=None, cfg=None):
        self.cfg = cfg or settings
        self.profile = profile or load_profile(self.cfg.profile_path)
        self.det_cfg = self.profile["detector"]
        self.pp = self.profile["plate"]
        self.stacked = stacked_options(self.pp)
        self.vehicle_labels = vehicle_labels(self.det_cfg)
        floor = min([self.det_cfg["default_conf"], *self.det_cfg["class_conf"].values()])

        if objects is None:
            from app.detectors.hf_objects import HFObjectDetector, YoloObjectDetector
            m = self.cfg.hf_object_model
            if m.endswith(".pt"):
                objects = YoloObjectDetector(m, floor, vehicle_labels=self.vehicle_labels)
            else:
                objects = HFObjectDetector(m, floor, fp16=self.cfg.hf_fp16, vehicle_labels=self.vehicle_labels)
        if plates is None:
            from app.detectors.plate import PlateDetector
            if str(self.cfg.plate_weights).lower().endswith(".onnx"):
                from app.detectors.plate_onnx import OnnxPlateDetector
                plates = OnnxPlateDetector(self.cfg.plate_weights, self.cfg.conf_plate)
            else:
                plates = PlateDetector(self.cfg.plate_weights, self.cfg.conf_plate)
        if reader is _UNSET:
            try:
                from app.detectors.plate import PlateReader
                reader = PlateReader(self.cfg.ocr_model)
            except Exception as e:   # keep boxes working if OCR is missing
                log.warning("Plate OCR unavailable (%s): plates will be boxed but not read", e)
                reader = None
        self.objects, self.plates, self.reader = objects, plates, reader

        self.rules = PlateRules(self.pp["rules"])
        self.tracker = IoUTracker(**self.profile["tracking"])
        self.voters = {}
        self.timings = {}
        self.last_objs = []
        self._frame_no = 0
        self._last_event = {}
        self.far = None
        default_zone = self.profile.get("far", {"enabled": False, "roi": [0, 0, 1, 1]})
        self.zone = load_zone(self.profile, self.cfg) if profile is None else validate_zone(default_zone)
        self.reset()

    def set_zone(self, zone):
        zone = validate_zone(zone)
        if self.zone != zone:
            self.zone = zone
            self._reset_lane()

    def _reset_lane(self):
        self.far = None
        if self.zone["enabled"]:
            config = {**default_profile()["far"], **self.profile.get("far", {}), **self.zone}
            self.far = FarLane(config, self.pp)
        self.diagnostics = {}

    def best_plate(self, d):
        if self.far and d.extra.get("zone") == "far" and d.extra.get("plate_confirmed"):
            return self.far.best.get(d.extra.get("far_id", d.track_id))
        if d.extra.get("plate_confirmed"):
            return self._upright.get((d.track_id, d.extra["plate_text"]))
        return None

    def reset(self):
        """Forget tracks, plate votes and cooldowns (call when the source changes)."""
        self._reset_lane()
        self.tracker.reset()
        self.voters.clear()
        self._upright = {}
        self._slow_live = False
        self._last_event.clear()
        self._frame_no = 0

    @staticmethod
    def _ms(t0):
        return round((time.perf_counter() - t0) * 1000, 1)

    # ------------------------------------------------------------------
    def analyse(self, frame, tracking=None, *, live=False):
        tracking = self.cfg.tracking_enabled if tracking is None else bool(tracking)
        self._frame_no += 1
        tm = {}

        t = time.perf_counter()
        fast = live and (self._slow_live or getattr(self.cfg, "live_fast", False) or
                         bool(self.zone["enabled"] and ("roll_deg" in self.zone or self.zone.get("auto"))))
        objs = self._detect_objects(frame, tracking, fast)
        self.last_objs = objs
        tm["objects_ms"] = self._ms(t)
        if live and not fast and self._frame_no > 1 and tm["objects_ms"] > 800:
            self._slow_live = True

        t = time.perf_counter()
        dets = objs + self._detect_plates(frame, objs)
        large_plates = [d.bbox for d in dets if d.kind == "plate" and
                        d.bbox[2] - d.bbox[0] > self.far.cfg["max_width"]] if self.far else []
        tm["plate_det_ms"] = self._ms(t)

        t = time.perf_counter()
        if tracking:
            dets, dead = self.tracker.update(dets, frame)
            for tid in dead:
                self.voters.pop(tid, None)
            if dead:
                self._upright = {k: v for k, v in self._upright.items() if k[0] not in dead}
        else:
            self._upright.clear()
            for d in dets:
                d.is_new = True
        tm["track_ms"] = self._ms(t)

        self._link_plates(dets)

        t = time.perf_counter()
        self._read_plates(frame, dets, tracking)
        tm["ocr_ms"] = self._ms(t)

        lane = {"enabled": self.far is not None, "roi": self.zone["roi"]}
        if self.far:
            t = time.perf_counter()
            try:
                hits = self.far.analyse(frame, self.plates, dets, tracking,
                                        self._ocr if self.reader is not None else None, self.rules, large_plates, single_row=self._read_once,
                                        batch_read=getattr(self.reader, "read_batch", None))
                dets.extend(hits)
                self._link_plates(dets)
                lane.update(self.far.stats)
            except Exception as e:
                # An optional lane failure must never discard the standard results.
                log.exception("Far lane failed")
                self._reset_lane()
                lane["error"] = type(e).__name__
            tm["far_ms"] = self._ms(t)
        tm["total_ms"] = round(sum(tm.values()), 1)
        self.timings = tm
        self.diagnostics = {
            "resolution": [frame.shape[1], frame.shape[0]], "vehicles": sum(d.kind == "vehicle" for d in objs),
            "lane": lane, "timings": tm, "fast_live": fast, "ocr_available": self.reader is not None,
            "plates": [{"zone": d.extra.get("zone", "standard"),
                        "roll_deg": d.extra.get("roll_deg"),
                        "layout": d.extra.get("layout"), "row_split": d.extra.get("row_split"),
                        "vehicle_type": d.extra.get("vehicle_type"),
                        "size": [round(d.bbox[2]-d.bbox[0]), round(d.bbox[3]-d.bbox[1])],
                        "detector_conf": round(d.confidence, 4),
                        "recognition_conf": d.extra.get("recognition_conf"),
                        "agreement": d.extra.get("plate_conf"),
                        "refined": bool(d.extra.get("refined")),
                        "status": d.extra.get("plate_status"), "reads": d.extra.get("plate_reads", 0),
                        "sharpness": d.extra.get("quality", {}).get("sharpness")}
                       for d in dets if d.kind == "plate"]}
        return dets

    def _detect_objects(self, frame, tracking, fast=False):
        tl = self.det_cfg.get("tiling") or {}
        use_tiles = tl.get("enabled_video" if tracking else "enabled", False)
        raw = detect_tiled(self.objects.detect, frame, tl) if use_tiles and not fast \
            else self.objects.detect(frame)
        return suppress(raw, self.det_cfg, frame.shape)

    # ---- plates --------------------------------------------------------
    @staticmethod
    def _owner(plate, vehicles):
        inside = [v for v in vehicles if _center_inside(plate.bbox, v.bbox)]
        return min(inside, key=lambda v: _area(v.bbox)) if inside else None

    def _plate_ok(self, plate, vehicle):
        va = _area(vehicle.bbox)
        return va > 0 and _area(plate.bbox) / va <= self.pp["max_plate_to_vehicle_area"]

    def _detect_plates(self, frame, objs):
        pp = self.pp
        vehicles = [d for d in objs if d.kind == "vehicle"]
        cands = []
        if pp["search_in_crops"]:
            searchable = [v for v in vehicles
                          if v.bbox[2] - v.bbox[0] >= pp["min_vehicle_px"]
                          or (v.bbox[2] - v.bbox[0] >= pp["quality"]["min_width"]
                              and v.bbox[3] - v.bbox[1] >= pp["min_vehicle_px"])]
            found = self.plates.detect_in_boxes(
                frame, [v.bbox for v in searchable],
                pad=pp["vehicle_pad"], imgsz=pp["crop_imgsz"])
            for p in found:
                v = searchable[p.extra.pop("src_box")]
                if self._plate_ok(p, v):
                    cands.append(p)
        else:
            for p in self.plates.detect(frame):
                v = self._owner(p, vehicles)
                if v is None:
                    if pp["require_vehicle"]:
                        continue
                elif not self._plate_ok(p, v):
                    continue
                cands.append(p)
        return nms(cands, pp["nms_iou"])

    def _link_plates(self, dets):
        vehicles = [(i, d) for i, d in enumerate(dets) if d.kind == "vehicle"]
        for p in dets:
            if p.kind != "plate":
                continue
            inside = [(i, v) for i, v in vehicles if _center_inside(p.bbox, v.bbox)]
            if inside:
                i, v = min(inside, key=lambda iv: _area(iv[1].bbox))
                p.linked_vehicle = i
                p.extra["vehicle_type"] = vehicle_type(v.label, self.vehicle_labels)
                if v.track_id is not None:
                    p.extra["vehicle_track_id"] = v.track_id

    def _read_once(self, img) -> PlateRead:
        rd = getattr(self.reader, "read_detailed", None)
        return rd(img) if rd else PlateRead(str(self.reader.read(img)))

    def _ocr(self, crop) -> PlateRead:
        """Single-row plates are read whole; near-square (two-row) plates are
        split into rows and concatenated."""
        h, w = crop.shape[:2]
        if w / h >= self.pp["two_row_max_aspect"]:
            return self._read_once(crop)
        mid, ov = h // 2, max(1, int(h * 0.04))
        a, b = self._read_once(crop[: mid + ov]), self._read_once(crop[mid - ov:])
        alts = None
        if a.alts and b.alts:
            alts = a.alts[: len(a.text)] + b.alts[: len(b.text)]
        score = None
        if a.confidence is not None and b.confidence is not None and a.text and b.text:
            score = (a.confidence ** len(a.text) * b.confidence ** len(b.text)) ** (1 / (len(a.text) + len(b.text)))
        return PlateRead(a.text + b.text, alts, confidence=score)

    def _voter(self, d, tracking):
        v = self.pp["voting"]
        if not tracking:
            v = {**v, **self.pp["image_mode"]}
        args = dict(min_reads=v["min_reads"], min_share=v["min_share"], window=v["window"],
                    invalid_weight=v["invalid_weight"], stable_share=v["stable_share"])
        if tracking and d.track_id is not None:
            if d.track_id not in self.voters:
                self.voters[d.track_id] = PlateVoter(**args)
            return self.voters[d.track_id]
        return PlateVoter(**args)

    def _read_plates(self, frame, dets, tracking):
        pp = self.pp
        for d in dets:
            if d.kind != "plate":
                continue
            d.is_new = False
            d.extra["plate_confirmed"] = False
            if self.reader is None:
                d.extra["plate_status"] = "ocr_unavailable"
                continue
            voter = self._voter(d, tracking)
            observed_text = None
            skip = (tracking and voter.stable
                    and self._frame_no % pp["voting"]["reread_every"] != 0)
            if skip or d.extra.get("coasting"):
                d.extra["plate_status"] = "tracked"
            elif (rect := tilted_border(frame, d.bbox)) is not None:
                text, weight, upright = read_tilted(
                    frame, rect, pp["quality"], self._read_once, self.rules, d.extra
                )
                if text:
                    d.extra["plate_status"] = "reading"
                    observed_text = text
                    self._upright[(d.track_id, text)] = upright
                if weight:
                    voter.add(text, weight, d.extra.get("frame_ocr_conf"))
            elif (stacked := compact_crop(frame, d.bbox, options=self.stacked)) is not None:
                crop, split = stacked
                text, weight = read_stacked(crop, pp["quality"], self._read_once, self.rules,
                                            d.extra, getattr(self.reader, "read_batch", None), self.stacked, split=split)
                if text:
                    observed_text = text
                    self._upright[(d.track_id, text)] = crop
                if weight:
                    voter.add(text, weight, d.extra.get("frame_ocr_conf"))
            else:
                crop = crop_box(frame, d.bbox, pp["ocr_pad"])
                ok, weight, info = assess(crop, pp["quality"])
                d.extra["quality"] = info
                if not ok:
                    d.extra["plate_status"] = info.get("reason", "low_quality")
                else:
                    read = self._ocr(crop)
                    m = self.rules.fit(read.text, read.alts)
                    candidates = [(read, m)] if m else []
                    # A larger single-line crop can clip end characters. Verify
                    # weak reads on two margins before changing the text.
                    if (tracking and crop.shape[1] >= 96
                            and crop.shape[1] / crop.shape[0] >= pp["two_row_max_aspect"]
                            and read.confidence is not None
                            and (not m or m.cost or read.confidence < .9)):
                        retries = []
                        for dx, dy in ((.14, .15), (.20, .03)):
                            view = context_view(frame, d.bbox, dx, dy)
                            alt = self._read_once(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
                            match = self.rules.fit(alt.text, alt.alts)
                            if match and match.cost == 0:
                                retries.append((alt, match))
                        candidates.extend(retries)
                        if len(retries) == 2 and retries[0][1].text == retries[1][1].text:
                            read, m = retries[0]
                            d.extra["refined"] = True
                    # A truncated read can fit a shorter grammar by changing
                    # a letter to a digit. For small live plates use exact votes
                    # here and let the far reader corroborate corrected strings.
                    if (m and m.cost and tracking and self.far and self.far.scan
                            and d.bbox[2] - d.bbox[0] < 80):
                        m = None
                    observed_text = m.text if m else None
                    d.extra["plate_raw"] = read.text
                    voter.add(observed_text, weight * (m.score if m else 1.0),
                              view_score(candidates, observed_text))
                    d.extra["plate_status"] = "reading"
            res = voter.result()
            d.extra["plate_candidate"] = res.text
            d.extra["plate_conf"] = round(float(res.share), 3)
            d.extra["recognition_conf"] = res.recognition_conf
            d.extra["plate_reads"] = int(res.reads)
            if res.confirmed:
                d.extra["fresh_read"] = observed_text == res.text
                d.extra["plate_text"] = res.text
                d.extra["plate_confirmed"] = True
                d.extra["plate_status"] = "confirmed"
                if not voter.announced:
                    voter.announced = True
                    d.is_new = True

    # ------------------------------------------------------------------
    def process(self, frame, camera_id=None, use_cooldown=True):
        """Analyse + persist evidence. use_cooldown=False means one-shot
        (image) mode: no tracking, always save."""
        tracking = self.cfg.tracking_enabled and use_cooldown
        dets = self.analyse(frame, tracking=tracking)
        if not dets:
            return None
        if tracking:
            if not any(d.is_new for d in dets):
                return {"suppressed": True}
        elif use_cooldown:
            now = time.monotonic()
            kinds = {d.kind for d in dets}
            fresh = {k for k in kinds
                     if now - self._last_event.get(k, -1e9) >= self.cfg.cooldown_seconds}
            if not fresh:
                return {"suppressed": True}
            for k in fresh:
                self._last_event[k] = now
        from app.evidence import (
            save_event,  # lazy: keeps the core testable without cv/IO deps
        )
        meta, folder = save_event(frame, dets, camera_id or self.cfg.camera_id)
        meta["folder"] = str(folder)
        return meta
