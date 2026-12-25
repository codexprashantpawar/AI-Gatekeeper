"""Number-plate DETECTION (YOLO weights) and plate-text RECOGNITION (fast-plate-ocr)."""
import logging
import os
from pathlib import Path

from app.config import settings
from app.plate_score import character_score
from app.types import Detection, PlateRead

log = logging.getLogger("gate_ai.plate")


class PlateDetector:
    def __init__(self, weights: str, conf: float):
        from ultralytics import YOLO  # imported lazily
        if not weights or not Path(weights).is_file():
            raise FileNotFoundError(f"Plate weights not found: {weights!r}")
        self.model = YOLO(weights)
        self.conf = conf

    def classes(self):
        return dict(self.model.names)

    def _dets(self, result, dx=0.0, dy=0.0, extra=None):
        out = []
        for b in result.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append(Detection("plate", self.model.names[int(b.cls[0])], float(b.conf[0]),
                                 (x1 + dx, y1 + dy, x2 + dx, y2 + dy),
                                 extra=dict(extra or {})))
        return out

    def detect(self, frame_bgr, imgsz=None):
        imgsz = imgsz or settings.plate_imgsz
        out = self._dets(self.model(frame_bgr, conf=self.conf, imgsz=imgsz, verbose=False)[0])
        if out:
            return out
        import cv2
        h, w = frame_bgr.shape[:2]
        pad = cv2.copyMakeBorder(frame_bgr, 2*h, 2*h, 2*w, 2*w, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return self._dets(self.model(pad, conf=self.conf, imgsz=imgsz, verbose=False)[0], -2*w, -2*h)

    def detect_in_boxes(self, frame_bgr, boxes, pad: float = 0.05, imgsz: int = 640, conf=None):
        """Search for plates only inside the given (vehicle) boxes, one batched call.
        Small plates get far more pixels this way than in a full-frame pass.
        Each result carries extra['src_box'] = index into `boxes`."""
        h, w = frame_bgr.shape[:2]
        crops, origins, src = [], [], []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            bw, bh = x2 - x1, y2 - y1
            cx1, cy1 = max(0, int(x1 - bw * pad)), max(0, int(y1 - bh * pad))
            cx2, cy2 = min(w, int(x2 + bw * pad)), min(h, int(y2 + bh * pad))
            if cx2 - cx1 < 8 or cy2 - cy1 < 8:
                continue
            crops.append(frame_bgr[cy1:cy2, cx1:cx2])
            origins.append((cx1, cy1))
            src.append(i)
        if not crops:
            return []
        out = []
        # Bound peak tensor memory for crowded views. Preserve source indices
        # across batches so every plate remains linked to the right vehicle.
        results = (result for start in range(0, len(crops), 8)
                   for result in self.model(crops[start:start+8], conf=self.conf if conf is None else conf,
                                            imgsz=imgsz, verbose=False))
        for r, (ox, oy), i in zip(results, origins, src):
            out += self._dets(r, ox, oy, {"src_box": i})
        return out


class PlateReader:
    """OCR wrapper. Its own confidence stays ~0.99 even on wrong reads, so no
    confidence gate here: correctness is decided by grammar + temporal voting
    in the pipeline. When the installed fast-plate-ocr exposes per-character
    probabilities, the top alternatives per position are returned so the
    grammar corrector can pick evidence-backed fixes (see scripts/probe_ocr.py)."""

    def __init__(self, model):
        from fast_plate_ocr import LicensePlateRecognizer
        device = os.getenv("OCR_DEVICE")
        options = {"device": device} if device else {}
        if device == "cpu":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            options["sess_options"] = opts
        self.m = LicensePlateRecognizer(model, **options)
        self._alphabet = self._find_alphabet()
        if self._alphabet is None:
            log.info("PlateReader: per-character alternatives unavailable (alphabet not found)")

    def _find_alphabet(self):
        for chain in (("config", "alphabet"), ("ocr_model", "config", "alphabet"),
                      ("model_config", "alphabet"), ("alphabet",)):
            obj = self.m
            for attr in chain:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if isinstance(obj, str) and obj:
                return obj
        return None

    def _alts(self, pred, text, k: int = 3):
        probs = getattr(pred, "char_probs", None)
        if probs is None or self._alphabet is None:
            return None
        try:
            import numpy as np
            p = np.asarray(probs)
            if p.ndim != 2 or p.shape[1] != len(self._alphabet) or p.shape[0] < len(text):
                return None
            return [{self._alphabet[j]: float(row[j]) for j in np.argsort(row)[::-1][:k]}
                    for row in p[:len(text)]]
        except Exception:  # never let optional extras break reading
            return None

    def _infer(self, source):
        try:
            return self.m.run(source, return_confidence=True)
        except TypeError as exc:
            if "return_confidence" not in str(exc):
                raise
            return self.m.run(source)

    def read_detailed(self, img) -> PlateRead:
        if img is None or img.size == 0:
            return PlateRead("")
        return self._prediction(self._infer(img)[0])

    def read_batch(self, images):
        """Keep memory bounded when a parking area fills the frame."""
        result = []
        for start in range(0, len(images), 16):
            batch = images[start:start+16]
            try:
                preds = self._infer(batch)
                if len(preds) != len(batch):
                    raise ValueError("OCR batch size mismatch")
            except Exception:
                # Some deployed OCR runtimes only support one image.
                return [self.read_detailed(img) for img in images]
            result.extend(self._prediction(p) for p in preds)
        return result

    def _prediction(self, pred):
        text = getattr(pred, "plate", pred)
        text = text if isinstance(text, str) else str(text)
        text = text.rstrip("_ ")
        return PlateRead(text, self._alts(pred, text), getattr(pred, "region", None),
                         character_score(getattr(pred, "char_probs", None), text))

    def read(self, img) -> str:          # backward compatible
        return self.read_detailed(img).text
