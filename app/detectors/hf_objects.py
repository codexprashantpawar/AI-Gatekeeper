"""Vehicle + animal + person detection with a Hugging Face pretrained model
(default: PekingU/rtdetr_r50vd, COCO classes, Apache-2.0), or a YOLO .pt file
(fast on CPU, set HF_OBJECT_MODEL=yolov8n.pt).

`conf` here is only the FLOOR passed to the model; the real per-class
thresholds are applied afterwards in app.postprocess (profile.json)."""
import logging

import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from app.config import ANIMAL_CLASSES, PERSON_CLASSES, settings
from app.types import Detection
from app.vehicle_types import vehicle_type

log = logging.getLogger("gate_ai.objects")


def _kind(name, labels=None):
    if vehicle_type(name, labels):
        return "vehicle"
    if name in ANIMAL_CLASSES:
        return "animal"
    if name in PERSON_CLASSES:
        return "person"
    return None


class HFObjectDetector:
    def __init__(self, model_id: str, conf: float, fp16: bool = False, vehicle_labels=None):
        self.vehicle_labels = vehicle_labels
        self.conf = conf
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fp16 = bool(fp16) and self.device == "cuda"
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForObjectDetection.from_pretrained(model_id)
        self.model.to(self.device).eval()
        if self.fp16:
            self.model.half()
        self.id2label = self.model.config.id2label
        log.info("object detector %s on %s (fp16=%s)", model_id, self.device, self.fp16)
        if self.device == "cpu":
            log.warning("CUDA not available: object detection runs on CPU "
                        "(seconds per frame). This is the usual cause of multi-second frame times.")

    def classes(self):
        return sorted(set(self.id2label.values()))

    @torch.inference_mode()
    def detect(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        if self.fp16:
            inputs["pixel_values"] = inputs["pixel_values"].half()
        outputs = self.model(**inputs)
        res = self.processor.post_process_object_detection(
            outputs, threshold=self.conf,
            target_sizes=torch.tensor([img.size[::-1]]).to(self.device))[0]
        scores = res["scores"].float().cpu().tolist()
        labels = res["labels"].cpu().tolist()
        boxes = res["boxes"].float().cpu().tolist()
        dets = []
        for score, label, box in zip(scores, labels, boxes):
            name = self.id2label[int(label)]
            kind = _kind(name, self.vehicle_labels)
            if kind:
                dets.append(Detection(kind, name, float(score), tuple(float(v) for v in box)))
        return dets


class YoloObjectDetector:
    def __init__(self, weights: str, conf: float, vehicle_labels=None):
        self.vehicle_labels = vehicle_labels
        from ultralytics import YOLO
        self.m, self.conf = YOLO(weights), conf

    def detect(self, frame_bgr):
        r = self.m.predict(frame_bgr, imgsz=settings.obj_imgsz, conf=self.conf, verbose=False)[0]
        dets = []
        for b in r.boxes:
            name = r.names[int(b.cls)]
            kind = _kind(name, self.vehicle_labels)
            if kind:
                dets.append(Detection(kind, name, float(b.conf), tuple(float(v) for v in b.xyxy[0])))
        return dets