"""Visual continuity for the preview only. Never turn a display match into an OCR vote."""

from dataclasses import dataclass, replace

import cv2

from app.postprocess import iou
from app.types import Detection


def _patch(frame, box):
    x, y, r, b = (round(v) for v in box)
    patch = frame[max(0, y) : max(0, b), max(0, x) : max(0, r)]
    if min(patch.shape[:2]) < 6:
        return None
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)


@dataclass
class _Label:
    detection: Detection
    patch: object
    missing_since: float | None = None

    def locate(self, frame):
        """Match the original plate, not an ever-changing patch of the background."""
        if self.patch is None:
            return None
        h, w = self.patch.shape
        x, y = (round(a) for a in self.detection.bbox[:2])
        margin = max(5, min(80, round(max(h, w) * 0.45)))
        l, t = max(0, x - margin), max(0, y - margin)
        area = frame[t : y + h + margin, l : x + w + margin]
        if area.shape[0] < h or area.shape[1] < w:
            return None
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        _, score, _, (u, v) = cv2.minMaxLoc(
            cv2.matchTemplate(gray, self.patch, cv2.TM_CCOEFF_NORMED)
        )
        if score < 0.86:
            return None
        x, y = l + u, t + v
        return (x, y, x + w, y + h)


class PlateDisplay:
    def __init__(self):
        self.labels = {}
        self.last_result = None
        self.active = []
        self.shape = None

    def update(self, frame, projected, observed, source, result_id, now):
        if self.shape != frame.shape:
            self.labels.clear()
            self.shape = frame.shape
        fresh = result_id != self.last_result
        self.last_result = result_id
        confirmed = {}
        if fresh and source is not None and source.shape == frame.shape:
            for d in observed:
                text = d.extra.get("plate_text")
                if (
                    d.kind != "plate"
                    or not text
                    or not d.extra.get("plate_confirmed")
                    or d.extra.get("coasting")
                ):
                    continue
                if not d.extra.get("fresh_read", True):
                    continue
                for old, label in list(self.labels.items()):
                    if old != text and iou(d.bbox, label.detection.bbox) > 0.35:
                        del self.labels[old]
                patch = _patch(source, d.bbox)
                if patch is not None and patch.std() >= 5:
                    self.labels[text] = _Label(d, patch)
                confirmed[text] = d

        visible = []
        for text, label in list(self.labels.items()):
            box = (
                label.detection.bbox
                if source is frame and text in confirmed
                else label.locate(frame)
            )
            if box is None:
                if label.missing_since is None:
                    label.missing_since = now
                elif now - label.missing_since > 0.8:
                    del self.labels[text]
                continue
            label.missing_since = None
            label.detection = replace(label.detection, bbox=box)
            visible.append(label.detection)
        for text, d in confirmed.items():
            if text not in self.labels and source is frame:
                visible.append(d)
        self.active = [
            {"text": d.extra["plate_text"], "bbox": list(d.bbox)} for d in visible
        ]
        # Unconfirmed candidates may be drawn, but never cover an existing number.
        others = [
            d
            for d in projected
            if d.kind != "plate"
            or (
                not d.extra.get("plate_confirmed")
                and not any(iou(d.bbox, v.bbox) > 0.2 for v in visible)
            )
        ]
        return others + visible
