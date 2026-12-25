"""Visual continuity for the preview only. Never turn a display match into an OCR vote."""

from dataclasses import dataclass, replace

import cv2

from app.plate_score import scores
from app.postprocess import iou
from app.types import Detection


def _patch(frame, box):
    x, y, r, b = (round(v) for v in box)
    patch = frame[max(0, y) : max(0, b), max(0, x) : max(0, r)]
    if min(patch.shape[:2]) < 6:
        return None
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)


def _context(frame, box):
    """Use the bumper around the plate to check a noisy stationary match."""
    x, y, r, b = box
    dx, dy = (r - x) * 0.5, (b - y) * 0.75
    patch = _patch(frame, (x - dx, y - dy, r + dx, b + dy))
    return (
        cv2.resize(patch, (64, 40), interpolation=cv2.INTER_AREA)
        if patch is not None
        else None
    )


@dataclass
class _Label:
    detection: Detection
    patch: object
    context: object
    missing_since: float | None = None

    def locate(self, frame):
        """Match the original plate, not an ever-changing patch of the background."""
        if self.patch is None:
            return None
        h, w = self.patch.shape
        x, y = (round(a) for a in self.detection.bbox[:2])
        # Parked cars usually haven't moved. Avoid a search over the full
        # neighbourhood for every plate on every high-resolution frame.
        original_x, original_y = x, y
        current = _patch(frame, (x, y, x + w, y + h))
        if (
            current is not None
            and current.shape == self.patch.shape
            and cv2.norm(current, self.patch, cv2.NORM_L1) <= h * w * 2
        ):
            return self.detection.bbox
        margin = max(5, min(80, round(max(h, w) * 0.45)))
        # A live preview can be several captures ahead of the OCR source.
        # Search along the observed direction, but draw only on a pixel match.
        dx, dy = self.detection.extra.get("motion_step", (0, 0))
        l, t = max(0, x - margin + min(0, 3*dx)), max(0, y - margin + min(0, 3*dy))
        area = frame[t : y + h + margin + max(0, 3*dy), l : x + w + margin + max(0, 3*dx)]
        if area.shape[0] < h or area.shape[1] < w:
            return None
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        _, score, _, (u, v) = cv2.minMaxLoc(
            cv2.matchTemplate(gray, self.patch, cv2.TM_CCOEFF_NORMED)
        )
        x, y = l + u, t + v
        if score < 0.86:
            if (
                score < 0.68
                or self.context is None
                or abs(x - original_x) > 5
                or abs(y - original_y) > 5
            ):
                return None
            context = _context(frame, (x, y, x + w, y + h))
            if (
                context is None
                or cv2.matchTemplate(context, self.context, cv2.TM_CCOEFF_NORMED)[0, 0]
                < 0.94
            ):
                return None
        return (x, y, x + w, y + h)


class PlateDisplay:
    def __init__(self):
        self.labels = {}
        self.last_result = None
        self.active = []
        self.shape = None
        self.visible = []

    def frozen(self):
        """Render last-known labels only on a clearly marked disconnected image."""
        self.active = []
        return list(self.visible)

    def update(self, frame, projected, observed, source, result_id, now, moving=()):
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
                    self.labels[text] = _Label(d, patch, _context(source, d.bbox))
                confirmed[text] = d

        for passage in moving:
            d = passage.detection
            text = d.extra["plate_text"]
            confirmed.pop(text, None)
            self.labels[text] = _Label(d, passage.patch, None)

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
        self.visible = visible
        self.active = [
            {"text": d.extra["plate_text"], "bbox": list(d.bbox), **scores(d)} for d in visible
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
