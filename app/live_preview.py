"""Small preview buffers. The camera frame remains immutable for AI and evidence."""

import time

import cv2

from app.plate_score import scores
from app.types import Detection

GW, GH = 160, 90


def gray(frame):
    small = cv2.resize(frame, (GW, GH))
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype("float32")


def preview(frame, live):
    h, w = frame.shape[:2]
    width = min(w, 960 if live else 1280)
    view = (
        cv2.resize(frame, (width, max(1, round(h * width / w))))
        if width < w
        else frame.copy()
    )
    return view, view.shape[1] / w, view.shape[0] / h


def overlay(dets, ref, started, frame, live):
    if not live or not dets:
        return dets
    if time.time() - started > 5 or ref is None:
        return []
    (dx, dy), response = cv2.phaseCorrelate(ref, gray(frame))
    if response < 0.05:
        return []
    dx, dy = dx * frame.shape[1] / GW, dy * frame.shape[0] / GH
    return [
        Detection(
            d.kind,
            d.label,
            d.confidence,
            (d.bbox[0] + dx, d.bbox[1] + dy, d.bbox[2] + dx, d.bbox[3] + dy),
            extra=d.extra,
        )
        for d in dets
    ]


class PreviewRate:
    def __init__(self):
        self.start = time.monotonic()
        self.count = 0
        self.fps = 0.0
        self.last_seq = None

    def tick(self, seq):
        if seq == self.last_seq:
            return
        self.last_seq = seq
        self.count += 1
        now = time.monotonic()
        elapsed = now - self.start
        if elapsed >= 1:
            self.fps = round(self.count / elapsed, 1)
            self.start, self.count = now, 0


def draw(view, detections, sx, sy, *, show_score=False):
    crowded = sum(bool(d.extra.get("plate_confirmed")) for d in detections) > 8
    for d in detections:
        # Vehicle boxes and unconfirmed plate proposals are internal to ANPR.
        # Keep person, face and animal overlays unchanged.
        if d.kind == "vehicle" or (d.kind == "plate" and (
            not d.extra.get("plate_confirmed") or not d.extra.get("plate_text")
        )):
            continue
        x1, y1, x2, y2 = (
            round(a * scale) for a, scale in zip(d.bbox, (sx, sy, sx, sy))
        )
        if d.kind == "face":
            color = (0, 255, 255) if d.extra.get("known") else (80, 80, 255)
        elif d.kind == "plate" and d.extra.get("plate_confirmed"):
            color = (0, 255, 0)
        else:
            color = (255, 140, 0)
        length = max(5, min(x2 - x1, y2 - y1) // 4)
        for x, y, dx, dy in (
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(view, (x, y), (x + dx * length, y), color, 3)
            cv2.line(view, (x, y), (x, y + dy * length), color, 3)
        text = (
            d.extra["plate_text"] if d.kind == "plate" else d.extra.get("text") or d.label
        ).upper()
        if show_score and not crowded:
            details = scores(d)
            if d.kind == "plate" and details["conf_source"] == "ocr":
                text += " OCR " + details["conf"]
            elif not d.extra.get("border_only"):
                text += " " + details["conf"]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.34 if crowded else 0.6
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        if crowded:
            x1 = (x1 + x2 - tw - 10) // 2
        x1 = max(0, min(x1, view.shape[1] - tw - 10))
        y0 = max(th + 12, y1)
        cv2.rectangle(view, (x1, y0 - th - 12), (x1 + tw + 10, y0), color, -1)
        cv2.putText(view, text, (x1 + 5, y0 - 6), font, scale, (0, 0, 0), 1, cv2.LINE_AA)


def fresh_events(observed, active, frame, last, now, cooldown, still):
    """Cooldown follows the number across grid cells while it remains in view."""
    # Refresh only continuously visible registrations. A first frame after
    # departure must not overwrite the last-seen time before checking cooldown.
    previous = last.get(("visible_plates",), set())
    current = {plate["text"] for plate in active}
    for text in previous & current:
        key = ("plate", text)
        if key in last:
            last[key] = now
    last[("visible_plates",)] = current
    h, w = frame.shape[:2]
    for index, d in enumerate(observed):
        if d.kind == "plate":
            if not d.extra.get("plate_confirmed") or not d.extra.get(
                "fresh_read", True
            ):
                continue
            key = (d.kind, d.extra["plate_text"])
        else:
            cx, cy = (d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2
            key = (
                d.kind,
                d.extra.get("text") or d.label,
                int(cx * 4 / w),
                int(cy * 4 / h),
            )
        if key not in last or (not still and now - last[key] > cooldown):
            last[key] = now
            yield index, d
