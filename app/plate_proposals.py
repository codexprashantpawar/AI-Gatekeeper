"""Supplement live detection with high-contrast plate borders."""

import cv2
import numpy as np

from app.stacked_plate import row_break, stacked_options
from app.tilted_plate import upright
from app.types import Detection


def border_hits(frame, cfg):
    """Find native-size rectangles containing a row of separated dark strokes.

    These are geometric proposals only. They carry no detector confidence and
    must pass the same image quality, OCR and temporal checks as neural hits.
    """
    h, w = frame.shape[:2]
    x, y, r, b = [round(a * n) for a, n in zip(cfg["roi"], (w, h, w, h))]
    if min(r - x, b - y) < cfg["min_height"]:
        return
    gray = cv2.cvtColor(frame[y:b, x:r], cv2.COLOR_BGR2GRAY)
    otsu, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    yield from _single_borders(gray, binary, cfg, x, y)
    if cfg.get("bright_borders"):
        # A dark vehicle body may merge into the plate at the global threshold.
        high = cv2.minMaxLoc(gray)[1]
        for fraction in cfg["bright_borders"]:
            level = otsu + fraction * (high - otsu)
            binary = cv2.threshold(gray, level, 255, cv2.THRESH_BINARY)[1]
            yield from _single_borders(gray, binary, cfg, x, y)


def _single_borders(gray, binary, cfg, x, y):
    contours = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in contours:
        if cv2.contourArea(c) < cfg["min_width"] * cfg["min_height"] * 0.75:
            continue
        (cx, cy), (width, height), angle = cv2.minAreaRect(c)
        if height > width:
            width, height = height, width
            angle += 90
        angle = (angle + 90) % 180 - 90
        if (
            height < cfg["min_height"]
            or width < cfg["min_width"]
            or not 2.6 <= width / height <= 6.5
            or abs(angle) > 70
            or cv2.contourArea(c) < 0.82 * width * height
        ):
            continue
        rect = (cx, cy, width, height, angle)
        plate = upright(gray, rect, pad=(0, 0))
        if plate.std() < 24:
            continue
        ink = cv2.threshold(plate, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        rows, cols = ink.shape
        band = ink[rows // 4 : 3 * rows // 4, cols // 20 : -max(1, cols // 20)]
        if not 0.12 <= band.mean() / 255 <= 0.65:
            continue
        # Count dark runs across several scan lines. Reject windows and blank signs.
        runs = np.count_nonzero(np.diff(band > 0, axis=1), axis=1) / 2
        if not cfg.get("min_strokes", 7) <= np.median(runs) <= 23:
            continue
        l, t, dw, dh = cv2.boundingRect(c)
        box = (x + l, y + t, x + l + dw, y + t + dh)
        extra = {
            "zone": "far",
            "border_only": True,
            "rotated_rect": (x + cx, y + cy, width, height, angle),
        }
        yield Detection("plate", "plate", 0.0, box, extra=extra)


def stacked_hits(frame, cfg):
    """Find bright two-row plates even when the object or plate model misses."""
    h, w = frame.shape[:2]
    left, top, right, bottom = [round(a * n) for a, n in zip(cfg["roi"], (w, h, w, h))]
    roi = frame[top:bottom, left:right]
    opts = cfg.get("stacked") or stacked_options()
    if min(roi.shape[:2]) < opts["min_height"]:
        return
    scale = min(1.0, opts["search_long_edge"] / max(roi.shape[:2]))
    if scale < 1:
        roi = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    minimum = cfg["min_width"] * scale
    min_height = opts["min_height"] * scale
    # Separate reflective plates from bright bumpers at progressively higher levels.
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    bright = np.searchsorted(
        np.cumsum(histogram), gray.size * opts["bright_percentile"] / 100
    )
    levels = {int(otsu)}
    if bright > otsu:
        levels.update(
            round(otsu + (bright - otsu) * f) for f in opts["brightness_fractions"]
        )
    # Close small gaps between characters at the downsampled plate scale.
    side = max(1, round(min_height / 4)) * 2 - 1
    kernel = np.ones((side, side), np.uint8)
    for threshold in sorted(levels):
        binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        for c in cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if area < minimum * min_height * opts["min_fill"]:
                continue
            (cx, cy), (a, b), angle = cv2.minAreaRect(c)
            if b > a:
                a, b = b, a
                angle += 90
            angle = (angle + 90) % 180 - 90
            if (
                a < minimum
                or b < min_height
                or not opts["min_aspect"] <= a / b <= opts["max_aspect"]
                or abs(angle) > opts["max_roll_deg"]
                or area < opts["min_fill"] * a * b
            ):
                continue
            rect = (left + cx / scale, top + cy / scale, a / scale, b / scale, angle)
            if row_break(upright(frame, rect, pad=(0, 0)), opts) is None:
                continue
            x, y, dw, dh = cv2.boundingRect(c)
            box = (
                left + x / scale,
                top + y / scale,
                min(right, left + (x + dw) / scale),
                min(bottom, top + (y + dh) / scale),
            )
            yield Detection(
                "plate",
                "plate",
                0.0,
                box,
                extra={
                    "zone": "far",
                    "border_only": True,
                    "rotated_rect": rect,
                    "layout": "two_row",
                },
            )
