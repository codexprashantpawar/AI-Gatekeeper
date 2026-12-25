"""Find slanted single-line plates, keeping all external boxes in source pixels."""

import math
from collections import Counter

import cv2
import numpy as np

from app.quality import assess


def tilted_border(frame, box):
    """Only treat a compact detection as rotated if a long, filled border supports it."""
    x, y, r, b = box
    w, h = r - x, b - y
    if min(w, h) < 16 or not 0.45 <= w / h <= 2.2:
        return None
    cx, cy = (x + r) / 2, (y + b) / 2
    radius = 0.75 * max(w, h)
    left, top = max(0, int(cx - radius)), max(0, int(cy - radius))
    patch = frame[top : round(cy + radius), left : round(cx + radius)]
    if not patch.size:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    for mask in (binary, cv2.Canny(gray, 60, 150)):
        contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
            (u, v), (a, d), angle = cv2.minAreaRect(c)
            if d > a:
                a, d = d, a
                angle += 90
            angle = (angle + 90) % 180 - 90
            if d < 8 or not 2.5 <= a / d <= 6.5 or not 18 <= abs(angle) <= 75:
                continue
            if cv2.contourArea(c) < 0.73 * a * d or not 0.65 <= a / max(w, h) <= 1.55:
                continue
            if abs(left + u - cx) <= w * 0.2 and abs(top + v - cy) <= h * 0.2:
                return (left + u, top + v, a, d, angle)
    return None


def upright(frame, rect, offset=0, pad=(0.2, 0.3)):
    x, y, w, h, angle = rect
    dx, dy = w * (0.5 + pad[0]), h * (0.5 + pad[1])
    matrix = cv2.getRotationMatrix2D((x, y), angle + offset, 1)
    matrix[:, 2] += (dx - x, dy - y)
    return cv2.warpAffine(
        frame, matrix, (round(2 * dx), round(2 * dy)), flags=cv2.INTER_CUBIC
    )


def read_tilted(frame, rect, quality, read, rules, extra):
    """Multiple views count as at most one vote. Never repair a conflicting string."""
    extra["roll_deg"] = round(rect[4], 1)
    crop = upright(frame, rect, pad=(0, 0))
    ok, weight, info = assess(crop, quality)
    extra["quality"] = info
    if not ok:
        extra["plate_status"] = info["reason"]
        return None, 0, None
    votes = Counter()
    # Slight skew and margin changes can recover clipped first/last characters.
    for offset, margin in [(0, 0.3), (-3, 0.5), (3, 0.5), (-6, 0.5), (6, 0.5)]:
        view = upright(frame, rect, offset, (0.2, margin))
        text = read(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)).text
        match = rules.fit(text)
        if match and match.cost == 0:
            votes[match.text] += 1
    if votes:
        text, count = votes.most_common(1)[0]
        if count >= 2 and count * 2 > sum(votes.values()):
            extra["plate_raw"] = text
            return text, weight, crop
    extra["plate_status"] = "uncertain"
    return None, weight, crop


def rotated_hits(frame, detector, cfg):
    """One bounded inference on a levelled lane, then map hits back for native OCR."""
    h, w = frame.shape[:2]
    x, y, r, b = [round(a * n) for a, n in zip(cfg["roi"], (w, h, w, h))]
    angle = cfg["roll_deg"]
    side = cfg["imgsz"]
    co, si = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
    scale = side / max(1, co * (r - x) + si * (b - y), si * (r - x) + co * (b - y))
    center = ((r - x) / 2, (b - y) / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[:, 2] += side / 2 - np.asarray(center)
    tile = cv2.warpAffine(frame[y:b, x:r], matrix, (side, side), borderValue=(114,) * 3)
    inv = cv2.invertAffineTransform(matrix)
    hits = detector.detect_in_boxes(
        tile, [(0, 0, side, side)], pad=0, imgsz=side, conf=cfg["confidence"]
    )
    for hit in hits:
        l, t, right, bottom = hit.bbox
        width, height = (right - l) / scale, (bottom - t) / scale
        if height <= 0 or not 2 <= width / height <= 8:
            continue
        cx, cy = inv @ [(l + right) / 2, (t + bottom) / 2, 1]
        cx, cy = float(cx + x), float(cy + y)
        dx, dy = (co * width + si * height) / 2, (si * width + co * height) / 2
        if not (x <= cx < r and y <= cy < b):
            continue
        hit.bbox = (max(x, cx - dx), max(y, cy - dy), min(r, cx + dx), min(b, cy + dy))
        hit.extra = {"zone": "far", "rotated_rect": (cx, cy, width, height, angle)}
        yield hit
