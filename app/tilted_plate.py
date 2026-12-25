"""Find slanted single-line plates, keeping all external boxes in source pixels."""

import math
from collections import Counter

import cv2
import numpy as np

from app.config import default_profile
from app.plate_score import view_score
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
    def read_views(refine):
        candidates = []
        for offset in (0, -3, 3, -6, 6):
            pad = (.15, .15) if refine else (.2, .5 if offset else .3)
            patch = upright(frame, rect, offset, pad)
            if refine:
                patch = cv2.resize(patch, (192, 64), interpolation=cv2.INTER_CUBIC)
            raw = read(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
            match = rules.fit(raw.text)
            if match and match.cost == 0:
                candidates.append((raw, match))
        return candidates

    candidates = read_views(False)
    votes = Counter(m.text for _, m in candidates)
    text, count = votes.most_common(1)[0] if votes else (None, 0)
    accepted = count >= 2 and count * 2 > len(candidates)
    score = view_score(candidates, text)
    # Try a tighter crop if the initial pass was weak or incomplete. Never
    # resolve two conflicting valid strings just by sampling more angles.
    if (rect[2] >= 72 and len(votes) <= 1
            and (not accepted or (score is not None and score < .90))):
        refined = read_views(True)
        options = {m.text for _, m in refined}
        required = 2 if accepted else 3
        if len(refined) >= required and len(options | set(votes)) == 1:
            text = refined[0][1].text
            accepted = True
            score = view_score(refined, text)
            extra["refined"] = True
        elif accepted and options - {text}:
            score = view_score(candidates + refined, text)
    if accepted:
        extra["plate_raw"] = text
        extra["frame_ocr_conf"] = score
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
    compact_aspect = cfg.get("two_row_max_aspect", default_profile()["plate"]["two_row_max_aspect"])
    for hit in hits:
        l, t, right, bottom = hit.bbox
        width, height = (right - l) / scale, (bottom - t) / scale
        if height <= 0 or not 1 <= width / height <= 8:
            continue
        cx, cy = inv @ [(l + right) / 2, (t + bottom) / 2, 1]
        cx, cy = float(cx + x), float(cy + y)
        dx, dy = (co * width + si * height) / 2, (si * width + co * height) / 2
        if not (x <= cx < r and y <= cy < b):
            continue
        hit.bbox = (max(x, cx - dx), max(y, cy - dy), min(r, cx + dx), min(b, cy + dy))
        hit.extra = {"zone": "far", "rotated_rect": (cx, cy, width, height, angle)}
        if width < compact_aspect * height:
            hit.extra["compact"] = True
        yield hit
