"""Deterministic OCR pre-processing. Keep the original crop for evidence."""

import cv2
import numpy as np


def enhance(crop, scale=2):
    image = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Only rectify a strong, almost full-plate quadrilateral. A digit is too small.
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150)
    for c in sorted(
        cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
        reverse=True,
    )[:3]:
        quad = cv2.approxPolyDP(c, 0.025 * cv2.arcLength(c, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 0.52 * w * h:
            continue
        points = quad.reshape(4, 2).astype(np.float32)
        left, right = np.split(points[points[:, 0].argsort()], 2)
        tl, bl = left[left[:, 1].argsort()]
        tr, br = right[right[:, 1].argsort()]
        if min(tr[0] - tl[0], br[0] - bl[0]) < 0.6 * w or min(bl[1] - tl[1], br[1] - tr[1]) < 0.45 * h:
            continue
        m = cv2.getPerspectiveTransform(
            np.float32([tl, tr, br, bl]), np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        )
        gray = cv2.warpPerspective(gray, m, (w, h))
        break
    gray = cv2.createCLAHE(clipLimit=1.7, tileGridSize=(4, 2)).apply(gray)
    sharp = cv2.addWeighted(gray, 1.45, cv2.GaussianBlur(gray, (0, 0), 1.2), -0.45, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def context_view(frame, bbox, x_pad, y_pad):
    """Preserve margin around small characters before the recognizer resizes them."""
    from app.quality import crop_box

    l, t, r, b = bbox
    dx, dy = (r - l) * x_pad, (b - t) * y_pad
    patch = crop_box(frame, (l - dx, t - dy, r + dx, b + dy))
    return cv2.resize(patch, (192, 64), interpolation=cv2.INTER_CUBIC)
