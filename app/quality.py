"""Crop quality gate for plate OCR: unreadable crops are never read, readable
ones are weighted by how trustworthy they are in the temporal vote."""
import cv2


def crop_box(frame, bbox, pad: float = 0.0):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(round(x1 - bw * pad)))
    y1 = max(0, int(round(y1 - bh * pad)))
    x2 = min(w, int(round(x2 + bw * pad)))
    y2 = min(h, int(round(y2 + bh * pad)))
    return frame[y1:y2, x1:x2]


def assess(crop, q: dict):
    """-> (ok, weight 0..1, info). `q` is profile['plate']['quality']."""
    if crop is None or crop.size == 0:
        return False, 0.0, {"reason": "empty"}
    h, w = crop.shape[:2]
    info = {"w": int(w), "h": int(h)}
    if w < q["min_width"] or h < q["min_height"]:
        info["reason"] = "too_small"
        return False, 0.0, info
    aspect = w / h
    info["aspect"] = round(float(aspect), 2)
    if not (q["min_aspect"] <= aspect <= q["max_aspect"]):
        info["reason"] = "bad_aspect"
        return False, 0.0, info
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    nw = int(q["norm_width"])
    nh = max(8, int(round(h * nw / w)))
    gray = cv2.resize(gray, (nw, nh),
                      interpolation=cv2.INTER_AREA if w > nw else cv2.INTER_LINEAR)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    info["sharpness"] = round(sharp, 1)
    if sharp < q["min_sharpness"]:
        info["reason"] = "blurry"
        return False, 0.0, info
    weight = min(1.0, sharp / q["ref_sharpness"]) * min(1.0, w / q["ref_width"])
    return True, max(0.05, float(weight)), info
