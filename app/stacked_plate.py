"""Read stacked registration plates without depending on the vehicle class."""

import cv2
import numpy as np

from app.config import default_profile
from app.plate_score import view_score
from app.quality import assess
from app.tilted_plate import upright
from app.types import PlateRead


def stacked_options(plate=None):
    defaults = default_profile()["plate"]
    quality = (plate or defaults)["quality"]
    return {
        **defaults["stacked"],
        **(plate or {}).get("stacked", {}),
        "norm_width": quality["norm_width"],
        "min_height": quality["min_height"],
        "min_aspect": quality["min_aspect"],
    }


def row_break(crop, options=None):
    """Locate the centre valley in the horizontal ink projection."""
    opts = options or stacked_options()
    if min(crop.shape[:2]) < opts["min_height"]:
        return None
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Normalising the projection keeps stroke counts comparable across scales.
    # OCR still uses the original source pixels.
    w = opts["norm_width"]
    h = w // 2
    gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_LINEAR)
    dy, dx = max(1, h // 16), max(1, w // 16)
    center = gray[dy:-dy, dx:-dx]
    if center.size == 0 or center.std() < opts["min_contrast"]:
        return None
    mask = cv2.threshold(center, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    if np.count_nonzero(mask) > mask.size / 2:
        mask = cv2.bitwise_not(mask)
    runs = np.count_nonzero(np.diff(mask, axis=1), axis=1) / 2
    ink = np.convolve(mask.mean(axis=1) / 255, [0.25, 0.5, 0.25], mode="same")
    middle = len(ink) // 2
    radius = min(middle - 1, round(len(ink) * opts["gap_search_fraction"]))
    if radius < 1:
        return None
    indices = np.arange(middle - radius, middle + radius + 1)
    # Prefer a central gap when several adjacent rows are almost blank.
    mid = int(indices[np.argmin(ink[indices] + np.abs(indices - middle) / (2 * w))])
    margin = max(1, round(len(ink) * opts["row_overlap"]))
    strokes = (runs >= opts["min_row_strokes"]) & (runs <= opts["max_row_strokes"])
    for lo, hi in [(margin, mid - margin), (mid + margin + 1, len(ink) - margin)]:
        band = ink[lo:hi]
        if hi <= lo or ink[mid] > opts["max_gap_ink_ratio"] * band.max():
            return None
        if np.count_nonzero(strokes[lo:hi]) < opts["min_stroke_height_fraction"] * len(
            ink
        ):
            return None
    return (mid + dy) / h


def compact_crop(frame, box, rect=None, options=None):
    """Check source pixels for a second row, including wide scooter plates."""
    x, y, r, b = box
    rect = rect or ((x + r) / 2, (y + b) / 2, r - x, b - y, 0)
    opts = options or stacked_options()
    if (
        rect[3] < opts["min_height"]
        or not opts["min_aspect"] <= rect[2] / rect[3] <= opts["max_aspect"]
    ):
        return None
    crop = upright(frame, rect, pad=(0, 0))
    split = row_break(crop, opts)
    return (crop, split) if split is not None else None


def row_views(crop, split, options=None):
    h, w = crop.shape[:2]
    mid = min(h - 1, max(1, round(split * h)))
    pad = max(1, round(h * (options or stacked_options())["row_overlap"]))
    for line in (crop[: mid + pad], crop[mid - pad :]):
        # Keep the source characters and neutral margins. A second version
        # normalises uneven lighting without clipping the first/last letter.
        rgb = cv2.cvtColor(line, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(line, cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(gray, [5, 95])
        normalized = cv2.convertScaleAbs(
            np.clip(gray, lo, hi) - lo, alpha=225 / max(1.0, hi - lo), beta=15
        )
        yield rgb
        yield cv2.copyMakeBorder(
            cv2.cvtColor(normalized, cv2.COLOR_GRAY2RGB),
            pad,
            pad,
            max(1, w // 20),
            max(1, w // 20),
            cv2.BORDER_REPLICATE,
        )


def read_stacked(
    crop, quality, read, rules, extra, batch_read=None, options=None, *, split=None
):
    """Two crops per row produce at most one complete vote per source frame."""
    ok, weight, info = assess(crop, quality)
    extra.update(quality=info, layout="two_row")
    if not ok:
        extra["plate_status"] = info["reason"]
        return None, 0
    if split is None:
        split = row_break(crop, options)
    if split is None:
        extra["plate_status"] = "uncertain"
        return None, weight
    extra["row_split"] = round(split, 3)
    views = list(row_views(crop, split, options))
    reads = batch_read(views) if batch_read else [read(v) for v in views]
    candidates = [
        candidate
        for a, b in zip(reads[:2], reads[2:])
        if (candidate := _exact_pair(a, b, rules))
    ]
    # One usable view on a small plate can be corroborated with a different
    # interpolation. Never resolve two conflicting registrations by retrying.
    if len(candidates) == 1 and crop.shape[1] < quality["ref_width"]:
        scale = quality["norm_width"] / crop.shape[1]
        zoomed = [
            cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            for view in views[::2]
        ]
        a, b = batch_read(zoomed) if batch_read else [read(v) for v in zoomed]
        if candidate := _exact_pair(a, b, rules):
            candidates.append(candidate)
    if len(candidates) != 2 or candidates[0][1].text != candidates[1][1].text:
        extra["plate_status"] = "uncertain" if candidates else "invalid_format"
        return None, weight
    text = candidates[0][1].text
    extra.update(
        plate_raw=text,
        frame_ocr_conf=view_score(candidates, text),
        plate_status="reading",
    )
    return text, weight


def _exact_pair(a, b, rules):
    if min(len(a.text), len(b.text)) < 2 or "_" in a.text + b.text:
        return None
    text = a.text + b.text
    match = rules.fit(text)
    if not match or match.cost:
        return None
    confidence = None
    if a.confidence is not None and b.confidence is not None:
        confidence = (a.confidence ** len(a.text) * b.confidence ** len(b.text)) ** (
            1 / len(text)
        )
    return PlateRead(text, confidence=confidence), match
