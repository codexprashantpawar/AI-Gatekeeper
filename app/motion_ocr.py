"""Read moving single-line plates and reject unresolved motion blur."""

import cv2
import numpy as np

from app.plate_score import view_score
from app.quality import assess
from app.tilted_plate import upright


def blur_kernel(gray, options):
    """Look for paired edges one exposure length apart along either camera axis."""
    best = None
    for axis in (0, 1):
        edge = np.diff(gray.astype(np.float32), n=2, axis=axis)
        if axis == 0:
            edge = edge.T
        limit = min(options["max_blur_px"], edge.shape[1] // 4)
        if limit < 3:
            continue
        power = (edge * edge).mean()
        if not power:
            continue
        correlation = [
            (edge[:, :-k] * edge[:, k:]).mean() / power for k in range(1, limit + 1)
        ]
        length = int(np.argmin(correlation)) + 1
        strength = -correlation[length - 1]
        if (
            length >= 3
            and strength >= options["blur_evidence"]
            and (not best or strength > best[0])
        ):
            best = (strength, length, axis)
    return best[1:] if best else None


def restore(gray, length, axis, noise):
    """Regularised inversion of a measured linear blur on a small padded crop."""
    size = gray.shape[axis]
    kernel = np.zeros(size)
    kernel[:length] = 1 / length
    response = np.fft.rfft(np.roll(kernel, -(length // 2)))
    inverse = np.conj(response) / (np.abs(response) ** 2 + noise)
    if axis == 0:
        inverse = inverse[:, None]
    image = np.fft.irfft(np.fft.rfft(gray, axis=axis) * inverse, n=size, axis=axis)
    return cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def read_line(frame, detection, quality, rules, reader, options):
    """Corroborate an unedited registration across views before any temporal vote."""
    extra = detection.extra
    rect = extra["rotated_rect"]
    x, y, w, h, angle = rect
    crop = upright(frame, rect, pad=(0, 0))
    ok, _, info = assess(crop, quality)
    extra.update(quality=info, roll_deg=round(angle, 1))
    if not ok:
        return None

    def read(source, box, margins, resample=False):
        views = [
            cv2.cvtColor(upright(source, box, pad=pad), cv2.COLOR_BGR2RGB)
            for pad in margins
        ]
        if resample:
            views = [
                cv2.resize(v, (192, 64), interpolation=cv2.INTER_CUBIC) for v in views
            ]
        return [
            (a, rules.fit(a.text))
            for a in reader.read_batch(views)
            if "_" not in a.text
        ]

    def agreement(reads):
        exact = [(a, m) for a, m in reads if m and m.cost == 0]
        if len(exact) < 2 or len({m.text for _, m in exact}) != 1:
            return None
        text = exact[0][1].text
        extra.update(
            plate_text=text,
            recognition_conf=view_score(exact, text),
            plate_confirmed=True,
            fresh_read=True,
            plate_status="confirmed",
            plate_conf=1.0,
        )
        return crop

    # Measure blur in camera coordinates before rotating the plate. Never
    # substitute a restored image for the unmodified evidence in the database.
    pad = options["max_blur_px"]
    left, top, right, bottom = detection.bbox
    l, t = max(0, int(left) - pad), max(0, int(top) - pad)
    patch = frame[t : int(bottom) + pad, l : int(right) + pad]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    kernel = blur_kernel(gray, options)
    margins = options["ocr_margins"]
    # Strong blur on an angled plate smears adjacent character rows. Inspect
    # the tight source view first, then corroborate it on the restored crop.
    # Use wider context only if the vertical rise across the plate is less
    # than its height. Steep plates need a tighter crop to exclude the bumper.
    wide = (
        0 < abs(angle) < np.degrees(np.arctan2(h, w))
        and w / h >= options["wide_aspect"]
    )
    if wide:
        margins = options["context_margins"]
        native = read(frame, rect, margins, True)
        if sum(bool(m and not m.cost) for _, m in native) >= 2:
            return agreement(native)
    elif kernel and angle:
        native = read(frame, rect, [(0, 0)])
    else:
        native = read(frame, rect, margins)
        if sum(bool(m and m.cost == 0) for _, m in native) >= 2:
            return agreement(native)
        native.extend(read(frame, rect, [(0, 0)]))
        if (raw := agreement(native)) is not None:
            return raw
    exact = {m.text for _, m in native if m and m.cost == 0}
    if len(exact) > 1 or not kernel:
        return None
    length, axis = kernel
    restored = restore(gray, length, axis, options["noise_ratio"])
    local_rect = (x - l, y - t, w, h, angle)
    refined = read(restored, local_rect, margins, wide)
    if wide and sum(bool(m and not m.cost) for _, m in refined) == 1:
        refined.extend(read(restored, local_rect, [options["extra_margin"]], True))
    if (result := agreement(refined)) is None:
        return None
    text = extra["plate_text"]
    if exact and text not in exact:
        return None

    # Require independent support without blur inversion in the same passage.
    def supports(readings):
        return any(m and m.cost <= 1 and m.text == text for _, m in readings)

    support = supports(native)
    if wide and not support:
        sharpened = cv2.addWeighted(patch, 2, cv2.GaussianBlur(patch, (0, 0), 2), -1, 0)
        contrast = read(sharpened, local_rect, margins, True)
        if any(m and not m.cost and m.text != text for _, m in contrast):
            return None
        support = supports(contrast)
    extra["source_support"] = support
    extra["blur_px"] = length
    return result
