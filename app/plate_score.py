"""Keep plate localisation, OCR evidence and vote agreement separate."""

import math


def character_score(probs, text):
    """Geometric mean over the decoded characters only, excluding pad slots."""
    if not text or probs is None:
        return None
    try:
        values = [float(v) for v in probs[: len(text)]]
    except (TypeError, ValueError):
        return None
    if len(values) != len(text) or any(not 0 <= p <= 1 for p in values):
        return None
    return math.prod(values) ** (1 / len(values))


def view_score(candidates, text):
    """Score a single frame, including dissent from other valid views."""
    if not text:
        return None
    scored = [
        (read.confidence, match)
        for read, match in candidates
        if read.confidence is not None
    ]
    if not scored or not any(m.text == text for _, m in scored):
        return None
    return sum(c * m.score for c, m in scored if m.text == text) / len(scored)


def scores(d):
    """Legacy clients read 'conf'. Preserve the raw model output for auditing."""
    if d.kind != "plate":
        return {"conf": f"{d.confidence:.0%}"}
    recognition = d.extra.get("recognition_conf")
    return {
        **({"vehicle_type": d.extra["vehicle_type"]} if d.extra.get("vehicle_type") else {}),
        "conf": f"{recognition if recognition is not None else d.confidence:.0%}",
        "conf_source": "ocr" if recognition is not None else "detector",
        "detector_conf": float(d.confidence),
        "recognition_conf": recognition,
        "agreement": d.extra.get("plate_conf"),
        "reads": d.extra.get("plate_reads", 0),
    }


def current_plate(event, active):
    """Refresh the latest card without changing the stored first-read event."""
    if event:
        for plate in active:
            if plate["text"] == event["text"] and "conf" in plate:
                return {**event, **plate}
    return event
