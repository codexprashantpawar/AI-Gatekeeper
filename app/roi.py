"""Normalized lane coordinates, stored separately from the checked-in profile."""

import hashlib
import json
import logging
import math
import os
import tempfile
from pathlib import Path

from app.config import settings


def validate_zone(value):
    if not isinstance(value, dict) or type(value.get("enabled")) is not bool:
        raise ValueError("enabled must be a boolean")
    roi = value.get("roi")
    if (
        not isinstance(roi, list)
        or len(roi) != 4
        or not all(type(x) in (float, int) and 0 <= x <= 1 and math.isfinite(x) for x in roi)
    ):
        raise ValueError("Select a rectangle inside the image")
    if roi[2] - roi[0] < 0.02 or roi[3] - roi[1] < 0.02:
        raise ValueError("Select a larger rectangle")
    angle = value.get("roll_deg", 0)
    if type(angle) not in (int, float) or not -90 <= angle <= 90:
        raise ValueError("Plate angle must be between -90 and 90 degrees")
    zone = {"enabled": value["enabled"], "roi": roi}
    if "roll_deg" in value:
        zone["roll_deg"] = angle
    if type(value.get("auto", False)) is not bool:
        raise ValueError("auto must be a boolean")
    if value.get("auto"):
        if "roll_deg" in value:
            raise ValueError("Use auto or a fixed angle")
        zone["auto"] = True
    return zone


def zone_path(cfg=settings):
    key = hashlib.sha256(cfg.camera_id.encode()).hexdigest()[:16]
    return Path(cfg.output_dir) / "zones" / (key + ".json")


def load_zone(profile, cfg=settings, *, live=False):
    default = validate_zone(profile.get("far", {"enabled": False, "roi": [0, 0, 1, 1]}))
    angle = getattr(cfg, "plate_roll_deg", 0)
    if angle:
        default = validate_zone({"enabled": True, "roi": [0, 0, 1, 1], "roll_deg": angle})
    elif live and not default["enabled"] and profile.get("far", {}).get("auto_live"):
        default = {"enabled": True, "roi": [0, 0, 1, 1], "auto": True}
    path = zone_path(cfg)
    try:
        return validate_zone(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return default
    except (OSError, ValueError):
        logging.getLogger(__name__).warning("Unavailable lane settings. Using profile defaults.")
        return default


def save_zone(value, cfg=settings):
    zone = validate_zone(value)
    path = zone_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        json.dump(zone, tmp)
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return zone
