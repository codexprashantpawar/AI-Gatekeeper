import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# load_dotenv() 
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

DEFAULT_PROFILE = Path(__file__).parent / "data" / "profile.json"


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    camera_url: str = os.getenv("CAMERA_URL", "http://192.0.0.2:8080")
    camera_timeout_ms: int = max(1000, int(os.getenv("CAMERA_TIMEOUT_MS", "5000")))
    camera_id: str = os.getenv("CAMERA_ID", "PHONE-01")
    hf_object_model: str = os.getenv("HF_OBJECT_MODEL", "PekingU/rtdetr_r50vd")
    plate_weights: str = os.getenv("PLATE_WEIGHTS", "")
    conf_objects: float = float(os.getenv("CONF_OBJECTS", "0.5"))   # fallback; per-class values live in profile.json
    conf_plate: float = float(os.getenv("CONF_PLATE", "0.4"))
    plate_imgsz: int = int(os.getenv("PLATE_IMGSZ", "960"))
    # obj_imgsz: int = int(os.getenv("OBJ_IMGSZ", "960"))
    obj_imgsz: int = int(os.getenv("OBJ_IMGSZ", "640"))
    ocr_model: str = os.getenv("OCR_MODEL", "cct-s-v2-global-model")
    cooldown_seconds: float = float(os.getenv("COOLDOWN_SECONDS", "10"))
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", "output"))
    tz_offset_hours: float = float(os.getenv("LOCAL_TZ_OFFSET_HOURS", "5.5"))
    # new
    profile_path: Path = Path(os.getenv("PROFILE_PATH", str(DEFAULT_PROFILE)))
    tracking_enabled: bool = _flag("TRACKING", "1")
    plate_roll_deg: float = float(os.getenv("PLATE_ROLL_DEG", "0"))
    live_fast: bool = _flag("LIVE_FAST", "0")
    hf_fp16: bool = _flag("HF_FP16", "0")        # try on GPU; keep 0 until you have compared outputs
    log_timings: bool = _flag("LOG_TIMINGS", "1")


settings = Settings()


def load_profile(path=None) -> dict:
    """Tunable rules (thresholds, plate grammar, tracking) as data, not code."""
    with open(Path(path or settings.profile_path), "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def default_profile():
    """Read-only fallback for profiles saved before new options were added."""
    return load_profile(DEFAULT_PROFILE)


# Retain the original public class list for callers importing it directly.
VEHICLE_CLASSES = {"car", "motorcycle", "motorbike", "bus", "truck", "bicycle"}
ANIMAL_CLASSES = {"bird", "cat", "dog", "horse", "sheep", "cow",
                  "elephant", "bear", "zebra", "giraffe"}
PERSON_CLASSES = {"person"}
