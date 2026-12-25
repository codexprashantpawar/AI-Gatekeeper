from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Detection:
    kind: str                 # "vehicle" | "animal" | "person" | "plate"
    label: str
    confidence: float
    bbox: tuple               # (x1, y1, x2, y2) in pixels
    linked_vehicle: Optional[int] = None   # index of vehicle for plates
    extra: dict = field(default_factory=dict)   # JSON-safe values only
    # filled by the tracker (video). In image mode: track_id None, confirmed True.
    track_id: Optional[int] = None
    confirmed: bool = True
    is_new: bool = False      # True exactly once, when a track/plate is first confirmed


@dataclass
class PlateRead:
    """One OCR pass over one plate crop."""
    text: str
    alts: Optional[list] = None   # per character position: {char: probability}
    region: Optional[str] = None
    confidence: Optional[float] = None  # OCR character score, excluding padding
