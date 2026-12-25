"""Temporal fusion: one plate is read many times as the vehicle moves; the
shown value is the weighted majority over a sliding window, and garbage reads
count against confidence instead of being silently dropped."""
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class VoteResult:
    text: Optional[str]
    share: float        # fraction of vote mass behind `text` (0..1)
    reads: int          # how many reads agreed on `text`
    confirmed: bool
    recognition_conf: Optional[float] = None


class PlateVoter:
    def __init__(self, min_reads=3, min_share=0.5, window=20,
                 invalid_weight=0.5, stable_share=0.8):
        self.min_reads = int(min_reads)
        self.min_share = float(min_share)
        self.invalid_weight = float(invalid_weight)
        self.stable_share = float(stable_share)
        self._reads = deque(maxlen=int(window))
        self.announced = False

    def add(self, text: Optional[str], weight: float, recognition: Optional[float] = None) -> None:
        """text=None records a read that failed grammar validation."""
        self._reads.append((text, float(weight), recognition))

    def result(self) -> VoteResult:
        mass, count, total = defaultdict(float), defaultdict(int), 0.0
        for text, w, _ in self._reads:
            if text is None:
                total += w * self.invalid_weight
            else:
                mass[text] += w
                count[text] += 1
                total += w
        if not mass:
            return VoteResult(None, 0.0, 0, False)
        best = max(mass, key=mass.get)
        share = mass[best] / total if total > 0 else 0.0
        # Score the winning text only. Invalid and competing votes reduce
        # its share. A visual hold contributes no new OCR evidence.
        scored = [(w, c) for text, w, c in self._reads if text == best and c is not None]
        weight = sum(w for w, _ in scored)
        recognition = share * sum(w*c for w, c in scored) / weight if weight else None
        return VoteResult(best, share, count[best],
                          count[best] >= self.min_reads and share >= self.min_share,
                          round(recognition, 4) if recognition is not None else None)

    @property
    def stable(self) -> bool:
        r = self.result()
        # Get up to three more independent reads before relying on a parked
        # template when the text agrees but the characters are weak.
        needs_check = (r.recognition_conf is not None and r.recognition_conf < .90
                       and r.reads < self.min_reads + 3)
        return r.confirmed and r.share >= self.stable_share and not needs_check
