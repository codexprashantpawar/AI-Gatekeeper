"""Camera-wide proposals plus rotating close-ups for a fixed surveillance camera."""

from statistics import median

from app.plate_proposals import border_hits, stacked_hits
from app.tilted_plate import rotated_hits


class LaneScan:
    # A fixed angle from the operator always takes priority over this search.
    probes = (0, 20, -20, 45, -45)

    def __init__(self, cfg):
        self.cfg = cfg
        self.angle = cfg.get("roll_deg")
        self.probe = self.cursor = self.misses = 0
        self.shape = self.focus = None

    def scan(self, frame, detector, tiles, near, tracking):
        h, w = frame.shape[:2]
        if (h, w) != self.shape:
            self.shape = (h, w)
            self.focus = None
            self.angle = self.cfg.get("roll_deg")
            self.cursor = self.probe = self.misses = 0
        if self.cfg.get("auto"):
            angles = [
                d.extra["roll_deg"]
                for d in near
                if d.kind == "plate"
                and d.extra.get("roll_deg")
                and not d.extra.get("coasting")
            ]
            if angles:
                self.angle = round(median(angles))
        angle = self.angle
        if angle is None:
            angle = self.probes[self.probe % len(self.probes)]
            self.probe += 1
        cfg = {**self.cfg, "roll_deg": angle}
        hits = list(rotated_hits(frame, detector, cfg))
        # Cover all detail tiles at least once within a four-frame tracker window.
        # Do not send an unbounded number of crops to the model for a 5 MP feed.
        detail = []
        if len(tiles) > 1:
            count = max(1, (len(tiles) + 3) // 4) if tracking else len(tiles)
            indices = [(self.cursor + i) % len(tiles) for i in range(count)]
            self.cursor = (self.cursor + count) % len(tiles)
            # A plate visible only in one tile needs several independent reads.
            # Revisit that tile without starving the regular sweep.
            if self.focus and self.focus[0] not in indices:
                indices.append(self.focus[0])
            count = len(indices)
            previous = self.focus
            if previous:
                self.focus = (previous[0], previous[1] - 1) if previous[1] > 1 else None
            for i in indices:
                x, y, r, b = tiles[i]
                roi = [x / w, y / h, r / w, b / h]
                found = list(rotated_hits(frame, detector, {**cfg, "roi": roi}))
                if tracking and found and not previous and not self.focus:
                    self.focus = (i, max(1, self.cfg["min_reads"] - 1))
                detail.extend(found)
        else:
            count = 0
        if self.cfg.get("auto"):
            if any(not d.extra.get("compact") for d in hits + detail):
                self.angle, self.misses = angle, 0
            else:
                self.misses += 1
                if self.misses >= 5:
                    self.angle = self.focus = None
        borders = list(border_hits(frame, cfg)) if self.cfg.get("auto") else []
        stacked = list(stacked_hits(frame, cfg))
        stats = {
            "stacked_proposals": len(stacked),
            "border_proposals": len(borders),
            "tiles": 1 + count,
            "detail_tiles": count,
            "detail_total": len(tiles) if count else 0,
            "roll_deg": angle,
            "auto": bool(self.cfg.get("auto")),
            "raw": len(hits) + len(detail),
        }
        return hits + detail + borders + stacked, stats
