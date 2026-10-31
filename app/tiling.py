"""Tiled detection for small / distant objects.

The detector resizes the whole frame to a fixed square (640x640 for the
default RT-DETR), so a car 60 px wide in a 1280 px frame arrives ~30 px wide
and is missed. Running the same detector on overlapping crops gives far
objects more pixels. Results are merged back into full-frame coordinates.

Cost: (tiles + 1) detector calls per frame. Fine on a GPU or for single
images; on CPU keep it off for live video. Controlled by profile.json ->
detector.tiling."""
from app.postprocess import _area, _inter


def tile_grid(h: int, w: int, rows: int, cols: int, overlap: float):
    """Overlapping tiles (x1, y1, x2, y2) that together cover the frame."""
    tw = w / (cols - (cols - 1) * overlap) if cols > 1 else w
    th = h / (rows - (rows - 1) * overlap) if rows > 1 else h
    sx = tw * (1 - overlap)
    sy = th * (1 - overlap)
    tiles = []
    for r in range(rows):
        for c in range(cols):
            x1, y1 = int(round(c * sx)), int(round(r * sy))
            x2, y2 = min(w, int(round(x1 + tw))), min(h, int(round(y1 + th)))
            tiles.append((x1, y1, x2, y2))
    return tiles


def _ios(a, b) -> float:
    """Intersection over the SMALLER box: ~1.0 for a partial box inside a full one."""
    m = min(_area(a), _area(b))
    return _inter(a, b) / m if m > 0 else 0.0


def merge(dets, ios_thr: float = 0.8):
    """Fuse duplicates of the same kind (full-frame hit + tile hit + border-cut
    partial hits). The fused box is the union, so a cut-off partial box is
    replaced by the whole object; confidence and label come from the best hit."""
    kept = []
    for d in sorted(dets, key=lambda x: -x.confidence):
        for k in kept:
            if k.kind == d.kind and _ios(d.bbox, k.bbox) >= ios_thr:
                k.bbox = (min(k.bbox[0], d.bbox[0]), min(k.bbox[1], d.bbox[1]),
                          max(k.bbox[2], d.bbox[2]), max(k.bbox[3], d.bbox[3]))
                break
        else:
            kept.append(d)
    return kept


def detect_tiled(detect_fn, frame, cfg: dict):
    h, w = frame.shape[:2]
    dets = list(detect_fn(frame)) if cfg.get("include_full_frame", True) else []
    for x1, y1, x2, y2 in tile_grid(h, w, int(cfg.get("rows", 2)),
                                    int(cfg.get("cols", 2)), float(cfg.get("overlap", 0.2))):
        for d in detect_fn(frame[y1:y2, x1:x2]):
            d.bbox = (d.bbox[0] + x1, d.bbox[1] + y1, d.bbox[2] + x1, d.bbox[3] + y1)
            dets.append(d)
    return merge(dets, float(cfg.get("merge_ios", 0.8)))
