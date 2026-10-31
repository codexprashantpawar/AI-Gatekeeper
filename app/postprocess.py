"""Detection clean-up between the detector and the tracker: per-class
thresholds, size floor, duplicate removal, and one cross-class rule for the
'same object labelled twice' failure (e.g. a TRUCK that also yields a PERSON).
All numbers come from profile.json -> detector."""
from app.types import Detection


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def iou(a, b) -> float:
    i = _inter(a, b)
    u = _area(a) + _area(b) - i
    return i / u if u > 0 else 0.0


def containment(inner, outer) -> float:
    """Share of `inner`'s area that lies inside `outer`."""
    a = _area(inner)
    return _inter(inner, outer) / a if a > 0 else 0.0


def nms(dets, thr: float):
    keep = []
    for d in sorted(dets, key=lambda x: -x.confidence):
        if all(iou(d.bbox, k.bbox) < thr for k in keep):
            keep.append(d)
    return keep


def suppress(dets, cfg: dict, frame_shape):
    h, w = frame_shape[:2]
    class_conf = cfg.get("class_conf", {})
    default = cfg.get("default_conf", 0.5)
    min_area = cfg.get("min_box_area_frac", 0.0) * h * w

    out = [d for d in dets
           if d.confidence >= class_conf.get(d.label, default) and _area(d.bbox) >= min_area]

    # same-kind duplicates (e.g. one vehicle labelled car AND truck)
    keep = set()
    for kind in {d.kind for d in out}:
        keep |= {id(d) for d in nms([d for d in out if d.kind == kind],
                                    cfg.get("group_nms_iou", 0.7))}
    out = [d for d in out if id(d) in keep]

    # cross-class: low-confidence 'contained' objects sitting inside a container
    cs = cfg.get("cross_suppress")
    if cs:
        containers = [d for d in out if d.label in cs["container_labels"]]
        drop = set()
        for d in out:
            if d.label in cs["contained_labels"] and d.confidence <= cs["max_contained_conf"]:
                if any(containment(d.bbox, c.bbox) >= cs["containment"] for c in containers):
                    drop.add(id(d))
        out = [d for d in out if id(d) not in drop]
    return out
