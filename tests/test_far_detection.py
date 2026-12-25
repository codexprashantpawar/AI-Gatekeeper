import json
from dataclasses import replace

import numpy as np
import pytest

from app.config import load_profile, settings
from app.far_detection import lane_tiles
from app.pipeline import Pipeline
from app.roi import load_zone, save_zone, validate_zone, zone_path
from app.types import Detection

FRAME = np.random.default_rng(55).integers(0, 255, (300, 600, 3), dtype=np.uint8)
ZONE = {"enabled": True, "roi": [0.1, 0.2, 0.9, 0.8]}
NUMBER = "GJ05AB1234"


class Objects:
    def __init__(self, vehicle):
        self.vehicle = vehicle

    def detect(self, frame):
        return [Detection("vehicle", "car", 0.9, (80, 70, 400, 220))] if self.vehicle else []


class Plates:
    def __init__(self):
        self.far_calls = []
        self.box = (120, 110, 180, 125)
        self.near_box = (120, 110, 280, 146)

    def detect_in_boxes(self, frame, boxes, pad, imgsz, conf=None):
        if conf is None:
            return [Detection("plate", "plate", 0.85, self.near_box, extra={"src_box": 0})] if boxes else []
        self.far_calls.append((boxes, conf))
        if self.box is None:
            return []
        return [Detection("plate", "plate", score, self.box) for score in (0.8, 0.7)]


class Reader:
    text = NUMBER

    def read(self, image):
        return self.text


def make(vehicle=False, enabled=True, reader=True):
    profile = load_profile()
    profile["detector"]["tiling"].update(enabled=False, enabled_video=False)
    profile["far"].update(ZONE, enabled=enabled)
    return Pipeline(Objects(vehicle), Plates(), Reader() if reader else None, profile=profile)


def plates(pipe, frame=FRAME, tracking=True):
    return [d for d in pipe.analyse(frame, tracking) if d.kind == "plate"]


def test_disabled_unchanged_near_and_no_extra_calls():
    baseline, dual = make(True, False), make(True)
    dual.plates.box = (125, 113, 183, 130)
    for i in range(8):
        near = plates(baseline)
        dual_near = [d for d in plates(dual) if d.track_id > 0]
        assert near == dual_near
    assert near[0].extra["plate_text"] == NUMBER
    assert baseline.plates.far_calls == []
    assert dual.plates.far_calls


def test_vehicle_missed_direct_lane_dedup_vote_and_best_evidence():
    p = make()
    for i in range(1, 5):
        (d,) = plates(p)
        assert d.track_id < 0 and d.extra["plate_reads"] == i
        assert d.is_new == (i == 3)
        assert d.extra["plate_confirmed"] == (i >= 3)
    assert p.best_plate(d).size
    assert p.plates.far_calls[0] == ([(60, 60, 540, 240)], 0.25)
    assert p.diagnostics["lane"]["raw"] == 2
    assert p.diagnostics["lane"]["candidates"] == 1
    json.dumps(p.diagnostics)
    p.plates.box = None
    for _ in range(4):
        assert not plates(p)
    assert not p.far.history and not p.far.best


def test_disable_reenable_and_source_reset_discard_votes():
    p = make()
    plates(p)
    plates(p)
    p.set_zone(dict(ZONE, enabled=False))
    assert plates(p) == []
    p.set_zone(ZONE)
    assert plates(p)[0].extra["plate_reads"] == 1
    p.reset()
    assert plates(p)[0].extra["plate_reads"] == 1
    p.set_zone(dict(ZONE, roi=[0, 0, 1, 1]))
    assert plates(p)[0].extra["plate_reads"] == 1


def test_failing_far_inference_keeps_existing_near_results():
    p = make(True)
    original = p.plates.detect_in_boxes

    def fail(*args, **kw):
        if "conf" in kw:
            raise RuntimeError("far pass failed")
        return original(*args, **kw)

    p.plates.detect_in_boxes = fail
    assert plates(p, tracking=False)[0].extra["plate_text"] == NUMBER
    assert p.diagnostics["lane"]["error"] == "RuntimeError"


def test_no_ocr_blur_and_tiny_box_rejection():
    assert plates(make(reader=False))[0].extra["plate_status"] == "ocr_unavailable"
    p = make()
    assert plates(p, np.zeros_like(FRAME))[0].extra["plate_status"] == "blurry"
    p.plates.box = (100, 100, 120, 105)
    assert plates(p)[0].extra["plate_status"] == "too_small"
    p.plates.box = (100, 100, 260, 150)
    assert not plates(p)


def test_image_mode_isolated():
    p = make()
    (d,) = plates(p, tracking=False)
    assert d.extra["plate_text"] == NUMBER
    assert not p.far.history
    assert not plates(p)[0].extra["plate_confirmed"]


def test_enhanced_only_never_confirms():
    p = make()
    p.reader.read = lambda img: NUMBER if img.shape[1] not in (192, 70) else "?"
    for _ in range(6):
        (d,) = plates(p)
        assert not d.extra["plate_confirmed"]
        assert d.extra.get("enhanced")


def test_disagreement_is_not_confirmed():
    p = make()
    for i in range(12):
        p.reader.text = NUMBER if i % 2 else "MH02CD3456"
        assert not plates(p)[0].extra["plate_confirmed"]


def test_small_crop_rescued_without_duplicate():
    p = make(True)
    p.plates.near_box = p.plates.box = (120, 110, 176, 121)
    for _ in range(4):
        (d,) = plates(p)
    assert d.extra["plate_text"] == NUMBER and d.linked_vehicle == 0


def test_tiled_5mp_coverage_and_budget():
    far = load_profile()["far"]
    for budget in (1, 4, 8, 40):
        mask = np.zeros((1944, 2592), np.uint8)
        boxes = lane_tiles(mask.shape, dict(far, roi=[0, 0, 1, 1], max_tiles=budget))
        assert len(boxes) <= budget
        for x, y, r, b in boxes:
            mask[y:b, x:r] = 1
        assert mask.all()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"enabled": 1, "roi": [0, 0, 1, 1]},
        dict(ZONE, roi=[0, 0, 0, 1]),
        dict(ZONE, roi=[0, 0, 1, 2]),
        dict(ZONE, roi=[0, 0, float("nan"), 1]),
        dict(ZONE, roi=[0, 1, 1, 0]),
    ],
)
def test_reject_bad_roi(bad):
    with pytest.raises(ValueError):
        validate_zone(bad)


def test_persist_zone_per_camera_and_bad_file(tmp_path):
    a = replace(settings, output_dir=tmp_path, camera_id="Gate/1")
    b = replace(a, camera_id="Gate/2")
    profile = load_profile()
    save_zone(ZONE, a)
    assert load_zone(profile, a) == ZONE
    assert not load_zone(profile, b)["enabled"]
    zone_path(a).write_text("{")
    assert not load_zone(profile, a)["enabled"]


def test_yolo_offsets_and_confidence_are_per_call():
    from types import SimpleNamespace

    from app.detectors.plate import PlateDetector

    class FakeYOLO:
        def __init__(self):
            self.names = {0: "plate"}
            self.calls = []

        def __call__(self, crops, conf, imgsz, verbose):
            self.calls.append((len(crops), conf, imgsz))
            box = SimpleNamespace(xyxy=np.array([[10, 20, 61, 34]]), cls=[0], conf=[0.9])
            return [SimpleNamespace(boxes=[box]) for crop in crops]

    detector = PlateDetector.__new__(PlateDetector)
    detector.model, detector.conf = FakeYOLO(), 0.4
    boxes = [(55, 40, 160, 120), (300, 100, 560, 200)]
    hits = detector.detect_in_boxes(FRAME, boxes, pad=0, conf=0.25)
    assert [d.bbox for d in hits] == [(65, 60, 116, 74), (310, 120, 361, 134)]
    detector.detect_in_boxes(FRAME, boxes[:1])
    assert detector.model.calls == [(2, 0.25, 640), (1, 0.4, 640)]
    burst = detector.detect_in_boxes(FRAME, boxes * 60, pad=0)
    assert [p.extra["src_box"] for p in burst] == list(range(120))
    assert max(n for n, _, _ in detector.model.calls) <= 8


def test_missing_far_section_in_custom_profile():
    profile = load_profile()
    profile.pop("far")
    p = Pipeline(Objects(False), Plates(), Reader(), profile=profile)
    assert p.far is None
    p.set_zone(ZONE)
    assert plates(p)[0].extra["zone"] == "far"


def test_far_text_written_to_offline_evidence(tmp_path):
    from app.evidence import save_event

    p = make()
    ds = plates(p, tracking=False)
    meta, _ = save_event(FRAME, ds, "test", tmp_path)
    assert meta["detections"][0]["plate_text"] == NUMBER


def test_two_row_read_and_distinct_tracks():
    p = make()
    p.plates.box = (120, 110, 178, 146)
    p.reader.read = lambda img: "GJ05A" if np.mean(img) < 130 else "B1234"
    frame = FRAME.copy()
    frame[:128] //= 2
    frame[128:] = frame[128:] // 2 + 128
    for _ in range(3):
        (d,) = plates(p, frame)
    assert d.extra["plate_text"] == NUMBER
    p.plates.box = (345, 110, 403, 146)
    (other,) = plates(p, frame)
    assert other.track_id != d.track_id and not other.extra["plate_confirmed"]


def test_single_image_disagreement_does_not_confirm():
    p = make()
    readings = iter([NUMBER, NUMBER, "MH02CD3456"])
    p.reader.read = lambda img: next(readings)
    d, = plates(p, tracking=False)
    assert d.extra["plate_status"] == "uncertain"
    assert "plate_text" not in d.extra


def test_moving_plate_keeps_one_far_track_and_confirms():
    # Live processing drops frames: a distant plate jumps further than its own
    # height between analysed frames. Votes must still accumulate on one track.
    p = make()
    ids = []
    for i in range(4):
        p.plates.box = (120 + 6 * i, 70 + 40 * i, 180 + 6 * i, 85 + 40 * i)
        (d,) = plates(p)
        ids.append(d.track_id)
    assert len(set(ids)) == 1
    assert d.extra["plate_confirmed"] and d.extra["plate_text"] == NUMBER


def test_motion_tracker_gates_distance_and_size():
    from app.far_detection import MotionTracker

    def det(box):
        return Detection("plate", "plate", 0.8, box)

    t = MotionTracker()
    (a,), _ = t.update([det((100, 100, 160, 115))])
    (b,), _ = t.update([det((100, 150, 160, 165))])     # 50 px jump, < 2 widths
    assert a.track_id == b.track_id
    (c,), _ = t.update([det((100, 200, 160, 215))])     # follows the predicted path
    assert c.track_id == a.track_id
    (d,), _ = t.update([det((400, 200, 460, 215))])     # 5 widths away
    assert d.track_id != a.track_id
    (e,), _ = t.update([det((100, 250, 250, 290))])     # wrong size for that track
    assert e.track_id not in (a.track_id, d.track_id)
    for _ in range(4):
        _, dead = t.update([])
    assert set(dead) >= {e.track_id}


def test_parked_conflict_needs_matching_rechecks_before_it_can_vote():
    wrong = "GJ05AB1284"
    p = make()
    for _ in range(4):
        reads = iter([NUMBER, wrong, wrong, NUMBER, wrong])
        p.reader.read = lambda img, reads=reads: next(reads)
        d, = plates(p)
        assert d.extra["plate_status"] == "uncertain"
        assert d.extra["plate_reads"] == 0
        assert not d.extra["plate_confirmed"]
    p.reset()
    for frame in range(3):
        reads = iter([NUMBER, wrong, wrong, NUMBER, NUMBER])
        p.reader.read = lambda img, reads=reads: next(reads)
        d, = plates(p)
        assert d.extra["plate_reads"] == frame + 1
    assert d.extra["plate_text"] == NUMBER
