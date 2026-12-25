"""Regression checks for rolled cameras and latest-frame display."""

import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

from app.config import load_profile, settings
from app.live_preview import PreviewRate, overlay, preview
from app.pipeline import Pipeline
from app.roi import load_zone, save_zone, validate_zone
from app.tilted_plate import tilted_border, upright
from app.types import Detection

PLATE = "GJ05AB1234"


def scene(angle=45):
    image = np.full((400, 400, 3), 25, np.uint8)
    cv2.rectangle(image, (132, 185), (268, 215), (245,) * 3, -1)
    cv2.putText(image, PLATE, (140, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (18,) * 3, 2)
    return cv2.warpAffine(
        image, cv2.getRotationMatrix2D((200, 200), -angle, 1), (400, 400)
    )


class Objects:
    calls = 0

    def detect(self, frame):
        self.calls += 1
        return []


class Detector:
    def detect_in_boxes(self, image, boxes, pad, imgsz, conf=None):
        if conf is None:
            return []
        assert image.shape == (640, 640, 3)
        assert boxes == [(0, 0, 640, 640)]
        # Horizontal after rotation. The original frame is 400 x 400.
        return [Detection("plate", "plate", 0.88, (243, 302, 397, 338))]


class Reader:
    calls = 0

    def read(self, image):
        assert image.shape[1] > 2.2 * image.shape[0]
        self.calls += 1
        return PLATE


def make():
    profile = load_profile()
    profile["far"].update(enabled=True, roi=[0, 0, 1, 1], roll_deg=45)
    return Pipeline(Objects(), Detector(), Reader(), profile=profile)


@pytest.mark.parametrize("angle", [-52, -35, 36, 48])
def test_finds_and_levels_single_row(angle):
    image = scene(angle)
    rect = tilted_border(image, (136, 136, 264, 264))
    assert rect and abs(rect[4] - angle) < 2
    crop = upright(image, rect, pad=(0, 0))
    assert crop.shape[1] > 3.5 * crop.shape[0]
    assert not tilted_border(scene(0), (136, 136, 264, 264))
    assert not tilted_border(np.zeros_like(image), (136, 136, 264, 264))


def test_standard_auto_deskew_without_camera_setup():
    p = make()
    p.set_zone({"enabled": False, "roi": [0, 0, 1, 1]})
    d = Detection("plate", "plate", 0.95, (136, 136, 264, 264))
    p._read_plates(scene(), [d], False)
    assert d.extra["plate_text"] == PLATE
    assert p.best_plate(d).shape[1] > 100


def test_direct_lane_voting_and_live_cost():
    p = make()
    image = scene()
    for i in range(3):
        (d,) = p.analyse(image, tracking=True, live=True)
        assert d.extra["plate_reads"] == i + 1
        assert d.extra["plate_confirmed"] == (i == 2)
        assert d.bbox == pytest.approx((140, 140, 260, 260), abs=1)
    assert d.extra["plate_text"] == PLATE and p.objects.calls == 3
    assert p.best_plate(d).shape[1] > 100
    calls = p.reader.calls
    (held,) = p.analyse(image, tracking=True, live=True)
    assert held.extra["reused"] and held.extra["plate_reads"] == 3
    assert calls == p.reader.calls
    p.analyse(image, tracking=True, live=True)
    assert p.reader.calls > calls
    p.reset()
    (first,) = p.analyse(image, tracking=True, live=True)
    assert first.extra["plate_reads"] == 1
    assert not first.extra["plate_confirmed"]


def test_tilt_disagreement_or_low_quality_withheld():
    p = make()
    reads = iter([PLATE, "MH02CD3456", PLATE, "MH02CD3456", ""])
    p.reader.read = lambda image: next(reads)
    (uncertain,) = p.analyse(scene(), tracking=False)
    assert not uncertain.extra["plate_confirmed"]
    (blur,) = p.analyse(np.full_like(scene(), 16), tracking=False)
    assert blur.extra["plate_status"] == "blurry"


@pytest.mark.parametrize("bad", [91, -100, "45", float("nan"), True])
def test_invalid_tilt(bad):
    with pytest.raises(ValueError):
        validate_zone({"enabled": True, "roi": [0, 0, 1, 1], "roll_deg": bad})


def test_angle_setting_and_per_camera_override(tmp_path):
    cfg = replace(settings, output_dir=tmp_path, plate_roll_deg=45)
    assert load_zone({}, cfg) == {"enabled": True, "roi": [0, 0, 1, 1], "roll_deg": 45}
    saved = save_zone(
        {"enabled": True, "roi": [0.2, 0.1, 0.7, 0.9], "roll_deg": -30}, cfg
    )
    assert load_zone({}, cfg) == saved
    assert "roll_deg" not in load_zone(
        {}, replace(cfg, camera_id="other", plate_roll_deg=0)
    )


def test_preview_never_modifies_ai_or_recounts_frames():
    frame = np.zeros((1944, 2592, 3), np.uint8)
    view, sx, sy = preview(frame, live=True)
    assert view.shape == (720, 960, 3)
    assert sx == sy
    view[:] = 255
    assert not frame.any()
    rate = PreviewRate()
    for i in [2, 2, 2, 3, 3]:
        rate.tick(i)
    assert rate.count == 2
    dets = [Detection("plate", "plate", 0.9, (0, 0, 100, 50))]
    assert not overlay(dets, None, time.time() - 6, frame, True)
    assert overlay(dets, None, 0, frame, False) == dets


def test_auto_live_defaults_and_overrides(tmp_path):
    cfg = replace(settings, output_dir=tmp_path, plate_roll_deg=0)
    profile = load_profile()
    assert not load_zone(profile, cfg)["enabled"]
    assert load_zone(profile, cfg, live=True) == {"enabled": True, "roi": [0, 0, 1, 1], "auto": True}
    disabled = save_zone({"enabled": False, "roi": [0, 0, 1, 1]}, cfg)
    assert load_zone(profile, cfg, live=True) == disabled
    for invalid in ({"auto": 1}, {"auto": True, "roll_deg": 0}):
        with pytest.raises(ValueError):
            validate_zone({**disabled, **invalid})


def test_auto_tilt_recovers_tile_only_plate_without_starving_other_tiles(monkeypatch):
    from app import lane_scan
    from app.far_detection import lane_tiles

    config = dict(load_profile()["far"], enabled=True, auto=True, roi=[0, 0, 1, 1])
    scan = lane_scan.LaneScan(config)
    image = np.zeros((1944, 2592, 3), np.uint8)
    tiles = lane_tiles(image.shape, config)
    seen = set()
    target = tiles[2]

    def local_hits(frame, detector, cfg):
        region = tuple(round(a*n) for a, n in zip(cfg["roi"], (2592, 1944, 2592, 1944)))
        seen.add(region)
        if region == target and cfg["roll_deg"] == 20:
            yield Detection("plate", "plate", .9, (200, 250, 290, 282))

    monkeypatch.setattr(lane_scan, "rotated_hits", local_hits)
    results = [scan.scan(image, None, tiles, [], True) for _ in range(4)]
    assert [len(hits) for hits, _ in results] == [0, 1, 1, 1]
    assert all(stats["tiles"] <= 4 for _, stats in results)
    assert set(tiles) <= seen


def test_tilted_refinement_requires_matching_text_and_one_vote_per_frame():
    from app.types import PlateRead

    p = make()
    seen = []
    def recognize(view):
        refined = view.shape[:2] == (64, 192)
        seen.append(refined)
        return PlateRead(PLATE, confidence=.95 if refined else .77)

    p.reader.read_detailed = recognize
    for i in range(3):
        (d,) = p.analyse(scene(), tracking=True, live=True)
        assert d.extra["plate_reads"] == i+1
        assert d.extra["plate_confirmed"] == (i == 2)
        assert d.extra["recognition_conf"] == .95
    assert seen.count(True) == seen.count(False) == 15
    p.reset()
    p.reader.read_detailed = lambda v: PlateRead(
        "MH02CD3456" if v.shape[:2] == (64, 192) else PLATE, confidence=.77
    )
    (d,) = p.analyse(scene(), tracking=True, live=True)
    assert d.extra["recognition_conf"] < .77 and not d.extra["plate_confirmed"]


def test_tight_crop_can_recover_incomplete_tilted_read():
    from app.types import PlateRead

    p = make()
    p.reader.read_detailed = lambda view: PlateRead(
        PLATE if view.shape[:2] == (64, 192) else "?", confidence=.94
    )
    for _ in range(3):
        (d,) = p.analyse(scene(), tracking=True, live=True)
    assert d.extra["refined"] and d.extra["plate_text"] == PLATE
    assert d.extra["plate_reads"] == 3
