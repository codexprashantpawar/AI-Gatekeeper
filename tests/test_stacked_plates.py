import os

import cv2
import numpy as np
import pytest

from app.config import load_profile
from app.pipeline import Pipeline
from app.plate_proposals import stacked_hits
from app.plate_rules import PlateRules
from app.stacked_plate import read_stacked, row_break
from app.tilted_plate import rotated_hits
from app.types import Detection, PlateRead
from app.vehicle_types import vehicle_type


def plate():
    image = np.full((104, 188, 3), 245, np.uint8)
    for text, y in [("GJ05", 38), ("AB1234", 88)]:
        w = cv2.getTextSize(text, 0, 1.32, 3)[0][0]
        cv2.putText(image, text, (94 - w // 2, y), 0, 1.32, (10,) * 3, 3, cv2.LINE_AA)
    return image


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("2 Wheeler", "motorcycle"),
        ("motorbike", "motorcycle"),
        ("scooter", "motorcycle"),
        ("3-wheeler", "three_wheeler"),
        ("auto rickshaw", "three_wheeler"),
        ("10 wheeler", "truck"),
        ("lorry", "truck"),
        ("van", "car"),
        ("bus", "bus"),
        ("plate", None),
    ],
)
def test_vehicle_labels(label, expected):
    assert vehicle_type(label) == expected


def test_tall_vehicle_is_searched_even_when_narrow():
    class Detector:
        def detect_in_boxes(self, frame, boxes, **kwargs):
            assert boxes == [(10, 5, 64, 132)]
            return [
                Detection("plate", "plate", 0.9, (14, 70, 59, 96), extra={"src_box": 0})
            ]

    p = Pipeline(objects=object(), plates=Detector(), reader=None)
    for name in ["scooter", "bicycle", "unknown"]:
        vehicle = Detection("vehicle", name, 0.97, (10, 5, 64, 132))
        found = p._detect_plates(np.zeros((144, 144, 3), np.uint8), [vehicle])
        assert len(found) == 1


def test_compact_neural_box_survives_lane_rotation():
    class Detector:
        def detect_in_boxes(self, *args, **kwargs):
            return [Detection("plate", "plate", 0.9, (291, 302, 349, 338))]

    frame = np.zeros((640, 640, 3), np.uint8)
    cfg = dict(load_profile()["far"], roi=[0, 0, 1, 1], roll_deg=0)
    (hit,) = rotated_hits(frame, Detector(), cfg)
    assert hit.bbox == (291, 302, 349, 338)
    assert hit.extra["compact"]


def test_stacked_proposals_respect_roi_and_ignore_blank_signs():
    frame = np.full((400, 640, 3), 55, np.uint8)
    frame[120:224, 45:233] = plate()
    frame[120:224, 360:548] = plate()
    cfg = dict(load_profile()["far"], roi=[0.5, 0, 1, 1])
    hits = list(stacked_hits(frame, cfg))
    assert hits and all(hit.bbox[0] >= 320 for hit in hits)
    frame[120:224, 360:548] = 240
    assert not list(stacked_hits(frame, cfg))
    assert row_break(frame[120:224, 360:548]) is None


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["GJ05", "GJ05", "AB1234", "AB1234"], "GJ05AB1234"),
        (["GJ05", "GJ05", "AB1234", "AB1284"], None),
        (["GJ05", "GJ05", "", ""], None),
        (["GJ05", "GJ05", "AB12_34", "AB12_34"], None),
    ],
)
def test_two_rows_require_consistent_complete_text(lines, expected):
    profile = load_profile()["plate"]
    rows = iter(lines)
    extra = {}
    text, weight = read_stacked(
        plate(),
        profile["quality"],
        lambda _: PlateRead(next(rows), confidence=0.85),
        PlateRules(profile["rules"]),
        extra,
    )
    assert weight > 0 and text == expected
    if expected:
        assert extra["frame_ocr_conf"] == pytest.approx(0.85)
    else:
        assert "frame_ocr_conf" not in extra


def test_small_plate_retry_never_overrules_two_valid_numbers():
    cfg = load_profile()["plate"]
    crop = cv2.resize(plate(), (64, 36))
    for alternate, expected in [("AB1284", None), ("", "GJ05AB1234")]:
        answers = iter(["GJ05", "GJ05", "AB1234", alternate, "GJ05", "AB1234"])
        text, _ = read_stacked(
            crop,
            cfg["quality"],
            lambda _, answers=answers: PlateRead(next(answers)),
            PlateRules(cfg["rules"]),
            {},
        )
        assert text == expected
        if alternate:
            assert next(answers) == "GJ05"


def test_profile_can_register_a_new_model_label_without_code_changes():
    profile = load_profile()
    profile["detector"]["vehicle_aliases"]["truck"].append("freight carrier")
    p = Pipeline(objects=object(), plates=object(), reader=None, profile=profile)
    vehicle = Detection("vehicle", "Freight_Carrier", 0.95, (10, 10, 380, 250))
    number = Detection("plate", "plate", 0.89, (80, 100, 240, 142))
    p._link_plates([vehicle, number])
    assert number.extra["vehicle_type"] == "truck"
    assert vehicle_type(vehicle.label) is None


def test_legacy_profile_can_use_both_layouts_and_new_options_can_narrow_search():
    profile = load_profile()
    del profile["plate"]["stacked"]
    del profile["detector"]["vehicle_aliases"]
    p = Pipeline(objects=object(), plates=object(), reader=None, profile=profile)
    p.set_zone({"enabled": True, "auto": True, "roi": [0, 0, 1, 1]})
    frame = np.full((280, 320, 3), 20, np.uint8)
    frame[82:186, 50:238] = plate()
    assert list(stacked_hits(frame, p.far.cfg))
    assert not list(
        stacked_hits(frame, {**p.far.cfg, "stacked": {**p.stacked, "max_aspect": 1.2}})
    )


@pytest.mark.parametrize(
    "level, x, y, angle", [(89, 64, 72, -27), (159, 160, 124, 13), (248, 315, 208, 39)]
)
def test_scene_changes_position_brightness_and_rotation(level, x, y, angle):
    cfg = dict(load_profile()["far"], roi=[0, 0, 1, 1])
    tile = cv2.convertScaleAbs(plate(), alpha=level / 255)
    transform = cv2.getRotationMatrix2D((94, 52), -angle, 0.5)
    transform[:, 2] += (x - 94, y - 52)
    image = cv2.warpAffine(tile, transform, (405, 300), borderValue=(15,) * 3)
    assert any(
        abs(cx - x) < 3 and abs(cy - y) < 3 and abs(deg - angle) < 3
        for d in stacked_hits(image, cfg)
        for cx, cy, _, _, deg in [d.extra["rotated_rect"]]
    )


@pytest.mark.skipif(
    os.getenv("RUN_DISTANCE_REPLAY") != "1", reason="requires plate and OCR weights"
)
def test_randomised_plates_without_vehicle_boxes(monkeypatch, tmp_path):
    """Generate reproducible ground truth independently of the OCR pipeline."""
    from dataclasses import replace

    from app.config import settings
    from app.plate_display import PlateDisplay

    class Empty:
        def detect(self, frame):
            return []

    monkeypatch.setenv("OCR_DEVICE", "cpu")
    config = replace(settings, output_dir=tmp_path, plate_weights="models/far.onnx")
    p = Pipeline(objects=Empty(), cfg=config)
    p.set_zone({"enabled": True, "auto": True, "roi": [0, 0, 1, 1]})
    rng = np.random.default_rng(913)
    expected = {}
    frame = np.full((1944, 2592, 3), 34, np.uint8)
    for i in range(24):
        row, col = divmod(i, 6)
        x, y = (
            col * 432 + int(rng.integers(135, 297)),
            row * 486 + int(rng.integers(162, 324)),
        )
        num = (
            f"{rng.choice(p.pp['rules']['regions'])}{rng.integers(1, 99):02d}"
            + "".join(rng.choice(list("ABCDEGHJKLMNPRSTUVWXYZ"), 2))
            + f"{rng.integers(1, 9999):04d}"
        )
        split = int(rng.choice([4, 5, 6]))
        angle = rng.uniform(-45, 45)
        w = int(rng.integers(60, 160))
        level = int(rng.integers(105, 250))
        tile = np.full((256, 256, 3), 34, np.uint8)
        color = (level,) * 3 if i % 2 == 0 else (20, int(level * 0.84), level)
        cv2.rectangle(tile, (34, 76), (222, 180), color, -1)
        for line, base in [(num[:split], 114), (num[split:], 164)]:
            width = cv2.getTextSize(line, 0, 1.32, 3)[0][0]
            cv2.putText(
                tile, line, (128 - width // 2, base), 0, 1.32, (8,) * 3, 3, cv2.LINE_AA
            )
        frame[y - 128 : y + 128, x - 128 : x + 128] = cv2.warpAffine(
            tile,
            cv2.getRotationMatrix2D((128, 128), -angle, w / 188),
            (256, 256),
            borderValue=(34,) * 3,
        )
        expected[num] = (x, y)

    display = PlateDisplay()
    for i in range(5):
        detections = p.analyse(frame, tracking=True, live=True)
        display.update(frame, detections, detections, frame, i, i)
        if i < 2:
            assert not display.active
            continue
        assert len(display.active) == len(expected)
        assert {d["text"] for d in display.active} == set(expected)
        for d in display.active:
            x, y = expected[d["text"]]
            left, top, right, bottom = d["bbox"]
            assert left < x < right and top < y < bottom
