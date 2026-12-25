"""Passage tests use independent captures. No registration enters the scanner."""

import itertools
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.config import load_profile
from app.live_preview import fresh_events
from app.motion_ocr import blur_kernel
from app.motion_scan import MotionScan, MotionWorker
from app.plate_display import PlateDisplay
from app.plate_rules import PlateRules
from app.types import Detection, PlateRead

ZONE = {"enabled": True, "auto": True, "roi": [0, 0, 1, 1]}


class Reader:
    def __init__(self):
        self.text = "GJ05AB1234"

    def read_detailed(self, image):
        return PlateRead(self.text, confidence=0.92)

    def read_batch(self, images):
        return [self.read_detailed(v) for v in images]


def scene(x=None, number="GJ05AB1234"):
    image = np.full((270, 1280, 3), 45, np.uint8)
    if x is not None:
        cv2.rectangle(image, (x, 105), (x + 174, 147), (244,) * 3, -1)
        cv2.putText(image, number, (x + 10, 136), 0, 0.77, (15,) * 3, 2, cv2.LINE_AA)
    return image


def scanner():
    worker = MotionScan(load_profile(), Reader())
    assert not worker.scan(scene(), ZONE, 0)
    return worker


def test_large_jump_exact_reads_and_preview_match():
    worker = scanner()
    assert not worker.scan(scene(10), ZONE, 0.08)
    assert not worker.scan(scene(380), ZONE, 0.16)
    (result,) = worker.scan(scene(750), ZONE, 0.24)
    d = result.detection
    assert d.extra["plate_reads"] == 3 and d.extra["read_span_ms"] == 160
    assert d.extra["recognition_conf"] == pytest.approx(0.92)
    assert result.evidence.size
    display = PlateDisplay()
    current = scene(1090)
    (moved,) = display.update(current, [], [], None, 1, 0.3, [result])
    assert abs(moved.bbox[0] - 1090) < 3
    assert not display.update(scene(), [], [], None, 2, 0.4)
    assert not display.active


def test_duplicate_stale_and_conflicting_frames_do_not_confirm():
    worker = scanner()
    for x, t in [(10, 0.1), (380, 0.1), (750, 0.1), (380, 0.2)]:
        assert not worker.scan(scene(x), ZONE, t)
    worker.reader.text = "GJ05AB1284"
    assert not worker.scan(scene(750), ZONE, 0.3)
    worker.reader.text = "GJ05AB1234"
    assert not worker.scan(scene(900), ZONE, 1.35)
    assert not worker.scan(scene(540), ZONE, 1.45)
    assert not worker.scan(scene(180), dict(ZONE, roi=[0, 0, 0.9, 1]), 1.55)


def test_motion_rejects_conflicting_views_and_still_frames():
    worker = scanner()

    def conflict(images):
        return [
            PlateRead("GJ05AB1234" if i == 0 else "GJ05AB1284")
            for i, _ in enumerate(images)
        ]

    worker.reader.read_batch = conflict
    for i, x in enumerate([10, 380, 750, 1090], 1):
        assert not worker.scan(scene(x), ZONE, i / 12)
    assert not worker.history
    worker = scanner()
    for i in range(10):
        assert not worker.scan(scene(150), ZONE, (i + 1) / 20)
    assert worker.stats["reads"] == 1


def test_repeated_restore_needs_unmodified_evidence():
    worker = scanner()
    for x in [10, 60, 110, 160]:
        d = Detection(
            "plate",
            "plate",
            0.8,
            (x, 100, x + 174, 146),
            extra={
                "plate_text": "GJ05AB1234",
                "quality": {"sharpness": 50},
                "source_support": False,
            },
        )
        assert worker.observe(d, x / 500, scene(x), scene(x)) is None


def test_latest_only_and_reset_cancels_inflight_result():
    state = SimpleNamespace(zone=ZONE)
    reader = SimpleNamespace(url="source", ok=True, sync=False)
    w = MotionWorker(SimpleNamespace(profile=load_profile()), state, reader)
    for i in range(8):
        w.offer(scene(i), i)
    version, seq, *_ = w.slot
    assert seq == 7
    w.clear()
    w.publish(version, None)
    assert not w.drain()
    w.offer(scene(40), 9)
    reader.ok = False
    assert not w.drain() and not w.slot
    state.zone = dict(ZONE, enabled=False)
    w.offer(scene(80), 10)
    assert not w.slot


def test_short_burst_is_bounded_and_never_replays_expired_samples():
    w = MotionWorker(
        SimpleNamespace(profile=load_profile()),
        SimpleNamespace(zone=ZONE),
        SimpleNamespace(url="source", ok=True, sync=False),
    )
    w.offer(scene(), 0)
    w.sampling = True
    for seq in range(1, 9):
        w.offer(scene(seq), seq)
    assert len(w.burst) == 2
    now = w.slot[-1]
    assert w.take(now)[1] == 1
    assert w.take(now + 1)[1] == 8
    assert w.slot is None and not w.burst
    w.offer(scene(), 9)
    assert w.take(w.slot[-1])[1] == 9
    assert w.slot is None and not w.burst
    w.offer(scene(), 10)
    w.clear()
    assert not w.sampling and not w.burst and w.slot is None


def test_busy_frame_rotates_priority_across_vehicles():
    worker = scanner()
    worker.options["work_budget_ms"] = 0
    confirmed = []
    sides = []
    for i in range(1, 7):
        frame = np.maximum(scene(40 * i), scene(700 + 40 * i))
        worker.scan(frame, ZONE, i / 25, confirmed.append)
        # Both signs have the same test text. Inspect the chosen position
        # directly to check scheduling independently of the text matcher.
        x = worker.history[worker.reader.text][-1][1][0]
        sides.append(x < 600)
    assert all(a != b for a, b in itertools.pairwise(sides))


def test_motion_cooldown_allows_new_pass_after_departure():
    worker = scanner()
    for i in range(3):
        results = worker.scan(scene(30 + i * 360), ZONE, (i + 1) / 20)
    d = results[0].detection
    active = [{"text": d.extra["text"]}]
    last = {}
    assert len(list(fresh_events([d, d], active, scene(), last, 1, 2, False))) == 1
    assert not list(fresh_events([d], active, scene(), last, 4, 2, False))
    assert not list(fresh_events([], [], scene(), last, 5, 2, False))
    assert len(list(fresh_events([d], active, scene(), last, 8, 2, False))) == 1


@pytest.mark.parametrize("axis,length", [(1, 5), (0, 7)])
def test_blur_estimate_from_pixels(axis, length):
    img = np.random.default_rng(30).integers(0, 256, (150, 220), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 1)
    blurred = cv2.blur(img, (length, 1) if axis == 1 else (1, length))
    assert blur_kernel(blurred, load_profile()["motion"]) == (length, axis)


def test_short_zone_number_does_not_accept_blind_corrections():
    rules = PlateRules(load_profile()["plate"]["rules"])
    assert rules.fit("DL4CA1234").cost == 0
    assert rules.fit("DL4CA123X") is None


@pytest.mark.skipif(
    os.getenv("RUN_DISTANCE_REPLAY") != "1", reason="requires local OCR weights"
)
def test_two_vehicles_moving_in_opposite_directions(monkeypatch):
    from app.config import settings
    from app.detectors.plate import PlateReader

    monkeypatch.setenv("OCR_DEVICE", "cpu")
    scanner = MotionScan(load_profile(), PlateReader(settings.ocr_model))
    scanner.scan(scene(), ZONE, 0)
    confirmed = {}
    for i in range(5):
        frame = np.maximum(scene(20 + 80 * i), scene(1060 - 80 * i, "MH12CD4567"))
        for result in scanner.scan(frame, ZONE, (i + 1) / 25):
            d = result.detection
            confirmed[d.extra["plate_text"]] = d.extra["motion_step"][0]
    assert confirmed == {"GJ05AB1234": 80, "MH12CD4567": -80}


@pytest.mark.skipif(
    os.getenv("RUN_DISTANCE_REPLAY") != "1", reason="requires local OCR weights"
)
@pytest.mark.parametrize(
    "speed,angle,number",
    [
        (50, 0, "GJ05AB1234"),
        (100, 0, "MH12CD4567"),
        (100, -22, "KA03EF4567"),
        (50, 18, "GJ05AB6543"),
    ],
)
def test_speed_simulation_with_motion_blur(speed, angle, number, monkeypatch):
    """25 fps, 1/1250 exposure and 112 px per 52 cm. Speed is simulated."""
    from app.config import settings
    from app.detectors.plate import PlateReader

    monkeypatch.setenv("OCR_DEVICE", "cpu")
    scanner = MotionScan(load_profile(), PlateReader(settings.ocr_model))
    fps, pixels, exposure = 25, 112, 1250
    velocity = speed / 3.6 * pixels / 0.52
    tile = np.full((150, 260, 3), 45, np.uint8)
    cv2.rectangle(tile, (40, 51), (220, 99), (12,) * 3, -1)
    cv2.rectangle(tile, (43, 54), (217, 96), (244,) * 3, -1)
    cv2.putText(tile, number, (53, 85), 0, 0.77, (15,) * 3, 2, cv2.LINE_AA)
    matrix = cv2.getRotationMatrix2D((130, 75), angle, pixels / 175)
    tile = cv2.warpAffine(tile, matrix, (260, 150), borderValue=(45,) * 3)
    tile = cv2.blur(tile, (round(velocity / exposure), 1))
    base = np.full((1944, 2592, 3), 45, np.uint8)
    scanner.scan(base, ZONE, 0)
    for i in range(fps):
        x = round(i * velocity / fps)
        if x + 260 > base.shape[1]:
            break
        frame = base.copy()
        frame[900:1050, x : x + 260] = tile
        jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])[1]
        frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        found = scanner.scan(frame, ZONE, (i + 1) / fps)
        if found:
            assert i >= 2 and len(found) == 1
            assert found[0].detection.extra["text"] == number
            return
    pytest.fail("No registration confirmed during the simulated passage")
