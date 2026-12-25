"""Regression checks for the live overlay, OCR evidence and camera retries."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.detectors.plate import PlateReader
from app.live_preview import draw
from app.plate_score import character_score, current_plate, scores
from app.plate_vote import PlateVoter
from app.stream_health import StreamHealth
from app.types import Detection

NUMBER = "GJ05AB1234"


@pytest.mark.parametrize("standalone", [False, True])
def test_no_car_or_pending_boxes_then_green_only(standalone):
    frame = np.zeros((150, 480, 3), np.uint8)
    vehicle = Detection("vehicle", "car", 0.95, (10, 16, 400, 140))
    plate = Detection("plate", "plate", 0.77, (50, 75, 165, 100))
    plate.extra["plate_text"] = NUMBER
    draw(frame, [vehicle, plate], 1, 1, show_score=standalone)
    assert not frame.any()
    plate.extra.update(plate_confirmed=True, recognition_conf=0.945)
    draw(frame, [vehicle, plate], 1, 1, show_score=standalone)
    assert frame[:, :, 1].any()
    assert not frame[:, :, (0, 2)].any()
    draw(frame, [Detection("person", "person", 0.9, (200, 32, 310, 120))], 1, 1)
    assert frame[:, :, 0].any()


def test_real_character_scores_include_weak_digits_and_exclude_padding():
    assert character_score([1.0, 0.36, 0.0], "AB") == pytest.approx(0.6)
    assert character_score([1.0, 0.0], "AB") == 0
    assert character_score([float("nan")], "A") is None
    assert character_score([0.9], "AB") is None
    reader = PlateReader.__new__(PlateReader)
    reader._alphabet = None
    pred = SimpleNamespace(plate="AB__", char_probs=[1.0, 0.36, 0.0, 0.0])
    reader.m = SimpleNamespace(
        run=lambda source, return_confidence: [pred] if return_confidence else []
    )
    img = np.ones((20, 80, 3), np.uint8)
    assert reader.read_detailed(img).confidence == pytest.approx(0.6)
    assert reader.read_batch([img])[0].confidence == pytest.approx(0.6)
    reader.m = SimpleNamespace(run=lambda source: ["AB"])
    assert reader.read_detailed(img).confidence is None


def test_conflict_lowers_score_and_no_floor_or_fake_ocr():
    voter = PlateVoter(min_reads=3)
    for _ in range(3):
        voter.add(NUMBER, 1.0, 0.96)
    assert voter.result().recognition_conf == 0.96
    voter.add("MH02CD3456", 1.0, 0.99)
    result = voter.result()
    assert result.confirmed and result.recognition_conf == 0.72
    d = Detection("plate", "plate", 0.77, (20, 40, 130, 80))
    assert scores(d)["conf"] == "77%" and scores(d)["conf_source"] == "detector"
    d.extra.update(
        plate_confirmed=True, plate_reads=3, recognition_conf=result.recognition_conf
    )
    active = [{"text": NUMBER, **scores(d)}]
    assert active[0]["conf"] == "72%" and active[0]["detector_conf"] == 0.77
    event = {"text": NUMBER, "id": 3, "conf": "96%"}
    assert current_plate(event, active)["conf"] == "72%"
    assert event["conf"] == "96%"
    assert current_plate(event, [{"text": "MH02CD3456", **scores(d)}]) == event


def test_network_decode_retry_and_timeout(monkeypatch):
    from app import stream_health

    health = StreamHealth()
    frame = np.ones((20, 80, 3), np.uint8)

    def capture(*responses):
        return SimpleNamespace(read=iter(responses).__next__)

    monkeypatch.setattr(stream_health.time, "sleep", lambda _: None)
    missed = (False, None)
    ok, img = health.read(capture(missed, (True, frame)))
    assert ok and img is frame and health.recovered_reads == 1
    assert health.read(capture(missed, missed)) == missed
    assert health.report()["failed_reads"] == 1
    monkeypatch.setattr(stream_health.time, "monotonic", iter([0.0, 5.0]).__next__)
    assert health.read(capture(missed)) == missed
    assert health.failed_reads == 2


def test_disputed_characters_trigger_bounded_early_rereads():
    voter = PlateVoter(min_reads=3)
    for _ in range(3):
        voter.add(NUMBER, 1.0, 0.72)
    assert voter.result().confirmed and not voter.stable
    for _ in range(3):
        voter.add(NUMBER, 1.0, 0.72)
    assert voter.stable and voter.result().recognition_conf == 0.72
