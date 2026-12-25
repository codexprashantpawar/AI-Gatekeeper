import numpy as np

from app.plate_display import PlateDisplay
from app.types import Detection


def label(text="GJ05AB1234", x=40):
    return Detection(
        "plate",
        "plate",
        0.94,
        (x, 30, x + 92, 55),
        extra={
            "text": text,
            "plate_text": text,
            "plate_confirmed": True,
        },
    )


def test_long_parking_and_occlusion_without_repeated_inference():
    d = PlateDisplay()
    image = np.random.default_rng(6).integers(20, 225, (80, 300, 3), dtype=np.uint8)
    a, b = label(), label("GJ05AB1235", 160)
    assert len(d.update(image, [], [a, b], image.copy(), 1, 0)) == 2
    for sec in (1, 6, 12, 100, 600):
        visible = d.update(image, [], [], image, sec + 1, sec)
        assert [v.extra["text"] for v in visible] == ["GJ05AB1234", "GJ05AB1235"]
    occluded = image.copy()
    occluded[30:55, 40:132] = 0
    assert len(d.update(occluded, [], [], image, 601, 601)) == 1
    assert len(d.update(image, [], [], image, 601, 601.3)) == 2
    assert not d.update(np.zeros_like(image), [], [], image, 602, 602)
    assert not d.active
    assert not d.update(np.zeros_like(image), [], [], image, 603, 603)
    assert not d.update(image, [], [], image, 604, 604)


def test_replacement_does_not_inherit_stale_track_or_delayed_result():
    d = PlateDisplay()
    rng = np.random.default_rng(24)
    old, new = rng.integers(5, 245, (2, 100, 210, 3), dtype=np.uint8)
    previous = label()
    assert not d.update(new, [], [previous], old, 10, 20)
    assert d.update(old, [], [previous], old, 11, 21)
    previous.extra["fresh_read"] = False
    assert not d.update(new, [previous], [previous], new, 12, 22)
    current = label("MH02AB5234")
    latest = d.update(new, [current], [current], new, 13, 23)
    assert [p.extra["text"] for p in latest] == ["MH02AB5234"]
    assert len(d.labels) == 1


def test_label_follows_plate_without_visual_match_becoming_an_event():
    d = PlateDisplay()
    rng = np.random.default_rng(70)
    image = rng.integers(0, 255, (70, 230, 3), dtype=np.uint8)
    plate = label()
    d.update(image, [], [plate], image, 1, 0)
    for i in range(1, 10):
        moved = np.roll(image, i * 7, axis=1)
        visible = d.update(moved, [], [], image, 2, i / 10)
        assert visible[0].bbox[0] == 40 + 7 * i
    assert plate.bbox == (40, 30, 132, 55)


def test_confirmed_number_logged_once_while_parked():
    from app.live_preview import fresh_events

    last = {}
    frame = np.zeros((100, 310, 3), np.uint8)
    plate = label()
    active = [{"text": plate.extra["plate_text"]}]
    assert len(list(fresh_events([plate], active, frame, last, 0, 10, False))) == 1
    for sec in (5, 9, 12, 60, 600):
        assert not list(
            fresh_events([label(x=93)], active, frame, last, sec, 10, False)
        )
    assert len(list(fresh_events([plate], [], frame, last, 630, 10, False))) == 1
    unknown = Detection("plate", "plate", 0.98, (10, 10, 90, 36))
    assert not list(fresh_events([unknown], [], frame, last, 900, 10, False))


def test_120_independent_labels_reconnect_and_departure():
    d = PlateDisplay()
    image = np.random.default_rng(7).integers(0, 255, (1944, 2592, 3), dtype=np.uint8)
    plates = []
    for i in range(120):
        row, col = divmod(i, 12)
        plate = label(f"GJ05AB{1000+i}")
        x, y = 40 + col*210, 50 + row*180
        plate.bbox = (x, y, x+100, y+24)
        plates.append(plate)
    assert len(d.update(image, [], plates, image, 1, 0)) == 120
    assert len(d.update(image.copy(), [], [], None, 2, 120)) == 120
    assert len(d.frozen()) == 120 and not d.active
    assert len(d.update(image, [], [], None, 3, 240)) == 120
    replacement = image.copy()
    replacement[:180] = 0
    d.update(replacement, [], [], None, 4, 241)
    assert {a["text"] for a in d.active} == {p.extra["text"] for p in plates[12:]}
    assert not d.update(np.zeros_like(image), [], [], None, 5, 242)
