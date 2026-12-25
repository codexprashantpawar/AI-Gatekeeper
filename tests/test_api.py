import base64
import os
import sys
from datetime import datetime, timedelta, timezone

os.environ["DB_URL"] = "sqlite://"
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.settings import cfg

cfg.ingest_key, cfg.secret, cfg.cooldown = "k", "s" * 32, 30

from api import check_db, import_gallery
from api.db import Base, Session, engine, odbc_string
from api.main import app
from api.models import Camera, User
from api.rules import face_verdict, norm_plate, vehicle_verdict
from api.security import hash_pw

KEY = {"X-Ingest-Key": "k"}
PW = "password123"


@pytest.fixture()
def c():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    cfg.ingest_key, cfg.cooldown = "k", 30
    with Session() as db:
        for e, r in (("admin@x.com", "Admin"), ("op@x.com", "Operator"), ("view@x.com", "Viewer")):
            db.add(User(email=e, full_name=r, password_hash=hash_pw(PW), role=r))
        db.add(Camera(name="Gate", source_url="rtsp://user:secret@cam/1"))
        db.add(Camera(name="Back", source_url="0"))
        db.commit()
    with TestClient(app) as cl:
        yield cl


def auth(c, who):
    r = c.post("/api/auth/token", data={"username": f"{who}@x.com", "password": PW})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def vec(n=1, seed=0):
    return base64.b64encode(np.random.default_rng(seed).normal(size=(n, 512)).astype(np.float32).tobytes()).decode()


def person(c, name="Ravi", access="Allowed", consent=True, who="op"):
    r = c.post("/api/persons", json={"full_name": name, "access": access, "consent": consent}, headers=auth(c, who))
    assert r.status_code == 201, r.text
    return r.json()["id"]


def face(c, **kw):
    body = dict(camera_id=1, kind="Face", confidence=0.9, similarity=0.0) | kw
    return c.post("/api/ingest/face", json=body, headers=KEY)


def veh(c, **kw):
    body = dict(camera_id=1, vtype="car", confidence=0.9) | kw
    return c.post("/api/ingest/vehicle", json=body, headers=KEY)


# ---------- auth and roles
def test_login_and_me(c):
    assert c.post("/api/auth/token", data={"username": "admin@x.com", "password": "wrong"}).status_code == 401
    assert c.post("/api/auth/token", data={"username": "nobody@x.com", "password": PW}).status_code == 401
    h = auth(c, "admin")
    assert c.get("/api/auth/me", headers=h).json()["role"] == "Admin"
    assert c.get("/api/auth/me").status_code == 401
    assert c.get("/api/auth/me", headers={"Authorization": "Bearer junk"}).status_code == 401
    with Session() as db:
        db.query(User).filter_by(email="view@x.com").one().is_active = False
        db.commit()
    assert c.post("/api/auth/token", data={"username": "view@x.com", "password": PW}).status_code == 401


def test_deactivated_user_token_stops_working(c):
    h = auth(c, "view")
    with Session() as db:
        db.query(User).filter_by(email="view@x.com").one().is_active = False
        db.commit()
    assert c.get("/api/auth/me", headers=h).status_code == 401


def test_roles_enforced(c):
    body = {"full_name": "A", "consent": True}
    assert c.post("/api/persons", json=body, headers=auth(c, "view")).status_code == 403
    assert c.post("/api/persons", json=body, headers=auth(c, "op")).status_code == 201
    user = {"email": "n@x.com", "full_name": "N", "password": PW, "role": "Viewer"}
    assert c.post("/api/users", json=user, headers=auth(c, "op")).status_code == 403
    assert c.post("/api/users", json=user, headers=auth(c, "admin")).status_code == 201
    assert c.post("/api/users", json=user, headers=auth(c, "admin")).status_code == 409
    assert c.post("/api/users", json=user | {"email": "bad", "password": "short"}, headers=auth(c, "admin")).status_code == 422
    assert c.get("/api/users", headers=auth(c, "view")).status_code == 403


def test_admin_cannot_lock_self_out(c):
    h = auth(c, "admin")
    me = c.get("/api/auth/me", headers=h).json()["id"]
    assert c.patch(f"/api/users/{me}", json={"is_active": False}, headers=h).status_code == 400
    assert c.patch(f"/api/users/{me}", json={"role": "Viewer"}, headers=h).status_code == 400
    assert c.patch(f"/api/users/{me}", json={"full_name": "Boss"}, headers=h).status_code == 200


def test_cameras_hide_address_from_non_admin(c):
    assert c.get("/api/cameras", headers=auth(c, "admin")).json()[0]["source_url"].startswith("rtsp://")
    assert all(x["source_url"] is None for x in c.get("/api/cameras", headers=auth(c, "view")).json())
    assert c.post("/api/cameras", json={"name": "Gate", "source_url": "x"}, headers=auth(c, "admin")).status_code == 409
    assert c.post("/api/cameras", json={"name": "New", "source_url": "x"}, headers=auth(c, "op")).status_code == 403


# ---------- registered people
def test_face_data_needs_consent_and_valid_vectors(c):
    pid = person(c, consent=False)
    h = auth(c, "op")
    put = lambda **kw: c.put(f"/api/persons/{pid}/faces", json=dict(model="m", count=2, vectors_b64=vec(2)) | kw, headers=h)
    assert put().status_code == 409
    assert c.patch(f"/api/persons/{pid}", json={"consent": True}, headers=h).json()["consent_at"].endswith("Z")
    assert c.patch(f"/api/persons/{pid}", json={"consent": False}, headers=h).status_code == 400
    assert put().json()["face_count"] == 2
    assert put(count=3).status_code == 422
    assert put(vectors_b64="!!!").status_code == 422
    assert put(count=11, vectors_b64=vec(11)).status_code == 422
    nan = base64.b64encode(np.full((1, 512), np.nan, np.float32).tobytes()).decode()
    assert put(count=1, vectors_b64=nan).status_code == 422
    assert "face_vectors" not in c.get(f"/api/persons/{pid}", headers=h).json()


def test_gallery_needs_key_and_returns_vectors(c):
    pid = person(c)
    h = auth(c, "op")
    raw = vec(3, seed=5)
    c.put(f"/api/persons/{pid}/faces", json=dict(model="m", count=3, vectors_b64=raw), headers=h)
    person(c, "NoFace")
    assert c.get("/api/faces/gallery").status_code == 401
    assert c.get("/api/faces/gallery", headers={"X-Ingest-Key": "bad"}).status_code == 401
    g = c.get("/api/faces/gallery", headers=KEY).json()
    assert len(g) == 1 and g[0]["person_id"] == pid and g[0]["count"] == 3 and g[0]["vectors_b64"] == raw
    cfg.ingest_key = None
    assert c.get("/api/faces/gallery", headers=KEY).status_code == 503


def test_forget_erases_person(c):
    pid = person(c, "Secret Name")
    c.put(f"/api/persons/{pid}/faces", json=dict(model="m", count=1, vectors_b64=vec()), headers=auth(c, "op"))
    assert c.post(f"/api/persons/{pid}/forget", headers=auth(c, "op")).status_code == 403
    assert c.post(f"/api/persons/{pid}/forget", headers=auth(c, "admin")).status_code == 204
    assert c.get(f"/api/persons/{pid}", headers=auth(c, "admin")).status_code == 404
    assert c.get("/api/faces/gallery", headers=KEY).json() == []
    with Session() as db:
        from api.models import Audit, Person
        p = db.get(Person, pid)
        assert p.full_name == "Deleted person" and p.face_vectors is None and not p.is_active
        assert db.query(Audit).filter_by(action="ForgetPerson").count() == 1


# ---------- registered vehicles
def test_vehicle_plates_normalised_and_unique(c):
    h = auth(c, "op")
    r = c.post("/api/vehicles", json={"plate": "mh 12-ab 1234", "vtype": "car"}, headers=h)
    assert r.status_code == 201 and r.json()["plate"] == "MH12AB1234"
    assert c.post("/api/vehicles", json={"plate": "MH12AB1234"}, headers=h).status_code == 409
    other = c.post("/api/vehicles", json={"plate": "KA01XY0001"}, headers=h).json()["id"]
    assert c.patch(f"/api/vehicles/{other}", json={"plate": "mh12ab1234"}, headers=h).status_code == 409
    assert c.delete(f"/api/vehicles/{r.json()['id']}", headers=h).status_code == 204
    assert c.post("/api/vehicles", json={"plate": "MH12AB1234"}, headers=h).status_code == 201
    assert len(c.get("/api/vehicles", headers=h).json()) == 2
    assert c.post("/api/vehicles", json={"plate": "MH12AB1234"}, headers=auth(c, "view")).status_code == 403


# ---------- ingest rules
def test_face_rules(c):
    ok, bad = person(c, "Ravi"), person(c, "Banned", "Blocked")
    r = face(c, person_id=ok, similarity=0.7).json()
    assert r["status"] == "Authorized" and r["alert_id"] is None
    r = face(c, person_id=bad, similarity=0.8).json()
    assert r["status"] == "Unauthorized" and r["alert_id"]
    r = face(c, similarity=0.1).json()
    assert r["status"] == "Unauthorized" and r["alert_id"]
    types = {a["type"] for a in c.get("/api/alerts", headers=auth(c, "view")).json()["items"]}
    assert types == {"BlockedPerson", "UnauthorizedPerson"}
    assert face(c, person_id=999).status_code == 404
    assert face(c, camera_id=99).status_code == 404
    assert face(c, confidence=1.5).status_code == 422


def test_animal_rules(c):
    assert face(c, kind="Animal", animal_type=None, similarity=None).status_code == 422
    r = face(c, kind="Animal", animal_type="dog", similarity=None, person_id=None).json()
    assert r["status"] == "Unauthorized" and r["alert_id"]
    a = c.get("/api/alerts", headers=auth(c, "view")).json()["items"][0]
    assert a["type"] == "Animal"


def test_ingest_needs_key(c):
    body = dict(camera_id=1, kind="Face", confidence=0.5)
    assert c.post("/api/ingest/face", json=body).status_code == 401
    assert c.post("/api/ingest/face", json=body, headers={"X-Ingest-Key": "nope"}).status_code == 401
    assert c.post("/api/ingest/face", json=body, headers=auth(c, "admin")).status_code == 401
    cfg.ingest_key = None
    assert c.post("/api/ingest/face", json=body, headers=KEY).status_code == 503


def test_vehicle_rules(c):
    h = auth(c, "op")
    c.post("/api/vehicles", json={"plate": "MH12AB1234", "access": "Allowed"}, headers=h)
    c.post("/api/vehicles", json={"plate": "KA01XY0001", "access": "Blocked"}, headers=h)
    r = veh(c, plate="mh12 ab-1234 ").json()
    assert r["status"] == "Authorized" and r["alert_id"] is None
    r = veh(c, plate="KA01XY0001").json()
    assert r["status"] == "Unauthorized" and r["alert_id"]
    r = veh(c, plate="DL09ZZ9999").json()
    assert r["status"] == "Unauthorized" and r["alert_id"]
    r = veh(c).json()
    assert r["status"] == "Unauthorized" and r["alert_id"] is None
    types = sorted(a["type"] for a in c.get("/api/alerts", headers=h).json()["items"])
    assert types == ["BlockedVehicle", "UnauthorizedVehicle"]
    lst = c.get("/api/detections/vehicles", headers=h).json()
    assert lst["total"] == 4 and lst["items"][-1]["plate"] == "MH12AB1234"


def test_alert_cooldown(c):
    assert face(c).json()["alert_id"]
    assert face(c).json()["alert_id"] is None
    assert face(c, camera_id=2).json()["alert_id"]
    assert face(c, kind="Animal", animal_type="dog", similarity=None).json()["alert_id"]
    assert face(c, kind="Animal", animal_type="dog", similarity=None).json()["alert_id"] is None
    assert face(c, kind="Animal", animal_type="cow", similarity=None).json()["alert_id"]
    assert veh(c, plate="DL09ZZ9999").json()["alert_id"]
    assert veh(c, plate="DL09ZZ9999").json()["alert_id"] is None
    assert veh(c, plate="DL09ZZ0000").json()["alert_id"]
    cfg.cooldown = 0
    assert face(c).json()["alert_id"]
    assert c.get("/api/detections/faces?camera_id=1&status=Unauthorized", headers=auth(c, "view")).json()["total"] >= 5


# ---------- alerts workflow
def test_alert_workflow(c):
    aid = face(c).json()["alert_id"]
    assert c.get("/api/alerts/counts", headers=auth(c, "view")).json() == {"New": 1, "Acknowledged": 0, "Resolved": 0}
    assert c.post(f"/api/alerts/{aid}/ack", headers=auth(c, "view")).status_code == 403
    r = c.post(f"/api/alerts/{aid}/ack", headers=auth(c, "op")).json()
    assert r["status"] == "Acknowledged" and r["acked_by"] and r["acked_at"].endswith("Z")
    assert c.post(f"/api/alerts/{aid}/ack", headers=auth(c, "op")).status_code == 409
    assert c.post(f"/api/alerts/{aid}/resolve", headers=auth(c, "admin")).json()["status"] == "Resolved"
    assert c.post(f"/api/alerts/{aid}/resolve", headers=auth(c, "admin")).status_code == 409
    assert c.post("/api/alerts/999/ack", headers=auth(c, "op")).status_code == 404
    assert c.get("/api/alerts/counts", headers=auth(c, "view")).json()["Resolved"] == 1


def test_detection_lists_filter_and_page(c):
    pid = person(c, "Ravi")
    for i in range(5):
        face(c, person_id=pid, similarity=0.5 + i / 20, detected_at=f"2026-01-0{i + 1}T10:00:00Z")
    h = auth(c, "view")
    r = c.get("/api/detections/faces?limit=2&offset=1", headers=h).json()
    assert r["total"] == 5 and len(r["items"]) == 2
    assert r["items"][0]["at"] == "2026-01-04T10:00:00Z" and r["items"][0]["person_name"] == "Ravi"
    r = c.get("/api/detections/faces?frm=2026-01-02T00:00:00Z&to=2026-01-04T00:00:00Z", headers=h).json()
    assert r["total"] == 2
    assert c.get("/api/detections/faces?person_id=999", headers=h).json()["total"] == 0
    assert c.get("/api/detections/faces?limit=0", headers=h).status_code == 422
    assert c.get("/api/detections/faces").status_code == 401


# ---------- reports
def test_daily_report_respects_time_zone(c):
    pid = person(c, "Ravi")
    face(c, person_id=pid, detected_at="2026-01-01T23:30:00Z")
    face(c, detected_at="2026-01-02T10:00:00Z")
    face(c, camera_id=2, kind="Animal", animal_type="dog", similarity=None, detected_at="2026-01-02T11:00:00Z")
    veh(c, plate="DL09ZZ9999", detected_at="2026-01-02T12:00:00Z")
    h = auth(c, "view")
    utc = c.get("/api/reports/daily?date=2026-01-02&tz=0", headers=h).json()
    t = utc["totals"]
    assert (t["authorized_faces"], t["unauthorized_faces"], t["animals"], t["unauthorized_vehicles"], t["alerts"]) == (0, 1, 1, 1, 3)
    assert [x["camera"] for x in utc["cameras"]] == ["Gate", "Back"] and utc["cameras"][1]["animals"] == 1
    ist = c.get("/api/reports/daily?date=2026-01-02&tz=330", headers=h).json()["totals"]
    assert ist["authorized_faces"] == 1
    rng = c.get("/api/reports/range?end=2026-01-02&days=2&tz=0", headers=h).json()
    assert [x["date"] for x in rng] == ["2026-01-01", "2026-01-02"] and rng[0]["authorized_faces"] == 1
    assert c.get("/api/reports/range?end=2026-01-02&days=99", headers=h).status_code == 422


def test_dashboard(c):
    person(c)
    face(c)
    d = c.get("/api/dashboard?tz=0", headers=auth(c, "view")).json()
    assert d["new_alerts"] == 1 and d["registered_persons"] == 1 and d["today"]["unauthorized_faces"] == 1
    assert d["cameras_total"] == 2 and d["cameras_online"] == 1


# ---------- tools
def test_import_gallery(c, tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(1)
    names = ["Ravi"] * 12 + ["Sita"] * 2 + ["Bad"]
    embs = rng.normal(size=(15, 512)).astype(np.float32)
    embs[-1] = np.nan
    np.savez(tmp_path / "gallery.npz", names=np.array(names), embs=embs)
    (tmp_path / "Ravi_3.jpg").write_bytes(b"x")
    (tmp_path / "Ravi_x_4.jpg").write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "gallery.npz")])
    import_gallery.main()
    out = capsys.readouterr().out
    assert "imported 2 person(s)" in out
    ps = {p["full_name"]: p for p in c.get("/api/persons", headers=auth(c, "view")).json()}
    assert set(ps) == {"Ravi", "Sita"} and ps["Ravi"]["face_count"] == 10 and ps["Sita"]["face_count"] == 2
    assert ps["Ravi"]["photo_path"].endswith("Ravi_3.jpg") and ps["Sita"]["photo_path"] is None
    assert ps["Ravi"]["consent_at"] is None
    g = c.get("/api/faces/gallery", headers=KEY).json()
    assert {x["name"]: len(base64.b64decode(x["vectors_b64"])) for x in g} == {"Ravi": 10 * 2048, "Sita": 2 * 2048}
    import_gallery.main()
    assert "imported 0 person(s), skipped 2" in capsys.readouterr().out


def test_check_db_detects_missing_table(c):
    with pytest.raises(SystemExit) as e:
        check_db.main()
    assert e.value.code == 0
    Base.metadata.tables["Alerts"].drop(engine)
    with pytest.raises(SystemExit) as e:
        check_db.main()
    assert e.value.code == 1


def test_odbc_string():
    class C:
        db_driver, db_server, db_name, db_user, db_pass = "ODBC Driver 17 for SQL Server", r"(localdb)\MSSQLLocalDB", "GateAI", None, None
    s = odbc_string(C)
    assert s.startswith("DRIVER={ODBC Driver 17 for SQL Server};SERVER=(localdb)\\MSSQLLocalDB;DATABASE=GateAI")
    assert "Trusted_Connection=yes" in s and "UID=" not in s
    C.db_user, C.db_pass = "sa", "pw"
    assert "UID=sa;PWD=pw" in odbc_string(C) and "Trusted_Connection" not in odbc_string(C)


def test_rules_and_health(c):
    assert norm_plate(" mh-12 ab/1234 ") == "MH12AB1234" and norm_plate("---") is None and norm_plate(None) is None

    class P:
        is_active, access, full_name = True, "Allowed", "A"
    assert face_verdict("Face", P())[0] == "Authorized"
    P.access = "Blocked"
    assert face_verdict("Face", P())[1] == "BlockedPerson"
    assert face_verdict("Face", None)[1] == "UnauthorizedPerson"
    assert vehicle_verdict("X1", None)[1] == "UnauthorizedVehicle" and vehicle_verdict(None, None)[1] is None
    assert c.get("/api/health").json() == {"status": "ok"}


def test_lane_admin_only_and_readback(c, monkeypatch, tmp_path):
    from api import live
    from app import roi
    monkeypatch.setattr(roi, "zone_path", lambda cfg: tmp_path / "zone.json")
    monkeypatch.setattr(live.le.S, "zone", live.le.S.zone)
    value = {"enabled": True, "roi": [0.1, 0.2, 0.8, 0.9]}
    assert c.put("/live/zone", json=value).status_code == 401
    assert c.put("/live/zone", json=value, headers=auth(c, "view")).status_code == 403
    admin = auth(c, "admin")
    assert c.put("/live/zone", json={"enabled": 1}, headers=admin).status_code == 422
    assert c.put("/live/zone", json=value, headers=admin).json() == value
    assert c.get("/live/api/state").json()["zone"] == value


def test_live_storage_keeps_different_confirmed_numbers(c, monkeypatch, tmp_path):
    from api import events
    from api.models import VehDet

    monkeypatch.setattr(events, "_cache", {})
    monkeypatch.setattr(events.cfg, "media_dir", str(tmp_path))
    monkeypatch.setattr(events.le, "get_img", lambda key: None)
    with Session() as db:
        cam = db.get(Camera, 1)
        for i, text in enumerate(["GJ05AB1234", "GJ05AB1234", "GJ05AB1235", ""]):
            events._store(db, cam, {"id": i, "kind": "plate", "text": text, "conf": "95%"})
        assert sorted(row.plate for row in db.query(VehDet)) == ["GJ05AB1234", "GJ05AB1235"]


def test_live_burst_survives_ui_eviction_and_database_retry(c, monkeypatch, tmp_path):
    from pathlib import Path
    from api import events
    from api.models import VehDet
    from app.types import Detection

    state = events.le.State()
    monkeypatch.setattr(events.le, "S", state)
    monkeypatch.setattr(events, "_cache", {})
    monkeypatch.setattr(events.cfg, "media_dir", str(tmp_path))
    plates = [f"GJ05AB{1000+i}" for i in range(120)]
    for i, text in enumerate(plates):
        d = Detection("plate", "plate", .95, (0, 0, 64, 24), extra={"text": text})
        state.add(d, np.full((24, 64, 3), i, dtype=np.uint8))
    assert len(state.events) == events.le.MAX_EVENTS
    assert events.le.state()["pending_plates"] == len(plates)
    with Session() as db:
        cam = db.get(Camera, 1)
        store = events._store

        def fail(db, cam, event, image):
            if event["id"] == 11:
                raise OSError("simulated media outage")
            store(db, cam, event, image)

        monkeypatch.setattr(events, "_store", fail)
        with pytest.raises(OSError):
            events._drain_live(db, cam, 0)
        assert len(state.pending_plates) == 110
        monkeypatch.setattr(events, "_store", store)
        assert events._drain_live(db, cam, 0) == 120
        assert not state.pending_plates
        assert events._drain_live(db, cam, 120) == 120
        saved = db.query(VehDet).order_by(VehDet.id).all()
        assert [v.plate for v in saved] == plates
        assert all(Path(v.snapshot).read_bytes().startswith(b"\xff\xd8") for v in saved)


@pytest.mark.skipif(os.getenv("RUN_DISTANCE_REPLAY") != "1", reason="requires local plate and OCR weights")
def test_crowded_plate_grid_through_ocr_and_storage(c, monkeypatch, tmp_path):
    """Controlled readability test. No vehicle boxes or ground truth supplied to OCR."""
    from dataclasses import replace
    from pathlib import Path

    import cv2
    from api import events
    from api.models import VehDet
    from app.config import settings
    from app.live_preview import fresh_events
    from app.pipeline import Pipeline
    from app.plate_display import PlateDisplay

    class MissedVehicles:
        def detect(self, frame):
            return []

    monkeypatch.setenv("OCR_DEVICE", "cpu")
    monkeypatch.setattr(events, "_cache", {})
    monkeypatch.setattr(events.cfg, "media_dir", str(tmp_path))
    state = events.le.State()
    monkeypatch.setattr(events.le, "S", state)
    config = replace(settings, output_dir=tmp_path, plate_weights="models/far.onnx")
    pipeline = Pipeline(objects=MissedVehicles(), cfg=config)
    pipeline.set_zone({"enabled": True, "auto": True, "roi": [0, 0, 1, 1]})
    image = np.full((1944, 2592, 3), 124, np.uint8)
    expected = {}
    for k in range(120):
        row, col = divmod(k, 12)
        x, y = 108 + 216*col, 97 + 194*row
        text = f"GJ05AB{1234 + k*59}"
        expected[row, col] = text
        for w, h, color in [(102, 66, 48), (90, 24, 12), (87, 21, 244)]:
            cv2.rectangle(image, (x-w, y-h), (x+w, y+h), (color,)*3, -1)
        cv2.putText(image, text, (x-77, y+10), cv2.FONT_HERSHEY_SIMPLEX, .77, (15,)*3, 2, cv2.LINE_AA)

    display, last = PlateDisplay(), {}
    for i in range(4):
        ds = pipeline.analyse(image, tracking=True, live=True)
        for d in ds:
            d.extra["text"] = d.extra.get("plate_text")
        display.update(image, ds, ds, image, i, i)
        for _, d in fresh_events(ds, display.active, image, last, i, 10, False):
            state.add(d, pipeline.best_plate(d))
        if i < 2:
            assert not display.active
        else:
            assert len(display.active) == 120
            for plate in display.active:
                x, y, r, b = plate["bbox"]
                cell = (int((y+b)/388), int((x+r)/432))
                assert plate["text"] == expected[cell]
    assert len(state.pending_plates) == 120
    with Session() as db:
        events._drain_live(db, db.get(Camera, 1), 0)
        records = db.query(VehDet).all()
        assert len(records) == 120
        assert {v.plate for v in records} == set(expected.values())
        assert all(Path(v.snapshot).is_file() for v in records)


def test_live_plate_scores_keep_detector_and_recognition_separate(c, monkeypatch, tmp_path):
    from api import events
    from api.models import VehDet
    from app.types import Detection

    state = events.le.State()
    monkeypatch.setattr(events.le, "S", state)
    monkeypatch.setattr(events, "_cache", {})
    monkeypatch.setattr(events.cfg, "media_dir", str(tmp_path))
    plate = Detection("plate", "plate", .77, (0, 0, 100, 30), extra={
        "plate_text": "GJ05AB1234", "plate_confirmed": True, "plate_reads": 3,
        "plate_conf": 1., "recognition_conf": .9456,
    })
    state.add(plate, np.full((30, 100, 3), 127, dtype=np.uint8))
    status = c.get("/live/api/state").json()
    assert status["plate"]["conf"] == "95%"
    assert status["plate"]["conf_source"] == "ocr"
    assert status["events"][0]["detector_conf"] == .77
    with Session() as db:
        events._drain_live(db, db.get(Camera, 1), 0)
        row = db.query(VehDet).one()
        assert row.conf == pytest.approx(.77)
        assert row.plate_conf == pytest.approx(.9456)


@pytest.mark.skipif(os.getenv("RUN_DISTANCE_REPLAY") != "1", reason="requires local plate and OCR weights")
@pytest.mark.parametrize("plate_width", [188, 68])
def test_mixed_vehicle_plates_through_display_and_database(c, monkeypatch, tmp_path, plate_width):
    """Real plate detector and OCR. Only the vehicle labels and boxes are fixtures."""
    from dataclasses import replace
    from pathlib import Path

    import cv2
    from api import events
    from api.models import VehDet
    from app.config import settings
    from app.live_preview import fresh_events
    from app.pipeline import Pipeline
    from app.plate_display import PlateDisplay
    from app.types import Detection

    cases = [
        ("scooter", "motorcycle", "GJ05", "AB1234", 0),
        ("auto rickshaw", "three_wheeler", "MH12", "CD4567", -12),
        ("10-wheeler", "truck", "KA03EF", "4567", 15),
        ("motorcycle", "motorcycle", "MH14A", "P5879", 32),
        (None, "unknown", "GJ05AB", "5678", -35),
        ("car", "car", "GJ05AB6543", "", 0),
    ]
    image = np.full((720, 1280, 3), 55, np.uint8)
    vehicles, expected = [], {}
    for i, (label, kind, upper, lower, angle) in enumerate(cases):
        row, col = divmod(i, 3)
        y, x = row * 320, col * 400
        if label:
            vehicles.append((label, (x + 16, y + 10, x + 384, y + 310)))
        expected[upper + lower] = kind
        tile = image[y:y+320, x:x+400]
        if lower:
            color = (24, 210, 250) if i in (1, 3) else (245,)*3
            cv2.rectangle(tile, (106, 108), (294, 212), color, -1)
            for text, baseline in [(upper, 146), (lower, 196)]:
                w = cv2.getTextSize(text, 0, 1.32, 3)[0][0]
                cv2.putText(tile, text, (200-w//2, baseline), 0, 1.32, (10,)*3, 3, cv2.LINE_AA)
            rotation = cv2.getRotationMatrix2D((200, 160), -angle, 1)
            tile[:] = cv2.warpAffine(tile, rotation, (400, 320), borderValue=(55,)*3)
        else:
            cv2.rectangle(tile, (113, 139), (287, 181), (244,)*3, -1)
            cv2.putText(tile, upper, (123, 170), 0, .77, (15,)*3, 2, cv2.LINE_AA)

    if plate_width != 188:
        # The OCR still operates on source pixels, even when the vehicle is
        # small compared with the full Matrix camera frame.
        scale = plate_width / 188
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        image = np.full((1944, 2592, 3), 55, np.uint8)
        top, left = 800, 1000
        image[top:top+small.shape[0], left:left+small.shape[1]] = small
        vehicles = [(label, tuple(round(a*scale) + offset for a, offset in
                                  zip(box, (left, top, left, top)))) for label, box in vehicles]

    class Vehicles:
        def detect(self, frame):
            return [Detection("vehicle", name, .95, box) for name, box in vehicles]

    monkeypatch.setenv("OCR_DEVICE", "cpu")
    monkeypatch.setattr(events, "_cache", {})
    monkeypatch.setattr(events.cfg, "media_dir", str(tmp_path))
    state = events.le.State()
    monkeypatch.setattr(events.le, "S", state)
    config = replace(settings, output_dir=tmp_path, plate_weights="models/far.onnx")
    pipeline = Pipeline(objects=Vehicles(), cfg=config)
    pipeline.set_zone({"enabled": True, "auto": True, "roi": [0, 0, 1, 1]})
    display, last = PlateDisplay(), {}
    for i in range(5):
        ds = pipeline.analyse(image, tracking=True, live=True)
        for d in ds:
            if d.kind == "plate":
                d.extra["text"] = d.extra.get("plate_text")
        display.update(image, ds, ds, image, i, i)
        for _, d in fresh_events(ds, display.active, image, last, i, 10, False):
            if d.kind == "plate":
                state.add(d, pipeline.best_plate(d))
        if i < 2:
            assert not display.active
        else:
            assert {v["text"] for v in display.active} == set(expected)
    assert len(state.pending_plates) == len(expected)
    with Session() as db:
        events._drain_live(db, db.get(Camera, 1), 0)
        records = db.query(VehDet).all()
        assert len(records) == len(expected)
        assert {v.plate: v.vtype for v in records} == expected
        assert all(Path(v.snapshot).is_file() for v in records)
