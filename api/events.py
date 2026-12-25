import logging
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session as DB

from api import schemas as s
from api.db import Session, get_db
from api.deps import audit, current_user, ingest_key, need, to_utc
from api.models import Alert, Camera, FaceDet, Person, User, VehDet, Vehicle, now
from api.rules import face_verdict, norm_plate, vehicle_verdict
from api.settings import cfg
from app import live_engine as le
from app.config import load_profile
from app.vehicle_types import vehicle_labels, vehicle_type

r = APIRouter(tags=["events"])


def live_camera(db, cid):
    c = db.get(Camera, cid)
    if not c or not c.is_active:
        raise HTTPException(404, "camera not found or inactive")
    c.last_seen = now()
    return c


def raise_alert(db, cam, atype, msg, at, face=None, veh=None, same=None):
    """one alert per (camera, type, same subject) inside the cooldown window"""
    if atype is None:
        return None
    if cfg.cooldown > 0:
        since = at - timedelta(seconds=cfg.cooldown)
        st = select(Alert.id).where(Alert.camera_id == cam, Alert.type == atype, Alert.created_at >= since, Alert.created_at <= at)
        if face is not None:
            st = st.join(FaceDet, Alert.face_id == FaceDet.id).where(same)
        if veh is not None:
            st = st.join(VehDet, Alert.veh_id == VehDet.id).where(same)
        if db.scalar(st.limit(1)):
            return None
    a = Alert(camera_id=cam, type=atype, message=msg, face_id=face, veh_id=veh, created_at=at)
    db.add(a)
    db.flush()
    return a.id


@r.post("/api/ingest/face", response_model=s.Ingested, status_code=201, dependencies=[Depends(ingest_key)])
def ingest_face(b: s.IngestFace, db: DB = Depends(get_db)):
    cam = live_camera(db, b.camera_id)
    person = None
    if b.kind == "Face":
        if b.person_id:
            person = db.get(Person, b.person_id)
            if not person or person.deleted_at:
                raise HTTPException(404, "person not found")
    elif not b.animal_type:
        raise HTTPException(422, "animal_type is required for animals")
    status, atype, msg = face_verdict(b.kind, person)
    d = FaceDet(camera_id=cam.id, at=to_utc(b.detected_at), kind=b.kind, person_id=person.id if person else None,
                similarity=(b.similarity or 0.0) if b.kind == "Face" else None,
                animal=b.animal_type if b.kind == "Animal" else None, conf=b.confidence, status=status,
                snapshot=b.snapshot_path)
    db.add(d)
    db.flush()
    same = FaceDet.animal == d.animal if b.kind == "Animal" else (FaceDet.person_id == d.person_id if d.person_id else FaceDet.person_id.is_(None))
    aid = raise_alert(db, cam.id, atype, msg, d.at, face=d.id, same=same)
    db.commit()
    return s.Ingested(detection_id=d.id, status=status, alert_id=aid)


@r.post("/api/ingest/vehicle", response_model=s.Ingested, status_code=201, dependencies=[Depends(ingest_key)])
def ingest_vehicle(b: s.IngestVehicle, db: DB = Depends(get_db)):
    cam = live_camera(db, b.camera_id)
    plate = norm_plate(b.plate)
    veh = db.scalar(select(Vehicle).where(Vehicle.plate == plate, Vehicle.deleted_at.is_(None))) if plate else None
    status, atype, msg = vehicle_verdict(plate, veh)
    d = VehDet(camera_id=cam.id, at=to_utc(b.detected_at), vtype=b.vtype, plate=plate, plate_conf=b.plate_conf,
               conf=b.confidence, vehicle_id=veh.id if veh else None, status=status, snapshot=b.snapshot_path)
    db.add(d)
    db.flush()
    aid = raise_alert(db, cam.id, atype, msg, d.at, veh=d.id, same=VehDet.plate == plate)
    db.commit()
    return s.Ingested(detection_id=d.id, status=status, alert_id=aid)


def span(st, model, cam, frm, to):
    if cam:
        st = st.where(model.camera_id == cam)
    if frm:
        st = st.where(model.at >= to_utc(frm))
    if to:
        st = st.where(model.at < to_utc(to))
    return st



@r.get("/api/detections/faces", response_model=s.Page[s.FaceDetOut])
def faces(camera_id: int | None = None, kind: str | None = None, status: str | None = None, person_id: int | None = None,
          frm: datetime | None = None, to: datetime | None = None, limit: int = Query(50, ge=1, le=500),
          offset: int = Query(0, ge=0), _: User = Depends(current_user), db: DB = Depends(get_db)):
    st = span(select(FaceDet), FaceDet, camera_id, frm, to)
    for col, v in ((FaceDet.kind, kind), (FaceDet.status, status), (FaceDet.person_id, person_id)):
        if v is not None:
            st = st.where(col == v)
    total = db.scalar(select(func.count()).select_from(st.order_by(None).subquery()))
    rows = db.scalars(st.order_by(FaceDet.at.desc(), FaceDet.id.desc()).limit(limit).offset(offset)).unique().all()
    items = [s.FaceDetOut(id=x.id, camera_id=x.camera_id, at=x.at, kind=x.kind, person_id=x.person_id,
                          person_name=x.person.full_name if x.person else None, similarity=x.similarity,
                          animal=x.animal, conf=x.conf, status=x.status, snapshot=x.snapshot) for x in rows]
    return s.Page(total=total, items=items)


@r.get("/api/detections/vehicles", response_model=s.Page[s.VehDetOut])
def vehicles(camera_id: int | None = None, status: str | None = None, plate: str | None = None, frm: datetime | None = None,
             to: datetime | None = None, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
             _: User = Depends(current_user), db: DB = Depends(get_db)):
    st = span(select(VehDet), VehDet, camera_id, frm, to)
    if status:
        st = st.where(VehDet.status == status)
    if plate:
        st = st.where(VehDet.plate.like(f"%{norm_plate(plate) or plate}%"))
    total = db.scalar(select(func.count()).select_from(st.order_by(None).subquery()))
    rows = db.scalars(st.order_by(VehDet.at.desc(), VehDet.id.desc()).limit(limit).offset(offset)).unique().all()
    items = [s.VehDetOut(id=x.id, camera_id=x.camera_id, at=x.at, vtype=x.vtype, plate=x.plate, plate_conf=x.plate_conf,
                         conf=x.conf, vehicle_id=x.vehicle_id, owner=x.vehicle.owner if x.vehicle else None,
                         status=x.status, snapshot=x.snapshot) for x in rows]
    return s.Page(total=total, items=items)


def alert_out(a):
    f, v = a.face, a.veh
    return s.AlertOut(id=a.id, camera_id=a.camera_id, type=a.type, message=a.message, status=a.status,
                      created_at=a.created_at, acked_by=a.acked_by, acked_at=a.acked_at, face_id=a.face_id,
                      veh_id=a.veh_id, person_name=f.person.full_name if f and f.person else None,
                      plate=v.plate if v else None, snapshot=(f.snapshot if f else v.snapshot if v else None))


@r.get("/api/alerts", response_model=s.Page[s.AlertOut])
def alerts(status: str | None = None, type: str | None = None, camera_id: int | None = None, limit: int = Query(50, ge=1, le=500),
           offset: int = Query(0, ge=0), _: User = Depends(current_user), db: DB = Depends(get_db)):
    st = select(Alert)
    for col, v in ((Alert.status, status), (Alert.type, type), (Alert.camera_id, camera_id)):
        if v is not None:
            st = st.where(col == v)
    total = db.scalar(select(func.count()).select_from(st.order_by(None).subquery()))
    rows = db.scalars(st.order_by(Alert.created_at.desc(), Alert.id.desc()).limit(limit).offset(offset)).unique().all()
    return s.Page(total=total, items=[alert_out(a) for a in rows])


@r.get("/api/alerts/counts")
def alert_counts(_: User = Depends(current_user), db: DB = Depends(get_db)):
    got = dict(db.execute(select(Alert.status, func.count()).group_by(Alert.status)).all())
    return {k: got.get(k, 0) for k in ("New", "Acknowledged", "Resolved")}


def close(aid, state, user, db):
    a = db.get(Alert, aid)
    if not a:
        raise HTTPException(404, "alert not found")
    if a.status == "Resolved" or (a.status == state):
        raise HTTPException(409, f"alert is already {a.status}")
    a.status = state
    a.acked_by, a.acked_at = (a.acked_by or user.id), (a.acked_at or now())
    audit(db, user, "ResolveAlert" if state == "Resolved" else "AckAlert", "Alerts", aid)
    db.commit()
    return alert_out(a)


@r.post("/api/alerts/{aid}/ack", response_model=s.AlertOut)
def ack(aid: int, u: User = Depends(need("Operator")), db: DB = Depends(get_db)):
    return close(aid, "Acknowledged", u, db)


@r.post("/api/alerts/{aid}/resolve", response_model=s.AlertOut)
def resolve(aid: int, u: User = Depends(need("Operator")), db: DB = Depends(get_db)):
    return close(aid, "Resolved", u, db)



# ---- live engine -> database
_log = logging.getLogger("uvicorn.error")
_ANIMALS = {"dog", "cat", "cow", "horse", "sheep", "bird", "elephant", "bear", "zebra", "giraffe", "monkey"}

_halt = threading.Event()


def _pct(v):
    m = re.search(r"[\d.]+", str(v))
    return min(1.0, float(m.group()) / 100) if m else 0.0


def _snap(ev):
    b = le.get_img(str(ev["id"]))
    if not b:
        return None
    d = Path(cfg.media_dir)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{ev['kind']}_{int(time.time())}_{ev['id']}.jpg"
    f.write_bytes(b)
    return str(f)


def _sync_gallery(db):
    people = db.scalars(select(Person).where(Person.deleted_at.is_(None), Person.is_active == True,
                                             Person.face_count > 0)).all()
    if not people:
        return
    names, embs = [], []
    for p in people:
        v = np.frombuffer(p.face_vectors, np.float32).reshape(-1, 512)
        names += [p.full_name] * len(v)
        embs.append(v)
    with le.G.lock:
        le.G.names, le.G.embs = names, np.vstack(embs)


_cache, _unk = {}, []


def _sharp(b):
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE) if b else None
    return 0.0 if im is None else float(cv2.Laplacian(im, cv2.CV_64F).var()) * min(im.shape[:2])


def _write(ev, b):
    d = Path(cfg.media_dir)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{ev['kind']}_{int(time.time())}_{ev['id']}.jpg"
    f.write_bytes(b)
    return str(f)


def _seen(db, model, hit, q, b, ev):
    """Same subject again: refresh its timer, keep only the sharper and larger picture."""
    row = db.get(model, hit["det"])
    if not row:
        return False
    hit["t"] = time.time()
    if b and q > hit["q"]:
        old, row.snapshot, hit["q"] = row.snapshot, _write(ev, b), q
        if old:
            try:
                Path(old).unlink()
            except OSError:
                pass
    db.commit()
    return True


def _store(db, cam, ev, image=None):
    profile = load_profile()
    sc = profile["storage"]
    kind, label, text = ev["kind"], (ev.get("label") or "").lower(), ev.get("text") or ""
    conf, at, t = _pct(ev["conf"]), now(), time.time()
    b = image if image is not None else le.get_img(str(ev["id"]))
    q = _sharp(b)
    for k in [k for k, v in _cache.items() if t - v["t"] > 3600]:
        del _cache[k]
    _unk[:] = [u for u in _unk if t - u["t"] < sc["unknown_face_s"]]
    if kind == "plate" or (kind == "vehicle" and sc["store_plateless_vehicles"]):
        plate = norm_plate(text) if kind == "plate" else None
        if kind == "plate" and not plate:
            return
        detected_type = vehicle_type(ev.get("vehicle_type") or label, vehicle_labels(profile["detector"]))
        if kind == "vehicle" and not detected_type:
            return
        tag = "plate" if plate else "veh"
        hit = next((v for k, v in _cache.items() if k[0] == cam.id and k[1] == tag and t - v["t"] < sc["plate_s"]
                    and k[2] == (plate or label)), None)
        if hit and _seen(db, VehDet, hit, q, b, ev):
            return
        veh = db.scalar(select(Vehicle).where(Vehicle.plate == plate, Vehicle.deleted_at.is_(None))) if plate else None
        status, atype, msg = vehicle_verdict(plate, veh)
        # Preserve detector confidence independently of the plate reader.
        reader_conf = ev.get("recognition_conf")
        d = VehDet(camera_id=cam.id, at=at, vtype=detected_type or (veh.vtype if veh else None) or "unknown", plate=plate,
                   plate_conf=(reader_conf if reader_conf is not None else conf) if plate else None,
                   conf=ev.get("detector_conf", conf), vehicle_id=veh.id if veh else None,
                   status=status, snapshot=_write(ev, b) if b else None)
        db.add(d)
        db.flush()
        if plate:
            raise_alert(db, cam.id, atype, msg, at, veh=d.id, same=VehDet.plate == plate)
        key, entry = (cam.id, tag, plate or label), dict(t=t, det=d.id, q=q)
        db.commit()
        _cache[key] = entry
        return
    elif kind == "animal" or (kind not in ("face", "plate", "vehicle", "person") and label in _ANIMALS):
        key = (cam.id, "animal", label)
        hit = _cache.get(key)
        if hit and t - hit["t"] < sc["animal_s"] and _seen(db, FaceDet, hit, q, b, ev):
            return
        status, atype, msg = face_verdict("Animal", None)
        d = FaceDet(camera_id=cam.id, at=at, kind="Animal", person_id=None, similarity=None,
                    animal=(label or kind)[:30], conf=conf, status=status, snapshot=_write(ev, b) if b else None)
        db.add(d)
        db.flush()
        raise_alert(db, cam.id, atype, msg, at, face=d.id, same=FaceDet.animal == d.animal)
        _cache[key] = dict(t=t, det=d.id, q=q)
    elif kind == "face":
        person = None
        if text and text not in ("UNKNOWN", "FACE"):
            person = db.scalar(select(Person).where(Person.full_name == text, Person.deleted_at.is_(None)))
        v, hit = le.get_emb(ev["id"]), None
        if person:
            h = _cache.get((cam.id, "face", person.id))
            hit = h if h and t - h["t"] < sc["known_face_s"] else None
        elif v is None:
            return
        else:
            hit = next((u for u in _unk if float(u["emb"] @ v) >= sc["unknown_sim"]), None)
        if hit and _seen(db, FaceDet, hit, q, b, ev):
            return
        status, atype, msg = face_verdict("Face", person)
        d = FaceDet(camera_id=cam.id, at=at, kind="Face", person_id=person.id if person else None,
                    similarity=conf, animal=None, conf=conf, status=status, snapshot=_write(ev, b) if b else None)
        db.add(d)
        db.flush()
        same = FaceDet.person_id == d.person_id if d.person_id else FaceDet.person_id.is_(None)
        raise_alert(db, cam.id, atype, msg, at, face=d.id, same=same)
        if person:
            _cache[(cam.id, "face", person.id)] = dict(t=t, det=d.id, q=q)
        else:
            _unk.append(dict(t=t, emb=v, det=d.id, q=q))
    db.commit()


def _drain_live(db, cam, last_id):
    """Acknowledge each plate only once storage succeeds, even across UI eviction."""
    state = le.S
    with state.lock:
        batch = {e["id"]: (e, None) for e in state.events
                 if e["id"] > last_id and e["kind"] != "plate"}
        batch.update(state.pending_plates)
    for event_id, (event, image) in sorted(batch.items()):
        _store(db, cam, event, image)
        if image is not None:
            with state.lock:
                state.pending_plates.pop(event_id, None)
        last_id = max(last_id, event_id)
    return last_id


def _bridge_loop():
    last_id, last_sync, last_beat = 0, 0.0, 0.0
    while not _halt.is_set():
        try:
            with Session() as db:
                cam = db.scalar(select(Camera).where(Camera.is_active == True).order_by(Camera.id))
                if time.time() - last_sync > 10:
                    _sync_gallery(db)
                    last_sync = time.time()
                if cam and not le.S.status.startswith("camera disconnected") and time.time() - last_beat > 5:
                    cam.last_seen = now()
                    db.commit()
                    last_beat = time.time()
                if cam:
                    last_id = _drain_live(db, cam, last_id)
        except Exception:
            _log.exception("bridge error")
        _halt.wait(1.0)


def bridge_start():
    threading.Thread(target=_bridge_loop, daemon=True, name="bridge").start()


def bridge_stop():
    _halt.set()


    

@r.get("/api/media/{name}")
def media(name: str, _: User = Depends(current_user)):
    root = Path(cfg.media_dir).resolve()
    f = (root / Path(name).name).resolve()
    if not f.is_file() or not f.is_relative_to(root):
        raise HTTPException(404, "image not found")
    return FileResponse(f, media_type="image/jpeg")
