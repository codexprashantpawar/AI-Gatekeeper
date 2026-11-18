import base64
import binascii
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session as DB

from api import schemas as s
from api.db import get_db
from api.deps import audit, current_user, ingest_key, need
from api.models import Camera, Person, User, Vehicle, now
from api.rules import norm_plate
from api.settings import cfg

r = APIRouter(tags=["registry"])
VEC = 512 * 4
MAX_IMG = 10 << 20
_eng, _lock = None, threading.Lock()


def engine():
    global _eng
    with _lock:
        if _eng is None:
            from app.faces import FaceEngine
            _eng = FaceEngine()
        return _eng


def rm_file(p):
    if not p:
        return
    try:
        f, root = Path(p).resolve(), Path(cfg.media_dir).resolve()
        if f.is_file() and f.is_relative_to(root):
            f.unlink()
    except OSError:
        pass


def get_or_404(db, model, i, what):
    o = db.get(model, i)
    if not o or getattr(o, "deleted_at", None):
        raise HTTPException(404, f"{what} not found")
    return o


def conflict(db, msg):
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, msg)


# ---- cameras
@r.get("/api/cameras", response_model=list[s.CameraOut])
def cameras(u: User = Depends(current_user), db: DB = Depends(get_db)):
    out = [s.CameraOut.model_validate(c) for c in db.scalars(select(Camera).order_by(Camera.id))]
    if u.role != "Admin":
        for c in out:
            c.source_url = None
    return out


@r.post("/api/cameras", response_model=s.CameraOut, status_code=201)
def add_camera(b: s.CameraIn, a: User = Depends(need("Admin")), db: DB = Depends(get_db)):
    c = Camera(name=b.name.strip(), location=b.location, source_url=b.source_url.strip())
    db.add(c)
    conflict(db, "camera name already exists")
    audit(db, a, "AddCamera", "Cameras", c.id, c.name)
    db.commit()
    return c


@r.patch("/api/cameras/{cid}", response_model=s.CameraOut)
def edit_camera(cid: int, b: s.CameraPatch, a: User = Depends(need("Admin")), db: DB = Depends(get_db)):
    c = get_or_404(db, Camera, cid, "camera")
    for k, v in b.model_dump(exclude_unset=True).items():
        setattr(c, k, v.strip() if isinstance(v, str) else v)
    conflict(db, "camera name already exists")
    audit(db, a, "EditCamera", "Cameras", cid)
    db.commit()
    return c


# ---- registered persons
@r.get("/api/persons", response_model=list[s.PersonOut])
def persons(q: str = "", _: User = Depends(current_user), db: DB = Depends(get_db)):
    st = select(Person).where(Person.deleted_at.is_(None)).order_by(Person.full_name)
    if q:
        st = st.where(Person.full_name.like(f"%{q}%"))
    return db.scalars(st).all()


@r.get("/api/persons/{pid}", response_model=s.PersonOut)
def person(pid: int, _: User = Depends(current_user), db: DB = Depends(get_db)):
    return get_or_404(db, Person, pid, "person")


@r.post("/api/persons", response_model=s.PersonOut, status_code=201)
def add_person(b: s.PersonIn, a: User = Depends(need("Operator")), db: DB = Depends(get_db)):
    p = Person(full_name=b.full_name.strip(), access=b.access, notes=b.notes, created_by=a.id,
               consent_at=now() if b.consent else None)
    db.add(p)
    db.flush()
    audit(db, a, "AddPerson", "RegisteredPersons", p.id, p.full_name)
    db.commit()
    return p


@r.patch("/api/persons/{pid}", response_model=s.PersonOut)
def edit_person(pid: int, b: s.PersonPatch, a: User = Depends(need("Operator")), db: DB = Depends(get_db)):
    p = get_or_404(db, Person, pid, "person")
    d = b.model_dump(exclude_unset=True)
    if "consent" in d:
        if d.pop("consent"):
            p.consent_at = p.consent_at or now()
        else:
            raise HTTPException(400, "consent can only be recorded, not removed; use forget to erase a person")
    for k, v in d.items():
        setattr(p, k, v.strip() if isinstance(v, str) else v)
    audit(db, a, "EditPerson", "RegisteredPersons", pid, ", ".join(b.model_dump(exclude_unset=True)))
    db.commit()
    return p


@r.put("/api/persons/{pid}/faces", response_model=s.PersonOut)
def put_faces(pid: int, b: s.FacesIn, a: User = Depends(need("Operator")), db: DB = Depends(get_db)):
    p = get_or_404(db, Person, pid, "person")
    if not p.consent_at:
        raise HTTPException(409, "record the person's consent before storing face data")
    try:
        raw = base64.b64decode(b.vectors_b64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(422, "vectors_b64 is not valid base64")
    if len(raw) != b.count * VEC:
        raise HTTPException(422, f"expected {b.count * VEC} bytes ({b.count} x 512 float32), got {len(raw)}")
    if not np.isfinite(np.frombuffer(raw, np.float32)).all():
        raise HTTPException(422, "vectors contain NaN or infinity")
    p.face_vectors, p.face_count, p.face_model = raw, b.count, b.model
    audit(db, a, "SetFaces", "RegisteredPersons", pid, f"{b.count} angles, {b.model}")
    db.commit()
    return p


@r.post("/api/persons/{pid}/faces/enroll")
def enroll_faces(pid: int, files: list[UploadFile] = File(...), a: User = Depends(need("Operator")),
                 db: DB = Depends(get_db)):
    from app.faces import face_cfg, quality
    p = get_or_404(db, Person, pid, "person")
    if not p.consent_at:
        raise HTTPException(409, "record the person's consent before storing face data")
    if not 0 < len(files) <= 10:
        raise HTTPException(422, "send 1 to 10 images")
    c = face_cfg()
    e = c["enroll"]
    vecs = list(np.frombuffer(p.face_vectors, np.float32).reshape(-1, 512)) if p.face_vectors else []
    eng, skipped, saved = engine(), [], 0
    for f in files:
        raw = f.file.read(MAX_IMG + 1)
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if len(raw) <= MAX_IMG else None
        why = None
        if img is None:
            why = "not a valid image (max 10 MB)"
        elif len(vecs) >= e["max_per_person"]:
            why = f"{e['max_per_person']} angles already saved"
        else:
            fs = eng.faces(img)
            if not fs:
                why = "no face found"
            elif len(fs) > 1:
                why = "more than one face in the photo"
            else:
                why = quality(img, fs[0], e)
                if not why and vecs and float((np.stack(vecs) @ fs[0].emb).max()) >= e["dup_sim"]:
                    why = "same angle already saved"
                if not why:
                    vecs.append(fs[0].emb)
                    saved += 1
        if why:
            skipped.append({"file": f.filename, "why": why})
    if saved:
        p.face_vectors, p.face_count = np.stack(vecs).astype(np.float32).tobytes(), len(vecs)
        p.face_model = Path(c["rec_file"]).stem
        audit(db, a, "EnrollFaces", "RegisteredPersons", pid, f"+{saved} angles")
        db.commit()
    return {"saved": saved, "count": p.face_count, "skipped": skipped}




@r.post("/api/faces/recognize_snapshot")
def recognize_snapshot(_: User = Depends(need("Operator")), db: DB = Depends(get_db)):
    thr, src = os.getenv("FACE_MATCH_SIM"), os.getenv("ENROLL_CAMERA")
    if not thr or not src:
        raise HTTPException(500, "set FACE_MATCH_SIM and ENROLL_CAMERA in .env")
    cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW) if src.isdigit() else cv2.VideoCapture(src)
    if not cap.isOpened():
        raise HTTPException(503, "cannot open the camera")
    try:
        for _i in range(5):
            cap.read()
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise HTTPException(503, "camera gave no frame")
    people = db.scalars(select(Person).where(Person.deleted_at.is_(None), Person.is_active == True,
                                             Person.face_count > 0)).all()
    gal = [(p, np.frombuffer(p.face_vectors, np.float32).reshape(-1, 512)) for p in people]
    out = []
    for f in engine().faces(frame):
        best, score = None, -1.0
        for p, v in gal:
            sc = float((v @ f.emb).max())
            if sc > score:
                best, score = p, sc
        known = best is not None and score >= float(thr)
        out.append({"known": known, "name": best.full_name if known else None,
                    "access": best.access if known else None, "score": round(score, 3)})
    return {"faces": out}


_cam = {"frame": None, "labels": [], "t": 0.0, "run": False, "err": ""}
_cam_lock, _proc_lock = threading.Lock(), threading.Lock()


def _grab(src):
    cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW) if src.isdigit() else cv2.VideoCapture(src)
    if not cap.isOpened():
        _cam["err"], _cam["run"] = "cannot open the camera", False
        return
    _cam["err"] = ""
    while True:
        ok, f = cap.read()
        if ok:
            _cam["frame"] = f
        else:
            time.sleep(0.2)


@r.get("/api/live/frame.jpg")
def live_frame(_: User = Depends(current_user), db: DB = Depends(get_db)):
    src, thr = os.getenv("API_CAMERA"), os.getenv("FACE_MATCH_SIM")
    if not src or not thr:
        raise HTTPException(500, "set API_CAMERA and FACE_MATCH_SIM in .env")
    with _cam_lock:
        if not _cam["run"]:
            _cam["run"] = True
            threading.Thread(target=_grab, args=(src,), daemon=True).start()
    frame = _cam["frame"]
    if frame is None:
        raise HTTPException(503, _cam["err"] or "camera starting")
    with _proc_lock:
        if time.time() - _cam["t"] > 1.0:
            people = db.scalars(select(Person).where(Person.deleted_at.is_(None), Person.is_active == True,
                                                     Person.face_count > 0)).all()
            gal = [(p, np.frombuffer(p.face_vectors, np.float32).reshape(-1, 512)) for p in people]
            labels = []
            for f in engine().faces(frame):
                best, score = None, -1.0
                for p, v in gal:
                    sc = float((v @ f.emb).max())
                    if sc > score:
                        best, score = p, sc
                if best is not None and score >= float(thr):
                    labels.append((f"{best.full_name} ({best.access})", (0, 200, 0)))
                else:
                    labels.append(("Unknown person", (0, 0, 255)))
            _cam["labels"], _cam["t"] = labels, time.time()
    img = frame.copy()
    for i, (text, color) in enumerate(_cam["labels"]):
        cv2.putText(img, text, (10, 32 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    ok, buf = cv2.imencode(".jpg", img)
    return Response(buf.tobytes(), media_type="image/jpeg")


@r.post("/api/persons/{pid}/forget", status_code=204)
def forget(pid: int, a: User = Depends(need("Admin")), db: DB = Depends(get_db)):
    p = get_or_404(db, Person, pid, "person")
    path = p.photo_path
    p.full_name, p.notes, p.face_vectors, p.face_count = "Deleted person", None, None, 0
    p.face_model = p.photo_path = None
    p.is_active, p.deleted_at = False, now()
    audit(db, a, "ForgetPerson", "RegisteredPersons", pid, "face data and name erased")
    db.commit()
    rm_file(path)


@r.get("/api/faces/gallery", dependencies=[Depends(ingest_key)])
def gallery(db: DB = Depends(get_db)):
    rows = db.scalars(select(Person).where(Person.deleted_at.is_(None), Person.is_active == True, Person.face_count > 0))
    return [{"person_id": p.id, "name": p.full_name, "access": p.access, "model": p.face_model,
             "count": p.face_count, "vectors_b64": base64.b64encode(p.face_vectors).decode()} for p in rows]


# ---- registered vehicles
@r.get("/api/vehicles", response_model=list[s.VehicleOut])
def vehicles(q: str = "", _: User = Depends(current_user), db: DB = Depends(get_db)):
    st = select(Vehicle).where(Vehicle.deleted_at.is_(None)).order_by(Vehicle.plate)
    if q:
        st = st.where(Vehicle.plate.like(f"%{norm_plate(q) or q}%"))
    return db.scalars(st).all()


def plate_taken(db, plate, skip=None):
    st = select(Vehicle.id).where(Vehicle.plate == plate, Vehicle.deleted_at.is_(None))
    if skip:
        st = st.where(Vehicle.id != skip)
    return db.scalar(st) is not None


@r.post("/api/vehicles", response_model=s.VehicleOut, status_code=201)
def add_vehicle(b: s.VehicleIn, a: User = Depends(need("Operator")), db: DB = Depends(get_db)):
    plate = norm_plate(b.plate)
    if not plate or len(plate) < 3:
        raise HTTPException(422, "invalid plate number")
    if plate_taken(db, plate):
        raise HTTPException(409, "this plate is already registered")
    v = Vehicle(plate=plate, vtype=b.vtype, owner=b.owner, access=b.access, notes=b.notes, created_by=a.id)
    db.add(v)
    db.flush()
    audit(db, a, "AddVehicle", "RegisteredVehicles", v.id, plate)
    db.commit()
    return v


@r.patch("/api/vehicles/{vid}", response_model=s.VehicleOut)
def edit_vehicle(vid: int, b: s.VehiclePatch, a: User = Depends(need("Operator")), db: DB = Depends(get_db)):
    v = get_or_404(db, Vehicle, vid, "vehicle")
    d = b.model_dump(exclude_unset=True)
    if "plate" in d:
        d["plate"] = norm_plate(d["plate"])
        if not d["plate"] or plate_taken(db, d["plate"], vid):
            raise HTTPException(409, "invalid or already registered plate")
    for k, x in d.items():
        setattr(v, k, x)
    audit(db, a, "EditVehicle", "RegisteredVehicles", vid, ", ".join(d))
    db.commit()
    return v


@r.delete("/api/vehicles/{vid}", status_code=204)
def del_vehicle(vid: int, a: User = Depends(need("Operator")), db: DB = Depends(get_db)):
    v = get_or_404(db, Vehicle, vid, "vehicle")
    v.is_active, v.deleted_at = False, now()
    audit(db, a, "DeleteVehicle", "RegisteredVehicles", vid, v.plate)
    db.commit()
