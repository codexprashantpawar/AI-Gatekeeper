from datetime import date, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session as DB

from api.db import get_db
from api.deps import current_user
from api.models import Alert, Camera, FaceDet, Person, User, VehDet, Vehicle, now

r = APIRouter(tags=["reports"])
FIELDS = ("authorized_faces", "unauthorized_faces", "animals", "authorized_vehicles", "unauthorized_vehicles", "alerts")


def window(d, tz):
    a = datetime.combine(d, datetime.min.time()) - timedelta(minutes=tz)
    return a, a + timedelta(days=1)


def daily(db, d, tz):
    a, b = window(d, tz)
    rows = {c.id: dict(camera_id=c.id, camera=c.name, **dict.fromkeys(FIELDS, 0)) for c in db.scalars(select(Camera))}

    def fold(st, key):
        for cam, *k, n in db.execute(st).all():
            if cam in rows:
                rows[cam][key(*k)] += n

    f = select(FaceDet.camera_id, FaceDet.kind, FaceDet.status, func.count()).where(FaceDet.at >= a, FaceDet.at < b)
    fold(f.group_by(FaceDet.camera_id, FaceDet.kind, FaceDet.status),
         lambda kind, st: "animals" if kind == "Animal" else ("authorized_faces" if st == "Authorized" else "unauthorized_faces"))
    v = select(VehDet.camera_id, VehDet.status, func.count()).where(VehDet.at >= a, VehDet.at < b)
    fold(v.group_by(VehDet.camera_id, VehDet.status), lambda st: "authorized_vehicles" if st == "Authorized" else "unauthorized_vehicles")
    al = select(Alert.camera_id, func.count()).where(Alert.created_at >= a, Alert.created_at < b)
    fold(al.group_by(Alert.camera_id), lambda: "alerts")
    cams = list(rows.values())
    return dict(date=d.isoformat(), tz=tz, cameras=cams, totals={k: sum(c[k] for c in cams) for k in FIELDS})


@r.get("/api/reports/daily")
def daily_report(date: date = Query(...), tz: int = Query(330, ge=-720, le=840), _: User = Depends(current_user),
                 db: DB = Depends(get_db)):
    return daily(db, date, tz)


@r.get("/api/reports/range")
def range_report(end: date = Query(...), days: int = Query(7, ge=1, le=31), tz: int = Query(330, ge=-720, le=840),
                 _: User = Depends(current_user), db: DB = Depends(get_db)):
    return [dict(date=x["date"], **x["totals"]) for x in
            (daily(db, end - timedelta(days=i), tz) for i in range(days - 1, -1, -1))]


@r.get("/api/dashboard")
def dashboard(tz: int = Query(330, ge=-720, le=840), _: User = Depends(current_user), db: DB = Depends(get_db)):
    today = (now() + timedelta(minutes=tz)).date()
    seen = now() - timedelta(minutes=2)
    count = lambda st: db.scalar(select(func.count()).select_from(st.subquery()))
    return dict(
        today=daily(db, today, tz)["totals"],
        new_alerts=count(select(Alert.id).where(Alert.status == "New")),
        registered_persons=count(select(Person.id).where(Person.deleted_at.is_(None))),
        registered_vehicles=count(select(Vehicle.id).where(Vehicle.deleted_at.is_(None))),
        cameras_total=count(select(Camera.id).where(Camera.is_active == True)),
        cameras_online=count(select(Camera.id).where(Camera.is_active == True, Camera.last_seen >= seen)))
