from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.orm import Session as DB

from api import schemas as s
from api.db import get_db
from api.deps import audit, current_user, need
from api.models import Device, User, now
from api.security import DUMMY, hash_pw, make_token, verify_pw

r = APIRouter(tags=["auth"])


@r.post("/api/auth/token", response_model=s.Token)
def login(f: OAuth2PasswordRequestForm = Depends(), db: DB = Depends(get_db)):
    u = db.scalar(select(User).where(User.email == f.username.strip().lower()))
    ok = verify_pw(u.password_hash if u else DUMMY, f.password)
    if not (u and ok and u.is_active):
        raise HTTPException(401, "wrong email or password")
    u.last_login = now()
    db.commit()
    return s.Token(access_token=make_token(u), role=u.role, name=u.full_name)


@r.get("/api/auth/me", response_model=s.UserOut)
def me(u: User = Depends(current_user)):
    return u


@r.get("/api/users", response_model=list[s.UserOut])
def users(_: User = Depends(need("Admin")), db: DB = Depends(get_db)):
    return db.scalars(select(User).order_by(User.id)).all()


@r.post("/api/users", response_model=s.UserOut, status_code=201)
def add_user(b: s.UserIn, a: User = Depends(need("Admin")), db: DB = Depends(get_db)):
    email = b.email.strip().lower()
    if db.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(409, "email already exists")
    u = User(email=email, full_name=b.full_name.strip(), password_hash=hash_pw(b.password), role=b.role)
    db.add(u)
    db.flush()
    audit(db, a, "CreateUser", "Users", u.id, f"{email} as {b.role}")
    db.commit()
    return u


@r.patch("/api/users/{uid}", response_model=s.UserOut)
def edit_user(uid: int, b: s.UserPatch, a: User = Depends(need("Admin")), db: DB = Depends(get_db)):
    u = db.get(User, uid)
    if not u:
        raise HTTPException(404, "user not found")
    if uid == a.id and (b.role not in (None, a.role) or b.is_active is False):
        raise HTTPException(400, "you cannot change your own role or deactivate yourself")
    if b.full_name is not None:
        u.full_name = b.full_name.strip()
    if b.role is not None:
        u.role = b.role
    if b.is_active is not None:
        u.is_active = b.is_active
    if b.password is not None:
        u.password_hash = hash_pw(b.password)
    audit(db, a, "EditUser", "Users", uid, ", ".join(k for k, v in b.model_dump().items() if v is not None and k != "password"))
    db.commit()
    return u


@r.post("/api/devices", status_code=204)
def add_device(b: s.DeviceIn, u: User = Depends(current_user), db: DB = Depends(get_db)):
    d = db.scalar(select(Device).where(Device.push_token == b.push_token))
    if d:
        d.user_id, d.platform = u.id, b.platform
    else:
        db.add(Device(user_id=u.id, push_token=b.push_token, platform=b.platform))
    db.commit()
