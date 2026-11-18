import hmac
from datetime import datetime, timezone

from fastapi import Depends, Header, HTTPException
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session as DB

from api.db import get_db
from api.models import Audit, User
from api.security import read_token
from api.settings import cfg

RANK = {"Viewer": 1, "Operator": 2, "Admin": 3}
oauth = OAuth2PasswordBearer(tokenUrl="/api/auth/token")


def current_user(token: str = Depends(oauth), db: DB = Depends(get_db)):
    uid = read_token(token)
    u = db.get(User, uid) if uid else None
    if not u or not u.is_active:
        raise HTTPException(401, "invalid or expired token", {"WWW-Authenticate": "Bearer"})
    return u


def need(role):
    def dep(u: User = Depends(current_user)):
        if RANK[u.role] < RANK[role]:
            raise HTTPException(403, f"{role} role required")
        return u
    return dep


def ingest_key(x_ingest_key: str | None = Header(None)):
    if not cfg.ingest_key:
        raise HTTPException(503, "ingest is disabled: set INGEST_KEY in .env")
    if not x_ingest_key or not hmac.compare_digest(x_ingest_key, cfg.ingest_key):
        raise HTTPException(401, "bad ingest key")


def audit(db, user, action, entity, entity_id=None, details=None):
    db.add(Audit(user_id=user.id if user else None, action=action, entity=entity,
                 entity_id=None if entity_id is None else str(entity_id), details=details))


def to_utc(dt):
    if dt is None:
        return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    if dt.tzinfo:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.replace(microsecond=0)
