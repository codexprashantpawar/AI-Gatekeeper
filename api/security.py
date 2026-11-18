from datetime import datetime, timedelta, timezone

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

from api.settings import cfg

ph = PasswordHasher()
DUMMY = ph.hash("not-a-real-password")


def hash_pw(p):
    return ph.hash(p)


def verify_pw(h, p):
    try:
        return ph.verify(h, p)
    except VerificationError:
        return False


def make_token(user):
    exp = datetime.now(timezone.utc) + timedelta(minutes=cfg.token_min)
    return jwt.encode({"sub": str(user.id), "role": user.role, "exp": exp}, cfg.secret, algorithm="HS256")


def read_token(t):
    try:
        return int(jwt.decode(t, cfg.secret, algorithms=["HS256"])["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        return None
