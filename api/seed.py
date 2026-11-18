"""python -m api.seed  -> creates the first Admin (and a test camera if there is none)"""
import getpass
import sys

from sqlalchemy import select

from api.db import Session
from api.models import Camera, User
from api.security import hash_pw


def main():
    with Session() as db:
        if db.scalar(select(User.id).where(User.role == "Admin")):
            sys.exit("an Admin already exists, nothing to do")
        email = input("admin email: ").strip().lower()
        name = input("full name: ").strip() or "Administrator"
        pw = getpass.getpass("password (min 8 characters): ")
        if "@" not in email or len(pw) < 8:
            sys.exit("invalid email or password too short")
        db.add(User(email=email, full_name=name, password_hash=hash_pw(pw), role="Admin"))
        if not db.scalar(select(Camera.id)):
            db.add(Camera(name="Gate Camera", location="Main gate", source_url="set the camera address here"))
        db.commit()
        print("created Admin and a camera named 'Gate Camera'; edit its address in the API")


if __name__ == "__main__":
    main()
