"""python -m api.import_gallery [path]  -> copies the people registered in the live view (gallery.npz) into the database"""
import re
import sys
from pathlib import Path

import numpy as np
from sqlalchemy import select

from api.db import Session
from api.models import Person
from api.settings import cfg

MODEL = "arcface_w600k_r50"


def load(path):
    z, groups = np.load(path), {}
    for n, e in zip(z["names"], z["embs"]):
        e = np.asarray(e, np.float32)
        if e.shape == (512,) and np.isfinite(e).all():
            groups.setdefault(str(n), []).append(e)
    return groups


def photo(folder, name):
    pat = re.compile(rf"^{re.escape(name)}_\d+\.jpg$")
    return next((str(f) for f in sorted(folder.glob("*.jpg")) if pat.match(f.name)), None)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(cfg.media_dir) / "faces" / "gallery.npz"
    if not path.is_file():
        sys.exit(f"not found: {path}")
    added = skipped = 0
    with Session() as db:
        for name, vs in load(path).items():
            if db.scalar(select(Person.id).where(Person.full_name == name, Person.deleted_at.is_(None))):
                skipped += 1
                continue
            vs = vs[:10]
            db.add(Person(full_name=name, face_vectors=np.stack(vs).tobytes(), face_count=len(vs), face_model=MODEL,
                          photo_path=photo(path.parent, name), notes="imported from the live view gallery"))
            added += 1
        db.commit()
    print(f"imported {added} person(s), skipped {skipped} already in the database")
    print("consent is not recorded for imported people: record it in the API before relying on them")


if __name__ == "__main__":
    main()
