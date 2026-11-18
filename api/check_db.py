"""python -m api.check_db  -> compares the API models with the real database tables and columns"""
import sys

from sqlalchemy import inspect

from api import models  # noqa: F401
from api.db import Base, engine


def main():
    ins, bad = inspect(engine), 0
    have = set(ins.get_table_names())
    for t in Base.metadata.sorted_tables:
        if t.name not in have:
            print("MISSING TABLE", t.name)
            bad += 1
            continue
        cols = {c["name"] for c in ins.get_columns(t.name)}
        for c in t.columns:
            if c.name not in cols:
                print("MISSING COLUMN", f"{t.name}.{c.name}")
                bad += 1
    print("database matches the API models" if not bad else f"{bad} problem(s) found")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
