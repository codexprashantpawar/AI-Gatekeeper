from urllib.parse import quote_plus

from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import StaticPool

from api.settings import cfg


class Base(DeclarativeBase):
    pass


def odbc_string(c=cfg):
    p = [f"DRIVER={{{c.db_driver}}}", f"SERVER={c.db_server}", f"DATABASE={c.db_name}", "TrustServerCertificate=yes"]
    p += [f"UID={c.db_user}", f"PWD={c.db_pass}"] if c.db_user else ["Trusted_Connection=yes"]
    return ";".join(p)


def make_engine(c=cfg):
    if c.db_url:
        kw = {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}} if c.db_url.startswith("sqlite") else {}
        e = create_engine(c.db_url, **kw)
    else:
        e = create_engine(URL.create("mssql+pyodbc", query={"odbc_connect": odbc_string(c)}), pool_pre_ping=True)
    if e.dialect.name == "sqlite":
        event.listen(e, "connect", lambda con, _: con.execute("PRAGMA foreign_keys=ON"))
    return e


engine = make_engine()
Session = sessionmaker(engine, expire_on_commit=False)


def get_db():
    with Session() as s:
        yield s
