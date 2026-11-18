import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from api import auth, events, live, registry, reports
from app.live_engine import engine
from api.db import Session
from api.settings import cfg

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def life(_):
    if not cfg.secret_set:
        log.warning("API_SECRET is not set: a random key is used, so logins reset on every restart")
    if not cfg.ingest_key:
        log.warning("INGEST_KEY is not set: the AI worker cannot send detections yet")
    try:
        engine.start()
        events.bridge_start()
    except Exception:
        log.exception("Live engine failed to start")
    yield
    
    events.bridge_stop()
    engine.shutdown()


app = FastAPI(title="AI Gatekeeper API", version="1.0", lifespan=life)
if cfg.cors:
    app.add_middleware(CORSMiddleware, allow_origins=cfg.cors, allow_methods=["*"], allow_headers=["*"])
for m in (auth, registry, events, reports, live):
    app.include_router(m.r)


@app.get("/api/health")
def health():
    with Session() as db:
        db.execute(text("SELECT 1"))
    return {"status": "ok"}
