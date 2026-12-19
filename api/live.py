from fastapi import APIRouter, Depends, HTTPException, Response

from api.deps import need
from app import live_engine as le
from app.roi import save_zone

r = APIRouter(prefix="/live", tags=["live"])


@r.get("/frame.jpg")
def frame():
    b = le.S.jpg
    return Response(
        b or b"",
        media_type="image/jpeg",
        status_code=200 if b else 404,
        headers={"Cache-Control": "no-store"},
    )


@r.get("/api/state")
def state():
    return le.state()


@r.get("/img/{k}")
def img(k: str):
    b = le.get_img(k)
    return Response(b or b"", media_type="image/jpeg", status_code=200 if b else 404)


@r.post("/camera")
def camera():
    le.S.src = le.S.cam
    return {"ok": True}


@r.put("/zone", dependencies=[Depends(need("Admin"))])
def set_zone(value: dict):
    try:
        with le.S.lock:
            le.S.zone = save_zone(value)
            return le.S.zone
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except OSError as e:
        raise HTTPException(500, "Unable to save lane") from e
