from fastapi import APIRouter, Response

from app import live_engine as le

r = APIRouter(prefix="/live", tags=["live"])


@r.get("/frame.jpg")
def frame():
    b = le.S.jpg
    return Response(b or b"", media_type="image/jpeg", status_code=200 if b else 404,
                    headers={"Cache-Control": "no-store"})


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