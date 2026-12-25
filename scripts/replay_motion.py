"""Replay a short local clip at its recorded FPS through the live API and temporary DB."""

import argparse
import json
import os
import secrets
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np


def encode(frame):
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("Cannot encode source frame")
    return data.tobytes()


def load_clip(path, seconds):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps <= 240:
            raise ValueError("Expected a video file with a valid frame rate")
        frames = []
        for _ in range(round(seconds * fps)):
            ok, frame = cap.read()
            if not ok:
                break
            if not frames:
                blank = encode(np.full_like(frame, 45))
            frames.append(encode(frame))
        if not frames:
            raise ValueError("No decoded frames")
        return frames, blank, fps
    finally:
        cap.release()


class NoFaces:
    def __init__(self):
        self.c = {"min_score": 0.5, "min_recog_px": 40}

    def faces_in(self, *args):
        return []


def replay(frames, blank, fps, destination):
    ready = threading.Event()
    starts = []

    class CameraFeed(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.end_headers()
            deadline = time.monotonic()
            i = 0
            try:
                while True:
                    data = blank
                    if ready.is_set() and i < len(frames):
                        if i == 0:
                            starts.append(time.monotonic())
                        data = frames[i]
                        i += 1
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                        % len(data)
                        + data
                        + b"\r\n"
                    )
                    deadline += 1 / fps
                    time.sleep(max(0, deadline - time.monotonic()))
            except OSError:
                return

    with ThreadingHTTPServer(("127.0.0.1", 0), CameraFeed) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            return measure(
                server.server_port, ready, starts, len(frames) / fps, destination
            )
        finally:
            server.shutdown()


def measure(port, ready, starts, duration, destination):
    # Set these before importing application modules, which read settings on import.
    os.environ.update(
        PYTHON_DOTENV_DISABLED="1",
        CAMERA_URL=f"http://127.0.0.1:{port}",
        CAMERA_ID="replay",
        DB_URL="sqlite://",
        OUTPUT_DIR=str(destination),
        API_SECRET=secrets.token_hex(32),
        INGEST_KEY=secrets.token_hex(24),
    )
    os.environ.setdefault("HF_OBJECT_MODEL", "models/yolo11n.pt")
    os.environ.setdefault("PLATE_WEIGHTS", "models/far.onnx")
    os.environ.setdefault("OCR_DEVICE", "cpu")
    from fastapi.testclient import TestClient

    from api.db import Base, Session, engine
    from api.main import app
    from api.models import Camera, VehDet
    from app import live_engine

    if engine.dialect.name != "sqlite" or engine.url.database:
        raise RuntimeError("Replay requires a fresh in-memory database")
    live_engine.FaceEngine = NoFaces
    Base.metadata.create_all(engine)
    with Session() as db:
        db.add(Camera(name="Replay", source_url=os.environ["CAMERA_URL"]))
        db.commit()
    visible, events = {}, {}
    with TestClient(app) as client:

        def state():
            return client.get("/live/api/state").raise_for_status().json()

        deadline = time.monotonic() + 60
        while state()["diagnostics"].get("motion", {}).get("frames", 0) < 10:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Motion worker did not start. Check model paths and lane settings."
                )
            time.sleep(0.05)
        ready.set()
        deadline = time.monotonic() + duration + 3
        while time.monotonic() < deadline:
            data = state()
            if len(starts) > 1:
                raise RuntimeError("Camera reconnected during the measurement")
            if starts:
                elapsed = round(1000 * (time.monotonic() - starts[0]))
                for item in data["active_plates"]:
                    if item["text"] not in visible:
                        visible[item["text"]] = elapsed
                        picture = client.get("/live/frame.jpg").raise_for_status()
                        (destination / f"green-{len(visible)}.jpg").write_bytes(
                            picture.content
                        )
                for item in data["events"]:
                    if item["kind"] == "plate":
                        events.setdefault(item["text"], elapsed)
            time.sleep(0.012)
        if not starts:
            raise RuntimeError("Replay did not start")
        with Session() as db:
            saved = [row.plate for row in db.query(VehDet).all()]
    return {"first_visible_ms": visible, "first_event_ms": events, "saved": saved}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--expect", nargs="+", help="Expected numbers for scoring only")
    args = parser.parse_args()
    if not args.video.is_file() or not 0 < args.seconds <= 60:
        parser.error("Use a local clip and a duration of up to 60 seconds")
    frames, blank, fps = load_clip(args.video, args.seconds)
    root = Path("output/speed")
    root.mkdir(exist_ok=True, parents=True)
    destination = Path(tempfile.mkdtemp(prefix="replay-", dir=root))
    report = replay(frames, blank, fps, destination)
    report.update(fps=fps, frames=len(frames), clip=args.video.name)
    if args.expect:
        expected = {v.upper() for v in args.expect}
        saved = set(report["saved"])
        report.update(
            missing=sorted(expected - saved), unexpected=sorted(saved - expected)
        )
    result = json.dumps(report, indent=2)
    (destination / "stats.json").write_text(result)
    print(destination, result, sep="\n")
    if report.get("missing") or report.get("unexpected"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
