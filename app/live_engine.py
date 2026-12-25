"""Live camera engine used by the API (no web server here)."""
import logging
import os
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
import cv2
import torch

from app.config import load_profile, settings
from app.evidence import crop, save_event
from app.faces import FaceEngine, Gallery
from app.live_preview import PreviewRate, draw, fresh_events, gray, overlay, preview
from app.motion_scan import MotionWorker
from app.pipeline import Pipeline
from app.plate_display import PlateDisplay
from app.plate_score import current_plate, scores
from app.roi import load_zone
from app.stream_health import StreamHealth
from app.types import Detection

MAX_EVENTS = 30
MAX_PENDING_PLATES = 4096
IMG = {".jpg", ".jpeg", ".png", ".bmp"}


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpg, self.status = None, "starting"
        self.events, self.imgs, self.plate = [], {}, None
        # The dashboard is a short history, not the persistence queue.
        self.pending_plates = {}
        self.plate_overflow = 0
        self.zone = load_zone(load_profile(), live=True)
        self.active_plates = []
        self.preview_fps = 0.0
        self.debug = {}
        self.reader = None
        self.nid, self.save = 0, False
        self.src, self.cam, self.label = None, "", "CAMERA"
        self.cnt, self.scan, self.msg = {}, False, (0, "")
        self.embs = {}

    def add(self, d, img):
        if img.size == 0:
            return
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return
        text = d.extra.get("plate_text") or d.extra.get("text") or ""
        k = d.kind
        if k == "face":
            k = "known" if d.extra.get("known") else "unknown" if text == "UNKNOWN" else "face"
        with self.lock:
            self.cnt[k] = self.cnt.get(k, 0) + 1
            self.nid += 1
            ev = dict(id=self.nid, kind=d.kind, label=d.label, text=text,
                      time=time.strftime("%H:%M:%S"), **scores(d))
            self.imgs[self.nid] = buf.tobytes()
            if d.kind == "plate" and text:
                if len(self.pending_plates) < MAX_PENDING_PLATES:
                    self.pending_plates[self.nid] = (ev, self.imgs[self.nid])
                else:
                    self.plate_overflow += 1
                    logging.getLogger(__name__).error("Plate storage queue full at event %d", self.nid)
            if d.extra.get("emb") is not None:
                self.embs[self.nid] = d.extra["emb"]
            self.events.insert(0, ev)
            for old in self.events[MAX_EVENTS:]:
                self.imgs.pop(old["id"], None)
                self.embs.pop(old["id"], None)
            del self.events[MAX_EVENTS:]
            if d.kind == "plate" and (text or not (self.plate and self.plate["text"])):
                self.imgs["plate"] = self.imgs[self.nid]
                self.plate = ev


S = State()
G = Gallery()


def state():
    with S.lock:
        return dict(status=S.status, plate=current_plate(S.plate, S.active_plates), active_plates=S.active_plates, events=list(S.events), scan=S.scan, msg=S.msg,
                    pending_plates=len(S.pending_plates), plate_overflow=S.plate_overflow,
                    zone=S.zone, diagnostics=S.debug, stream=S.reader.health.report() if S.reader else {}, preview_fps=S.preview_fps, cnt=S.cnt, faces=list(dict.fromkeys(list(G.names))))


def get_img(k):
    with S.lock:
        return S.imgs.get(k if k == "plate" else int(k) if k.isdigit() else -1)


def get_emb(k):
    with S.lock:
        return S.embs.get(int(k))


class Reader(threading.Thread):
    """Keeps only the newest camera frame."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url = int(url) if str(url).isdigit() else url
        self.frame, self.lock = None, threading.Lock()
        self.stop, self.ok = False, False
        self.motion = None
        self.seq = self.seen = 0
        self.sync = False
        self.health = StreamHealth()

    def run(self):
        while not self.stop:
            url = self.url
            if url is None:
                self.ok = False
                time.sleep(0.2)
                continue
            local = self.sync = Path(str(url)).is_file()
            if local and Path(str(url)).suffix.lower() in IMG:
                with self.lock:
                    self.frame = cv2.imread(str(url))
                    self.seq += 1
                self.ok = self.frame is not None
                while not self.stop and self.url == url:
                    time.sleep(0.1)
                continue
            network = isinstance(url, str) and not local
            if network:
                tmo = settings.camera_timeout_ms
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, tmo, cv2.CAP_PROP_READ_TIMEOUT_MSEC, tmo])
            else:
                cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                cap.release()
                if network:
                    self.health.open_failures += 1
                self.ok = False
                time.sleep(1)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            while not self.stop and self.url == url:
                ok, f = self.health.read(cap) if network else cap.read()
                if not ok:
                    if self.motion:
                        self.motion.clear()
                    self.ok = local
                    break
                with self.lock:
                    if url != self.url:
                        break
                    self.frame = f
                    self.seq += 1
                    self.ok = True
                    if self.motion and not local:
                        self.motion.offer(f, self.seq)
                if local:
                    t = time.time()
                    while self.seen < self.seq and not self.stop and self.url == url and time.time() - t < 15:
                        time.sleep(0.02)
                    for _ in range(int((time.time() - t) * fps)):
                        cap.grab()
            cap.release()
            if not local and not self.ok:
                time.sleep(0.25)

    def get(self):
        with self.lock:
            return self.frame, self.seq


class Detector(threading.Thread):
    """Runs AI in the background on the latest frame."""

    def __init__(self, reader):
        super().__init__(daemon=True)
        self.reader, self.stop = reader, False
        self.pipe = Pipeline()
        self.reset_pending, self.last_seq = False, -1
        self.faces = FaceEngine()
        self.out, self.ms = ([], None, 0, {}, None), 0

    def run(self):
        motion = MotionWorker(self.pipe, S, self.reader)
        if motion.options["enabled"] and self.pipe.reader is not None and self.pipe.cfg.tracking_enabled:
            self.reader.motion = motion
            motion.start()
        while not self.stop:
            with self.reader.lock:
                seq = self.reader.seq
                source = self.reader.url
                f = self.reader.frame
            if f is None:
                time.sleep(0.05)
                continue
            if seq == self.last_seq:
                time.sleep(0.01)
                continue
            self.last_seq = seq
            if self.reset_pending:
                self.reset_pending = False
                self.pipe.reset()
            t = time.time()
            still = self.reader.sync and Path(str(self.reader.url)).suffix.lower() in IMG
            try:
                self.pipe.set_zone(S.zone)
                dets = self.pipe.analyse(f, tracking=not still, live=not self.reader.sync)
            except Exception:
                traceback.print_exc()
                dets = []
            for p in dets:
                if p.kind == "plate" and p.extra.get("plate_text"):
                   p.extra["text"] = p.extra["plate_text"]
            try:
                fc = self.faces.c
                fmin, rpx = float(fc["min_score"]), int(fc["min_recog_px"])
                big = lambda x: min(x.bbox[2] - x.bbox[0], x.bbox[3] - x.bbox[1]) >= rpx
                fs = []
                people = [p for p in dets if p.kind == "person"]
                if people:
                    fs += [x for x in self.faces.faces_in(f, [p.bbox for p in people]) if x.score >= fmin and big(x)]
                for x in fs:
                    n, sim = G.match(x.emb)
                    dets.append(Detection("face", "face", sim if G.names else x.score, x.bbox,
                                          extra={"text": (n or "UNKNOWN") if G.names else "FACE", "known": n is not None,
                                                 "emb": x.emb}))
            except Exception:
                traceback.print_exc()
            if source != self.reader.url or self.reset_pending:
                continue
            S.debug = self.pipe.diagnostics
            best = {i: self.pipe.best_plate(d) for i, d in enumerate(dets) if d.kind == "plate"}
            self.out = (dets, gray(f) if dets and not self.reader.sync else None, t, best, f)
            self.ms = int((time.time() - t) * 1000)
            self.reader.seen = seq


class Engine:
    def __init__(self):
        self.reader = self.detector = None
        self.stop = False

    def start(self, url=None):
        cu = settings.camera_url
        url = url or (cu if cu.startswith("rtsp") or cu.isdigit() else cu.rstrip("/") + "/video")
        torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) - 2)))
        S.cam = int(url) if str(url).isdigit() else url
        self.reader = S.reader = Reader(url)
        self.detector = Detector(self.reader)
        self.reader.start()
        self.detector.start()
        threading.Thread(target=self._loop, daemon=True).start()

    def shutdown(self):
        self.stop = True
        if self.reader:
            self.reader.stop = True
        if self.detector:
            self.detector.stop = True

    def _loop(self):
        reader, detector, last = self.reader, self.detector, {}
        rate, rendered, announced = PreviewRate(), None, None
        display = PlateDisplay()
        while not self.stop:
            if S.src:
                S.active_plates = []
                display = PlateDisplay()
                rate = PreviewRate()
                with reader.lock:
                    reader.url, S.src = S.src, None
                    reader.frame = None
                    if reader.motion:
                        reader.motion.clear()
                    reader.health = StreamHealth()
                    detector.reset_pending = True
                S.jpg = None
                S.label = "CAMERA" if reader.url == S.cam else Path(str(reader.url)).name.split("_", 1)[-1]
                last.clear()
                with S.lock:
                    S.events.clear(); S.imgs.clear(); S.plate = None; S.cnt = {}
                detector.out = ([], None, 0, {}, None)
                S.debug = {}
                S.scan = Path(str(reader.url)).is_file()
            frame, seq = reader.get()
            if frame is None:
                S.status = ("camera disconnected - reconnecting" if not reader.ok else "waiting for first frame")
                time.sleep(0.03)
                continue
            if reader.sync and reader.seen < reader.seq:
                S.status = f"scanning {S.label}..."
                time.sleep(0.02)
                continue
            result = detector.out
            keyframe = (seq, result[2], reader.ok)
            moving = reader.motion.drain() if reader.motion else []
            if keyframe == rendered and not S.save and not moving:
                time.sleep(0.008)
                continue
            rendered = keyframe
            observed, ref, t0, best, source_frame = result
            h, w = frame.shape[:2]
            dets = overlay(observed, ref, t0, frame, not reader.sync)
            online = reader.ok or reader.sync
            if online:
                dets = display.update(frame, dets, observed, source_frame, t0, time.monotonic(), moving)
                active = display.active
            else:
                # A stream outage freezes the last image. Keep visual references,
                # never count the frozen frame or report live vehicles from it.
                dets = display.frozen()
                active = []
                detector.reset_pending = True
                detector.out = ([], None, 0, {}, None)
            view, sx, sy = preview(frame, not reader.sync)
            now = time.time()
            draw(view, dets, sx, sy, show_score=False)
            still = reader.sync and Path(str(reader.url)).suffix.lower() in IMG
            # Never crop an old detection out of the new preview.
            if not online:
                cv2.rectangle(view, (0, 0), (view.shape[1], 34), (15, 45, 150), -1)
                cv2.putText(view, "RECONNECTING - LAST FRAME", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
            events = observed if online and t0 != announced else []
            main_count = len(events)
            if moving and online:
                events = events + [item.detection for item in moving]
            if reader.motion and not reader.sync:
                S.debug = {**S.debug, "motion": reader.motion.stats}
            for index, d in fresh_events(events, active, frame, last, now, settings.cooldown_seconds, still):
                if index >= main_count:
                    # Evidence comes from the capture, even after the vehicle exits.
                    S.add(d, moving[index - main_count].evidence)
                    continue
                picture = best.get(index)
                if picture is None:
                    picture = crop(source_frame, d.bbox, 0.35 if d.kind == "face" else 0.1)
                S.add(d, picture)
            announced = t0
            if not online:
                S.save = False
                st = "camera disconnected - reconnecting"
            elif frame[::16, ::16].mean() < 15:
                st = "image too dark / camera covered"
            else:
                st = f"{S.label} {w}x{h} | AI: {detector.ms} ms/frame | detections: {len(dets)}"
            ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 80 if not reader.sync else 90])
            if S.debug.get("ocr_available") is False:
                st += " | OCR unavailable"
            rate.tick(seq)
            if not reader.sync:
                S.preview_fps = rate.fps if reader.ok else 0.0
                st += f" | preview: {S.preview_fps} fps"
            else:
                S.preview_fps = 0.0
            with S.lock:
                if ok:
                    S.jpg, S.scan = buf.tobytes(), False
                S.status, S.active_plates = st, active
            if S.save and online:
                _, folder = save_event(frame, dets, settings.camera_id)
                print("saved", folder)
                S.save = False
            time.sleep(0.02)


engine = Engine()