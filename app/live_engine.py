"""Live camera engine used by the API (no web server here)."""
import os, threading, time
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
import cv2
import torch
from app.config import load_profile, settings
from app.roi import load_zone
from app.evidence import crop, save_event
from app.faces import FaceEngine, Gallery
from app.pipeline import Pipeline
from app.types import Detection

GREEN, BLUE = (0, 255, 0), (255, 140, 0)
FACE_OK, FACE_NO = (0, 255, 255), (80, 80, 255)
GW, GH = 160, 90
MAX_EVENTS = 30
IMG = {".jpg", ".jpeg", ".png", ".bmp"}


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpg, self.status = None, "starting"
        self.events, self.imgs, self.plate = [], {}, None
        self.zone = load_zone(load_profile())
        self.debug = {}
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
        text = d.extra.get("text") or ""
        k = d.kind
        if k == "face":
            k = "known" if d.extra.get("known") else "unknown" if text == "UNKNOWN" else "face"
        with self.lock:
            self.cnt[k] = self.cnt.get(k, 0) + 1
            self.nid += 1
            ev = dict(id=self.nid, kind=d.kind, label=d.label, text=text,
                      conf=f"{d.confidence:.0%}", time=time.strftime("%H:%M:%S"))
            self.imgs[self.nid] = buf.tobytes()
            if d.extra.get("emb") is not None:
                self.embs[self.nid] = d.extra["emb"]
            self.events.insert(0, ev)
            for old in self.events[MAX_EVENTS:]:
                self.imgs.pop(old["id"], None)
                self.embs.pop(old["id"], None)
            del self.events[MAX_EVENTS:]
            if d.kind == "plate":
                self.imgs["plate"] = self.imgs[self.nid]
                self.plate = ev


S = State()
G = Gallery()


def state():
    with S.lock:
        return dict(status=S.status, plate=S.plate, events=S.events, scan=S.scan, msg=S.msg,
                    zone=S.zone, diagnostics=S.debug, cnt=S.cnt, faces=list(dict.fromkeys(list(G.names))))


def get_img(k):
    with S.lock:
        return S.imgs.get(k if k == "plate" else int(k) if k.isdigit() else -1)


def get_emb(k):
    with S.lock:
        return S.embs.get(int(k))


def gray(f):
    return cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (GW, GH)).astype("float32")


def brackets(img, x1, y1, x2, y2, col, t=2):
    n = max(14, min(x2 - x1, y2 - y1) // 4)
    for x, y, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (x, y), (x + sx * n, y), col, t)
        cv2.line(img, (x, y), (x, y + sy * n), col, t)


class Reader(threading.Thread):
    """Keeps only the newest camera frame."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url = int(url) if str(url).isdigit() else url
        self.frame, self.lock = None, threading.Lock()
        self.stop, self.ok = False, False
        self.seq = self.seen = 0
        self.sync = False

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
            if isinstance(url, str) and not local:
                tmo = int(getattr(settings, "camera_timeout_ms", 5000))
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, tmo, cv2.CAP_PROP_READ_TIMEOUT_MSEC, tmo])
            else:
                cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                self.ok = False
                time.sleep(1)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            while not self.stop and self.url == url:
                ok, f = cap.read()
                if not ok:
                    self.ok = local
                    break
                with self.lock:
                    if url != self.url:
                        break
                    self.frame = f
                    self.seq += 1
                self.ok = True
                if local:
                    t = time.time()
                    while self.seen < self.seq and not self.stop and self.url == url and time.time() - t < 15:
                        time.sleep(0.02)
                    for _ in range(int((time.time() - t) * fps)):
                        cap.grab()
            cap.release()

    def get(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()


class Detector(threading.Thread):
    """Runs AI in the background on the latest frame."""

    def __init__(self, reader):
        super().__init__(daemon=True)
        self.reader, self.stop = reader, False
        self.pipe = Pipeline()
        self.reset_pending, self.last_seq = False, -1
        self.faces = FaceEngine()
        self.out, self.ms = ([], None, 0, {}), 0

    def run(self):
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
            f = f.copy()
            if self.reset_pending:
                self.reset_pending = False
                self.pipe.reset()
            t = time.time()
            still = self.reader.sync and Path(str(self.reader.url)).suffix.lower() in IMG
            try:
                self.pipe.set_zone(S.zone)
                dets = self.pipe.analyse(f, tracking=not still)
            except Exception:
                import traceback; traceback.print_exc()
                dets = []
                print("dets", [(d.kind, round(d.confidence, 2), d.extra.get("plate_status"), d.extra.get("plate_raw")) for d in dets])
            for p in dets:
                if p.kind == "plate" and p.extra.get("plate_text"):
                   p.extra["text"] = p.extra["plate_text"]
            # fc = self.faces.c
            # fmin, rpx = float(fc["min_score"]), int(fc["min_recog_px"])
            # big = lambda x: min(x.bbox[2] - x.bbox[0], x.bbox[3] - x.bbox[1]) >= rpx
            # inside = lambda x, b: b[0] <= (x.bbox[0] + x.bbox[2]) / 2 <= b[2] and b[1] <= (x.bbox[1] + x.bbox[3]) / 2 <= b[3]
            # fs = [x for x in self.faces.faces(f) if x.score >= fmin and big(x)]
            # people = [p for p in dets if p.kind == "person" and not any(inside(x, p.bbox) for x in fs)]
            # if people:
            #     fs += [x for x in self.faces.faces_in(f, [p.bbox for p in people]) if x.score >= fmin and big(x)]
            # for x in fs:
            #     # n, sim = G.match(x.emb); print("match", n, round(sim, 2), G.thr, G.margin, int(x.bbox[2] - x.bbox[0]))
            #     n, sim = G.match(x.emb)
            #     dets.append(Detection("face", "face", sim if G.names else x.score, x.bbox,
            #                           extra={"text": (n or "UNKNOWN") if G.names else "FACE", "known": n is not None,
            #                                  "emb": x.emb}))

            try:
                fc = self.faces.c
                fmin, rpx = float(fc["min_score"]), int(fc["min_recog_px"])
                big = lambda x: min(x.bbox[2] - x.bbox[0], x.bbox[3] - x.bbox[1]) >= rpx
                inside = lambda x, b: b[0] <= (x.bbox[0] + x.bbox[2]) / 2 <= b[2] and b[1] <= (x.bbox[1] + x.bbox[3]) / 2 <= b[3]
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
             import traceback; traceback.print_exc()
            if source != self.reader.url or self.reset_pending:
                continue
            S.debug = self.pipe.diagnostics
            best = {i: self.pipe.best_plate(d) for i, d in enumerate(dets) if d.kind == "plate"}
            self.out = (dets, gray(f), t, best)
            self.ms = int((time.time() - t) * 1000)
            self.reader.seen = seq


class Engine:
    def __init__(self):
        self.reader = self.detector = None
        self.stop = False

    def start(self, url=None):
        cu = settings.camera_url
        url = url or (cu if cu.startswith("rtsp") or cu.isdigit() else cu.rstrip("/") + "/video")
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
        S.cam = int(url) if str(url).isdigit() else url
        self.reader = Reader(url)
        self.reader.start()
        self.detector = Detector(self.reader)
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
        while not self.stop:
            if S.src:
                with reader.lock:
                    reader.url, S.src = S.src, None
                    reader.frame = None
                    detector.reset_pending = True
                S.label = "CAMERA" if reader.url == S.cam else Path(str(reader.url)).name.split("_", 1)[-1]
                last.clear()
                with S.lock:
                    S.events.clear(); S.imgs.clear(); S.plate = None; S.cnt = {}
                detector.out = ([], None, 0, {})
                S.debug = {}
                S.scan = Path(str(reader.url)).is_file()
            frame = reader.get()
            if frame is None:
                S.status = ("camera disconnected - reconnecting" if not reader.ok else "waiting for first frame")
                time.sleep(0.03)
                continue
            if reader.sync and reader.seen < reader.seq:
                S.status = f"scanning {S.label}..."
                time.sleep(0.02)
                continue
            dets, ref, t0, best = detector.out
            h, w = frame.shape[:2]
            (dx, dy), resp = cv2.phaseCorrelate(ref, gray(frame)) if ref is not None and not reader.sync else ((0, 0), 1)
            if not reader.sync and (time.time() - t0 > 5 or resp < 0.05):
                dets = []
            dx, dy = dx * w / GW, dy * h / GH
            dets = [Detection(d.kind, d.label, d.confidence,
                              (d.bbox[0] + dx, d.bbox[1] + dy, d.bbox[2] + dx, d.bbox[3] + dy), extra=d.extra)
                    for d in dets]
            view, now = frame.copy(), time.time()
            for index, d in enumerate(dets):
                x1, y1, x2, y2 = map(int, d.bbox)
                col = (FACE_OK if d.extra.get("known") else FACE_NO) if d.kind == "face" else BLUE if d.kind == "vehicle" else GREEN
                brackets(view, x1, y1, x2, y2, col, 3)
                tag = d.extra.get("text") or ("number plate" if d.kind == "plate" else d.label)
                # txt = f"{tag.upper()} {d.confidence:.0%}"
                txt = f"{tag.upper()}"  # score hidden for client demo: f"{tag.upper()} {d.confidence:.0%}"
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                y0 = max(th + 12, y1)
                cv2.rectangle(view, (x1, y0 - th - 12), (x1 + tw + 10, y0), col, -1)
                cv2.putText(view, txt, (x1 + 5, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
                cx, cy = (d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2
                key = (d.kind, d.extra.get("text") or d.label, int(cx * 4 / w), int(cy * 4 / h))
                still = reader.sync and Path(str(reader.url)).suffix.lower() in IMG
                if (key not in last) if still else (now - last.get(key, 0) > settings.cooldown_seconds):
                    last[key] = now
                    S.add(d, best[index] if best.get(index) is not None else crop(frame, d.bbox, 0.35 if d.kind == "face" else 0.1))
            if not reader.ok:
                st = "camera disconnected - reconnecting"
            elif frame.mean() < 15:
                st = "image too dark / camera covered"
            else:
              st = f"{S.label} {w}x{h} | AI: {detector.ms} ms/frame | detections: {len(dets)}"
            if w > 1280:
                view = cv2.resize(view, (1280, int(h * 1280 / w)))
            ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                S.jpg, S.scan = buf.tobytes(), False
            S.status = st
            if S.save:
                _, folder = save_event(frame, dets, settings.camera_id)
                print("saved", folder)
                S.save = False
            time.sleep(0.02)


engine = Engine()