"""Face detection (SCRFD) + recognition (ArcFace) on the HF buffalo_l ONNX models, and a face gallery."""
import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
ort.set_default_logger_severity(3)  # hide harmless shape warnings; errors still show

from app.config import settings

PROFILE = Path(__file__).parent / "data" / "profile.json"
STRIDES = (8, 16, 32)
ARC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def face_cfg():
    return json.loads(PROFILE.read_text(encoding="utf-8"))["face"]


@dataclass
class Face:
    bbox: tuple
    score: float
    kps: np.ndarray
    emb: np.ndarray = None


def nms(boxes, scores, thr):
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(i)
        r = order[1:]
        w = np.maximum(0, np.minimum(boxes[i, 2], boxes[r, 2]) - np.maximum(boxes[i, 0], boxes[r, 0]))
        h = np.maximum(0, np.minimum(boxes[i, 3], boxes[r, 3]) - np.maximum(boxes[i, 1], boxes[r, 1]))
        a = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        order = r[w * h / (a(boxes[i]) + a(boxes[r]) - w * h) <= thr]
    return keep


def align(img, kps, size=112):
    m = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), ARC, method=cv2.LMEDS)[0]
    return cv2.warpAffine(img, m, (size, size), borderValue=0)


class FaceEngine:
    def __init__(self, cfg=None):
        from huggingface_hub import hf_hub_download
        self.c = cfg or face_cfg()
        load = lambda f: ort.InferenceSession(hf_hub_download(self.c["repo"], f),
                                              providers=["CPUExecutionProvider"])
        self.det, self.rec = load(self.c["det_file"]), load(self.c["rec_file"])

    def detect(self, img):
        n = self.c["det_size"]
        h, w = img.shape[:2]
        s = min(n / h, n / w)
        canvas = np.zeros((n, n, 3), np.uint8)
        canvas[:int(h * s), :int(w * s)] = cv2.resize(img, (int(w * s), int(h * s)))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (n, n), (127.5,) * 3, swapRB=True)
        outs = self.det.run(None, {self.det.get_inputs()[0].name: blob})
        by = {d: sorted([o for o in outs if o.shape[1] == d], key=lambda o: -o.shape[0]) for d in (1, 4, 10)}
        boxes, scores, kpss = [], [], []
        for i, st in enumerate(STRIDES):
            sc, bb, kp = by[1][i][:, 0], by[4][i] * st, by[10][i] * st
            g = n // st
            ctr = (np.stack(np.mgrid[:g, :g][::-1], -1).reshape(-1, 2) * st).astype(np.float32)
            ctr = np.repeat(ctr, sc.shape[0] // len(ctr), axis=0)
            k = sc >= self.c["det_conf"]
            c = ctr[k]
            boxes.append(np.hstack([c - bb[k][:, :2], c + bb[k][:, 2:]]))
            kpss.append((c[:, None, :] + kp[k].reshape(-1, 5, 2)))
            scores.append(sc[k])
        if not scores or not sum(map(len, scores)):
            return []
        boxes, scores, kpss = np.vstack(boxes) / s, np.concatenate(scores), np.vstack(kpss) / s
        return [Face(tuple(map(float, boxes[i])), float(scores[i]), kpss[i])
                for i in nms(boxes, scores, self.c["nms_iou"])]

    def embed(self, img, faces):
        if not faces:
            return faces
        blob = cv2.dnn.blobFromImages([align(img, f.kps) for f in faces], 1 / 127.5, (112, 112),
                                      (127.5,) * 3, swapRB=True)
        e = self.rec.run(None, {self.rec.get_inputs()[0].name: blob})[0]
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        for f, v in zip(faces, e):
            f.emb = v.astype(np.float32)
        return faces

    def faces(self, img):
        m = self.c["min_face_px"]
        fs = [f for f in self.detect(img) if min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]) >= m]
        return self.embed(img, fs)

    def faces_in(self, img, boxes, pad=0.1, upper=0.45):
        h, w = img.shape[:2]
        out = []
        for x1, y1, x2, y2 in boxes:
            bw, bh = x2 - x1, y2 - y1
            ox, oy = max(0, int(x1 - bw * pad)), max(0, int(y1 - bh * pad))
            ex, ey = min(w, int(x2 + bw * pad)), min(h, int(y1 + bh * upper))
            if ex - ox < 16 or ey - oy < 16:
                continue
            for f in self.faces(img[oy:ey, ox:ex]):
                f.bbox = (f.bbox[0] + ox, f.bbox[1] + oy, f.bbox[2] + ox, f.bbox[3] + oy)
                f.kps = f.kps + np.array([ox, oy], np.float32)
                out.append(f)
        return out


def quality(img, f, c):
    x1, y1, x2, y2 = f.bbox
    if min(x2 - x1, y2 - y1) < c["min_px"]:
        return "face too small"
    if f.score < c["min_det"]:
        return "low detection confidence"
    k = f.kps
    mid = (k[0] + k[1]) / 2
    if abs(k[2][0] - mid[0]) / max(float(np.linalg.norm(k[1] - k[0])), 1e-6) > c["max_yaw"]:
        return "head turned too far"
    g = cv2.cvtColor(align(img, k), cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(g, cv2.CV_64F).var() < c["min_sharp"]:
        return "image too blurry"
    return None


class Gallery:
    def __init__(self, root=None, thr=None):
        c = face_cfg()
        self.dir = Path(root or settings.output_dir / c["gallery_dir"])
        self.thr = c["match_threshold"] if thr is None else thr
        self.margin, self.enroll = c.get("margin", 0), c.get("enroll")
        self.f = self.dir / "gallery.npz"
        self.lock = threading.RLock()
        self.names, self.embs = [], np.zeros((0, 512), np.float32)
        if self.f.is_file():
            z = np.load(self.f)
            self.names, self.embs = list(z["names"]), z["embs"]

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        np.savez(self.f, names=np.array(self.names, dtype=str), embs=self.embs)

    def add(self, name, face, img=None):
        with self.lock:
            self.names.append(name)
            self.embs = np.vstack([self.embs, face.emb[None]])
            if img is not None:
                self.dir.mkdir(parents=True, exist_ok=True)
                x1, y1, x2, y2 = map(int, face.bbox)
                h, w = img.shape[:2]
                cv2.imwrite(str(self.dir / f"{name}_{len(self.names)}.jpg"),
                            img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)])
            self.save()

    def try_add(self, name, face, img):
        e = self.enroll
        why = quality(img, face, e)
        if why:
            return why
        with self.lock:
            mine = [i for i, n in enumerate(self.names) if n == name]
            if len(mine) >= e["max_per_person"]:
                return f"{e['max_per_person']} angles already saved"
            if mine and float((self.embs[mine] @ face.emb).max()) >= e["dup_sim"]:
                return "same angle already saved, turn your head a little"
            self.add(name, face, img)
        return None

    def match(self, emb):
        with self.lock:
            if not len(self.names):
                return None, 0.0
            sims = self.embs @ emb
            best = {}
            for n, s in zip(self.names, sims):
                best[n] = max(best.get(n, -1.0), float(s))
            top = sorted(best.items(), key=lambda kv: -kv[1])
            n, s = top[0]
            ok = s >= self.thr and (len(top) < 2 or s - top[1][1] >= self.margin)
            return (n if ok else None), s

    def enroll_step(self, en, fs, img, now):
        if fs:
            x = max(fs, key=lambda b: (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]))
            why = self.try_add(en["name"], x, img)
            if why:
                en["why"][why] = en["why"].get(why, 0) + 1
            else:
                en["saved"] += 1
            msg = f"enrolling {en['name']}: {en['saved']}/{en['shots']} saved ({why or 'good angle'})"
        else:
            msg = f"enrolling {en['name']}: {en['saved']}/{en['shots']} saved (no face seen)"
        if en["saved"] >= en["shots"] or now > en["end"]:
            miss = ", ".join(f"{k} x{v}" for k, v in en["why"].items())
            return True, f"{en['name']}: {en['saved']} angle(s) saved" + (f" | skipped: {miss}" if miss else "")
        return False, msg

    def remove(self, name):
        with self.lock:
            keep = [i for i, n in enumerate(self.names) if n != name]
            gone = len(self.names) - len(keep)
            if gone:
                self.names, self.embs = [self.names[i] for i in keep], self.embs[keep]
                self.save()
                pat = re.compile(rf"^{re.escape(name)}_\d+\.jpg$")
                for f in self.dir.glob("*.jpg"):
                    if pat.match(f.name):
                        f.unlink()
            return gone

    def clear(self):
        with self.lock:
            self.names, self.embs = [], np.zeros((0, 512), np.float32)
            self.save()