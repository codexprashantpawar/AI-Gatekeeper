"""python -m scripts.probe_live [seconds] [url]  -> per-stage report on the live camera"""
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
import cv2

from app.config import settings
from app.faces import FaceEngine
from app.live_engine import gray
from app.pipeline import Pipeline

BLUE, RED, GREEN = (255, 140, 0), (0, 0, 255), (0, 255, 0)


def fw(x):
    return int(min(x.bbox[2] - x.bbox[0], x.bbox[3] - x.bbox[1]))


def mark(img, b, col, txt):
    x1, y1, x2, y2 = map(int, b)
    cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
    cv2.putText(img, txt, (x1, max(24, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 40
    cu = sys.argv[2] if len(sys.argv) > 2 else settings.camera_url
    url = cu if cu.startswith("rtsp") or cu.isdigit() else cu.rstrip("/") + "/video"
    if url.isdigit():
        cap = cv2.VideoCapture(int(url))
    else:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit("cannot open the camera")
    live = {"f": None, "n": 0}

    def grab():
        while True:
            ok, f = cap.read()
            if ok:
                live["f"], live["n"] = f, live["n"] + 1

    threading.Thread(target=grab, daemon=True).start()
    print("loading models...")
    pipe, fe = Pipeline(), FaceEngine()
    out = Path(settings.output_dir) / "probe"
    out.mkdir(parents=True, exist_ok=True)
    print(f"camera ok, probing {secs:.0f}s, images go to {out}")
    end, last, n, ms_all, hid, seen_p, seen_f = time.time() + secs, 0, 0, [], 0, 0, 0
    while time.time() < end:
        f = live["f"]
        if f is None or live["n"] == last:
            time.sleep(0.01)
            continue
        last, n = live["n"], n + 1
        h, w = f.shape[:2]
        dets = pipe.analyse(f, tracking=False)
        tm = pipe.timings
        resp = cv2.phaseCorrelate(gray(f), gray(live["f"]))[1]
        raw = pipe.objects.detect(f)
        kept = getattr(pipe, "last_objs", [])
        pers = [p for p in kept if p.kind == "person"]
        t = time.time()
        full = fe.detect(f)
        fd = int((time.time() - t) * 1000)
        t = time.time()
        inp = fe.faces_in(f, [p.bbox for p in pers]) if pers else []
        fi = int((time.time() - t) * 1000)
        plates = [d for d in dets if d.kind == "plate"]
        ms_all.append(tm["total_ms"])
        hid += resp < 0.05
        seen_p += bool(pers)
        seen_f += bool(full or inp)
        print(f"#{n} {w}x{h} pipe {tm['total_ms']:.0f}ms (obj {tm['objects_ms']:.0f} plate {tm['plate_det_ms']:.0f} "
              f"ocr {tm['ocr_ms']:.0f}) drift {resp:.2f}")
        print(f"    objects raw {[(o.label, round(o.confidence, 2)) for o in raw]} kept {[o.label for o in kept]}")
        print(f"    faces full-frame {fd}ms {[(fw(x), round(x.score, 2)) for x in full]} | "
              f"in-person {fi}ms {[(fw(x), round(x.score, 2)) for x in inp]}  (px, score; names need >= {fe.c['min_recog_px']}px)")
        if plates:
            print(f"    plates {[(int(d.bbox[2] - d.bbox[0]), round(d.confidence, 2), d.extra.get('plate_status'), d.extra.get('plate_raw')) for d in plates]}")
        if (raw or full or inp) and n % 3 == 1:
            img = f.copy()
            for o in raw:
                mark(img, o.bbox, BLUE, f"{o.label} {o.confidence:.2f}")
            for x in full + inp:
                mark(img, x.bbox, RED, f"face {fw(x)}px {x.score:.2f}")
            for d in plates:
                mark(img, d.bbox, GREEN, f"plate {int(d.bbox[2] - d.bbox[0])}px")
            cv2.imwrite(str(out / f"probe_{n:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    avg = sum(ms_all) / max(len(ms_all), 1)
    print(f"\nSUMMARY: {n} frames in {secs:.0f}s = {n / secs:.2f} AI fps | avg pipeline {avg:.0f} ms | "
          f"frames with a person {seen_p} | with a face {seen_f} | drift<0.05 (boxes hidden on the live page) {hid}")


if __name__ == "__main__":
    main()