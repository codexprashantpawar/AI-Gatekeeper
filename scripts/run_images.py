"""Phase 2: run on a folder of test images."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from app.pipeline import Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    a = ap.parse_args()
    pipe = Pipeline()
    for p in sorted(Path(a.folder).glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        img = cv2.imread(str(p))
        if img is None:
            print(f"{p.name}: unreadable")
            continue
        dets = pipe.analyse(img, tracking=False)
        print(f"{p.name}: {len(dets)} detections, {pipe.timings}")
        for d in dets:
            w, x = int(d.bbox[2] - d.bbox[0]), d.extra
            tail = f" text={x.get('plate_text') or x.get('plate_candidate')} raw={x.get('plate_raw')} status={x.get('plate_status')}" if d.kind == "plate" else ""
            print(f"      {d.kind:7} {d.label:12} conf={d.confidence:.2f} w={w}px{tail}")


if __name__ == "__main__":
    main()