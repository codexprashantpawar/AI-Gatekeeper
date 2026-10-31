import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from app.config import settings
from app.faces import FaceEngine, face_cfg


def main():
    paths = sys.argv[1:]
    if len(paths) < 2:
        sys.exit("usage: python scripts\\test_face.py same_a.jpg same_b.jpg [other.jpg ...]")
    e = FaceEngine()
    out = settings.output_dir / "face_test"
    out.mkdir(parents=True, exist_ok=True)
    big, thr = [], face_cfg()["match_threshold"]
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(p, "unreadable")
            big.append(None)
            continue
        t = time.time()
        fs = e.faces(img)
        print(f"{Path(p).name}: {len(fs)} face(s), {int((time.time() - t) * 1000)} ms, scores {[round(f.score, 2) for f in fs]}")
        for f in fs:
            x1, y1, x2, y2 = map(int, f.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            for x, y in f.kps:
                cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)
        cv2.imwrite(str(out / Path(p).name), img)
        big.append(max(fs, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if fs else None)
    if big[0] is None:
        sys.exit("no face in the first image")
    for p, f in zip(paths[1:], big[1:]):
        if f is not None:
            s = float(big[0].emb @ f.emb)
            print(f"{Path(paths[0]).name} vs {Path(p).name}: similarity {s:.3f} -> {'MATCH' if s >= thr else 'different'} (threshold {thr})")
    print("annotated images in", out)


main()