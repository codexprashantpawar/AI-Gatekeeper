"""Measure same-person vs different-person similarity on your own photos and suggest a match threshold.
Folder layout:  faces_test/<person_name>/*.jpg   (2+ people, 3+ photos each, different angles/lighting)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def analyse(embs, labels, target_fmr=0.001):
    e, y = np.asarray(embs), np.asarray(labels)
    s = e @ e.T
    iu = np.triu_indices(len(y), 1)
    same = (y[:, None] == y[None, :])[iu]
    sc = s[iu]
    gen, imp = np.sort(sc[same]), np.sort(sc[~same])
    if not len(gen) or not len(imp):
        raise ValueError("need at least 2 people with 2+ photos each")
    q = np.quantile(imp, 1 - target_fmr)
    thr = float(max(q, imp.max()) + 1e-6) if len(imp) * target_fmr < 1 else float(q)
    return dict(n_gen=len(gen), n_imp=len(imp), gen_mean=float(gen.mean()), gen_min=float(gen[0]),
                gen_p10=float(np.quantile(gen, 0.1)), imp_mean=float(imp.mean()), imp_max=float(imp[-1]),
                thr=thr, tar=float((gen >= thr).mean()), fmr=float((imp >= thr).mean()))


def main():
    from app.faces import FaceEngine, face_cfg
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "faces_test")
    eng, embs, labels = FaceEngine(), [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in IMG:
                continue
            img = cv2.imread(str(f))
            fs = eng.faces(img) if img is not None else []
            if not fs:
                print("no face:", d.name, f.name)
                continue
            b = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            embs.append(b.emb)
            labels.append(d.name)
        if len(embs) < 4:
         sys.exit(f"only {len(embs)} face(s) found. Put photos in faces_test\\<name>\\ folders first.")
    r = analyse(embs, labels)
    print(f"people {len(set(labels))}, photos {len(labels)}, same-person pairs {r['n_gen']}, different-person pairs {r['n_imp']}")
    print(f"same person   : mean {r['gen_mean']:.2f}  10th pct {r['gen_p10']:.2f}  min {r['gen_min']:.2f}")
    print(f"different     : mean {r['imp_mean']:.2f}  max {r['imp_max']:.2f}")
    print(f"suggested threshold {r['thr']:.2f} -> same-person accepted {r['tar']:.0%}, wrong accepts {r['fmr']:.2%}")
    print(f"current profile.json match_threshold: {face_cfg()['match_threshold']}")


if __name__ == "__main__":
    main()