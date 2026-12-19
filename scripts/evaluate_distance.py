"""Replay the SAME decoded frames with the lane off and on. No live event writes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from app.pipeline import Pipeline


def evaluate(pipe, video, zone, limit, expected=None):
    pipe.set_zone(zone)
    pipe.reset()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video}")
    statuses, sizes, times = Counter(), [], []
    seen = confirmed = correct = wrong = 0
    first = None
    try:
        while len(times) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            ds = pipe.analyse(frame, tracking=True)
            if pipe.diagnostics["lane"].get("error"):
                raise RuntimeError(pipe.diagnostics["lane"]["error"])
            plates = [d for d in ds if d.kind == "plate"]
            texts = {d.extra["plate_text"] for d in plates if d.extra.get("plate_confirmed")}
            seen += bool(plates)
            confirmed += bool(texts)
            if expected:
                correct += expected in texts
                wrong += bool(texts - {expected})
                if expected in texts and first is None:
                    first = len(times) + 1
            statuses.update(d.extra["plate_status"] for d in plates)
            sizes.extend(d.bbox[2] - d.bbox[0] for d in plates)
            times.append(pipe.timings["total_ms"])
    finally:
        cap.release()
    if not times:
        raise ValueError("No decoded frames")
    return {
        "enabled": zone["enabled"],
        "frames": len(times),
        "resolution": pipe.diagnostics["resolution"],
        "frames_with_plate": seen,
        "frames_confirmed": confirmed,
        "statuses": dict(statuses),
        "median_width_px": round(float(np.median(sizes)), 1) if sizes else None,
        "exact_frames": correct if expected else None,
        "other_text_frames": wrong if expected else None,
        "first_exact_frame": first,
        "median_ms": round(float(np.median(times)), 1),
        "p95_ms": round(float(np.percentile(times, 95)), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--roi", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--expected", help="Known single plate in these videos, without spaces")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--direct-only", action="store_true", help="Simulate a missed vehicle")
    args = parser.parse_args()

    class Miss:
        def detect(self, frame):
            return []

    pipe = Pipeline(objects=Miss() if args.direct_only else None)
    if pipe.reader is None:
        parser.error("OCR is unavailable")
    report = {"roi": args.roi or pipe.zone["roi"], "direct_only": args.direct_only, "runs": []}
    for video in args.videos:
        for enabled in (False, True):
            result = evaluate(
                pipe,
                video,
                {"enabled": enabled, "roi": report["roi"]},
                args.frames,
                args.expected.upper() if args.expected else None,
            )
            report["runs"].append(dict(video=video.name, **result))
            print(video.name, json.dumps(result), flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
