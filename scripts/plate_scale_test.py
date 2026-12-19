"""Create a controlled video from a known single-car clip. No physical distance is inferred."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from app.detectors.plate_onnx import OnnxPlateDetector


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--weights", default="models/far.onnx")
    ap.add_argument("--width", type=int, required=True, help="target plate width in pixels")
    ap.add_argument("--frames", type=int, default=42)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    if args.output.exists() or args.output.resolve() == args.source.resolve():
        ap.error("Choose a new file for the output")
    if min(args.width, args.frames) < 1 or args.start < 0:
        ap.error("Invalid clip extent")
    model = OnnxPlateDetector(args.weights, 0.25)
    video = cv2.VideoCapture(str(args.source))
    video.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    out = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 10, (2592, 1944))
    try:
        if not video.isOpened() or not out.isOpened():
            raise RuntimeError("Cannot open input or output")
        for i in range(args.frames):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Missing source frame {args.start + i}")
            plates = model.detect(frame)
            if not plates:
                raise ValueError(f"Missing reference plate at {args.start + i}")
            x, y, r, b = max(plates, key=lambda p: p.confidence).bbox
            scale = args.width / (r - x)
            if scale > 1:
                raise ValueError("Use footage with a larger reference plate")
            scene = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            canvas = np.full((1944, 2592, 3), 96, np.uint8)
            left = round(1220 + i * 3 - scale * (r + x) / 2)
            top = round(890 + i - scale * (b + y) / 2)
            h, w = scene.shape[:2]
            if left < 0 or top < 0 or left + w > 2592 or top + h > 1944:
                raise ValueError("Scene leaves the test frame")
            canvas[top : top + h, left : left + w] = scene
            out.write(canvas)
    finally:
        out.release()
        video.release()


if __name__ == "__main__":
    main()
