"""Optional single-image YOLOv9 end-to-end ONNX export from open-image-models."""

import cv2
import onnxruntime as ort

from app.types import Detection


class OnnxPlateDetector:
    def __init__(self, weights, conf):
        self.conf = conf
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.net = ort.InferenceSession(weights, opts, providers=["CPUExecutionProvider"])
        inp = self.net.get_inputs()[0]
        self.name, self.side = inp.name, inp.shape[-1]
        if (
            not isinstance(self.side, int)
            or inp.shape != [1, 3, self.side, self.side]
            or self.net.get_outputs()[0].shape[-1] != 7
        ):
            raise ValueError("Expected fixed-size YOLOv9 end2end plate ONNX with seven output columns")

    def classes(self):
        return {0: "plate"}

    def detect(self, frame_bgr, imgsz=None):
        h, w = frame_bgr.shape[:2]
        return self.detect_in_boxes(frame_bgr, [(0, 0, w, h)], pad=0)

    def detect_in_boxes(self, frame_bgr, boxes, pad=0.05, imgsz=None, conf=None):
        # The static graph fixes input size and batch size.
        result = []
        height, width = frame_bgr.shape[:2]
        for i, (x, y, r, b) in enumerate(boxes):
            px, py = pad * (r - x), pad * (b - y)
            x, y = max(0, int(x - px)), max(0, int(y - py))
            w, h = min(width, int(r + px)) - x, min(height, int(b + py)) - y
            if min(w, h) < 8:
                continue
            ratio = self.side / max(w, h)
            nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
            left, top = (self.side - nw) // 2, (self.side - nh) // 2
            image = cv2.resize(frame_bgr[y : y + h, x : x + w], (nw, nh))
            image = cv2.copyMakeBorder(
                image,
                top,
                self.side - nh - top,
                left,
                self.side - nw - left,
                cv2.BORDER_CONSTANT,
                value=(114,) * 3,
            )
            tensor = cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True)
            for _, x1, y1, x2, y2, _, score in self.net.run(None, {self.name: tensor})[0]:
                if score < (self.conf if conf is None else conf):
                    continue
                coords = [float(z) for z in (x1, y1, x2, y2)]
                box = tuple(
                    origin + min(length, max(0, (n - offset) / ratio))
                    for n, origin, length, offset in zip(
                        coords, (x, y, x, y), (w, h, w, h), (left, top, left, top)
                    )
                )
                if box[2] > box[0] and box[3] > box[1]:
                    result.append(Detection("plate", "plate", float(score), box, extra={"src_box": i}))
        return result
