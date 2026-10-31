import time
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

REPO = "public-data/insightface"
for f in ("models/buffalo_l/det_10g.onnx", "models/buffalo_l/w600k_r50.onnx"):
    p = hf_hub_download(REPO, f)
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    print(f, "->", p)
    for i in s.get_inputs():
        print("  in ", i.name, i.shape, i.type)
    for o in s.get_outputs():
        print("  out", o.name, o.shape)
    shape = [d if isinstance(d, int) else 640 for d in s.get_inputs()[0].shape]
    x = np.random.rand(*shape).astype("float32")
    t = time.time()
    s.run(None, {s.get_inputs()[0].name: x})
    print("  ms", int((time.time() - t) * 1000))