#!/bin/bash
# Offline replay for this checkout. Keep demo camera settings separate.
set -eu
cd "$(dirname "$0")/.."
export PYTHON_DOTENV_DISABLED=1
export HF_OBJECT_MODEL=models/yolo11n.pt PLATE_WEIGHTS=models/far.onnx
export OCR_DEVICE=cpu OUTPUT_DIR=output/distance-demo CAMERA_ID=offline-distance-demo
export PROFILE_PATH=app/data/profile.json
clip=output/validation/scaled68.mp4
for asset in .venv/bin/python "$HF_OBJECT_MODEL" "$PLATE_WEIGHTS" "$clip"; do
  if [ ! -f "$asset" ]; then
    echo "Missing $asset. See docs/distant-plates.md for setup."
    exit 1
  fi
done
.venv/bin/python - <<'PY'
from app.roi import save_zone, zone_path
if not zone_path().exists():
    save_zone({"enabled": True, "roi": [.39, .39, .61, .54]})
PY
exec .venv/bin/python -m scripts.live_view --url "$clip" --no-faces --every-frame --port 18768 "$@"
