# Moving plates on a live camera

The FastAPI dashboard and standalone viewer run an additional scanner on live camera frames. It searches changed regions at the original resolution while the existing vehicle and parked-plate pipeline continues. Uploaded files still use the original file path. The replay tool below sends a local clip as a camera stream to exercise the new path.

## Setup

Follow [the lane setup](distant-plates.md). Keep tracking, the live lane and OCR enabled. The automatic lane uses the entire image. For a fixed gate, a smaller lane covering the complete approach can reduce the number of distracting candidates. A previously saved disabled lane takes precedence over the automatic setting.

The scanner uses the plate grammar from the selected profile. The packaged profile also accepts the single-digit DL zone format without character substitutions. Older profiles inherit the new motion defaults, but keep their own plate grammar. Set `motion.enabled` to `false` and restart to disable the additional worker without changing the parked-plate settings.

## What gets recorded

- The default profile requires matching registration text across three separate captures within a one-second window. The worker uses a change in position or size as evidence of movement. It allows large jumps between frames without requiring overlapping boxes.
- When a crop has signs of linear motion blur, the scanner can check additional restored views. These need supporting evidence from a view without blur inversion. The stored crop comes from the source frame.
- The worker normally takes the latest frame. During a read it can retain two intermediate samples for up to 250 ms. Source changes, enrollment and stream loss invalidate pending work. The per-frame budget is a scheduling target between candidates. It cannot interrupt an inference already running.
- A confirmed event may arrive after a vehicle exits. The dashboard draws a green tag only when the plate still matches the image. The API stores events under the existing duplicate cooldown. Several passes of the same vehicle may yield a single database record.

## Check timing

In `/live/api/state`, inspect `diagnostics.motion`. The counts refer to processed frames and successful reads, not unique vehicles. `read_span_ms` measures the capture timestamps of matching votes. `processing_ms` includes waiting for the worker on the most recent scan. Neither is the time from vehicle entry to the first visible tag.

For a short video with the local models and API dependencies installed, run these from the project root.

```sh
python -m scripts.replay_motion /path/to/clip.mp4 --seconds 15
PYTHON_DOTENV_DISABLED=1 HF_HUB_OFFLINE=1 RUN_DISTANCE_REPLAY=1 python -m pytest -q tests/test_motion_scan.py
```

The replay command sends JPEG frames at the clip's nominal FPS to a loopback server. It starts a fresh API process within the command, disables face recognition, uses an in-memory SQLite database and writes images and a JSON report to a new folder under `output/speed`. The default local weights are `models/yolo11n.pt` and `models/far.onnx`. The command ignores project dotenv files. Use exported environment variables to select other local models. Pass `--expect` followed by space-separated registration numbers to check the saved set. The expected values only enter the comparison after replay.

The report gives the first observed API event and live tag times from the beginning of the clip. Start the clip at the vehicle's first readable frame for a latency test. To measure losses, include all passages, including misses. Check actual speed independently. The synthetic test assumes a 52 cm plate, 112 pixels across, 25 FPS, horizontal travel and 1/1250 s exposure. Those settings describe the test, not a measured camera installation.

## On-site check

Record the original main stream and log the measured speed, distance, scene lighting, frame rate and exposure. Run the same footage through both versions. For each passage, compare the complete saved text against the expected registration and time the first correct event and first green tag separately. Include parked vehicles, opposing movements, motorcycles and a blank scene. If every source crop is smeared or clipped, check camera exposure, illumination, field of view and angle before tuning recognition thresholds. Keep missed or incorrect reads in the results.
