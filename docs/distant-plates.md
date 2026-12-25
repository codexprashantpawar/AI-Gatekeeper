# Distant plates

## Live camera setup and plate visibility

Use the Python environment and working directory of the API service. The standalone viewer and API share the lane file when their `CAMERA_ID` and `OUTPUT_DIR` match. The standalone viewer keeps a local event list. Persistent database storage runs in the FastAPI service.

1. Run `python -m scripts.configure_lane` to check the current camera ID, saved settings and path.
2. Set the tilt from the **current main stream**. For a plate sloping down towards the right at 45°, run `python -m scripts.configure_lane --roll 45`. For a level camera run `python -m scripts.configure_lane --roll 0`. A plate sloping down to the left needs a negative value. Use one setting per fixed camera position. The command saves one direct scan of the whole frame by default. To give small plates more pixels, restrict the scan to the entrance. For example, `python -m scripts.configure_lane --roll 30 --roi 0.15 0.1 0.9 0.75` uses left, top, right, bottom fractions. Include the whole approach path. The regular vehicle crop pass still runs.
3. Restart the API once, with one live worker per camera. Check `/live/api/state` for the intended zone, `diagnostics.ocr_available`, source resolution, per-stage timings and `preview_fps`. Check the actual preview at `/live/frame.jpg`. The alternative viewer supports **Plate tilt** and **Save lane**. Saved settings override environment defaults. To turn off direct search use `python -m scripts.configure_lane --disable` and restart.
4. On a slow CPU, use the local YOLO model described below if available, set `OCR_DEVICE=cpu` and check object detection timing. Live single-pass mode skips four extra object tiles when a roll has been configured, when `LIVE_FAST=1`, or after slow object detection exceeds 800 ms beyond startup. This can miss small objects outside the lane. Uploaded clips keep their configured tiling. The camera preview is scaled to at most 960 pixels wide. OCR and saved evidence still use the original frame.
5. After a confirmation, green text follows the matching plate on each preview frame. The API field `active_plates` lists the currently visible matches. The existing `plate` field and crop show the last confirmed read, including after departure. A detector miss alone does not clear the label. If the plate is covered, the car leaves, or the camera disconnects, the overlay can disappear. Visual matches create no extra OCR votes or database records. The database uses exact normalized numbers for the existing per-camera cooldown. Check that the intended camera is the active database camera when testing the single-camera bridge.

For acceptance, measure the distance at the gate. Use different cars at rest and moving. Check each label against the actual vehicle and the stored image. Test a departure and replacement in the same position. Compare camera time to dashboard time separately from AI inference time. A reconnect message indicates a stream interruption, so check camera and network logs as well. A resized screenshot replay cannot measure physical range or network lag.

## Run the offline demo

On this Mac, launch `scripts/demo_distance.command` from the repository. It uses the local virtual environment, public test weights and a scaled clip. It opens the dashboard on localhost port 18768 with an isolated demo camera ID and a preselected lane. It skips face inference and replays the clip once, processing every frame. Stop it with Ctrl+C. The demo uses `output/distance-demo` and leaves the gate profile alone.

The recordings, downloaded weights, environment and raw reports are local and ignored by Git. See the reproduction steps below for a fresh clone.

## Enable on a gate camera

1. Use the existing camera credentials and weights. Confirm the camera has a distinct `CAMERA_ID`. Point `CAMERA_URL` at its main RTSP stream. Keep passwords in the local environment.
2. Start `python -m scripts.live_view`. Check the source dimensions in **Distant plates**. The requested Matrix stream should be 2592 × 1944. The browser preview can be smaller.
3. Locate the 10 m and 12 m marks in an actual camera frame. Choose **Draw lane**, drag across the area where plates pass between those marks and select **Save lane**. Include room for the full plate at both edges. A short rectangle spanning just one lane keeps the tile count low.
4. Check the lane time, plate width and height in source pixels, sharpness, read count and status. `too_small` and `blurry` refer to the original padded crop. `uncertain` means a still lacks agreement. An empty number means the software has no confirmed reading.
5. To revert, clear **Enable** and click **Save lane**. This clears the distant track history and retains the rectangle. Each camera has a separate file under `OUTPUT_DIR/zones`. Changing the camera position or framing requires drawing the lane again.

The dashboard and API are separate processes. Settings are read at startup, and each server applies its own changes live. Restart the other process if both run against the same settings. Admins can also send a PUT to `/live/zone` with the normalized left, top, right and bottom coordinates. Inspect `/live/api/state` for the active zone and diagnostics.

```json
{"enabled":true,"roi":[0.39,0.39,0.61,0.54]}
```

These example coordinates belong to the demo. Use the marked positions on the road to set the rectangle.

## What changes

The standard vehicle-first detector and its thresholds remain in place. The optional lane calls the plate model directly on overlapping crops of the original frame even if no vehicle was detected. It deduplicates tile hits, filters boxes wider than 120 pixels and leaves overlapping large or already confirmed standard plates alone. Separate tracks keep distant votes out of the existing tracker. The distant tracker matches each plate to a constant-velocity prediction, gated at `track_gate` plate widths with a size check, because the live engine processes only a few frames per second and a moving distant plate jumps further than its own height between them.

The lane tries several crop margins, with a contrast, perspective and sharpening fallback. Each observed video frame contributes at most one vote. Defaults require three matching reads, 75% of the vote weight and at least two matching readings without grammar edits or the sharpening fallback. A confirmed track keeps the best matching source crop for the live event. A still requires two exact crop readings and no conflicting valid string. These decisions can still be wrong. The ordinary near-image rules remain unchanged.

The controls in `app/data/profile.json` under `far` include the tile size, overlap, batch limit, confidence, size limits and voting thresholds. Larger areas cost more inference time. At the tile budget the algorithm covers the rectangle with larger tiles, reducing magnification. Use one tile when possible. The static ONNX model runs one tile at a time. The existing Ultralytics detector supports batches.

## What was measured

The original gate weights, RTSP connection and measured-distance Matrix clips were unavailable. Tests used YOLO11n for vehicles, [Open Image Models YOLOv9-t 640](https://github.com/ankandrew/open-image-models/releases/tag/assets) for plates and fast-plate-ocr 1.1.0 with cct-s-v2-global-model. The same models ran on both sides of the comparison.

The [public Indian driving video](https://github.com/vipulcj/AUTOMATIC-LICENSE-PLATE-RECOGNITION-FOR-INDIAN-VEHICLES-/blob/HEAD/input.mp4) shows one car. The scale test reduced each source frame and placed it on a neutral 2592 × 1944 canvas with controlled movement. Plate width was estimated using the detector. There is no simulated optical blur, physical range calibration or independent vehicle sample in this comparison.

| Source, first 42 frames | Frames showing a box, off → on | Frames showing the correct confirmed number, off → on | First correct frame, off → on |
|---|---:|---:|---:|
| 56 px target | 40 → 42 | 0 → 27 | none → 16 |
| 68 px target | 40 → 42 | 34 → 36 | 9 → 7 |
| Original, about 254 px | 40 → 40 | 35 → 35 | 8 → 8 |

No other numbers were confirmed in these runs. Counts include held confirmations across a track. A track can display a correct number on many successive frames. Measuring accuracy across vehicles requires independent passages. Crop tuning used the first part of the clip.

- A second segment starting at frame 110 simulated a vehicle-detector miss. With only the direct lane available, correct confirmations were visible in 39/42 frames at 56 px and 40/42 at 68 px. It was the same car.
- The first 20 frames from each of [traffic_01, traffic_02 and traffic_03](https://github.com/lightyagami2109/Recognize-License-Plates-Using-OCR/tree/HEAD/samples/footage) gave no confirmed numbers. These unlabeled samples include night glare. They cannot establish night reading accuracy.
- In a separate OCR stress test, the first 100 rows of [Indian plate crops](https://huggingface.co/datasets/zenitsu09/indian-number-plate) yielded 19 distinct labels. Each first crop was resized to 56 and 68 px and surrounded by a neutral margin. Before tightening the still check there were one and three incorrect confirmations respectively. After tuning on those examples only 1/19 was correct at each size, 18 were withheld and zero incorrect readings were confirmed. This is a serious limitation for single images. The test bypassed plate detection and used the supplied crop boundaries.
- Motion test: the 56 px clip was regenerated with the plate moving 1, 8, 14 and 20 px down per frame (lane `.30 .15 .70 .75`). With the earlier box-overlap tracker the lane confirmed 24, 32, 0 and 0 frames: every jump of 14 px or more restarted the vote. With the motion tracker it confirmed 24, 25, 19 and 18, with no other number confirmed. At 8 px the earlier figure was helped by a broken detector box that split the track and discarded five wrong early reads. The motion tracker keeps them, so confirmation comes later.
- A separate 20-frame CPU run with two PyTorch threads measured median total times of 368 → 553 ms at 56 px and 346 → 523 ms at 68 px. Face inference and browser rendering were excluded. The live reader keeps only the latest frame and may miss a moving car before enough votes arrive.
- The local dashboard was exercised in Chrome with a still and a video, including drawing, saving, reloading, observing a correct confirmation and disabling the lane. Existing tests plus the new tests passed with the Hugging Face hub offline.

Before using distant reads for gate decisions, evaluate independent car and bike passages at the actual markings, at rest and moving, in daylight and at night. Count exact numbers, missed passages, wrong confirmations and time until first confirmation. A miss or uncertain reading should go to review. If characters are indistinguishable in the original crop, adjust the capture position, exposure or optical framing.

## Reproduce on a fresh checkout

Use Python 3.12 and the installation steps in the README. The following shell commands are for a disposable evaluation setup without a production .env. Use a clean output directory. The OCR package fetches its own weights on first use.

```bash
mkdir -p models output/validation
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o models/yolo11n.pt
curl -fL https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-640-license-plates-end2end.onnx -o models/far.onnx
curl -fL https://raw.githubusercontent.com/vipulcj/AUTOMATIC-LICENSE-PLATE-RECOGNITION-FOR-INDIAN-VEHICLES-/HEAD/input.mp4 -o output/validation/india.mp4
export HF_OBJECT_MODEL=models/yolo11n.pt PLATE_WEIGHTS=models/far.onnx OCR_DEVICE=cpu
v=output/validation
for width in 56 68; do
  python -m scripts.plate_scale_test "$v/india.mp4" "$v/scaled$width.mp4" --width "$width"
done
python -m scripts.evaluate_distance "$v/scaled56.mp4" "$v/scaled68.mp4" "$v/india.mp4" \
  --roi .39 .39 .61 .54 --frames 42 --expected KL07BA5252 --output "$v/verified.json"
python -m pip install -r requirements-api.txt
RUN_DISTANCE_REPLAY=1 HF_HUB_OFFLINE=1 python -m pytest -q tests
```

The optional replay test starts an isolated loopback server. It checks for one confirmed event in the 42-frame clip and waits beyond the cooldown to check for duplicates. Replay mode measures the cooldown in recorded seconds, independent of inference speed.

Use `--start 110` with fresh output filenames and `--direct-only` on the evaluator to repeat the missed-vehicle test. The evaluator replays files without submitting live events. Use `--expected` only for clips with a single known plate. The original .pt adapter supports the same lane interface. The actual site checkpoint was unavailable for testing. The ONNX adapter requires the specified end-to-end seven-column export.
