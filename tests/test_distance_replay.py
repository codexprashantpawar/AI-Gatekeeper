"""Optional end-to-end regression using the local demo weights and clip."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.getenv("RUN_DISTANCE_REPLAY") != "1", reason="requires local demo assets")
def test_single_pass_replay(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    profile = json.loads((ROOT / "app/data/profile.json").read_text())
    profile["far"].update(enabled=True, roi=[0.39, 0.39, 0.61, 0.54])
    config = tmp_path / "replay.json"
    config.write_text(json.dumps(profile))
    env = dict(
        os.environ,
        PYTHON_DOTENV_DISABLED="1",
        PROFILE_PATH=str(config),
        HF_OBJECT_MODEL="models/yolo11n.pt",
        PLATE_WEIGHTS="models/far.onnx",
        OCR_DEVICE="cpu",
        OUTPUT_DIR=str(tmp_path),
        COOLDOWN_SECONDS="10",
    )
    command = [
        sys.executable,
        "-m",
        "scripts.live_view",
        "--no-browser",
        "--no-faces",
        "--every-frame",
        "--url",
        "output/validation/scaled68.mp4",
        "--port",
        str(port),
    ]

    def state():
        with urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3) as response:
            return json.load(response)

    server = subprocess.Popen(command, cwd=ROOT, env=env)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            assert server.poll() is None
            time.sleep(0.25)
            try:
                data = state()
            except OSError:
                continue
            if data["diagnostics"].get("clip_frame") == 42 and not data["status"].startswith("scanning"):
                break
        else:
            pytest.fail("Replay did not finish all 42 frames")
        assert data["diagnostics"]["resolution"] == [2592, 1944]
        assert data["diagnostics"]["lane"]["enabled"]
        numbers = [event["text"] for event in data["events"] if event["kind"] == "plate" and event["text"]]
        assert numbers == ["KL07BA5252"]
        # The last image must not be counted again when the live cooldown expires.
        time.sleep(11)
        assert state()["events"] == data["events"]
    finally:
        server.terminate()
        server.wait(timeout=10)
