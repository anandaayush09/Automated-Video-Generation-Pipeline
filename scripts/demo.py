"""Run the whole pipeline on this computer with no API key:  uv run python scripts/demo.py

It makes a short sample video with your system voice, starts the server on a free port, uploads the video
with the normal client and builds the narrated cut. The language model is the built-in stand-in
(LLM_PROVIDER=mock), so the narration only shows that the pieces work together. The first run downloads
the Whisper model. Everything is written under Data/demo."""
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
# Set before the server module is imported: values already set win over the env file.
os.environ.update({"LLM_PROVIDER": "mock", "TRANSCRIPT_STORE": "local", "AVATAR_PROVIDER": "local",
                   "DATA_DIR": "./Data/demo", "API_KEY": "", "ALLOWED_ORIGINS": ""})

import uvicorn  # noqa: E402

import client  # noqa: E402
import main  # noqa: E402

SCRIPT = (
    "Welcome to this short talk about growing tomatoes at home. "
    "First, choose a place that gets at least six hours of sun each day. "
    "Next, use a deep pot with holes in the bottom, so that water can drain away. "
    "Water the soil in the morning and keep the leaves dry. "
    "Finally, tie the stem to a stick when the plant grows taller than your hand."
)


def make_sample(path: Path) -> None:
    speech = path.with_suffix(".wav")
    main.synthesize_speech(SCRIPT, str(speech))
    main.run_media(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25", "-i", str(speech),
                    "-shortest", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "44100", str(path)])
    speech.unlink()


def start_server() -> uvicorn.Server:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.time() + 30
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("The server did not start.")
        time.sleep(0.1)
    client.API_BASE = f"http://127.0.0.1:{port}"
    return server


def run() -> None:
    folder = ROOT / "Data" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    sample = folder / "sample.mp4"
    print("Making a sample video")
    make_sample(sample)
    server = start_server()
    try:
        data = client.upload_video(str(sample))
        print(f"Transcript: {data['transcript_path']}")
        final = client.create_avatar_narration(data["transcript_id"])
        print(f"Done: {final} ({main.get_video_duration(final):.1f} s, from a "
              f"{main.get_video_duration(str(sample)):.1f} s sample)")
    finally:
        server.should_exit = True


if __name__ == "__main__":
    try:
        run()
    except subprocess.CalledProcessError as e:
        sys.exit(f"ffmpeg failed: {e.stderr[-500:]}")
