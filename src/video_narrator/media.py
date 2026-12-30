"""Running ffmpeg and ffprobe, and timing each stage of the pipeline."""
import logging
import subprocess
import threading
import time
from contextlib import contextmanager

from . import config

logger = logging.getLogger(__name__)


# --- Stage timing ---
# Every pipeline stage logs "[TIMING] stage=<name> seconds=<s>" and is appended to TIMINGS, so
# scripts/bench.py and the job status endpoint can show where the time goes.
TIMINGS: list = []


_timings_lock = threading.Lock()


def record_timing(stage: str, start: float) -> None:
    """start is a time.perf_counter() value taken before the stage began."""
    seconds = time.perf_counter() - start
    with _timings_lock:
        TIMINGS.append((stage, round(seconds, 3)))
    logger.info(f"[TIMING] stage={stage} seconds={seconds:.2f}")


@contextmanager
def timed(stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        record_timing(stage, start)


# --- Helper functions ---
def run_media(cmd: list, check: bool = True) -> subprocess.CompletedProcess:
    """Run ffmpeg or ffprobe with a time limit, so one damaged file cannot hang the service."""
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                          timeout=config.MEDIA_TIMEOUT_SECONDS, check=check)


def extract_audio_with_ffmpeg(video_path, audio_path):
    try:
        run_media([
            'ffmpeg', '-y', '-i', video_path,
            '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',  # 16 kHz = Whisper's native rate
            audio_path
        ])
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg failed (code {e.returncode}): {e.stderr}")
        raise


def get_video_duration(path: str) -> float:
    result = run_media([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path
    ])
    return float(result.stdout.strip())


# --- Video composition ---
MAX_FPS = 60


def pick_frame_rate(average: str, nominal: str) -> str:
    """The rate to normalise to. The average is what a variable-rate video really plays at; the nominal
    rate of such a file can be huge (1000/1)."""
    for rate in (average, nominal):
        top, _, bottom = rate.partition("/")
        try:
            value = float(top) / float(bottom or 1)
        except (ValueError, ZeroDivisionError):
            continue
        if value > 0:
            return rate if value <= MAX_FPS else str(MAX_FPS)
    return "25"


def probe_video(path: str) -> dict:
    """Width/height (made even, as yuv420p needs) and frame rate of the first video stream."""
    out = run_media([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate", "-of", "default=noprint_wrappers=1", path
    ]).stdout
    info = dict(line.split("=", 1) for line in out.split() if "=" in line)
    width, height = int(info["width"]), int(info["height"])
    fps = pick_frame_rate(info.get("avg_frame_rate", ""), info.get("r_frame_rate", ""))
    return {"width": width - width % 2, "height": height - height % 2, "fps": fps}
