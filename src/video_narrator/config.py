"""Every setting, read once from the environment and the .env file when the program starts.

Other modules read them as config.NAME, so a test can change one."""
import logging
import os

from dotenv import load_dotenv

from . import llm, security

# Configure the root logger once
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
load_dotenv()

# Speed / behaviour knobs (all optional; see .env.example)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_THREADS = int(os.getenv("WHISPER_THREADS", "4"))  # 8 was no faster than 4 in bench tests
# Batched decoding (e.g. 16) was not reliably faster once hallucination guards were on, and still dropped
# phrases in one test video, so sequential (1) is the default.
WHISPER_BATCH_SIZE = int(os.getenv("WHISPER_BATCH_SIZE", "1"))  # audio chunks decoded together; 1 = sequential
AVATAR_CONCURRENCY = int(os.getenv("AVATAR_CONCURRENCY", os.getenv("HEYGEN_CONCURRENCY", "3")))  # renders in flight at once
CUT_WORKERS = int(os.getenv("CUT_WORKERS", max(1, min(4, (os.cpu_count() or 4) // 2))))
REFINE_CHUNK_LINES = int(os.getenv("REFINE_CHUNK_LINES", "100"))
SHARE_WITH_EMAIL = os.getenv("SHARE_WITH_EMAIL")  # with sheets: the one address each sheet is shared with
DATA_DIR = os.getenv("DATA_DIR", "./Data")
AVATAR_CACHE_DIR = os.path.join(DATA_DIR, "avatar_cache")
TRANSCRIPT_STORE = os.getenv("TRANSCRIPT_STORE", "local").lower()  # "local" CSV files, or "sheets"

# Who may call the API and what it accepts
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
API_KEY = os.getenv("API_KEY", "")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
ALLOWED_HOSTS = [h.strip().lower() for h in os.getenv("ALLOWED_HOSTS", "").split(",") if h.strip()]
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
MAX_VIDEO_MINUTES = float(os.getenv("MAX_VIDEO_MINUTES", "60"))
MEDIA_TIMEOUT_SECONDS = int(os.getenv("MEDIA_TIMEOUT_SECONDS", "900"))  # for one ffmpeg or ffprobe run
MAX_PENDING_JOBS = int(os.getenv("MAX_PENDING_JOBS", "5"))  # queued or running at the same time

# Who produces the narrator clip: "local" = free offline text-to-speech voice-over on a still image
# (default, no account needed); "heygen" = paid talking-avatar API (needs HEYGEN_API_KEY and credits).
AVATAR_PROVIDER = os.getenv("AVATAR_PROVIDER", "local").lower()
TTS_VOICE = os.getenv("TTS_VOICE", "")  # part of an installed voice's name; empty = system default
TTS_RATE = int(os.getenv("TTS_RATE", "175"))  # words per minute
AVATAR_IMAGE = os.getenv("AVATAR_IMAGE", "")  # optional picture shown during local narration
AVATAR_STYLE = os.getenv("AVATAR_STYLE", "presenter").lower()  # without a picture: "presenter" or "waveform"

# HeyGen Configuration - ENHANCED
HEYGEN_API_KEY = os.getenv("HEYGEN_API_KEY")
HEYGEN_API_URL = "https://api.heygen.com/v2/video/generate"
HEYGEN_STATUS_URL = "https://api.heygen.com/v1/video_status.get"
DEFAULT_AVATAR_ID = os.getenv("HEYGEN_AVATAR_ID", "Abigail_expressive_2024112501")
DEFAULT_VOICE_ID = os.getenv("HEYGEN_VOICE_ID", "73c0b6a2e29d4d38aca41454bf58c955")


def check_settings() -> None:
    """Stop early on settings that cannot work or are not safe."""
    if AVATAR_STYLE not in ("presenter", "waveform"):
        raise RuntimeError(f"AVATAR_STYLE={AVATAR_STYLE!r}: use 'presenter' or 'waveform'.")
    if llm.provider() not in llm.PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER={llm.provider()!r}: use 'gemini' or 'mock'.")
    if TRANSCRIPT_STORE not in ("local", "sheets"):
        raise RuntimeError(f"TRANSCRIPT_STORE={TRANSCRIPT_STORE!r}: use 'local' or 'sheets'.")
    if TRANSCRIPT_STORE == "sheets" and not SHARE_WITH_EMAIL:
        raise RuntimeError("TRANSCRIPT_STORE=sheets needs SHARE_WITH_EMAIL, or nobody can open the sheet.")
    if not security.is_local(HOST) and not API_KEY:
        raise RuntimeError(f"HOST={HOST} is reachable from the network: set API_KEY first.")


def data_path(*parts: str) -> str:
    return os.path.join(DATA_DIR, *parts).replace("\\", "/")
