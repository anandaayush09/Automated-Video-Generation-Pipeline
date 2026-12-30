"""Video narration backend (FastAPI).

Pipeline: upload -> ffmpeg audio -> faster-whisper transcript -> Gemini cleanup ->
Google Sheet -> Gemini picks key segments -> narrator clips (local voice by default,
HeyGen optional) -> ffmpeg stitches each intro in front of its original clip.
"""
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import google.generativeai as genai
import requests
from dotenv import load_dotenv
from faster_whisper import BatchedInferencePipeline, WhisperModel
from fastapi import FastAPI, UploadFile, File, HTTPException, Body, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

import security
import transcripts

# Configure root logger once
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)

logger = logging.getLogger(__name__)
load_dotenv()

# Configure Gemini
genai.configure(api_key=os.getenv("GOOGLE_GEMINI_API_KEY"))
# Model ids get retired by Google; keep it overridable without a code change.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Speed / behaviour knobs (all optional; see .env.example)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_THREADS = int(os.getenv("WHISPER_THREADS", "4"))  # 8 was no faster than 4 in bench tests
# Batched decoding (e.g. 16) was not reliably faster once hallucination guards were on, and still dropped
# phrases in one test video, so sequential (1) is the default.
WHISPER_BATCH_SIZE = int(os.getenv("WHISPER_BATCH_SIZE", "1"))  # audio chunks decoded together; 1 = sequential
AVATAR_CONCURRENCY = int(os.getenv("AVATAR_CONCURRENCY", os.getenv("HEYGEN_CONCURRENCY", "3")))  # renders in flight at once
CUT_WORKERS = int(os.getenv("CUT_WORKERS", max(1, min(4, (os.cpu_count() or 4) // 2))))
REFINE_CHUNK_LINES = int(os.getenv("REFINE_CHUNK_LINES", "300"))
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

# HeyGen Configuration - ENHANCED
HEYGEN_API_KEY = os.getenv("HEYGEN_API_KEY")
HEYGEN_API_URL = "https://api.heygen.com/v2/video/generate"
HEYGEN_STATUS_URL = "https://api.heygen.com/v1/video_status.get"
DEFAULT_AVATAR_ID = os.getenv("HEYGEN_AVATAR_ID", "Abigail_expressive_2024112501")
DEFAULT_VOICE_ID = os.getenv("HEYGEN_VOICE_ID", "73c0b6a2e29d4d38aca41454bf58c955")

# Google Sheets/Drive clients are only needed with TRANSCRIPT_STORE=sheets and are created on first use.
# One pair per thread: the HTTP client underneath is not safe to share between threads.
_google = threading.local()


def google_services():
    if not hasattr(_google, "services"):
        _google.services = _build_google_services()
    return _google.services


def _build_google_services():
    key_path = os.getenv("GOOGLE_SA_KEY_PATH")
    if not key_path or not os.path.isfile(key_path):
        raise FileNotFoundError("Google Service Account key file not found or path is not set correctly.")
    with open(key_path) as f:
        sa_info = json.load(f)
    logger.info(f"\U0001f510 Loaded Google credentials from: {key_path}")
    scopes = ["https://www.googleapis.com/auth/spreadsheets", "https://www.googleapis.com/auth/drive"]
    credentials = Credentials.from_service_account_info(sa_info, scopes=scopes)
    return (build('sheets', 'v4', credentials=credentials, cache_discovery=False),
            build('drive', 'v3', credentials=credentials))


def sheets_api():
    return google_services()[0]


def drive_api():
    return google_services()[1]


def check_settings() -> None:
    """Stop early on settings that cannot work or are not safe."""
    if TRANSCRIPT_STORE not in ("local", "sheets"):
        raise RuntimeError(f"TRANSCRIPT_STORE={TRANSCRIPT_STORE!r}: use 'local' or 'sheets'.")
    if TRANSCRIPT_STORE == "sheets" and not SHARE_WITH_EMAIL:
        raise RuntimeError("TRANSCRIPT_STORE=sheets needs SHARE_WITH_EMAIL, or nobody can open the sheet.")
    if not security.is_local(HOST) and not API_KEY:
        raise RuntimeError(f"HOST={HOST} is reachable from the network: set API_KEY first.")


app = FastAPI(title="Video narration")


@app.middleware("http")
async def guard_requests(request: Request, call_next):
    refused = security.refusal(request.url.path, request.headers, request.client.host if request.client else "",
                               API_KEY, ALLOWED_ORIGINS, ALLOWED_HOSTS)
    if refused:
        return JSONResponse({"detail": refused[1]}, status_code=refused[0])
    # Turn a huge upload away before reading it. The extra megabyte is room for the multipart wrapping.
    declared = request.headers.get("content-length", "")
    if request.url.path == "/process-video" and declared.isdigit() and int(declared) > (MAX_UPLOAD_MB + 1) * 1024 * 1024:
        return JSONResponse({"detail": f"The video is larger than {MAX_UPLOAD_MB} MB (MAX_UPLOAD_MB)."}, status_code=413)
    return await call_next(request)


if ALLOWED_ORIGINS:  # no cross-origin access unless a site is listed
    app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-API-Key"])

# --- Stage timing ---
# Every pipeline stage logs "[TIMING] stage=<name> seconds=<s>" and is appended to TIMINGS, so
# bench.py (and later the job status endpoint) can show where the time goes.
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
def gemini_generate(prompt: str, generation_config=None):
    """One Gemini call that fails fast: 90 s timeout and no silent SDK retries (those hid 429 quota
    errors for minutes). One manual retry after 5 s for transient 503/504 only."""
    model = genai.GenerativeModel(GEMINI_MODEL)
    for attempt in (1, 2):
        try:
            return model.generate_content(prompt, generation_config=generation_config,
                                          request_options={"timeout": 90, "retry": None})
        except Exception as e:
            transient = any(code in str(e) for code in ("503", "504", "Deadline"))
            if attempt == 1 and transient:
                logger.warning(f"Gemini transient error, retrying once: {e}")
                time.sleep(5)
                continue
            raise


def call_gemini(prompt: str) -> str:
    try:
        with timed("gemini_call"):
            return gemini_generate(prompt).text.strip()
    except Exception as e:
        logger.error(f"Gemini API call failed: {e}")
        if "429" in str(e) or "quota" in str(e).lower():
            raise HTTPException(status_code=503, detail="Gemini quota exhausted; retry later or set GEMINI_MODEL to another model.")
        raise HTTPException(status_code=500, detail="AI model call failed.")


def refine_in_chunks(header: str, lines: list, chunk_size: int = None) -> list:
    """Refine long transcripts in chunks so Gemini never has to echo 1,000+ lines in a single reply
    (a truncated reply leaves empty 'Refined' cells, and those segments are skipped later)."""
    chunk_size = chunk_size or REFINE_CHUNK_LINES
    refined = []
    for i in range(0, len(lines), chunk_size):
        refined += call_gemini(header + "\n".join(lines[i:i + chunk_size]) + "\n").splitlines()
    return refined

def run_media(cmd: list, check: bool = True) -> subprocess.CompletedProcess:
    """Run ffmpeg or ffprobe with a time limit, so one damaged file cannot hang the service."""
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                          timeout=MEDIA_TIMEOUT_SECONDS, check=check)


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

@functools.lru_cache(maxsize=1)
def get_whisper_model() -> WhisperModel:
    # Loading the model takes seconds and ~hundreds of MB; do it once per process.
    return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=WHISPER_THREADS)


def transcribe_audio(audio_path: str) -> list:
    """Whisper transcript as [{"start", "end", "text"}]; the single place transcription settings live.

    WHISPER_BATCH_SIZE > 1 switches to batched decoding (VAD chunking built in). without_timestamps=False
    keeps fine-grained segments (the batched default returns ~30 s blocks, too coarse to pick narration points)."""
    model = get_whisper_model()
    if WHISPER_BATCH_SIZE > 1:
        segments_generator, _ = BatchedInferencePipeline(model).transcribe(
            audio_path, language="en", batch_size=WHISPER_BATCH_SIZE, without_timestamps=False,
            # Without this, batched decoding looped ("I'm sorry" x56) and dropped a sentence in one
            # test video; 3 restored 96% word-sequence similarity with the sequential transcript.
            no_repeat_ngram_size=3)
    else:
        segments_generator, _ = model.transcribe(audio_path, no_speech_threshold=2.0, language="en")
    return [{"start": seg.start, "end": seg.end, "text": seg.text} for seg in segments_generator]


# --- AI-driven segment analysis ---

_STR, _INT = {"type": "string"}, {"type": "integer"}
SEGMENT_FIELDS = {
    "segment_index": _INT, "importance_score": _INT, "avatar_script": _STR, "estimated_duration": _INT,
    "script_complexity": {"type": "string", "enum": ["simple", "moderate", "complex", "comprehensive"]},
    "content_depth": {"type": "string", "enum": ["surface", "moderate", "deep", "comprehensive"]},
    "topic_summary": _STR, "why_important": _STR, "educational_value": _STR,
}
# Structured-output schema for Gemini's segment picks. Every field is listed under "required": in a
# Gemini schema fields are optional otherwise, and a live test returned items with only 3 of the 9 fields
# (no narration script), so every analysis fell back to the rule-based plan.
SEGMENT_SCHEMA = {"type": "array",
                  "items": {"type": "object", "properties": SEGMENT_FIELDS, "required": list(SEGMENT_FIELDS)}}
SEGMENT_KEYS = frozenset(SEGMENT_FIELDS)
MIN_CLIP_SECONDS = 10.0  # shortest clip cut from the original (matches the composer)


def _clip_window(item: dict, min_clip: float) -> tuple:
    """Time range the composer will actually cut: short segments are padded evenly to min_clip."""
    start, end = item['start_time'], item['end_time']
    if end - start < min_clip:
        pad = (min_clip - (end - start)) / 2
        start, end = max(0.0, start - pad), end + pad
    return start, end


def select_segments(items: list, limit: int = 6, min_clip: float = MIN_CLIP_SECONDS) -> list:
    """Top `limit` segments by importance whose clips do not overlap, returned in timeline order
    (the final video should follow the story of the original, not the importance ranking)."""
    chosen, windows = [], []
    for item in sorted(items, key=lambda x: -x['importance_score']):
        lo, hi = _clip_window(item, min_clip)
        if any(lo < w_hi and w_lo < hi for w_lo, w_hi in windows):
            continue
        chosen.append(item)
        windows.append((lo, hi))
        if len(chosen) == limit:
            break
    return sorted(chosen, key=lambda x: x['start_time'])


class SegmentAnalyzer:

    def _sanitize_gemini_json(self, text: str) -> str:
        """Keep only the outermost [...] of Gemini's reply (it may add prose or ``` fences)."""
        text = text.replace("\u201c", '"').replace("\u201d", '"')
        start, end = text.find("["), text.rfind("]")
        return text[start:end + 1] if start != -1 and end > start else text.strip()

    def analyze_segments_for_avatar_commentary(self, segments: list, query: str = "Identify key topics") -> list:
        """Analyze segments and create avatar commentary scripts with AI-determined optimal length"""

        full_transcript = "\n".join([
            f"Segment {i}: {seg['text']} (Duration: {seg['end']-seg['start']:.1f}s)"
            for i, seg in enumerate(segments)
        ])

        prompt = f"""
        You are a friendly human presenter watching a video with the audience.
        Narrate each chosen segment in a natural, conversational way as if reacting to what you see on screen.

        Presenter brief from the user (use it to decide which segments matter):
        {query}

        Rules for narration:
        - Speak as if you are reacting to what the viewer is seeing in the footage.
        - Use conversational language and contractions (you're, it's, we'll, etc.).
        - Include extra background details, relevant facts, or quick examples to enrich the explanation.
        - If possible, add a short personal anecdote or analogy that makes the concept more relatable.
        - Keep the flow natural but aim for a fuller, richer narration — target 1.5–2× the length of a basic explanation.
        - Vary pacing and sentence length, include natural pauses (...), and occasional light commentary.
        - Reference the visuals directly ("Notice how...", "Right here you can see...").
        - Avoid repeating the exact words from the original segment.

        IMPORTANT: You must return ONLY a valid JSON array.
        Each object in the array must strictly have these keys:
        - segment_index (integer)
        - importance_score (1–10 integer)
        - avatar_script (string)
        - estimated_duration (integer seconds)
        - script_complexity ("simple"|"moderate"|"complex"|"comprehensive")
        - content_depth ("surface"|"moderate"|"deep"|"comprehensive")
        - topic_summary (string)
        - why_important (string)
        - educational_value (string)

        Keep topic_summary, why_important and educational_value to one short sentence each.

        All string values must be JSON-safe: escape internal quotes (\") and remove unescaped newlines.

        Transcript:
        {full_transcript}
        """

        try:
            try:
                response = gemini_generate(prompt, generation_config={
                    "response_mime_type": "application/json", "response_schema": SEGMENT_SCHEMA})
            except Exception as e:
                if type(e).__name__ != "InvalidArgument":
                    raise  # quota, outage, bad key: the fallback below handles it
                logger.warning(f"Structured output rejected ({e}); retrying with a plain prompt")
                response = gemini_generate(prompt)
            analysis_text = response.text.strip()

            # Sanitize before parsing
            clean_text = self._sanitize_gemini_json(analysis_text)

            try:
                # Use the relaxed parser to handle newlines within string values
                analysis = json.loads(clean_text, strict=False) 
            except json.JSONDecodeError as e:
                # This block will now only catch more severe, unrecoverable JSON errors
                logger.error(f"[SANITIZER] JSON parsing failed even after cleaning: {e}")
                # For debugging, it's helpful to see what caused the failure
                logger.debug(f"--- FAILED JSON TEXT ---\n{clean_text}\n-------------------------")
                return self._create_enhanced_fallback(segments)

            if not isinstance(analysis, list):
                raise ValueError("Gemini reply was not a JSON array")
            enhanced_analysis = []
            for item in analysis:
                if (isinstance(item, dict) and SEGMENT_KEYS.issubset(item)
                        and isinstance(item['segment_index'], int)
                        and 0 <= item['segment_index'] < len(segments)):
                    segment = segments[item['segment_index']]
                    enhanced_item = {
                        **item,
                        'avatar_description': item['avatar_script'],
                        'start_time': segment['start'],
                        'end_time': segment['end'],
                        'original_text': segment['text'],
                        'dynamic_length': True,
                        'ai_optimized': True
                    }
                    enhanced_analysis.append(enhanced_item)

            logger.info(f"[ANALYZER] Selected {len(enhanced_analysis)} segments with AI-determined lengths")
            for item in enhanced_analysis:
                logger.info(f"  - Segment {item['segment_index']}: {item['estimated_duration']}s ({item['script_complexity']} complexity)")

            if not enhanced_analysis:
                logger.warning("[ANALYZER] No usable segments in Gemini reply; using fallback")
                return self._create_enhanced_fallback(segments)
            return select_segments(enhanced_analysis)

        except Exception as e:
            logger.error(f"Enhanced segment analysis failed: {e}")
            return self._create_enhanced_fallback(segments)

    
    def _create_enhanced_fallback(self, segments: list) -> list:
        """Create enhanced fallback with varied script lengths based on content analysis"""
        fallback = []
        for i in range(0, len(segments), max(1, len(segments)//4)):
            if i < len(segments):
                # Analyze content length to determine script complexity
                content_length = len(segments[i]['text'])
                duration = segments[i]['end'] - segments[i]['start']
                
                if content_length > 200 or duration > 30:
                    script_length = "comprehensive"
                    estimated_duration = 60
                    script = f"In this segment, we explore a crucial topic that builds on earlier insights. Here's what's coming up: {segments[i]['text'][:60]}..."
                elif content_length > 100 or duration > 15:
                    script_length = "moderate"
                    estimated_duration = 30
                    script = f"This part introduces key ideas that will shape your understanding. Here's what to expect: {segments[i]['text'][:60]}..."
                else:
                    script_length = "simple"
                    estimated_duration = 15
                    script = f"Here's a short but important insight to pay attention to: {segments[i]['text'][:50]}..."

                                
                fallback.append({
                    'segment_index': i,
                    'importance_score': 6,
                    'avatar_description': script,
                    'estimated_duration': estimated_duration,
                    'script_complexity': script_length,
                    'content_depth': script_length,
                    'topic_summary': segments[i]['text'][:50],
                    'why_important': f'Fallback selection with {script_length} complexity based on content analysis',
                    'educational_value': f'Provides {script_length} introduction to enhance comprehension',
                    'start_time': segments[i]['start'],
                    'end_time': segments[i]['end'],
                    'original_text': segments[i]['text'],
                    'dynamic_length': True,
                    'ai_optimized': False
                })
        return fallback[:5]  # Max 5 segments for fallback

# --- ENHANCED: HeyGen Integration with Dynamic Script Handling ---
class HeyGenAvatarGenerator:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Api-Key": api_key
        }
    
    def submit(self, script: str, avatar_id: str = None, voice_id: str = None,
               estimated_duration: int = None) -> dict:
        """Start a HeyGen render and return a handle for wait_and_download()."""
        avatar_id = avatar_id or DEFAULT_AVATAR_ID
        voice_id = voice_id or DEFAULT_VOICE_ID
        analysis = self._analyze_script_requirements(script, estimated_duration)
        logger.info(f"[HEYGEN] Submitting {analysis['complexity']} script (~{analysis['estimated_duration']}s): {script[:100]}...")

        config = self._get_generation_configs(analysis)[0]
        payload = {
            "video_inputs": [{
                "character": {"type": "avatar", "avatar_id": avatar_id, "avatar_style": config["avatar_style"]},
                "voice": {"type": "text", "input_text": script, "voice_id": voice_id,
                          "voice_settings": config.get("voice_settings", {})}
            }],
            "dimension": config["dimension"],
            "quality": config.get("quality", "medium")
        }
        with timed("heygen_submit"):
            response = requests.post(HEYGEN_API_URL, headers=self.headers, json=payload, timeout=60)
            response.raise_for_status()
        data = response.json().get("data", {})
        if "video_id" not in data:
            raise RuntimeError(f"HeyGen returned no video_id: {response.text[:200]}")
        logger.info(f"[HEYGEN] Video generation started (ID: {data['video_id']}) with {config['name']}")
        return {"video_id": data["video_id"]}

    def wait_and_download(self, handle: dict, output_path: str, max_wait_time: int = 600) -> str:
        """Poll until the render is done (default cap 10 min), then download it to output_path."""
        with timed("heygen_poll"):
            video_url = self._poll_for_completion(handle["video_id"], max_wait_time)
        if not video_url:
            raise RuntimeError(f"HeyGen render {handle['video_id']} failed or timed out")
        with timed("heygen_download"):
            return self._download_video(video_url, output_path)

    def generate_avatar_video(self, script: str, output_path: str, avatar_id: str = None,
                              voice_id: str = None, estimated_duration: int = None) -> str:
        """Blocking convenience wrapper: submit, wait, download."""
        handle = self.submit(script, avatar_id, voice_id, estimated_duration)
        return self.wait_and_download(handle, output_path)

    def _analyze_script_requirements(self, script: str, estimated_duration: int = None) -> dict:
        """Analyze script to determine optimal generation requirements"""
        word_count = len(script.split())
        char_count = len(script)
        
        # Estimate duration if not provided (average speaking rate: 150-160 words per minute)
        if not estimated_duration:
            estimated_duration = max(10, (word_count / 150) * 60)
        
        # Determine complexity based on multiple factors
        if word_count > 200 or estimated_duration > 90:
            complexity = "comprehensive"
        elif word_count > 100 or estimated_duration > 45:
            complexity = "complex"
        elif word_count > 50 or estimated_duration > 20:
            complexity = "moderate"
        else:
            complexity = "simple"
        
        return {
            "word_count": word_count,
            "char_count": char_count,
            "estimated_duration": estimated_duration,
            "complexity": complexity,
            "requires_high_quality": complexity in ["complex", "comprehensive"],
            "requires_extended_timeout": estimated_duration > 60
        }
    
    def _get_generation_configs(self, script_analysis: dict) -> list:
        """Force only 360p generation"""
        return [
            {
                "name": "Forced-360p-Only",
                "dimension": {"width": 640, "height": 360},
                "avatar_style": "normal",
                "quality": "medium"
            }
        ]

    def _poll_for_completion(self, video_id: str, max_wait_seconds: int = 600):
        """Poll HeyGen API for video completion with dynamic timeout"""
        status_url = f"{HEYGEN_STATUS_URL}?video_id={video_id}"
        max_attempts = max_wait_seconds // 5  # Poll every 5 seconds
        
        logger.info(f"[HEYGEN] Polling for up to {max_wait_seconds}s ({max_attempts} attempts)")
        
        for attempt in range(max_attempts):
            try:
                response = requests.get(status_url, headers=self.headers, timeout=30)
                response.raise_for_status()
                
                data = response.json().get("data", {})
                status = data.get("status")
                
                if attempt % 6 == 0:  # Log every 30 seconds
                    logger.info(f"[HEYGEN] Poll #{attempt+1}/{max_attempts}: Status = {status}")
                
                if status == "completed":
                    logger.info(f"[HEYGEN] Generation completed after {(attempt+1)*5}s")
                    return data.get("video_url")
                elif status == "failed":
                    logger.error(f"Generation failed: {data}")
                    return None
                
                time.sleep(5)
                
            except Exception as e:
                logger.error(f"Polling error: {e}")
                time.sleep(5)
        
        logger.error(f"Video generation timed out after {max_wait_seconds}s")
        return None
    
    def _download_video(self, video_url: str, output_path: str) -> str:
        """Download generated video with progress tracking"""
        try:
            logger.info(f"[HEYGEN] Downloading video from {video_url}")
            
            response = requests.get(video_url, stream=True, timeout=60)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with open(output_path, "wb") as f:
                downloaded = 0
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        
                        # Log progress for large files
                        if total_size > 0 and downloaded % (max(1, total_size // 10)) == 0:
                            progress = (downloaded / total_size) * 100
                            logger.info(f"[HEYGEN] Download progress: {progress:.1f}%")
            
            logger.info(f"[HEYGEN] Video saved to {output_path} ({downloaded/1024/1024:.1f}MB)")
            return output_path
            
        except Exception as e:
            logger.error(f"Download failed: {e}")
            raise

# --- Free local narration (default avatar provider) ---
# Runs in its own process: system speech engines (Windows SAPI via pyttsx3) are not thread-safe and the
# composer renders several narrations at once. Text goes in on stdin as UTF-8 (scripts contain curly quotes).
_TTS_SCRIPT = (
    "import sys, pyttsx3\n"
    "sys.stdin.reconfigure(encoding='utf-8')\n"
    "voice, rate, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]\n"
    "engine = pyttsx3.init()\n"
    "if voice:\n"
    "    match = [v.id for v in engine.getProperty('voices') if voice.lower() in v.name.lower()]\n"
    "    if match:\n"
    "        engine.setProperty('voice', match[0])\n"
    "engine.setProperty('rate', rate)\n"
    "engine.save_to_file(sys.stdin.read(), out)\n"
    "engine.runAndWait()\n"
)


def synthesize_speech(text: str, wav_path: str) -> None:
    """Offline text-to-speech into a WAV file (pyttsx3: Windows SAPI, macOS, or espeak on Linux)."""
    subprocess.run([sys.executable, "-c", _TTS_SCRIPT, TTS_VOICE, str(TTS_RATE), wav_path],
                   input=text, encoding="utf-8", check=True, capture_output=True, timeout=180)
    if not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 1000:
        raise RuntimeError("Text-to-speech produced no audio (is a system voice installed?)")


class LocalVoiceAvatarGenerator:
    """Free stand-in for HeyGen: a text-to-speech voice-over on a still image (AVATAR_IMAGE) or, without
    one, an audio waveform. Same submit()/wait_and_download() interface, so the composer cannot tell."""

    def submit(self, script: str, avatar_id: str = None, voice_id: str = None,
               estimated_duration: int = None) -> dict:
        return {"script": script}  # nothing to start remotely

    def wait_and_download(self, handle: dict, output_path: str, max_wait_time: int = 600) -> str:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        wav_path = output_path + ".wav"
        try:
            with timed("tts"):
                synthesize_speech(handle["script"], wav_path)
            with timed("narration_video"):
                run_media(self._ffmpeg_cmd(wav_path, output_path))
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)
        return output_path

    @staticmethod
    def _ffmpeg_cmd(wav_path: str, output_path: str) -> list:
        encode = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                  "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-shortest", output_path]
        if AVATAR_IMAGE and os.path.isfile(AVATAR_IMAGE):
            return (["ffmpeg", "-y", "-loop", "1", "-framerate", "25", "-i", AVATAR_IMAGE, "-i", wav_path,
                     "-vf", "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                     "-map", "0:v", "-map", "1:a", "-tune", "stillimage"] + encode)
        return (["ffmpeg", "-y", "-i", wav_path, "-filter_complex",
                 "[0:a]showwaves=s=640x360:mode=cline:rate=25:colors=0x4FC3F7,format=yuv420p[v]",
                 "-map", "[v]", "-map", "0:a"] + encode)


def make_avatar_generator():
    """The narrator-clip provider chosen by AVATAR_PROVIDER."""
    if AVATAR_PROVIDER == "heygen":
        if not HEYGEN_API_KEY:
            raise HTTPException(status_code=500, detail="HeyGen API key not configured (AVATAR_PROVIDER=heygen)")
        return HeyGenAvatarGenerator(HEYGEN_API_KEY)
    if AVATAR_PROVIDER == "local":
        return LocalVoiceAvatarGenerator()
    raise HTTPException(status_code=500, detail=f"Unknown AVATAR_PROVIDER {AVATAR_PROVIDER!r}: use 'local' or 'heygen'")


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


def build_transition_filter(width: int, height: int, fps: str) -> str:
    """Filter graph that joins [avatar][clip]. ffmpeg's concat filter needs identical size, frame
    rate, sample rate and channel layout, so both inputs are normalised first; HeyGen output is
    640x360 and fails to join a 720p or 1080p source otherwise."""
    norm_v = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
              f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps},setsar=1,format=yuv420p")
    norm_a = "aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo"
    return (f"[0:v]{norm_v}[v0];[1:v]{norm_v}[v1];[0:a]{norm_a}[a0];[1:a]{norm_a}[a1];"
            f"[v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa];[outa]afade=in:st=0:d=0.2[audio_out]")


def avatar_cache_path(script: str, avatar_id: str = None, voice_id: str = None) -> str:
    """Same script + avatar + voice + size gives the same render, so re-runs cost no HeyGen credits."""
    key = f"{AVATAR_PROVIDER}|{script}|{avatar_id or DEFAULT_AVATAR_ID}|{voice_id or DEFAULT_VOICE_ID}|{TTS_VOICE}|{TTS_RATE}|640x360"
    return os.path.join(AVATAR_CACHE_DIR, hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".mp4")


class AvatarVideoComposer:
    def __init__(self):
        self.temp_dir = os.path.join(DATA_DIR, "temp_compositions")
        os.makedirs(self.temp_dir, exist_ok=True)

    def _make_avatar(self, i: int, segment_data: dict, avatar_generator, avatar_id, voice_id):
        """Render (or reuse from cache) one avatar intro. Returns None on failure: one bad render
        must not sink the whole video."""
        avatar_path = os.path.join(self.temp_dir, f"avatar_intro_{i}_{uuid.uuid4().hex[:8]}.mp4")
        script = segment_data['avatar_description']
        cached = avatar_cache_path(script, avatar_id, voice_id)
        try:
            if os.path.isfile(cached):
                shutil.copyfile(cached, avatar_path)
                logger.info(f"[COMPOSER] Avatar {i+1}: cache hit, no HeyGen render needed")
            else:
                logger.info(f"[COMPOSER] Generating avatar {i+1}: {segment_data['script_complexity']} complexity, "
                            f"~{segment_data['estimated_duration']}s")
                with timed("avatar_segment"):
                    handle = avatar_generator.submit(script, avatar_id=avatar_id, voice_id=voice_id,
                                                     estimated_duration=segment_data.get('estimated_duration'))
                    avatar_generator.wait_and_download(handle, avatar_path)
                os.makedirs(AVATAR_CACHE_DIR, exist_ok=True)
                shutil.copyfile(avatar_path, cached)  # before trimming alters avatar_path
            actual_duration = get_video_duration(avatar_path)
            logger.info(f"[COMPOSER] Avatar {i+1} ready: {actual_duration:.1f}s actual vs "
                        f"{segment_data.get('estimated_duration', 0)}s estimated")
            return {'path': avatar_path, 'duration': actual_duration,
                    'estimated_duration': segment_data.get('estimated_duration', 0),
                    'complexity': segment_data['script_complexity'], 'segment_data': segment_data}
        except Exception as e:
            logger.error(f"Failed to generate avatar video {i}: {e}")
            return None

    def _cut_segment(self, i: int, avatar_data: dict, original_video: str, original_duration: float):
        """Cut the clip for one narrated segment out of the original video."""
        segment_info = avatar_data['segment_data']
        segment_path = os.path.join(self.temp_dir, f"segment_{i}_{uuid.uuid4().hex[:8]}.mp4")

        # Clip bounds come from the segment itself (never index analyzed_segments by i: avatar_videos
        # can be shorter than analyzed_segments after HeyGen failures).
        buffer_start, buffer_end = segment_info['start_time'], segment_info['end_time']

        # Ensure minimum segment duration for visual flow
        duration = buffer_end - buffer_start
        if duration < MIN_CLIP_SECONDS:
            needed_extension = MIN_CLIP_SECONDS - duration
            buffer_start = max(0, buffer_start - needed_extension / 2)
            buffer_end = min(original_duration, buffer_end + needed_extension / 2)
            duration = buffer_end - buffer_start

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(buffer_start),
            "-i", original_video,
            "-t", str(duration),
            "-avoid_negative_ts", "make_zero",
            "-fflags", "+genpts",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100",  # consistent audio
            "-af", "afade=in:st=0:d=0.3,afade=out:st={}:d=0.3".format(max(0.0, duration - 0.3)),
            segment_path
        ]
        try:
            with timed("cut_segment"):
                run_media(cmd)
            audio_check = run_media([
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=duration", "-of", "csv=p=0", segment_path
            ], check=False)
            if audio_check.returncode == 0 and audio_check.stdout.strip():
                logger.info(f"[COMPOSER] Extracted segment {i+1}: {duration:.1f}s with audio")
                return {'path': segment_path, 'duration': duration, 'avatar_video': avatar_data, 'has_audio': True}
            logger.warning(f"[COMPOSER] Segment {i+1} missing audio, skipping")
        except Exception as e:
            logger.error(f"Failed to extract video segment {i}: {e}")
        return None

    def create_narrated_video(self, original_video: str, analyzed_segments: list,
                              avatar_generator, output_path: str,
                              avatar_id: str = None, voice_id: str = None,
                              progress=None) -> str:
        """Create the narrated video. Each job works in a folder of its own, removed afterwards whether
        the job worked or not."""
        shared_dir = self.temp_dir
        self.temp_dir = tempfile.mkdtemp(prefix="job_", dir=shared_dir)
        try:
            return self._build(original_video, analyzed_segments, avatar_generator, output_path,
                               avatar_id, voice_id, progress)
        finally:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = shared_dir

    def _build(self, original_video, analyzed_segments, avatar_generator, output_path,
               avatar_id, voice_id, progress) -> str:
        """Avatar renders in parallel, clips cut in parallel, then joined."""
        progress = progress or (lambda stage: None)
        logger.info(f"[COMPOSER] Creating narrated video with {len(analyzed_segments)} segments")

        # Step 1: avatar intros. Renders take minutes and are independent, so run them side by side.
        progress("generating_avatars")
        workers = max(1, min(AVATAR_CONCURRENCY, len(analyzed_segments)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self._make_avatar, i, seg, avatar_generator, avatar_id, voice_id)
                       for i, seg in enumerate(analyzed_segments)]
            avatar_videos = [f.result() for f in futures]
        avatar_videos = [a for a in avatar_videos if a]  # keeps timeline order
        if not avatar_videos:
            raise Exception("No avatar videos were generated successfully")
        logger.info(f"[COMPOSER] Generated {len(avatar_videos)} avatar videos")

        # Step 2: cut the matching clips from the original.
        progress("cutting_clips")
        original_duration = get_video_duration(original_video)
        with ThreadPoolExecutor(max_workers=CUT_WORKERS) as pool:
            futures = [pool.submit(self._cut_segment, i, a, original_video, original_duration)
                       for i, a in enumerate(avatar_videos)]
            video_segments = [f.result() for f in futures]
        video_segments = [s for s in video_segments if s]

        # Step 3: join avatar + clip pairs, then the pairs.
        progress("composing")
        return self._compose_final_video(video_segments, output_path, original_video)

    def _make_transition(self, i: int, segment: dict, dims: dict):
        """Trim the avatar's trailing silence, then join [avatar][clip] into one normalised file."""
        with timed("trim_avatar"):
            avatar_path = self._trim_avatar_audio_silence(segment['avatar_video']['path'])
        transition_path = os.path.join(self.temp_dir, f"transition_{i}_{uuid.uuid4().hex[:8]}.mp4")
        cmd = [
            "ffmpeg", "-y",
            "-i", avatar_path,
            "-i", segment['path'],
            "-filter_complex", build_transition_filter(dims['width'], dims['height'], dims['fps']),
            "-map", "[outv]", "-map", "[audio_out]",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            transition_path
        ]
        try:
            with timed("transition_encode"):
                run_media(cmd)
            logger.info(f"[COMPOSER] Created transition segment {i+1}")
            return transition_path
        except Exception as e:
            logger.error(f"Failed to create transition segment {i}: {e}")
            return None

    def _compose_final_video(self, video_segments: list, output_path: str, original_video: str) -> str:
        """Join the avatar+clip pairs. Every pair is encoded with identical parameters, so the final
        step is a stream copy (no third re-encode)."""
        dims = probe_video(original_video)
        with ThreadPoolExecutor(max_workers=CUT_WORKERS) as pool:
            futures = [pool.submit(self._make_transition, i, seg, dims) for i, seg in enumerate(video_segments)]
            processed_segments = [f.result() for f in futures]
        processed_segments = [p for p in processed_segments if p]
        if not processed_segments:
            raise Exception("No segments processed successfully")

        concat_file = os.path.join(self.temp_dir, f"concat_{uuid.uuid4().hex[:8]}.txt")
        with open(concat_file, 'w') as f:
            for segment_path in processed_segments:
                f.write(f"file '{os.path.abspath(segment_path)}'\n")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        base = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_file]
        unfinished = os.path.join(self.temp_dir, "final.mp4")  # moved into place only once complete
        copy_cmd = base + ["-c", "copy", "-movflags", "+faststart", unfinished]
        reencode_cmd = base + ["-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
                               "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
                               "-map", "0:v:0", "-map", "0:a:0", "-movflags", "+faststart", unfinished]
        try:
            with timed("final_concat"):
                try:
                    run_media(copy_cmd)
                except subprocess.CalledProcessError as e:
                    logger.warning(f"Stream-copy concat failed ({e.stderr[-200:]}); re-encoding instead")
                    run_media(reencode_cmd)
            shutil.move(unfinished, output_path)
            logger.info(f"[COMPOSER] Final video created: {output_path}")
            return output_path
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg composition failed: {e.stderr}")
            raise Exception(f"Video composition failed: {e.stderr}")

    def _trim_avatar_audio_silence(self, video_path: str) -> str:
        """Trim trailing silence from avatar video"""
        try:
            detect_cmd = [
                "ffmpeg", "-i", video_path,
                "-af", "silencedetect=noise=-30dB:duration=0.5",
                "-f", "null", "-", "-hide_banner"
            ]
            result = run_media(detect_cmd, check=False)
            starts = re.findall(r"silence_start: (-?[\d.]+)", result.stderr)
            ends = re.findall(r"silence_end: (-?[\d.]+)", result.stderr)
            # Only silence that lasts to the end is trimmed: the narrator may pause and then carry on.
            trailing = bool(starts) and (len(ends) < len(starts)
                                         or float(ends[-1]) >= get_video_duration(video_path) - 0.25)
            last_silence_start = float(starts[-1]) if trailing else 0.0

            if last_silence_start > 2.0:
                trimmed_path = video_path.replace('.mp4', '_trimmed.mp4')
                trim_cmd = [
                    "ffmpeg", "-y",
                    "-i", video_path,
                    "-t", str(last_silence_start + 0.5),
                    "-af", "afade=out:st={}:d=0.3".format(last_silence_start + 0.2),
                    "-c:v", "copy", "-c:a", "aac",
                    trimmed_path
                ]
                run_media(trim_cmd)
                os.remove(video_path)
                os.rename(trimmed_path, video_path)
                logger.info(f"[COMPOSER] Trimmed avatar video to {last_silence_start + 0.5:.1f}s")
        except Exception as e:
            logger.warning(f"Avatar trimming failed: {e}")
        return video_path

# --- ENHANCED API ENDPOINTS ---

def data_path(*parts: str) -> str:
    return os.path.join(DATA_DIR, *parts).replace("\\", "/")


def save_upload(upload: UploadFile, destination: str) -> None:
    """Copy the upload to disk in pieces (never the whole video in RAM) and stop at the size limit."""
    limit = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    with open(destination, "wb") as f:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                raise HTTPException(status_code=413, detail=f"The video is larger than {MAX_UPLOAD_MB} MB (MAX_UPLOAD_MB).")
            f.write(chunk)


def checked_duration(video_path: str) -> float:
    """The video's length in seconds, after checking it is a video this server will take on."""
    if os.path.getsize(video_path) < 100000:
        raise HTTPException(status_code=400, detail="Uploaded file too small or corrupted.")
    try:
        duration = get_video_duration(video_path)
    except (subprocess.CalledProcessError, ValueError):
        raise HTTPException(status_code=400, detail="The file is not a readable video.")
    if duration > MAX_VIDEO_MINUTES * 60:
        raise HTTPException(status_code=413, detail=f"The video is longer than {MAX_VIDEO_MINUTES:g} minutes (MAX_VIDEO_MINUTES).")
    return duration


@app.post("/process-video")
def process_video(file: UploadFile = File(...)):
    check_settings()
    uploads_dir = data_path("Original_videos")
    audio_dir = data_path("Extracted_Audio")
    uid = str(uuid.uuid4())
    # The client's file name is only used as a readable label: no folders, no odd characters, not too long.
    base = (file.filename or "video").replace("\\", "/").rsplit("/", 1)[-1]
    stem = re.sub(r'[^a-zA-Z0-9_.-]', '_', os.path.splitext(base)[0])[:60] or "video"
    filename = f"{stem}_{uid}.mp4"
    video_path = f"{uploads_dir}/{filename}"
    audio_path = f"{audio_dir}/{stem}_{uid}.wav"
    stored = False
    try:
        t0 = time.time()
        logger.info(f" Start upload @ {t0:.3f}")
        _t_total = time.perf_counter()

        os.makedirs(uploads_dir, exist_ok=True)
        os.makedirs(audio_dir, exist_ok=True)
        save_upload(file, video_path)
        logger.info(f" Saved video in {time.time() - t0:.3f}s")
        duration = checked_duration(video_path)

        with timed("extract_audio"):
            try:
                extract_audio_with_ffmpeg(video_path, audio_path)
            except subprocess.CalledProcessError:
                raise HTTPException(status_code=400, detail="Could not read an audio track from the video.")
        logger.info(f" Audio extracted")

        # --- Transcribe with Whisper ---
        with timed("transcribe"):
            segments = transcribe_audio(audio_path)
        
        logger.info(f" Transcription complete with {len(segments)} segments.")
        
        # --- Prepare prompt for Gemini refinement ---
        prompt = """
        You are given a list of transcript segments transcribed by a whisper model, each prefixed by its timestamp.
        Your task is to refine each segment individually with these strict rules:
        
        1. Preserve the exact number of segments. Do not delete, merge, or split any segments.
        2. Minimal changes only: Remove only filler words ("So", "okay", "ok", "um," "uh," "like," "you know"). Correct obvious spelling mistakes or minor grammar errors.
        3. Maintain timestamps: Output exactly one line per input segment. Each line must begin with the original timestamp, a space, then the refined text.
        4. If a segment is empty or contains only a filler word, return it as is but without the filler word if possible.
        
        Now refine the following segments:\n
        """
        
        rows = [list(transcripts.HEADER)]

        current_t = 0
        segment_id_counter = 0
        prompt_lines = []  # transcript lines sent to Gemini, in chunks
        
        for seg in segments:
            if seg["start"] - current_t > 0.2:
                rows.append([
                    segment_id_counter, current_t, seg["start"], current_t, seg["start"],
                    "", "", 0, seg["start"] - current_t, seg["start"] - current_t,
                    "SILENCE", "yes", "", "", ""
                ])
                prompt_lines.append(f"{current_t}")
                segment_id_counter += 1
            
            prompt_lines.append(f"{seg['start']} {seg['text'].strip()}")
            rows.append([
                segment_id_counter, seg["start"], seg["end"], "", "", seg["text"].strip(),
                "", 0, "", seg["end"] - seg["start"], "", "yes", "", "", ""
            ])
            current_t = seg["end"]
            segment_id_counter += 1
        
        if duration - current_t > 1:
            rows.append([
                segment_id_counter, current_t, duration, current_t, duration,
                "", "", 0, duration - current_t, duration - current_t,
                "SILENCE", "yes", "", "", ""
            ])
        
        logger.info(f" Prompt & rows constructed")
        
        # --- Call Gemini ---
        with timed("refine_gemini"):
            refined_lines = refine_in_chunks(prompt, prompt_lines)
        logger.info(f" Gemini responded with {len(refined_lines)} lines")
        
        refined_map = {}
        for line in refined_lines:
            try:
                timestamp_str, text = line.split(' ', 1)
                refined_map[float(timestamp_str)] = text
            except ValueError:
                continue
        
        for i in range(1, len(rows)):
            start_time = rows[i][1]
            if isinstance(start_time, (int, float)) and start_time in refined_map:
                # Only update the 'Refined' column (index 6)
                rows[i][6] = refined_map[start_time]


        # --- Store the transcript ---
        _t_store = time.perf_counter()
        result = {"message": "Video processed successfully", "segments_count": len(segments)}
        if TRANSCRIPT_STORE == "sheets":
            transcript_id = transcripts.create_sheet(sheets_api(), drive_api(), filename, rows, SHARE_WITH_EMAIL)
            result["spreadsheetId"] = transcript_id
            result["spreadsheet_url"] = f"https://docs.google.com/spreadsheets/d/{transcript_id}/edit"
        else:
            transcript_id = uid
            result["transcript_path"] = os.path.abspath(transcripts.write_csv(data_path("transcripts"), uid, rows))
        transcripts.save_record(data_path("transcripts"), transcript_id, TRANSCRIPT_STORE, filename)
        result["transcript_id"] = transcript_id
        record_timing("store_transcript", _t_store)

        record_timing("process_video_total", _t_total)
        stored = True
        return JSONResponse(result)

    except HTTPException:
        raise
    except subprocess.TimeoutExpired:
        logger.exception("A video processing step timed out")
        raise HTTPException(status_code=500, detail="A video processing step took too long (MEDIA_TIMEOUT_SECONDS).")
    except Exception:
        logger.exception("Error in process_video endpoint")
        raise HTTPException(status_code=500, detail="Internal server error during video processing.")
    finally:
        leftovers = [audio_path] if stored else [audio_path, video_path]  # a failed upload leaves nothing behind
        for path in leftovers:
            if os.path.exists(path):
                os.remove(path)


def load_transcript(transcript_id: str):
    """(record, data rows) for one transcript id."""
    record = transcripts.load_record(data_path("transcripts"), transcript_id)
    if not record:
        raise HTTPException(status_code=404, detail="Unknown transcript id")
    try:
        if record["store"] == "sheets":
            return record, transcripts.read_sheet(sheets_api(), transcript_id)
        return record, transcripts.read_csv(data_path("transcripts"), transcript_id)
    except (HttpError, OSError) as e:
        logger.error(f"Failed to read transcript {transcript_id}: {e}")
        raise HTTPException(status_code=502, detail="Could not read the transcript.")


@app.get("/fetch-segments")
def fetch_segments(transcript_id: str = None, sheetId: str = None):
    _, values = load_transcript(transcript_id or sheetId)
    return JSONResponse({"segments": [
        {'id': row[0], 'start': row[1], 'end': row[2], 'original': row[5], 'refined': row[6]}
        for row in values if len(row) > 6
    ]})


def run_create_video(sheet_id: str, query: str, avatar_id: str, voice_id: str, progress=None) -> dict:
    """The whole 'create narrated video' job. Raises HTTPException for client-visible problems."""
    progress = progress or (lambda stage: None)
    t0 = time.time()
    _t_create = time.perf_counter()
    logger.info(f"[DYNAMIC-STYLE] Starting video creation for transcript: {sheet_id}")

    # 1. Read the transcript
    progress("reading_transcript")
    with timed("fetch_transcript"):
        record, values = load_transcript(sheet_id)
    if not values:
        raise HTTPException(status_code=404, detail="No transcript data found")

    # Extract segments with refined text
    segments = []
    for row in values:
        if len(row) > 6 and row[6].strip():
            try:
                segments.append({'start': float(row[1]), 'end': float(row[2]), 'text': row[6].strip()})
            except (ValueError, IndexError):
                continue
    if not segments:
        raise HTTPException(status_code=400, detail="No valid segments found")

    # 2. Analyze segments for AI-driven dynamic avatar commentary
    progress("analyzing")
    with timed("analyze_gemini"):
        analyzed_segments = SegmentAnalyzer().analyze_segments_for_avatar_commentary(segments, query)
    if not analyzed_segments:
        raise HTTPException(status_code=400, detail="No segments selected for commentary")

    total_intro_time = 0
    for i, seg in enumerate(analyzed_segments):
        duration = seg.get('estimated_duration', 0)
        total_intro_time += duration
        logger.info(f"  {i+1}. {seg['script_complexity']} ({duration}s): {seg['topic_summary']}")
    logger.info(f"[DYNAMIC-STYLE] Total estimated introduction time: {total_intro_time}s")

    # 3. Find the original video by the name we recorded at upload time
    filename = os.path.basename(record["video"])
    original_video_path = data_path("Original_videos", filename)
    if not os.path.isfile(original_video_path):
        raise HTTPException(status_code=404, detail="The uploaded video for this transcript is no longer there.")

    # 4. Output path
    output_dir = data_path("Final_videos")
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/ai_dynamic_{filename}"

    # 5. Generate the narrated video
    final_video_path = AvatarVideoComposer().create_narrated_video(
        original_video=original_video_path,
        analyzed_segments=analyzed_segments,
        avatar_generator=make_avatar_generator(),
        output_path=output_path,
        avatar_id=avatar_id,
        voice_id=voice_id,
        progress=progress
    )

    record_timing("create_video_total", _t_create)
    t1 = time.time()
    logger.info(f"[DYNAMIC-STYLE] Complete! Total time: {t1-t0:.2f}s")
    return {
        "message": "Narrated video created successfully!",
        "final_video_path": final_video_path,
        "segments_used": len(analyzed_segments),
        "total_intro_time_estimated": total_intro_time,
        "processing_time_seconds": round(t1 - t0, 2),
        "ai_analysis": [
            {
                "segment": i + 1,
                "topic": seg['topic_summary'],
                "complexity": seg['script_complexity'],
                "estimated_duration": seg['estimated_duration'],
                "importance_score": seg['importance_score'],
                "educational_value": seg['educational_value'],
                "script_preview": seg['avatar_description'][:150] + "..." if len(seg['avatar_description']) > 150 else seg['avatar_description'],
                "start_time": seg['start_time'],
                "end_time": seg['end_time'],
                "segment_duration": round(seg['end_time'] - seg['start_time'], 2)
            }
            for i, seg in enumerate(analyzed_segments)
        ]
    }


# --- Background jobs ---
# Creating a video takes minutes, so the POST returns a job id at once and the client polls
# GET /jobs/{id}. State is in memory (single process; lost on restart) and only one job runs at a
# time because HeyGen and Gemini are rate limited. TIMINGS in a job's result can include stages of
# a /process-video request running at the same moment.
JOBS: dict = {}
_jobs_lock = threading.Lock()
_job_executor = ThreadPoolExecutor(max_workers=1)
MAX_JOBS_KEPT = 50  # finished jobs whose results stay readable
FINISHED = ("done", "failed")


def _set_job(job_id: str, **fields):
    with _jobs_lock:
        JOBS.get(job_id, {}).update(fields)


def _run_job(job_id: str, sheet_id: str, query: str, avatar_id: str, voice_id: str):
    _set_job(job_id, status="running", stage="starting", started_at=time.time())
    mark = len(TIMINGS)
    try:
        result = run_create_video(sheet_id, query, avatar_id, voice_id,
                                  progress=lambda stage: _set_job(job_id, stage=stage))
        _set_job(job_id, status="done", stage="done", result=result)
    except HTTPException as e:
        _set_job(job_id, status="failed", error=e.detail)
    except subprocess.TimeoutExpired:
        logger.exception("A video processing step timed out")
        _set_job(job_id, status="failed",
                 error=f"A video processing step took longer than {MEDIA_TIMEOUT_SECONDS} seconds.")
    except Exception as e:
        logger.exception("Error in create video job")
        _set_job(job_id, status="failed", error=str(e))
    finally:
        _set_job(job_id, finished_at=time.time(), timings=list(TIMINGS[mark:]))


class CreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transcript_id: str = Field(validation_alias=AliasChoices("transcript_id", "sheetId"),
                               pattern=transcripts.ID_PATTERN)
    query: str = Field("Analyze and create comprehensive introductions for key segments", max_length=2000)
    avatar_id: str = Field(DEFAULT_AVATAR_ID, max_length=100)
    voice_id: str = Field(DEFAULT_VOICE_ID, max_length=100)


@app.post("/create-narrated-video")
def create_narrated_video(request: CreateRequest):
    """Queue the narrated-video job and return {job_id, status_url} immediately (HTTP 202)."""
    if AVATAR_PROVIDER == "heygen" and not HEYGEN_API_KEY:
        raise HTTPException(status_code=500, detail="HeyGen API key not configured")
    job_id = uuid.uuid4().hex
    with _jobs_lock:
        if sum(job["status"] not in FINISHED for job in JOBS.values()) >= MAX_PENDING_JOBS:
            raise HTTPException(status_code=429, detail="Too many jobs are waiting. Try again when one has finished.")
        finished = [key for key, job in JOBS.items() if job["status"] in FINISHED]
        for key in finished[:max(0, len(finished) - MAX_JOBS_KEPT)]:  # never a job that has not run yet
            del JOBS[key]
        JOBS[job_id] = {"job_id": job_id, "status": "queued", "stage": "queued", "created_at": time.time()}
    _job_executor.submit(_run_job, job_id, request.transcript_id, request.query, request.avatar_id, request.voice_id)
    return JSONResponse({"job_id": job_id, "status": "queued", "status_url": f"/jobs/{job_id}"}, status_code=202)


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with _jobs_lock:
        job = dict(JOBS.get(job_id) or {})
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job id")
    return JSONResponse(job)

# --- Legacy compatibility endpoint ---
@app.post("/create-highlight-video") 
def create_highlight_video(sheetId: str, query: str = Body(..., embed=True)):
    """Legacy endpoint - now creates AI-driven dynamic length videos by default"""
    try:
        request = CreateRequest(transcript_id=sheetId, query=query)
    except ValidationError:
        raise HTTPException(status_code=422, detail="Invalid sheetId or query.")
    return create_narrated_video(request)

if AVATAR_PROVIDER == "heygen" and not HEYGEN_API_KEY:
    logger.warning("AVATAR_PROVIDER=heygen but HEYGEN_API_KEY is not set: video creation will return 500")
else:
    logger.info(f"Avatar provider: {AVATAR_PROVIDER}")

if __name__ == "__main__":
    import uvicorn
    check_settings()  # a network address needs API_KEY; Sheets needs SHARE_WITH_EMAIL
    if TRANSCRIPT_STORE == "sheets":
        google_services()  # fail fast if the service-account key is missing
    uvicorn.run(app, host=HOST, port=PORT)
