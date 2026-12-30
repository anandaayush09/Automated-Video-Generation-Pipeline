"""The narrator clip spoken before each key moment: your computer's voice (default), or HeyGen (paid).

Every provider offers submit() and wait_and_download(), so the composer cannot tell them apart."""
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time

import requests
from fastapi import HTTPException

from . import config, media, presenter

logger = logging.getLogger(__name__)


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
        avatar_id = avatar_id or config.DEFAULT_AVATAR_ID
        voice_id = voice_id or config.DEFAULT_VOICE_ID
        analysis = self._analyze_script_requirements(script, estimated_duration)
        logger.info(f"[HEYGEN] Submitting {analysis['complexity']} script (~{analysis['estimated_duration']}s): {script[:100]}...")

        options = self._get_generation_configs(analysis)[0]
        payload = {
            "video_inputs": [{
                "character": {"type": "avatar", "avatar_id": avatar_id, "avatar_style": options["avatar_style"]},
                "voice": {"type": "text", "input_text": script, "voice_id": voice_id,
                          "voice_settings": options.get("voice_settings", {})}
            }],
            "dimension": options["dimension"],
            "quality": options.get("quality", "medium")
        }
        with media.timed("heygen_submit"):
            response = requests.post(config.HEYGEN_API_URL, headers=self.headers, json=payload, timeout=60)
            response.raise_for_status()
        data = response.json().get("data", {})
        if "video_id" not in data:
            raise RuntimeError(f"HeyGen returned no video_id: {response.text[:200]}")
        logger.info(f"[HEYGEN] Video generation started (ID: {data['video_id']}) with {options['name']}")
        return {"video_id": data["video_id"]}

    def wait_and_download(self, handle: dict, output_path: str, max_wait_time: int = 600) -> str:
        """Poll until the render is done (default cap 10 min), then download it to output_path."""
        with media.timed("heygen_poll"):
            video_url = self._poll_for_completion(handle["video_id"], max_wait_time)
        if not video_url:
            raise RuntimeError(f"HeyGen render {handle['video_id']} failed or timed out")
        with media.timed("heygen_download"):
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
        status_url = f"{config.HEYGEN_STATUS_URL}?video_id={video_id}"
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
    """Offline text-to-speech into a WAV file: pyttsx3 (Windows and macOS voices), or the espeak-ng
    program on Linux, where pyttsx3 could finish without writing anything."""
    espeak = shutil.which("espeak-ng") if sys.platform.startswith("linux") else None
    if espeak:
        cmd = [espeak, "--stdin", "-w", wav_path, "-s", str(config.TTS_RATE)] + (["-v", config.TTS_VOICE] if config.TTS_VOICE else [])
    else:
        cmd = [sys.executable, "-c", _TTS_SCRIPT, config.TTS_VOICE, str(config.TTS_RATE), wav_path]
    subprocess.run(cmd, input=text, encoding="utf-8", check=True, capture_output=True, timeout=180)
    if not os.path.isfile(wav_path) or os.path.getsize(wav_path) < 1000:
        raise RuntimeError("Text-to-speech produced no audio (is a system voice installed?)")


class LocalVoiceAvatarGenerator:
    """Free stand-in for HeyGen: a text-to-speech voice-over on a still image (AVATAR_IMAGE), a drawn
    presenter (the default) or an audio waveform. Same submit()/wait_and_download() interface, so the
    composer cannot tell."""

    def submit(self, script: str, avatar_id: str = None, voice_id: str = None,
               estimated_duration: int = None) -> dict:
        return {"script": script}  # nothing to start remotely

    def wait_and_download(self, handle: dict, output_path: str, max_wait_time: int = 600) -> str:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        wav_path = output_path + ".wav"
        try:
            with media.timed("tts"):
                synthesize_speech(handle["script"], wav_path)
            with media.timed("narration_video"):
                with tempfile.TemporaryDirectory(dir=os.path.dirname(output_path) or ".") as work:
                    frames = self._presenter_frames(wav_path, work)
                    media.run_media(self._ffmpeg_cmd(wav_path, output_path, frames))
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)
        return output_path

    @staticmethod
    def _presenter_frames(wav_path: str, folder: str):
        """Draw the presenter's frames for this speech, or None when another picture is shown."""
        if (config.AVATAR_IMAGE and os.path.isfile(config.AVATAR_IMAGE)) or config.AVATAR_STYLE != "presenter":
            return None
        audio = os.path.join(folder, "speech.raw")
        media.run_media(["ffmpeg", "-y", "-i", wav_path, "-f", "s16le", "-ac", "1", "-ar", str(presenter.SAMPLE_RATE), audio])
        with open(audio, "rb") as f:
            return presenter.write_frames(presenter.mouth_levels(f.read()), folder)

    @staticmethod
    def _ffmpeg_cmd(wav_path: str, output_path: str, frames: str = None) -> list:
        encode = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                  "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-shortest", output_path]
        if frames:
            return (["ffmpeg", "-y", "-framerate", str(presenter.FPS), "-i", frames, "-i", wav_path,
                     "-map", "0:v", "-map", "1:a"] + encode)
        if config.AVATAR_IMAGE and os.path.isfile(config.AVATAR_IMAGE):
            return (["ffmpeg", "-y", "-loop", "1", "-framerate", "25", "-i", config.AVATAR_IMAGE, "-i", wav_path,
                     "-vf", "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
                     "-map", "0:v", "-map", "1:a", "-tune", "stillimage"] + encode)
        return (["ffmpeg", "-y", "-i", wav_path, "-filter_complex",
                 "[0:a]showwaves=s=640x360:mode=cline:rate=25:colors=0x4FC3F7,format=yuv420p[v]",
                 "-map", "[v]", "-map", "0:a"] + encode)


def make_avatar_generator():
    """The narrator-clip provider chosen by AVATAR_PROVIDER."""
    if config.AVATAR_PROVIDER == "heygen":
        if not config.HEYGEN_API_KEY:
            raise HTTPException(status_code=500, detail="HeyGen API key not configured (AVATAR_PROVIDER=heygen)")
        return HeyGenAvatarGenerator(config.HEYGEN_API_KEY)
    if config.AVATAR_PROVIDER == "local":
        return LocalVoiceAvatarGenerator()
    raise HTTPException(status_code=500, detail=f"Unknown AVATAR_PROVIDER {config.AVATAR_PROVIDER!r}: use 'local' or 'heygen'")
