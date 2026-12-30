"""Small stand-ins and sample files shared by the tests."""
import shutil
import subprocess

import pytest

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                  reason="ffmpeg/ffprobe not installed")


# ---------------------------------------------------------------- composition (needs ffmpeg)
def _make_clip(path, width, height, seconds, fps=25, freq=440):
    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate={fps}",
        "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100", "-t", str(seconds),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True, capture_output=True)


class _FakeAvatar:
    """Copies a stored clip instead of calling HeyGen."""

    def __init__(self, clip):
        self.clip = clip

    def submit(self, script, avatar_id=None, voice_id=None, estimated_duration=None):
        return {"script": script}

    def wait_and_download(self, handle, output_path):
        shutil.copyfile(self.clip, output_path)
        return output_path


def _segment(start, end, i=0):
    return {"segment_index": i, "importance_score": 5, "avatar_description": f"intro {i}",
            "estimated_duration": 5, "script_complexity": "simple", "start_time": start, "end_time": end}


# ---------------------------------------------------------------- avatar providers
def _fake_tts(text, wav_path):
    """Stands in for the system voice: 3 s of tone, so tests need no speech engine."""
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=3", "-ar", "22050", wav_path],
                   check=True, capture_output=True)
