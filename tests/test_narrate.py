"""The narrator providers. Set RUN_TTS_SMOKE=1 to try the real system voice too."""
import os
import subprocess

import pytest
from fastapi import HTTPException

from video_narrator import config, media, narrate
from helpers import _fake_tts, needs_ffmpeg


def test_provider_factory_follows_avatar_provider(monkeypatch):
    monkeypatch.setattr(config, "AVATAR_PROVIDER", "local")
    assert isinstance(narrate.make_avatar_generator(), narrate.LocalVoiceAvatarGenerator)
    monkeypatch.setattr(config, "AVATAR_PROVIDER", "heygen")
    monkeypatch.setattr(config, "HEYGEN_API_KEY", None)
    with pytest.raises(HTTPException):  # heygen without a key must say so, not fail later
        narrate.make_avatar_generator()
    monkeypatch.setattr(config, "HEYGEN_API_KEY", "key")
    assert isinstance(narrate.make_avatar_generator(), narrate.HeyGenAvatarGenerator)
    monkeypatch.setattr(config, "AVATAR_PROVIDER", "nope")
    with pytest.raises(HTTPException):
        narrate.make_avatar_generator()


@needs_ffmpeg
def test_local_voice_provider_makes_a_640x360_video_with_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(narrate, "synthesize_speech", _fake_tts)
    monkeypatch.setattr(config, "AVATAR_IMAGE", "")
    gen = narrate.LocalVoiceAvatarGenerator()
    out = tmp_path / "narration.mp4"
    gen.wait_and_download(gen.submit("hello there"), str(out))
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height",
                            "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True).stdout
    assert "video,640,360" in probe and "audio" in probe
    assert 2.5 <= media.get_video_duration(str(out)) <= 4.5
    assert not (tmp_path / "narration.mp4.wav").exists()  # temp audio is cleaned up


@needs_ffmpeg
def test_local_voice_provider_with_a_still_image(tmp_path, monkeypatch):
    image = tmp_path / "face.png"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=300x300", "-frames:v", "1", str(image)],
                   check=True, capture_output=True)
    monkeypatch.setattr(narrate, "synthesize_speech", _fake_tts)
    monkeypatch.setattr(config, "AVATAR_IMAGE", str(image))
    gen = narrate.LocalVoiceAvatarGenerator()
    out = tmp_path / "narration.mp4"
    gen.wait_and_download(gen.submit("hello"), str(out))
    dims = media.probe_video(str(out))
    assert (dims["width"], dims["height"]) == (640, 360)
    assert 2.5 <= media.get_video_duration(str(out)) <= 4.5


@pytest.mark.skipif(os.getenv("RUN_TTS_SMOKE") != "1", reason="set RUN_TTS_SMOKE=1 to test the real system voice")
def test_real_system_voice_writes_a_wav(tmp_path):
    wav = tmp_path / "voice.wav"
    narrate.synthesize_speech("This is a short test of the narrator voice.", str(wav))
    assert wav.stat().st_size > 1000


@pytest.mark.parametrize("platform, program", [("linux", "/usr/bin/espeak-ng"), ("win32", None)])
def test_linux_speaks_with_espeak_and_others_with_pyttsx3(tmp_path, monkeypatch, platform, program):
    ran = []

    def fake_run(cmd, **kwargs):
        ran.append(cmd)
        (tmp_path / "out.wav").write_bytes(b"0" * 2000)

    monkeypatch.setattr(narrate.sys, "platform", platform)
    monkeypatch.setattr(narrate.shutil, "which", lambda name: program)
    monkeypatch.setattr(narrate.subprocess, "run", fake_run)
    narrate.synthesize_speech("hello", str(tmp_path / "out.wav"))
    assert ran[0][0] == (program or narrate.sys.executable)
