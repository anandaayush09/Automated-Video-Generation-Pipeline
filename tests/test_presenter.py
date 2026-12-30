"""The drawn presenter: the mouth follows the sound, and the clip is as long as the speech."""
import array
import math
import subprocess

import pytest
from PIL import ImageChops

from video_narrator import compose, config, media, narrate, presenter
from helpers import needs_ffmpeg

RATE = presenter.SAMPLE_RATE


def tone(seconds, loudness):
    return array.array("h", (int(loudness * math.sin(2 * math.pi * 220 * n / RATE))
                             for n in range(int(seconds * RATE)))).tobytes()


def test_the_mouth_is_shut_in_silence_and_opens_with_the_voice():
    levels = presenter.mouth_levels(tone(1, 0) + tone(1, 12000) + tone(1, 3000))
    assert len(levels) == 3 * presenter.FPS
    assert set(levels[:25]) == {0} and set(levels[25:50]) == {3} and set(levels[50:]) == {1}
    assert presenter.mouth_levels(b"") == []


def test_every_mouth_and_the_blink_look_different():
    frames = [presenter.draw_frame(mouth, True) for mouth in range(4)] + [presenter.draw_frame(0, False)]
    for n, first in enumerate(frames):
        assert first.size == (640, 360)
        for second in frames[n + 1:]:
            assert ImageChops.difference(first, second).getbbox()


def test_one_picture_per_frame_with_a_blink(tmp_path):
    pattern = presenter.write_frames([0] * presenter.BLINK_EVERY, str(tmp_path))
    assert len(list(tmp_path.glob("frame_*.png"))) == presenter.BLINK_EVERY
    assert open(pattern % 0, "rb").read() != open(pattern % (presenter.BLINK_EVERY - 1), "rb").read()


def _speech(seconds):
    def fake(text, wav_path):
        subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}", wav_path],
                       check=True, capture_output=True)
    return fake


@needs_ffmpeg
@pytest.mark.parametrize("style, drawn", [("presenter", True), ("waveform", False)])
def test_the_clip_is_as_long_as_the_speech(tmp_path, monkeypatch, style, drawn):
    monkeypatch.setattr(narrate, "synthesize_speech", _speech(4))
    monkeypatch.setattr(config, "AVATAR_IMAGE", "")
    monkeypatch.setattr(config, "AVATAR_STYLE", style)
    used = []
    monkeypatch.setattr(presenter, "write_frames", lambda *a, _real=presenter.write_frames: used.append(1) or _real(*a))

    out = tmp_path / "clip.mp4"
    narrate.LocalVoiceAvatarGenerator().wait_and_download({"script": "hello"}, str(out))

    assert bool(used) == drawn
    assert abs(media.get_video_duration(str(out)) - 4) < 0.3
    info = media.probe_video(str(out))
    assert (info["width"], info["height"]) == (640, 360)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clip.mp4"]  # frames and audio are removed


def test_a_cached_clip_is_not_reused_for_another_look(monkeypatch):
    seen = set()
    for style, image in (("presenter", ""), ("waveform", ""), ("presenter", "face.png")):
        monkeypatch.setattr(config, "AVATAR_STYLE", style)
        monkeypatch.setattr(config, "AVATAR_IMAGE", image)
        seen.add(compose.avatar_cache_path("hello"))
    assert len(seen) == 3
