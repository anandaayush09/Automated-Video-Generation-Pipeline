"""Tests for the parts of main.py that can go wrong silently. Run from the GenAI folder: pytest -q

They need ffmpeg/ffprobe on PATH for the composition tests (skipped otherwise), but no API keys,
no network and no Google credentials: main.py creates its Google clients lazily.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import pytest
from fastapi import HTTPException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                  reason="ffmpeg/ffprobe not installed")


# ---------------------------------------------------------------- JSON sanitizer
@pytest.mark.parametrize("reply", [
    '```json\n[{"a": 1}]\n```',
    '```\n[{"a": 1}]\n```',  # the old sanitizer returned "" for a plain fence
    'Sure! Here you go:\n[{"a": 1}]\nHope that helps',
    '[{"a": 1}]',
    '[{“a”: 1}]',  # smart quotes
])
def test_sanitizer_extracts_the_json_array(reply):
    cleaned = main.SegmentAnalyzer()._sanitize_gemini_json(reply)
    assert json.loads(cleaned) == [{"a": 1}]


# ---------------------------------------------------------------- Gemini structured output
def test_segment_schema_is_accepted_by_the_gemini_sdk_and_requires_every_field():
    """Regressions: (1) a typing.TypedDict schema was rejected by the SDK on Python < 3.12; (2) without
    "required", Gemini returned items missing the narration script, so every run used the fallback.
    Uses the SDK's own converter, so no network is needed."""
    from google.generativeai.types import generation_types
    cfg = generation_types.to_generation_config_dict(
        {"response_mime_type": "application/json", "response_schema": main.SEGMENT_SCHEMA})
    assert cfg["response_schema"] is not None
    assert set(main.SEGMENT_SCHEMA["items"]["required"]) == set(main.SEGMENT_KEYS)
    assert {"avatar_script", "importance_score", "segment_index"} <= set(main.SEGMENT_KEYS)


# ---------------------------------------------------------------- segment selection
def _item(start, end, score):
    return {"start_time": start, "end_time": end, "importance_score": score}


def test_select_segments_returns_timeline_order():
    items = [_item(100, 105, 9), _item(10, 15, 5), _item(50, 55, 7)]
    chosen = main.select_segments(items, limit=3)
    assert [c["start_time"] for c in chosen] == [10, 50, 100]  # not importance order


def test_select_segments_keeps_top_by_importance_when_over_limit():
    items = [_item(i * 60, i * 60 + 5, score) for i, score in enumerate([3, 9, 1, 8, 2, 7, 6, 5])]
    chosen = main.select_segments(items, limit=3)
    assert sorted(c["importance_score"] for c in chosen) == [7, 8, 9]


def test_select_segments_drops_overlapping_clips():
    # Both segments are padded to 10 s clips by the composer, so 10-13 and 14-17 would overlap.
    items = [_item(10, 13, 9), _item(14, 17, 8), _item(60, 63, 5)]
    chosen = main.select_segments(items, limit=6)
    assert [c["importance_score"] for c in chosen] == [9, 5]


# ---------------------------------------------------------------- transcript refinement
def test_refine_in_chunks_calls_gemini_per_chunk_and_keeps_order(monkeypatch):
    calls = []

    def fake_call(prompt):
        calls.append(prompt)
        return "\n".join(line for line in prompt.splitlines() if line.startswith("L"))

    monkeypatch.setattr(main, "call_gemini", fake_call)
    lines = [f"L{i} text" for i in range(7)]
    out = main.refine_in_chunks("HEADER\n", lines, chunk_size=3)
    assert out == lines
    assert len(calls) == 3 and all(c.startswith("HEADER") for c in calls)


# ---------------------------------------------------------------- filter graph and cache key
def test_transition_filter_normalises_both_inputs():
    graph = main.build_transition_filter(1280, 720, "30/1")
    assert graph.count("scale=1280:720") == 2 and graph.count("fps=30/1") == 2
    assert "concat=n=2:v=1:a=1" in graph and "aresample=44100" in graph


def test_avatar_cache_key_depends_on_script_avatar_and_voice():
    a = main.avatar_cache_path("hello", "av1", "vo1")
    assert a == main.avatar_cache_path("hello", "av1", "vo1")
    assert len({a, main.avatar_cache_path("hello!", "av1", "vo1"),
                main.avatar_cache_path("hello", "av2", "vo1"),
                main.avatar_cache_path("hello", "av1", "vo2")}) == 4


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


@needs_ffmpeg
@pytest.mark.parametrize("source_size", [(640, 360), (1280, 720)])
def test_composition_works_for_any_source_resolution(tmp_path, monkeypatch, source_size):
    """Regression: a 640x360 avatar used to break the join with a 720p source (concat needs equal sizes)."""
    source, avatar = tmp_path / "source.mp4", tmp_path / "avatar.mp4"
    _make_clip(source, *source_size, seconds=40)
    _make_clip(avatar, 640, 360, seconds=4, freq=880)
    monkeypatch.setattr(main, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = main.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path)
    out = tmp_path / "out.mp4"

    composer.create_narrated_video(
        str(source), [_segment(5, 8, 0), _segment(25, 28, 1)], _FakeAvatar(str(avatar)), str(out))

    dims = main.probe_video(str(out))
    assert (dims["width"], dims["height"]) == source_size
    # two pairs of (4 s avatar + 10 s minimum clip); allow container/trim slack
    assert 24 <= main.get_video_duration(str(out)) <= 30


@needs_ffmpeg
def test_failed_avatar_render_skips_that_segment_only(tmp_path, monkeypatch):
    source, avatar = tmp_path / "source.mp4", tmp_path / "avatar.mp4"
    _make_clip(source, 640, 360, seconds=40)
    _make_clip(avatar, 640, 360, seconds=4)

    class Flaky(_FakeAvatar):
        def submit(self, script, **kwargs):
            if script == "intro 0":
                raise RuntimeError("HeyGen is down")
            return super().submit(script, **kwargs)

    monkeypatch.setattr(main, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = main.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path)
    out = tmp_path / "out.mp4"
    composer.create_narrated_video(
        str(source), [_segment(5, 8, 0), _segment(25, 28, 1)], Flaky(str(avatar)), str(out))
    assert 10 <= main.get_video_duration(str(out)) <= 16  # one pair only


@needs_ffmpeg
def test_avatar_cache_prevents_a_second_render(tmp_path, monkeypatch):
    source, avatar = tmp_path / "source.mp4", tmp_path / "avatar.mp4"
    _make_clip(source, 640, 360, seconds=40)
    _make_clip(avatar, 640, 360, seconds=4)
    renders = []

    class Counting(_FakeAvatar):
        def submit(self, script, **kwargs):
            renders.append(script)
            return super().submit(script, **kwargs)

    monkeypatch.setattr(main, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = main.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path)
    for n in range(2):
        composer.create_narrated_video(
            str(source), [_segment(5, 8, 0)], Counting(str(avatar)), str(tmp_path / f"out{n}.mp4"))
    assert renders == ["intro 0"]  # second run reused the cached render


# ---------------------------------------------------------------- job API
def test_create_returns_job_id_then_status_reaches_done(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(main, "HEYGEN_API_KEY", "test-key")
    monkeypatch.setattr(main, "run_create_video",
                        lambda sheet_id, query, avatar_id, voice_id, progress=None: (progress("composing"), {"final_video_path": "x.mp4"})[1])
    client = TestClient(main.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
    resp = client.post("/create-narrated-video", json={"sheetId": "abc"})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    for _ in range(50):
        job = client.get(f"/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["status"] == "done" and job["result"]["final_video_path"] == "x.mp4"
    assert client.get("/jobs/does-not-exist").status_code == 404


# ---------------------------------------------------------------- avatar providers
def _fake_tts(text, wav_path):
    """Stands in for the system voice: 3 s of tone, so tests need no speech engine."""
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=3", "-ar", "22050", wav_path],
                   check=True, capture_output=True)


def test_provider_factory_follows_avatar_provider(monkeypatch):
    monkeypatch.setattr(main, "AVATAR_PROVIDER", "local")
    assert isinstance(main.make_avatar_generator(), main.LocalVoiceAvatarGenerator)
    monkeypatch.setattr(main, "AVATAR_PROVIDER", "heygen")
    monkeypatch.setattr(main, "HEYGEN_API_KEY", None)
    with pytest.raises(HTTPException):  # heygen without a key must say so, not fail later
        main.make_avatar_generator()
    monkeypatch.setattr(main, "HEYGEN_API_KEY", "key")
    assert isinstance(main.make_avatar_generator(), main.HeyGenAvatarGenerator)
    monkeypatch.setattr(main, "AVATAR_PROVIDER", "nope")
    with pytest.raises(HTTPException):
        main.make_avatar_generator()


def test_cache_key_differs_per_provider(monkeypatch):
    monkeypatch.setattr(main, "AVATAR_PROVIDER", "local")
    local = main.avatar_cache_path("hello")
    monkeypatch.setattr(main, "AVATAR_PROVIDER", "heygen")
    assert local != main.avatar_cache_path("hello")  # a HeyGen render must never be served for a local one


@needs_ffmpeg
def test_local_voice_provider_makes_a_640x360_video_with_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "synthesize_speech", _fake_tts)
    monkeypatch.setattr(main, "AVATAR_IMAGE", "")
    gen = main.LocalVoiceAvatarGenerator()
    out = tmp_path / "narration.mp4"
    gen.wait_and_download(gen.submit("hello there"), str(out))
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height",
                            "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True).stdout
    assert "video,640,360" in probe and "audio" in probe
    assert 2.5 <= main.get_video_duration(str(out)) <= 4.5
    assert not (tmp_path / "narration.mp4.wav").exists()  # temp audio is cleaned up


@needs_ffmpeg
def test_local_voice_provider_with_a_still_image(tmp_path, monkeypatch):
    image = tmp_path / "face.png"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=blue:s=300x300", "-frames:v", "1", str(image)],
                   check=True, capture_output=True)
    monkeypatch.setattr(main, "synthesize_speech", _fake_tts)
    monkeypatch.setattr(main, "AVATAR_IMAGE", str(image))
    gen = main.LocalVoiceAvatarGenerator()
    out = tmp_path / "narration.mp4"
    gen.wait_and_download(gen.submit("hello"), str(out))
    dims = main.probe_video(str(out))
    assert (dims["width"], dims["height"]) == (640, 360)
    assert 2.5 <= main.get_video_duration(str(out)) <= 4.5


@needs_ffmpeg
def test_full_composition_with_the_local_provider_on_a_720p_source(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    _make_clip(source, 1280, 720, seconds=40)
    monkeypatch.setattr(main, "synthesize_speech", _fake_tts)
    monkeypatch.setattr(main, "AVATAR_IMAGE", "")
    monkeypatch.setattr(main, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = main.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path)
    out = tmp_path / "out.mp4"
    composer.create_narrated_video(
        str(source), [_segment(5, 8, 0), _segment(25, 28, 1)], main.LocalVoiceAvatarGenerator(), str(out))
    dims = main.probe_video(str(out))
    assert (dims["width"], dims["height"]) == (1280, 720)
    assert 24 <= main.get_video_duration(str(out)) <= 32  # two (3 s narration + 10 s clip) pairs


@pytest.mark.skipif(os.getenv("RUN_TTS_SMOKE") != "1", reason="set RUN_TTS_SMOKE=1 to test the real system voice")
def test_real_system_voice_writes_a_wav(tmp_path):
    wav = tmp_path / "voice.wav"
    main.synthesize_speech("This is a short test of the narrator voice.", str(wav))
    assert wav.stat().st_size > 1000


@needs_ffmpeg
def test_whisper_can_read_audio_with_the_locked_libraries(tmp_path):
    """The speech model is not run in tests, so a library that could not decode audio went unnoticed."""
    from faster_whisper.audio import decode_audio
    wav = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=duration=2", "-ar", "16000", "-ac", "1", str(wav)],
                   check=True, capture_output=True)
    assert len(decode_audio(str(wav))) == 32000
