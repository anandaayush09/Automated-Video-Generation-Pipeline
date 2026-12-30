"""Cutting and joining: sizes, caching, failures, trailing silence and frame rates."""
import subprocess

import pytest

from video_narrator import compose, config, media, narrate
from helpers import _FakeAvatar, _fake_tts, _make_clip, _segment, needs_ffmpeg


# ---------------------------------------------------------------- filter graph and cache key
def test_transition_filter_normalises_both_inputs():
    graph = compose.build_transition_filter(1280, 720, "30/1")
    assert graph.count("scale=1280:720") == 2 and graph.count("fps=30/1") == 2
    assert "concat=n=2:v=1:a=1" in graph and "aresample=44100" in graph


def test_avatar_cache_key_depends_on_script_avatar_and_voice():
    a = compose.avatar_cache_path("hello", "av1", "vo1")
    assert a == compose.avatar_cache_path("hello", "av1", "vo1")
    assert len({a, compose.avatar_cache_path("hello!", "av1", "vo1"),
                compose.avatar_cache_path("hello", "av2", "vo1"),
                compose.avatar_cache_path("hello", "av1", "vo2")}) == 4


def test_cache_key_differs_per_provider(monkeypatch):
    monkeypatch.setattr(config, "AVATAR_PROVIDER", "local")
    local = compose.avatar_cache_path("hello")
    monkeypatch.setattr(config, "AVATAR_PROVIDER", "heygen")
    assert local != compose.avatar_cache_path("hello")  # a HeyGen render must never be served for a local one


@needs_ffmpeg
@pytest.mark.parametrize("source_size", [(640, 360), (1280, 720)])
def test_composition_works_for_any_source_resolution(tmp_path, monkeypatch, source_size):
    """Regression: a 640x360 avatar used to break the join with a 720p source (concat needs equal sizes)."""
    source, avatar = tmp_path / "source.mp4", tmp_path / "avatar.mp4"
    _make_clip(source, *source_size, seconds=40)
    _make_clip(avatar, 640, 360, seconds=4, freq=880)
    monkeypatch.setattr(config, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = compose.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path)
    out = tmp_path / "out.mp4"

    composer.create_narrated_video(
        str(source), [_segment(5, 8, 0), _segment(25, 28, 1)], _FakeAvatar(str(avatar)), str(out))

    dims = media.probe_video(str(out))
    assert (dims["width"], dims["height"]) == source_size
    # two pairs of (4 s avatar + 10 s minimum clip); allow container/trim slack
    assert 24 <= media.get_video_duration(str(out)) <= 30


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

    monkeypatch.setattr(config, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = compose.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path)
    out = tmp_path / "out.mp4"
    composer.create_narrated_video(
        str(source), [_segment(5, 8, 0), _segment(25, 28, 1)], Flaky(str(avatar)), str(out))
    assert 10 <= media.get_video_duration(str(out)) <= 16  # one pair only
    assert [s['avatar_description'] for s in composer.rendered] == ["intro 1"]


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

    monkeypatch.setattr(config, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = compose.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path)
    for n in range(2):
        composer.create_narrated_video(
            str(source), [_segment(5, 8, 0)], Counting(str(avatar)), str(tmp_path / f"out{n}.mp4"))
    assert renders == ["intro 0"]  # second run reused the cached render


@needs_ffmpeg
def test_full_composition_with_the_local_provider_on_a_720p_source(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    _make_clip(source, 1280, 720, seconds=40)
    monkeypatch.setattr(narrate, "synthesize_speech", _fake_tts)
    monkeypatch.setattr(config, "AVATAR_IMAGE", "")
    monkeypatch.setattr(config, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = compose.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path)
    out = tmp_path / "out.mp4"
    composer.create_narrated_video(
        str(source), [_segment(5, 8, 0), _segment(25, 28, 1)], narrate.LocalVoiceAvatarGenerator(), str(out))
    dims = media.probe_video(str(out))
    assert (dims["width"], dims["height"]) == (1280, 720)
    assert 24 <= media.get_video_duration(str(out)) <= 32  # two (3 s narration + 10 s clip) pairs


@needs_ffmpeg
def test_a_failed_composition_leaves_no_files_behind(tmp_path, monkeypatch):
    source, avatar = tmp_path / "source.mp4", tmp_path / "avatar.mp4"
    _make_clip(source, 640, 360, seconds=20)
    _make_clip(avatar, 640, 360, seconds=4)
    monkeypatch.setattr(config, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))

    def broken(*args, **kwargs):
        raise RuntimeError("join failed")

    composer = compose.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path / "work")
    (tmp_path / "work").mkdir()
    monkeypatch.setattr(composer, "_compose_final_video", broken)
    with pytest.raises(RuntimeError):
        composer.create_narrated_video(str(source), [_segment(5, 8)], _FakeAvatar(str(avatar)),
                                       str(tmp_path / "out.mp4"))
    assert list((tmp_path / "work").iterdir()) == []


# ---------------------------------------------------------------- trimming and frame rate
def _narration(path, parts):
    """A clip whose sound is the given ('tone' | 'quiet', seconds) parts in order."""
    inputs, total = [], 0
    for kind, seconds in parts:
        source = f"sine=frequency=300:duration={seconds}" if kind == "tone" else f"anullsrc=r=44100:cl=mono:d={seconds}"
        inputs += ["-f", "lavfi", "-t", str(seconds), "-i", source]
        total += seconds
    joined = "".join(f"[{n}:a]" for n in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1[a]"
    subprocess.run(["ffmpeg", "-y", *inputs, "-f", "lavfi", "-t", str(total), "-i", "color=c=blue:s=320x240",
                    "-filter_complex", joined, "-map", f"{len(parts)}:v", "-map", "[a]", "-c:v", "libx264",
                    "-c:a", "aac", str(path)], check=True, capture_output=True)


@needs_ffmpeg
def test_a_pause_in_the_middle_of_the_narration_is_not_cut_off(tmp_path):
    clip = tmp_path / "pause.mp4"
    _narration(clip, [("tone", 3), ("quiet", 1), ("tone", 2)])
    compose.AvatarVideoComposer()._trim_avatar_audio_silence(str(clip))
    assert media.get_video_duration(str(clip)) > 5.5


@needs_ffmpeg
def test_silence_at_the_end_is_trimmed(tmp_path):
    clip = tmp_path / "tail.mp4"
    _narration(clip, [("tone", 3), ("quiet", 3)])
    compose.AvatarVideoComposer()._trim_avatar_audio_silence(str(clip))
    assert media.get_video_duration(str(clip)) < 4.5


@pytest.mark.parametrize("average, nominal, expected", [
    ("30/1", "30/1", "30/1"),
    ("2997/100", "1000/1", "2997/100"),  # variable frame rate: the nominal rate is not real
    ("0/0", "25/1", "25/1"),
    ("120/1", "120/1", "60"),
    ("0/0", "0/0", "25"),
])
def test_frame_rate(average, nominal, expected):
    assert media.pick_frame_rate(average, nominal) == expected


@needs_ffmpeg
def test_a_failed_join_is_retried_and_only_what_was_joined_is_counted(tmp_path, monkeypatch):
    source, avatar = tmp_path / "source.mp4", tmp_path / "avatar.mp4"
    _make_clip(source, 640, 360, seconds=60)
    _make_clip(avatar, 640, 360, seconds=3)
    monkeypatch.setattr(config, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = compose.AvatarVideoComposer()
    composer.temp_dir = str(tmp_path)
    real, seen = composer._make_transition, []

    def flaky(i, segment, dims):
        seen.append(i)
        if i == 1 or (i == 0 and seen.count(0) == 1):  # pair 0 fails once, pair 1 always
            return None
        return real(i, segment, dims)

    monkeypatch.setattr(composer, "_make_transition", flaky)
    composer.create_narrated_video(str(source), [_segment(5, 8, 0), _segment(40, 43, 1)],
                                   _FakeAvatar(str(avatar)), str(tmp_path / "out.mp4"))
    assert [s["avatar_description"] for s in composer.rendered] == ["intro 0"]
    assert seen.count(0) == 2 and seen.count(1) == 2
