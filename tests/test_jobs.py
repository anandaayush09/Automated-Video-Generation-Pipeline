"""Jobs that must not hang or vanish, and two ffmpeg details that could spoil a video."""
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

import main
from test_pipeline import _FakeAvatar, _make_clip, _segment, needs_ffmpeg


@pytest.fixture(autouse=True)
def fresh_jobs(monkeypatch):
    monkeypatch.setattr(main, "JOBS", {})
    for name, value in {"API_KEY": "", "ALLOWED_ORIGINS": [], "ALLOWED_HOSTS": []}.items():
        monkeypatch.setattr(main, name, value)


def client():
    return TestClient(main.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))


def _jobs(status, count, prefix):
    return {f"{prefix}{n}": {"job_id": f"{prefix}{n}", "status": status} for n in range(count)}


# ---------------------------------------------------------------- the job queue
def test_a_full_queue_says_so(monkeypatch):
    main.JOBS.update(_jobs("queued", main.MAX_PENDING_JOBS, "q"))
    response = client().post("/create-narrated-video", json={"transcript_id": "abc"})
    assert response.status_code == 429 and len(main.JOBS) == main.MAX_PENDING_JOBS


def test_only_finished_jobs_are_forgotten(monkeypatch):
    monkeypatch.setattr(main, "run_create_video", lambda *a, **k: {})
    main.JOBS.update({"waiting": {"job_id": "waiting", "status": "queued"}})
    main.JOBS.update(_jobs("done", main.MAX_JOBS_KEPT + 5, "d"))
    assert client().post("/create-narrated-video", json={"transcript_id": "abc"}).status_code == 202
    assert "waiting" in main.JOBS and "d0" not in main.JOBS
    assert len([j for j in main.JOBS.values() if j["job_id"].startswith("d")]) <= main.MAX_JOBS_KEPT


def test_a_step_that_hangs_fails_the_job_with_a_readable_reason(monkeypatch):
    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(["ffmpeg", "-i", "C:/some/private/path.mp4"], 900)

    monkeypatch.setattr(main, "run_create_video", hang)
    job_id = client().post("/create-narrated-video", json={"transcript_id": "abc"}).json()["job_id"]
    for _ in range(100):
        job = client().get(f"/jobs/{job_id}").json()
        if job["status"] == "failed":
            break
        time.sleep(0.05)
    assert job["status"] == "failed" and "longer than" in job["error"] and "path.mp4" not in job["error"]


@needs_ffmpeg
def test_an_ffmpeg_that_never_ends_is_stopped(monkeypatch):
    monkeypatch.setattr(main, "MEDIA_TIMEOUT_SECONDS", 2)
    started = time.time()
    with pytest.raises(subprocess.TimeoutExpired):
        main.run_media(["ffmpeg", "-re", "-f", "lavfi", "-i", "anullsrc", "-f", "null", "-"])
    assert time.time() - started < 20


@needs_ffmpeg
def test_a_failed_composition_leaves_no_files_behind(tmp_path, monkeypatch):
    source, avatar = tmp_path / "source.mp4", tmp_path / "avatar.mp4"
    _make_clip(source, 640, 360, seconds=20)
    _make_clip(avatar, 640, 360, seconds=4)
    monkeypatch.setattr(main, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))

    def broken(*args, **kwargs):
        raise RuntimeError("join failed")

    composer = main.AvatarVideoComposer()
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
    main.AvatarVideoComposer()._trim_avatar_audio_silence(str(clip))
    assert main.get_video_duration(str(clip)) > 5.5


@needs_ffmpeg
def test_silence_at_the_end_is_trimmed(tmp_path):
    clip = tmp_path / "tail.mp4"
    _narration(clip, [("tone", 3), ("quiet", 3)])
    main.AvatarVideoComposer()._trim_avatar_audio_silence(str(clip))
    assert main.get_video_duration(str(clip)) < 4.5


@pytest.mark.parametrize("average, nominal, expected", [
    ("30/1", "30/1", "30/1"),
    ("2997/100", "1000/1", "2997/100"),  # variable frame rate: the nominal rate is not real
    ("0/0", "25/1", "25/1"),
    ("120/1", "120/1", "60"),
    ("0/0", "0/0", "25"),
])
def test_frame_rate(average, nominal, expected):
    assert main.pick_frame_rate(average, nominal) == expected


@needs_ffmpeg
def test_a_failed_join_is_retried_and_only_what_was_joined_is_counted(tmp_path, monkeypatch):
    source, avatar = tmp_path / "source.mp4", tmp_path / "avatar.mp4"
    _make_clip(source, 640, 360, seconds=60)
    _make_clip(avatar, 640, 360, seconds=3)
    monkeypatch.setattr(main, "AVATAR_CACHE_DIR", str(tmp_path / "cache"))
    composer = main.AvatarVideoComposer()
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
