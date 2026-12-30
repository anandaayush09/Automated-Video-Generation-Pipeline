"""The job queue: it answers, never hangs and never loses a waiting job."""
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from video_narrator import api, config, jobs, media
from helpers import needs_ffmpeg


@pytest.fixture(autouse=True)
def fresh_jobs(monkeypatch):
    monkeypatch.setattr(jobs, "JOBS", {})
    for name, value in {"API_KEY": "", "ALLOWED_ORIGINS": [], "ALLOWED_HOSTS": []}.items():
        monkeypatch.setattr(config, name, value)


def client():
    return TestClient(api.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))


def _jobs(status, count, prefix):
    return {f"{prefix}{n}": {"job_id": f"{prefix}{n}", "status": status} for n in range(count)}


# ---------------------------------------------------------------- the job queue
def test_a_full_queue_says_so(monkeypatch):
    jobs.JOBS.update(_jobs("queued", config.MAX_PENDING_JOBS, "q"))
    response = client().post("/create-narrated-video", json={"transcript_id": "abc"})
    assert response.status_code == 429 and len(jobs.JOBS) == config.MAX_PENDING_JOBS


def test_only_finished_jobs_are_forgotten(monkeypatch):
    monkeypatch.setattr(jobs, "run_create_video", lambda *a, **k: {})
    jobs.JOBS.update({"waiting": {"job_id": "waiting", "status": "queued"}})
    jobs.JOBS.update(_jobs("done", jobs.MAX_JOBS_KEPT + 5, "old"))  # not hex, unlike a new id
    assert client().post("/create-narrated-video", json={"transcript_id": "abc"}).status_code == 202
    assert "waiting" in jobs.JOBS and "old0" not in jobs.JOBS
    assert len([j for j in jobs.JOBS.values() if j["job_id"].startswith("old")]) <= jobs.MAX_JOBS_KEPT


def test_a_step_that_hangs_fails_the_job_with_a_readable_reason(monkeypatch):
    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(["ffmpeg", "-i", "C:/some/private/path.mp4"], 900)

    monkeypatch.setattr(jobs, "run_create_video", hang)
    job_id = client().post("/create-narrated-video", json={"transcript_id": "abc"}).json()["job_id"]
    for _ in range(100):
        job = client().get(f"/jobs/{job_id}").json()
        if job["status"] == "failed":
            break
        time.sleep(0.05)
    assert job["status"] == "failed" and "longer than" in job["error"] and "path.mp4" not in job["error"]


@needs_ffmpeg
def test_an_ffmpeg_that_never_ends_is_stopped(monkeypatch):
    monkeypatch.setattr(config, "MEDIA_TIMEOUT_SECONDS", 2)
    started = time.time()
    with pytest.raises(subprocess.TimeoutExpired):
        media.run_media(["ffmpeg", "-re", "-f", "lavfi", "-i", "anullsrc", "-f", "null", "-"])
    assert time.time() - started < 20


# ---------------------------------------------------------------- job API
def test_create_returns_job_id_then_status_reaches_done(monkeypatch):
    monkeypatch.setattr(config, "HEYGEN_API_KEY", "test-key")
    monkeypatch.setattr(jobs, "run_create_video",
                        lambda sheet_id, query, avatar_id, voice_id, progress=None: (progress("composing"), {"final_video_path": "x.mp4"})[1])
    client = TestClient(api.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000))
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
