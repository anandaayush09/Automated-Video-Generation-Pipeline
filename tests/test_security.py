"""Who may call the API, what it accepts, and where transcripts go."""
import json
import os
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import main
import transcripts
from test_pipeline import _make_clip, needs_ffmpeg

OWN = "http://127.0.0.1:8000"
OTHER = "https://attacker.example"


def client(address="127.0.0.1"):
    return TestClient(main.app, base_url=OWN, client=(address, 50000))


@pytest.fixture(autouse=True)
def defaults(tmp_path, monkeypatch):
    """Every test starts from the shipped settings, with its own data folder."""
    for name, value in {"API_KEY": "", "ALLOWED_ORIGINS": [], "ALLOWED_HOSTS": [], "HOST": "127.0.0.1",
                        "TRANSCRIPT_STORE": "local", "SHARE_WITH_EMAIL": None, "DATA_DIR": str(tmp_path / "Data"),
                        "MAX_UPLOAD_MB": 500, "MAX_VIDEO_MINUTES": 60}.items():
        monkeypatch.setattr(main, name, value)


# ---------------------------------------------------------------- who may call
def test_another_website_is_refused_and_our_own_page_is_not():
    refused = client().get("/jobs/x", headers={"origin": OTHER})
    assert refused.status_code == 403 and "access-control-allow-origin" not in refused.headers
    assert client().get("/jobs/x", headers={"origin": OWN}).status_code == 404  # reached the endpoint


def test_a_listed_origin_is_let_through(monkeypatch):
    monkeypatch.setattr(main, "ALLOWED_ORIGINS", [OTHER])
    assert client().get("/jobs/x", headers={"origin": OTHER}).status_code == 404


def test_unknown_host_name_is_refused():
    """A website can point its own name at 127.0.0.1; the Host header then shows that name."""
    assert client().get("/jobs/x", headers={"host": "attacker.example:8000"}).status_code == 403
    for host in ("localhost:8000", "[::1]:8000"):
        assert client().get("/jobs/x", headers={"host": host}).status_code == 404


def test_other_machines_are_refused_without_a_key():
    assert client("192.168.1.20").get("/jobs/x").status_code == 403


def test_key_is_required_once_it_is_set(monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "k-123")
    remote = client("192.168.1.20")
    assert remote.get("/jobs/x").status_code == 401
    assert remote.get("/jobs/x", headers={"x-api-key": "wrong"}).status_code == 401
    assert remote.get("/jobs/x", headers={"x-api-key": "k-123"}).status_code == 404
    assert client().get("/jobs/x").status_code == 401  # this machine needs it too


def test_network_address_without_a_key_does_not_start(monkeypatch):
    monkeypatch.setattr(main, "HOST", "0.0.0.0")
    with pytest.raises(RuntimeError, match="API_KEY"):
        main.check_settings()
    monkeypatch.setattr(main, "API_KEY", "k-123")
    main.check_settings()


def test_sheets_need_an_address_to_share_with(monkeypatch):
    monkeypatch.setattr(main, "TRANSCRIPT_STORE", "sheets")
    with pytest.raises(RuntimeError, match="SHARE_WITH_EMAIL"):
        main.check_settings()


# ---------------------------------------------------------------- uploads
def _upload(path_or_bytes, name="clip.mp4"):
    return client().post("/process-video", files={"file": (name, path_or_bytes, "video/mp4")})


def _stored_uploads():
    folder = os.path.join(main.DATA_DIR, "Original_videos")
    return os.listdir(folder) if os.path.isdir(folder) else []


@pytest.mark.parametrize("megabytes", [1.5, 3])  # caught while copying, and by the declared length
def test_upload_over_the_limit_is_refused_and_leaves_nothing(monkeypatch, megabytes):
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 1)
    assert _upload(b"\0" * int(megabytes * 1024 * 1024)).status_code == 413
    assert _stored_uploads() == []


def test_a_file_that_is_not_a_video_is_refused_and_removed():
    response = _upload(b"\0" * 200_000)
    assert response.status_code == 400 and _stored_uploads() == []


@needs_ffmpeg
def test_a_video_over_the_length_limit_is_refused(tmp_path, monkeypatch):
    clip = tmp_path / "long.mp4"
    _make_clip(clip, 640, 360, seconds=10)
    monkeypatch.setattr(main, "MAX_VIDEO_MINUTES", 0.1)
    assert _upload(clip.read_bytes()).status_code == 413
    assert _stored_uploads() == []


# ---------------------------------------------------------------- where transcripts go
def _no_google():
    raise AssertionError("the default settings must not call Google")


@needs_ffmpeg
def test_default_run_keeps_the_transcript_on_this_computer(tmp_path, monkeypatch):
    clip = tmp_path / "talk.mp4"
    _make_clip(clip, 640, 360, seconds=10)
    monkeypatch.setattr(main, "google_services", _no_google)
    monkeypatch.setattr(main, "transcribe_audio", lambda path: [{"start": 1.0, "end": 4.0, "text": "hello there"}])
    monkeypatch.setattr(main, "refine_in_chunks", lambda header, lines: lines)

    response = _upload(clip.read_bytes(), name="..\\..\\my talk.mp4")
    assert response.status_code == 200, response.text
    body = response.json()
    assert os.path.isfile(body["transcript_path"]) and "spreadsheetId" not in body
    assert _stored_uploads()[0].startswith("my_talk_")  # no folders from the client's file name

    rows = client().get("/fetch-segments", params={"transcript_id": body["transcript_id"]}).json()["segments"]
    assert any(row["original"] == "hello there" for row in rows)


def test_a_sheet_is_shared_with_the_owner_only(monkeypatch):
    sheets, drive = MagicMock(), MagicMock()
    sheets.spreadsheets.return_value.create.return_value.execute.return_value = {"spreadsheetId": "sheet123"}
    assert transcripts.create_sheet(sheets, drive, "title", [["a"]], "owner@example.com") == "sheet123"
    shared = [call.kwargs["body"] for call in drive.permissions.return_value.create.call_args_list]
    assert shared == [{"type": "user", "role": "writer", "emailAddress": "owner@example.com"}]


def test_text_that_looks_like_a_formula_stays_text(tmp_path):
    rows = [transcripts.HEADER, [0, 1.0, 2.0, "", "", "=HYPERLINK(\"x\")", "- yes", 0, "", 1.0, "", "", "", "", ""]]
    path = transcripts.write_csv(str(tmp_path), "abc", rows)
    with open(path, encoding="utf-8-sig") as f:
        assert "'=HYPERLINK" in f.read()
    stored = transcripts.read_csv(str(tmp_path), "abc")[0]
    assert stored[5] == "=HYPERLINK(\"x\")" and stored[6] == "- yes"


# ---------------------------------------------------------------- requests
@pytest.mark.parametrize("body", [
    {"transcript_id": "../../etc/passwd"},
    {"transcript_id": "abc", "unexpected": 1},
    {"transcript_id": "abc", "query": "x" * 2001},
    {},
])
def test_bad_requests_are_rejected(body):
    assert client().post("/create-narrated-video", json=body).status_code == 422


def test_unknown_or_path_like_ids_are_not_found():
    for wanted in ("nope", "..\\..\\main", "../main"):
        assert client().get("/fetch-segments", params={"transcript_id": wanted}).status_code == 404


def test_the_video_comes_from_our_record_not_from_outside(tmp_path, monkeypatch):
    """A sheet title or a record with folders in it must not reach a file outside the upload folder."""
    folder = os.path.join(main.DATA_DIR, "transcripts")
    row = [0, 1.0, 4.0, "", "", "hello", "hello", 0, "", 3.0, "", "", "", "", ""]
    transcripts.write_csv(folder, "abc", [transcripts.HEADER, row])
    transcripts.save_record(folder, "abc", "local", "..\\..\\secret.mp4")
    with open(os.path.join(folder, "abc.json"), encoding="utf-8") as f:
        assert json.load(f)["video"] == "secret.mp4"

    monkeypatch.setattr(main.SegmentAnalyzer, "analyze_segments_for_avatar_commentary", lambda *a: [
        {"estimated_duration": 1, "script_complexity": "simple", "topic_summary": "t"}])
    with pytest.raises(main.HTTPException) as missing:
        main.run_create_video("abc", "q", "a", "v")
    assert missing.value.status_code == 404 and "secret" not in str(missing.value.detail)
