"""The evaluation's own arithmetic, on made-up data with the stand-in model. No network."""
import json

import pytest

from evals import run

LINES = [{"start": n * 30.0, "end": n * 30.0 + 6, "text": f"point {n} with {'more words ' * n}"} for n in range(8)]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "FOLDER", tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    (tmp_path / "transcripts").mkdir()
    (tmp_path / "transcripts" / "a.json").write_text(json.dumps(LINES), encoding="utf-8")
    (tmp_path / "clips.json").write_text(json.dumps([{"id": "a", "split": "dev"}]), encoding="utf-8")
    return tmp_path


def test_the_baseline_is_evenly_spaced():
    assert run.even_picks(LINES) == [0, 2, 4, 6]
    assert run.even_picks(LINES[:3]) == [0, 1, 2]


def test_precision_recall_and_lines_that_end_up_in_a_clip():
    scores = run.pick_scores([0, 2], LINES, {2, 5})
    assert scores == {"precision": 0.5, "recall": 0.5, "recall_in_clips": 0.5}


def test_phrase_checks():
    flags = run.script_flags("Notice the 42 rockets. I remember my first one.", "there are 7 rockets")
    assert flags == {"visual": True, "personal": True, "new_number": True}
    assert run.script_flags("We hear about 7 rockets next.", "there are 7 rockets") == {
        "visual": False, "personal": False, "new_number": False}


def test_sheet_then_predict_then_score(folder, capsys):
    run.sheet()
    with pytest.raises(SystemExit):
        run.sheet()  # marks already made are never overwritten
    sheet = folder / "labels.csv"
    rows = sheet.read_text(encoding="utf-8-sig").splitlines()
    rows = [r.replace(",,", ",x,", 1) if r.split(",")[1] in ("6", "7") else r for r in rows]
    sheet.write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
    assert run.labels() == {"a": {6, 7}}

    run.predict(pause=0)
    saved = sorted(p.name for p in (folder / "replies" / "mock").iterdir())
    assert len(saved) == 2 * run.REPEATS + 1 and "a.refine.json" in saved  # one clean-up per clip
    capsys.readouterr()
    run.predict(pause=0)  # everything is saved, so nothing is asked again
    assert capsys.readouterr().out == ""

    results = run.score("mock")
    assert results[("dev", "evenly spaced")]["recall"] == 0.5  # line 6 of the two marked ones
    assert results[("dev", "v2")]["usable"] == 1 and results[("dev", "v2")]["recall"] == 1.0  # most words last
    assert results[("dev", "v2")]["cleaned"] == 1  # the stand-in returns every line
    assert "| Usable replies |" in run.table(results)

    sheet.unlink()  # before anything is marked, the other measures are still reported
    assert "precision" not in run.score("mock")[("dev", "v2")]
    assert run.score("mock")[("dev", "v2")]["usable"] == 1


def test_the_two_variants_send_what_each_version_sent():
    old, new = run.request("v1", LINES), run.request("v2", LINES)
    assert old["system"] is None and "Segment 0: point 0" in old["user"] and "what you see on screen" in old["user"]
    assert "{" not in old["user"].split("Transcript:")[0].replace("{query}", "")
    assert "only have the transcript" in new["system"] and new["user"].endswith("</transcript>")
