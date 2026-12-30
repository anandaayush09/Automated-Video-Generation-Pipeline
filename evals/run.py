"""How good are the chosen moments and the introductions? Steps, in order:

  python evals/run.py fetch        download the clips listed in clips.json into Data/eval (not in Git)
  python evals/run.py transcribe   speech to text, saved in evals/transcripts
  python evals/run.py sheet        write evals/labels.csv; mark the key lines in its 'important' column
  python evals/run.py predict      ask the model (old and new prompt, 3 times per clip, and one
                                   clean-up per clip), save every reply
  python evals/run.py score        print the results table from the saved replies; no network

'predict' stops at the first quota error and carries on where it left off next time."""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import analyze  # noqa: E402
import llm  # noqa: E402
import transcripts  # noqa: E402

FOLDER = ROOT / "evals"
MEDIA = ROOT / "Data" / "eval"
REPEATS = 3
MAX_LABELS = 6
# What each version of the pipeline sent as the viewer's brief.
BRIEF_V1 = (
    "Identify the most important segments in the transcript and write narration that sounds like "
    "a friendly human presenter is guiding the viewer while watching the footage together.\n\n"
    "- Use casual, conversational language.\n"
    "- Refer directly to what's happening in the video at that moment.\n"
    "- Flow naturally into explanations without rigid structure.\n"
    "- Include small pauses, varied pacing, and occasional light commentary.\n"
    "- Make it feel spontaneous and reactive, not scripted."
)
BRIEF_V2 = "Pick the moments a first-time viewer should not miss."
_STRING, _INTEGER = {"type": "string"}, {"type": "integer"}
_FIELDS_V1 = {
    "segment_index": _INTEGER, "importance_score": _INTEGER, "avatar_script": _STRING, "estimated_duration": _INTEGER,
    "script_complexity": {"type": "string", "enum": ["simple", "moderate", "complex", "comprehensive"]},
    "content_depth": {"type": "string", "enum": ["surface", "moderate", "deep", "comprehensive"]},
    "topic_summary": _STRING, "why_important": _STRING, "educational_value": _STRING,
}
SCHEMA_V1 = {"type": "array", "items": {"type": "object", "properties": _FIELDS_V1, "required": list(_FIELDS_V1)}}

# Phrase checks, not judgments: they catch wording that claims to see the picture or to have lived something.
VISUAL = re.compile(r"\b(you can see|as you see|notice|look(ing)? (at|here)|on (the )?screen|right here|"
                    r"watch(ing)? (this|as|how)|what you'?re seeing|here we see|pictured)\b", re.IGNORECASE)
PERSONAL = re.compile(r"\b(I remember|I once|when I|my (own|first|friend|family)|I've (seen|had|been)|personally)\b",
                      re.IGNORECASE)


def clips() -> list:
    return json.loads((FOLDER / "clips.json").read_text(encoding="utf-8"))


def transcript(clip_id: str) -> list:
    return json.loads((FOLDER / "transcripts" / f"{clip_id}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- making the data
def fetch() -> None:
    import requests
    MEDIA.mkdir(parents=True, exist_ok=True)
    for clip in clips():
        path = MEDIA / f"{clip['id']}.mp4"
        if path.exists() and path.stat().st_size == clip["bytes"]:
            continue
        print(f"{clip['id']}: {clip['bytes'] / 1e6:.1f} MB")
        with requests.get(clip["url"], stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(path, "wb") as f:
                for piece in response.iter_content(1024 * 1024):
                    f.write(piece)


def transcribe() -> None:
    import main  # the same speech-to-text settings as the service
    (FOLDER / "transcripts").mkdir(parents=True, exist_ok=True)
    for clip in clips():
        out = FOLDER / "transcripts" / f"{clip['id']}.json"
        if out.exists():
            continue
        audio = MEDIA / f"{clip['id']}.wav"
        main.extract_audio_with_ffmpeg(str(MEDIA / f"{clip['id']}.mp4"), str(audio))
        lines = [{"start": round(s["start"], 2), "end": round(s["end"], 2), "text": s["text"].strip()}
                 for s in main.transcribe_audio(str(audio))]
        audio.unlink()
        out.write_text(json.dumps(lines, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{clip['id']}: {len(lines)} lines")


def sheet() -> None:
    path = FOLDER / "labels.csv"
    if path.exists():
        sys.exit("evals/labels.csv exists already; it is not overwritten.")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "line", "seconds", "important", "text"])
        for clip in clips():
            for n, line in enumerate(transcript(clip["id"])):
                text = line["text"]
                writer.writerow([clip["id"], n, f"{line['start']:.0f}", "",
                                 "'" + text if text.startswith(transcripts.FORMULA_STARTS) else text])
    print(f"Mark up to {MAX_LABELS} lines per clip with an x in the 'important' column of {path}")


def labels() -> dict:
    marked = {}
    if not (FOLDER / "labels.csv").exists():
        return marked  # the measures that need no marks can still be scored
    # A spreadsheet may save another encoding; the columns read here are plain ASCII.
    with open(FOLDER / "labels.csv", newline="", encoding="utf-8-sig", errors="replace") as f:
        for row in csv.DictReader(f):
            if row["important"].strip():
                marked.setdefault(row["clip"], set()).add(int(row["line"]))
    return marked


# ---------------------------------------------------------------- asking the model
def request(variant: str, lines: list) -> dict:
    """What the old (v1) or new (v2) version of the pipeline sends for one transcript."""
    if variant == "v2":
        return {"system": analyze.load_prompt("analyze_v2"), "schema": analyze.SCHEMA,
                "user": "Brief from the person making the video (use it only to choose segments):\n"
                        f"{BRIEF_V2}\n\n{analyze.transcript_block(lines)}"}
    numbered = "\n".join(f"Segment {i}: {s['text']} (Duration: {s['end'] - s['start']:.1f}s)" for i, s in enumerate(lines))
    prompt = analyze.load_prompt("analyze_v1").replace("{query}", BRIEF_V1).replace("{full_transcript}", numbered)
    return {"system": None, "schema": SCHEMA_V1, "user": prompt}


def predict(pause: float) -> None:
    folder = FOLDER / "replies" / re.sub(r"[^A-Za-z0-9._-]", "_", llm.model_name())
    folder.mkdir(parents=True, exist_ok=True)
    for repeat in range(1, REPEATS + 1):  # all clips once before any clip twice, so a quota stop is usable
        for clip in clips():
            for variant in ("v1", "v2"):
                out = folder / f"{clip['id']}__{variant}__{repeat}.json"
                if out.exists():
                    continue
                usage = llm.Usage()
                try:
                    reply = llm.generate("analyze", usage=usage, **request(variant, transcript(clip["id"])))
                except llm.QuotaExhausted:
                    sys.exit("Quota used up. Run 'predict' again later; saved replies are kept.")
                out.write_text(json.dumps({"clip": clip["id"], "variant": variant, "model": usage.model,
                                           "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                                           "seconds": usage.seconds, "reply": reply}, indent=1) + "\n",
                               encoding="utf-8", newline="\n")
                print(f"{out.name}: {usage.seconds:.0f} s")
                time.sleep(pause)
    for clip in clips():  # the clean-up step, once per clip
        out = folder / f"{clip['id']}.refine.json"
        if out.exists():
            continue
        usage = llm.Usage()
        try:
            cleaned, kept = analyze.refine([s["text"] for s in transcript(clip["id"])], usage=usage)
        except llm.QuotaExhausted:
            sys.exit("Quota used up. Run 'predict' again later; saved replies are kept.")
        out.write_text(json.dumps({"clip": clip["id"], "model": usage.model, "kept_original": kept,
                                   "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                                   "seconds": usage.seconds, "lines": cleaned}, indent=1) + "\n",
                       encoding="utf-8", newline="\n")
        print(f"{out.name}: {usage.seconds:.0f} s, {kept} lines kept as heard")
        time.sleep(pause)


# ---------------------------------------------------------------- scoring
def even_picks(lines: list) -> list:
    """The baseline: up to five evenly spaced lines, as the old fallback chose them."""
    return list(range(0, len(lines), max(1, len(lines) // 4)))[:5]


def shown(picked: list, lines: list, marked: set) -> int:
    """Marked lines whose middle falls inside a clip that would be cut for a pick."""
    windows = [analyze._clip_window({"start_time": lines[i]["start"], "end_time": lines[i]["end"]},
                                    analyze.MIN_CLIP_SECONDS) for i in picked]
    return sum(any(lo <= (lines[i]["start"] + lines[i]["end"]) / 2 <= hi for lo, hi in windows) for i in marked)


def pick_scores(picked: list, lines: list, marked: set) -> dict:
    hits = len(set(picked) & marked)
    return {"precision": hits / len(picked) if picked else 0.0, "recall": hits / len(marked),
            "recall_in_clips": shown(picked, lines, marked) / len(marked)}


def script_flags(script: str, spoken: str) -> dict:
    return {"visual": bool(VISUAL.search(script)), "personal": bool(PERSONAL.search(script)),
            "new_number": bool(set(re.findall(r"\d+", script)) - set(re.findall(r"\d+", spoken)))}


def mean(values: list):
    return sum(values) / len(values) if values else None


def score(model: str = None) -> dict:
    """{(split, variant): measures}. Variants: 'evenly spaced', 'v1', 'v2'."""
    model = model or sorted(p.name for p in (FOLDER / "replies").iterdir())[-1]
    marked, results = labels(), {}
    for clip in clips():
        lines, wanted = transcript(clip["id"]), marked.get(clip["id"])
        spoken = " ".join(s["text"] for s in lines)
        if wanted:
            entry = results.setdefault((clip["split"], "evenly spaced"), {})
            for name, value in pick_scores(even_picks(lines), lines, wanted).items():
                entry.setdefault(name, []).append(value)
        cleanup = FOLDER / "replies" / model / f"{clip['id']}.refine.json"
        if cleanup.exists():
            kept = json.loads(cleanup.read_text(encoding="utf-8"))["kept_original"]
            results.setdefault((clip["split"], "v2"), {}).setdefault("cleaned", []).append(1 - kept / len(lines))
        for path in sorted((FOLDER / "replies" / model).glob(f"{clip['id']}__*.json")):
            saved = json.loads(path.read_text(encoding="utf-8"))
            entry = results.setdefault((clip["split"], saved["variant"]), {})
            for name in ("seconds", "input_tokens", "output_tokens"):
                entry.setdefault(name, []).append(saved[name])
            try:
                picks = analyze.select_segments(analyze.parse_picks(saved["reply"], lines))
            except analyze.UnusableReply:
                entry.setdefault("usable", []).append(0)
                continue
            entry.setdefault("usable", []).append(1)
            for pick in picks:
                for name, flag in script_flags(pick["avatar_description"], spoken).items():
                    entry.setdefault(name, []).append(int(flag))
            if wanted:
                for name, value in pick_scores([p["segment_index"] for p in picks], lines, wanted).items():
                    entry.setdefault(name, []).append(value)
    return {key: {name: mean(values) for name, values in entry.items()} for key, entry in results.items()}


MEASURES = [("precision", "Picked lines that were marked"), ("recall", "Marked lines that were picked"),
            ("recall_in_clips", "Marked lines inside a cut clip"), ("usable", "Usable replies"),
            ("cleaned", "Transcript lines the clean-up returned"),
            ("visual", "Introductions with visual wording"), ("personal", "Introductions with a personal story"),
            ("new_number", "Introductions with a number not in the transcript"),
            ("seconds", "Seconds per call"), ("input_tokens", "Input tokens per call"),
            ("output_tokens", "Output tokens per call")]


def table(results: dict) -> str:
    out = []
    for split in ("dev", "test"):
        variants = [v for v in ("evenly spaced", "v1", "v2") if (split, v) in results]
        if not variants:
            continue
        out += [f"\n{split} clips", "| Measure | " + " | ".join(variants) + " |", "|---" * (len(variants) + 1) + "|"]
        for key, name in MEASURES:
            cells = []
            for v in variants:
                value = results[(split, v)].get(key)
                cells.append("-" if value is None else
                             f"{value:.0f}" if key in ("seconds", "input_tokens", "output_tokens") else f"{value:.0%}")
            out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["fetch", "transcribe", "sheet", "predict", "score"])
    parser.add_argument("--pause", type=float, default=10, help="seconds between model calls (predict)")
    parser.add_argument("--model", help="which saved replies to score")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.step == "predict":
        from dotenv import find_dotenv, load_dotenv
        load_dotenv(find_dotenv(usecwd=True))
        predict(args.pause)
    elif args.step == "score":
        print(table(score(args.model)))
    else:
        {"fetch": fetch, "transcribe": transcribe, "sheet": sheet}[args.step]()
