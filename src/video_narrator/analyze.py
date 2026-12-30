"""What is sent to the language model and what is accepted back.

It needs no web server, Whisper or ffmpeg, so an evaluation can import it on its own. Prompts are files
in prompts/. Transcript text is always marked as data, and every reply is checked before it is used."""
import json
import logging
import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import llm

logger = logging.getLogger(__name__)

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
REFINE_PROMPT = "refine_v1"
ANALYZE_PROMPT = "analyze_v2"
MIN_CLIP_SECONDS = 10.0  # shortest clip cut from the original (matches the composer)
MAX_SEGMENTS = 6
WORDS_PER_SECOND = 2.5  # about 150 words a minute, to estimate how long a script takes to say


class UnusableReply(Exception):
    """The model answered, but not with something that can be used."""


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")


def one_line(text) -> str:
    """Transcript text on one line, unable to close the tag that marks it as data."""
    return " ".join(re.sub(r"</?\s*transcript", "transcript", str(text), flags=re.IGNORECASE).split())


def tagged(lines: list) -> str:
    return "<transcript>\n" + "\n".join(lines) + "\n</transcript>"


# ---------------------------------------------------------------- clean-up
def refine(texts: list, usage: llm.Usage = None, chunk_size: int = 100) -> tuple:
    """Clean up each line of a transcript. Returns (lines, how many kept their original text because
    the reply had no line for them, or one much longer than what was said).

    Lines are matched by number, so a dropped, merged or reordered line cannot shift the others. Long
    transcripts go in chunks: a reply cut off halfway would lose the rest."""
    refined = list(texts)
    answered = set()
    system = load_prompt(REFINE_PROMPT)
    for start in range(0, len(texts), chunk_size):
        chunk = range(start, min(start + chunk_size, len(texts)))
        reply = llm.generate("refine", tagged([f"{i}| {one_line(texts[i])}" for i in chunk]),
                             system=system, usage=usage)
        for number, text in re.findall(r"^[ \t]*(\d+)[ \t]*\|[ \t]*(.*?)\s*$", reply, re.MULTILINE):
            i = int(number)
            if i in chunk and i not in answered and text and len(text) <= 1.5 * len(texts[i]) + 20:
                refined[i] = text
                answered.add(i)
    return refined, len(texts) - len(answered)


# ---------------------------------------------------------------- choosing segments
class Pick(BaseModel):
    """One chosen segment, as the model has to return it."""
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)
    segment_index: int = Field(ge=0)
    importance_score: int = Field(ge=1, le=10)
    avatar_script: str = Field(min_length=1, max_length=1500)  # also limits how long a narration can get
    topic_summary: str = Field("", max_length=300)


# Every field is listed under "required": without that a model may leave out the script.
SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "segment_index": {"type": "integer"},
            "importance_score": {"type": "integer"},
            "avatar_script": {"type": "string"},
            "topic_summary": {"type": "string"},
        },
        "required": ["segment_index", "importance_score", "avatar_script", "topic_summary"],
    },
}


def extract_json_array(text: str) -> str:
    """Keep only the outermost [...] of a reply (a model may add prose or ``` fences)."""
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    start, end = text.find("["), text.rfind("]")
    return text[start:end + 1] if start != -1 and end > start else text.strip()


def parse_picks(reply: str, segments: list) -> list:
    """The usable picks of a reply. Items that fail the checks are left out."""
    try:
        data = json.loads(extract_json_array(reply), strict=False)  # allows newlines inside strings
    except json.JSONDecodeError:
        raise UnusableReply("it is not valid JSON")
    if not isinstance(data, list):
        raise UnusableReply("it is not a JSON array")

    picks, seen = [], set()
    for item in data:
        try:
            pick = Pick.model_validate(item)
        except ValidationError:
            continue
        if pick.segment_index >= len(segments) or pick.segment_index in seen:
            continue
        seen.add(pick.segment_index)
        segment = segments[pick.segment_index]
        picks.append({
            "segment_index": pick.segment_index,
            "importance_score": pick.importance_score,
            "avatar_description": pick.avatar_script,
            "topic_summary": pick.topic_summary,
            "estimated_duration": max(1, round(len(pick.avatar_script.split()) / WORDS_PER_SECOND)),
            "start_time": segment["start"],
            "end_time": segment["end"],
            "original_text": segment["text"],
        })
    if not picks:
        raise UnusableReply("no item has a valid segment number, a score from 1 to 10 and a script")
    return picks


def transcript_block(segments: list) -> str:
    return tagged([f"{i}| {one_line(seg['text'])} ({seg['end'] - seg['start']:.1f} s)" for i, seg in enumerate(segments)])


def pick_segments(segments: list, query: str, usage: llm.Usage = None) -> list:
    """Ask the model which segments to introduce. One more try after an unusable reply, then give up:
    a made-up stand-in would be passed off as analysis."""
    system = load_prompt(ANALYZE_PROMPT)
    user = (f"Brief from the person making the video (use it only to choose segments):\n{query}\n\n"
            f"{transcript_block(segments)}")
    reason = ""
    for attempt in (1, 2):
        again = f"\n\nYour last reply could not be used: {reason}. Send the JSON array only." if reason else ""
        reply = llm.generate("analyze", user + again, system=system, schema=SCHEMA, usage=usage)
        try:
            return select_segments(parse_picks(reply, segments))
        except UnusableReply as e:
            reason = str(e)
            logger.warning(f"[ANALYZER] Attempt {attempt}: unusable reply, {reason}")
    raise UnusableReply(f"The model's reply could not be used: {reason}.")


def _clip_window(item: dict, min_clip: float) -> tuple:
    """Time range the composer will actually cut: short segments are padded evenly to min_clip."""
    start, end = item['start_time'], item['end_time']
    if end - start < min_clip:
        pad = (min_clip - (end - start)) / 2
        start, end = max(0.0, start - pad), end + pad
    return start, end


def select_segments(items: list, limit: int = MAX_SEGMENTS, min_clip: float = MIN_CLIP_SECONDS) -> list:
    """Top `limit` segments by importance whose clips do not overlap, returned in timeline order
    (the final video should follow the story of the original, not the importance ranking)."""
    chosen, windows = [], []
    for item in sorted(items, key=lambda x: -x['importance_score']):
        lo, hi = _clip_window(item, min_clip)
        if any(lo < w_hi and w_lo < hi for w_lo, w_hi in windows):
            continue
        chosen.append(item)
        windows.append((lo, hi))
        if len(chosen) == limit:
            break
    return sorted(chosen, key=lambda x: x['start_time'])
