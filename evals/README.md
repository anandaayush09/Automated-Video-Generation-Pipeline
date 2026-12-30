# Evaluation

Does the model pick the lines a person would pick, and do its introductions stick to the transcript?

## Data
12 short narrated videos from NASA's ScienceCasts series, listed with their source links in `clips.json`. 8 are for tuning (`dev`) and 4 are held back for a final check (`test`). The split was fixed before any output was seen.

NASA states that its media "generally are not subject to copyright in the United States" and asks to be credited ([media usage guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/), read 30 December 2026). Credit: NASA. Only the transcripts are kept here, not the videos. NASA does not endorse this project.

## Run
```bash
uv run python evals/run.py fetch        # about 124 MB into Data/eval
uv run python evals/run.py transcribe
uv run python evals/run.py sheet        # then mark up to 6 key lines per clip in evals/labels.csv
uv run python evals/run.py predict      # calls the model; safe to run again after a quota stop
uv run python evals/run.py score        # offline, from the saved replies
```

## What is compared
- **evenly spaced**: up to five lines at equal distances, with no model (the old fallback).
- **v1**: the first prompt and brief, which asked for remarks about the picture.
- **v2**: the current prompt, limited to the transcript.

The clean-up step runs once per clip, and the share of lines it returns is reported.

## Limits
- 12 clips, one person's marks, one kind of video (narrated, English, a single speaker). Treat small differences as noise.
- The wording checks look for phrases and for numbers that are not in the transcript. They miss invented claims in other words.
- The moments are chosen from raw speech-to-text output, not from cleaned-up lines.
