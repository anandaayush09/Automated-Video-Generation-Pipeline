# Video narration

A FastAPI service that cuts out the key moments of a video (up to six) and puts a short spoken introduction before each one.

**Pipeline:** upload -> ffmpeg audio -> faster-whisper transcript -> Gemini clean-up -> a transcript file you can edit -> Gemini picks key segments and writes a short introduction for each -> a narrator clip per segment (your computer's voice by default) -> ffmpeg joins each introduction to its original clip.

How the parts fit together: [docs/architecture.md](docs/architecture.md).

## Setup
Prereqs: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 if needed), [ffmpeg](https://ffmpeg.org/) (with `ffprobe`) on your PATH, and a Gemini API key. A Google service-account key is needed only with `TRANSCRIPT_STORE=sheets`, and a HeyGen key only with `AVATAR_PROVIDER=heygen`.

```bash
uv sync                         # creates .venv from uv.lock
cp .env.example .env            # then fill in the Gemini key
```

To try it without any key: `uv run python scripts/demo.py`. It speaks a sample video with your system voice, runs the whole pipeline with a stand-in for the language model and writes to `Data/demo/`. The first run downloads the Whisper model.

## Run
```bash
uv run narrator-server            # API on http://127.0.0.1:8000 (interactive docs at /docs)
uv run narrator my_video.mp4      # in a second terminal
```
The client uploads the video, then stops so you can edit the transcript (`--yes` skips that). Output lands in `Data/Final_videos/` (git-ignored).

## What the language model may do
- It sees only the transcript, never the picture. The prompt ([prompts/analyze_v2.txt](prompts/analyze_v2.txt)) asks for introductions that use only what the transcript says. A prompt cannot guarantee that, so read the output before you share it.
- Every reply is checked. An unusable one is asked for once more; after that the job fails with the reason.
- Cleaned-up lines are matched by number. A line the model drops or blows up keeps its original text, and the upload reply says how many did.
- Transcript text is sent as data, apart from the instructions. This lowers the risk that words spoken in a video steer the model, but does not remove it.
- Each call logs its tokens and time, and a request above `MAX_REQUEST_TOKENS` is not sent.

## Evaluation
12 narrated NASA videos, split into 8 for tuning and 4 held back, to compare the current prompt, the first prompt and evenly spaced picks. See [evals/README.md](evals/README.md). There are no results yet: the key lines still have to be marked by hand.

## Privacy and access
- Videos and transcripts stay in `Data/` on your computer. With `TRANSCRIPT_STORE=sheets`, each sheet is shared with `SHARE_WITH_EMAIL` only.
- The transcript text is sent to Gemini (nothing is sent with `LLM_PROVIDER=mock`). On the free tier Google may use it to improve its products ([pricing page](https://ai.google.dev/gemini-api/docs/pricing), read 29 December 2026), so do not use it for private recordings.
- The server listens on `127.0.0.1`, refuses requests made by other websites, and will not start on a network address unless `API_KEY` is set. With a key set, send it as the `X-API-Key` header.
- Uploads are limited by `MAX_UPLOAD_MB` (500) and `MAX_VIDEO_MINUTES` (60).
- One job runs at a time. At most `MAX_PENDING_JOBS` (5) can be waiting or running; more get HTTP 429. One ffmpeg run is stopped after `MEDIA_TIMEOUT_SECONDS` (900).

## Endpoints
| Method | Path | What it does |
|---|---|---|
| POST | `/process-video` | Multipart `file`. Transcribes, cleans up and stores the transcript; returns `transcript_id` and where it is. |
| GET | `/fetch-segments?transcript_id=` | Returns the transcript rows. |
| POST | `/create-narrated-video` | JSON `{transcript_id, query?, avatar_id?, voice_id?}`. Queues a background job and returns `{job_id, status_url}` (HTTP 202) at once. |
| GET | `/jobs/{job_id}` | Job status: `queued`, `running` (with `stage`), `done` (with `result.final_video_path`) or `failed` (with `error`); also per-stage `timings`. |
| POST | `/create-highlight-video` | Legacy alias of the above. |

## Configuration
See `.env.example`. Never commit `.env` or any `*.json` key (they are in `.gitignore`).

## Speed and tests
- Narrator clips are produced in parallel (`AVATAR_CONCURRENCY`), identical scripts reuse `Data/avatar_cache/`, and clips are cut in parallel. Each clip is encoded twice (when cut, then when joined to its introduction) and the final join copies the streams. Whisper stays sequential by default (`WHISPER_BATCH_SIZE`). Every stage logs `[TIMING] stage=... seconds=...`.
- `uv run python scripts/bench.py --label NAME` times audio extraction, Whisper and composition on `test_videos/*.mp4`, or on two videos it makes itself, without calling HeyGen or a language model; `uv run python scripts/bench.py --compare before after` prints the change.
- Tests: `uv run pytest -q` (needs ffmpeg for the composition tests).

## Narrator provider (no HeyGen account needed)
`AVATAR_PROVIDER=local` (default) turns each narration script into speech with your computer's own voice (Windows and macOS voices through pyttsx3; on Linux install `espeak-ng`), then plays the original clip. While the voice speaks it shows a drawn presenter whose mouth follows the loudness of the sound; set `AVATAR_STYLE=waveform` for a waveform, or `AVATAR_IMAGE` for your own picture. It is free and offline. The mouth is not matched to the words, so this is not lip sync. `AVATAR_PROVIDER=heygen` uses the paid HeyGen avatar API (`HEYGEN_API_KEY` plus credits). Pick a voice with `TTS_VOICE`. Other providers can be added by implementing `submit()` and `wait_and_download()`; see `LocalVoiceAvatarGenerator` in [narrate.py](src/video_narrator/narrate.py).

## Limits
- English speech only.
- How good the chosen moments and introductions are has not been measured yet.
- A very short video can come out longer than it went in: each moment is cut at least 10 seconds long and gets an introduction.
- Each video takes at least two model requests: one clean-up per 100 transcript lines and one to choose the moments. On 30 December 2026 the Gemini free tier stopped answering for `gemini-3.6-flash` at 20 requests a day. Limits differ by model and change, so check yours.
- The HeyGen narrator and the Google Sheets store have not been run against the real services in this version.
- Made for one person on one computer: one job at a time, jobs are lost on restart, and there are no user accounts.
- Tested on Windows 11 and, in CI, on Ubuntu. Not tested on macOS.

## Built with
FastAPI (MIT), Uvicorn (BSD-3-Clause), faster-whisper (MIT), google-genai (Apache-2.0), PyAV (BSD-3-Clause), google-api-python-client (Apache-2.0), pyttsx3 (MPL-2.0), Pillow (MIT-CMU), Requests (Apache-2.0) and [FFmpeg](https://ffmpeg.org/), which you install separately.

## License
MIT. See [LICENSE](LICENSE).
