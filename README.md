# Video narration

A FastAPI service that turns a video into a shorter cut with a spoken introduction before each of its key moments.

**Pipeline:** upload -> ffmpeg audio -> faster-whisper transcript -> Gemini clean-up -> Google Sheet -> Gemini picks key segments and writes narration -> a narrator clip per segment (your computer's voice by default) -> ffmpeg joins each introduction to its original clip.

## Setup
Prereqs: Python 3.10+, [ffmpeg](https://ffmpeg.org/) (with `ffprobe`) on your PATH, a Gemini API key, and a Google service-account JSON key with the Sheets and Drive APIs enabled. A HeyGen API key is needed only with `AVATAR_PROVIDER=heygen`.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then fill in the keys; put your service-account JSON next to main.py
```

## Run
```bash
python main.py                  # API on http://127.0.0.1:8000 (interactive docs at /docs)
python client.py my_video.mp4   # in a second terminal: upload, then follow the job until the video is built
```
Output lands in `Data/Final_videos/` (git-ignored). Set `HOST=0.0.0.0` only if you really want it reachable from the network: the API has no authentication.

## Endpoints
| Method | Path | What it does |
|---|---|---|
| POST | `/process-video` | Multipart `file`. Transcribes, refines, creates a Google Sheet that anyone with the link can read, returns `spreadsheetId`. |
| GET | `/fetch-segments?sheetId=` | Returns the sheet's transcript rows. |
| POST | `/create-narrated-video` | JSON `{sheetId, query?, avatar_id?, voice_id?}`. Queues a background job and returns `{job_id, status_url}` (HTTP 202) at once. |
| GET | `/jobs/{job_id}` | Job status: `queued`, `running` (with `stage`), `done` (with `result.final_video_path`) or `failed` (with `error`); also per-stage `timings`. |
| POST | `/create-highlight-video` | Legacy alias of the above. |

## Configuration
See `.env.example`. Never commit `.env` or any `*.json` key (they are in `.gitignore`).

## Speed and measuring it
- Narrator clips are produced in parallel (`AVATAR_CONCURRENCY`), identical scripts reuse `Data/avatar_cache/`, and clips are cut in parallel. Each clip is encoded twice (when cut, then when joined to its introduction) and the final join copies the streams. Whisper stays sequential by default (`WHISPER_BATCH_SIZE`). Every stage logs `[TIMING] stage=... seconds=...`.
- `python bench.py --label NAME` times audio extraction, Whisper and composition on `test_videos/*.mp4` without HeyGen or Gemini calls; `python bench.py --compare before after` prints the change. It needs your own videos and a sample narrator clip at `Data/bench/avatar_sample.mp4`; neither is included.
- Tests: `pip install -r requirements-dev.txt` then `pytest -q` (needs ffmpeg for the composition tests).

## Narrator provider (no HeyGen account needed)
`AVATAR_PROVIDER=local` (default) turns each narration script into speech with your computer's own voice (pyttsx3: Windows voices, macOS, or espeak) and shows it over `AVATAR_IMAGE` (or an audio waveform), then plays the original clip. It is free and offline but is a voice-over, not a talking face. `AVATAR_PROVIDER=heygen` uses the paid HeyGen avatar API (`HEYGEN_API_KEY` plus credits). Pick a voice with `TTS_VOICE`. Other providers can be added by implementing `submit()` and `wait_and_download()`; see `LocalVoiceAvatarGenerator` in `main.py`.

## Built with
FastAPI (MIT), Uvicorn (BSD-3-Clause), faster-whisper (MIT), google-generativeai (Apache-2.0), google-api-python-client (Apache-2.0), pyttsx3 (MPL-2.0), Requests (Apache-2.0) and [FFmpeg](https://ffmpeg.org/), which you install separately.

## License
MIT. See [LICENSE](LICENSE).
