"""The HTTP API.

Pipeline: upload -> ffmpeg audio -> faster-whisper transcript -> clean-up by the language model ->
a transcript you can edit -> the model picks key moments and writes an introduction for each ->
narrator clips -> ffmpeg puts each introduction in front of its original clip."""
import logging
import os
import re
import subprocess
import time
import uuid
from dataclasses import asdict

from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from . import analyze, config, jobs, llm, media, security, store, transcribe

logger = logging.getLogger(__name__)

app = FastAPI(title="Video narration")


@app.middleware("http")
async def guard_requests(request: Request, call_next):
    refused = security.refusal(request.url.path, request.headers, request.client.host if request.client else "",
                               config.API_KEY, config.ALLOWED_ORIGINS, config.ALLOWED_HOSTS)
    if refused:
        return JSONResponse({"detail": refused[1]}, status_code=refused[0])
    # Turn a huge upload away before reading it. The extra megabyte is room for the multipart wrapping.
    declared = request.headers.get("content-length", "")
    if request.url.path == "/process-video" and declared.isdigit() and int(declared) > (config.MAX_UPLOAD_MB + 1) * 1024 * 1024:
        return JSONResponse({"detail": f"The video is larger than {config.MAX_UPLOAD_MB} MB (MAX_UPLOAD_MB)."}, status_code=413)
    return await call_next(request)


if config.ALLOWED_ORIGINS:  # no cross-origin access unless a site is listed
    app.add_middleware(CORSMiddleware, allow_origins=config.ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-API-Key"])


def save_upload(upload: UploadFile, destination: str) -> None:
    """Copy the upload to disk in pieces (never the whole video in RAM) and stop at the size limit."""
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    with open(destination, "wb") as f:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                raise HTTPException(status_code=413, detail=f"The video is larger than {config.MAX_UPLOAD_MB} MB (MAX_UPLOAD_MB).")
            f.write(chunk)


def checked_duration(video_path: str) -> float:
    """The video's length in seconds, after checking it is a video this server will take on."""
    if os.path.getsize(video_path) < 100000:
        raise HTTPException(status_code=400, detail="Uploaded file too small or corrupted.")
    try:
        duration = media.get_video_duration(video_path)
    except (subprocess.CalledProcessError, ValueError):
        raise HTTPException(status_code=400, detail="The file is not a readable video.")
    if duration > config.MAX_VIDEO_MINUTES * 60:
        raise HTTPException(status_code=413, detail=f"The video is longer than {config.MAX_VIDEO_MINUTES:g} minutes (MAX_VIDEO_MINUTES).")
    return duration


@app.post("/process-video")
def process_video(file: UploadFile = File(...)):
    config.check_settings()
    uploads_dir = config.data_path("Original_videos")
    audio_dir = config.data_path("Extracted_Audio")
    uid = str(uuid.uuid4())
    # The client's file name is only used as a readable label: no folders, no odd characters, not too long.
    base = (file.filename or "video").replace("\\", "/").rsplit("/", 1)[-1]
    stem = re.sub(r'[^a-zA-Z0-9_.-]', '_', os.path.splitext(base)[0])[:60] or "video"
    filename = f"{stem}_{uid}.mp4"
    video_path = f"{uploads_dir}/{filename}"
    audio_path = f"{audio_dir}/{stem}_{uid}.wav"
    stored = False
    try:
        t0 = time.time()
        logger.info(f" Start upload @ {t0:.3f}")
        _t_total = time.perf_counter()

        os.makedirs(uploads_dir, exist_ok=True)
        os.makedirs(audio_dir, exist_ok=True)
        save_upload(file, video_path)
        logger.info(f" Saved video in {time.time() - t0:.3f}s")
        duration = checked_duration(video_path)

        with media.timed("extract_audio"):
            try:
                media.extract_audio_with_ffmpeg(video_path, audio_path)
            except subprocess.CalledProcessError:
                raise HTTPException(status_code=400, detail="Could not read an audio track from the video.")
        logger.info(f" Audio extracted")

        # --- Transcribe with Whisper ---
        with media.timed("transcribe"):
            segments = transcribe.transcribe_audio(audio_path)

        logger.info(f" Transcription complete with {len(segments)} segments.")

        rows = [list(store.HEADER)]

        current_t = 0
        segment_id_counter = 0
        spoken = []  # row numbers that have words to clean up

        for seg in segments:
            if seg["start"] - current_t > 0.2:
                rows.append([
                    segment_id_counter, current_t, seg["start"], current_t, seg["start"],
                    "", "", 0, seg["start"] - current_t, seg["start"] - current_t,
                    "SILENCE", "yes", "", "", ""
                ])
                segment_id_counter += 1

            spoken.append(len(rows))
            rows.append([
                segment_id_counter, seg["start"], seg["end"], "", "", seg["text"].strip(),
                "", 0, "", seg["end"] - seg["start"], "", "yes", "", "", ""
            ])
            current_t = seg["end"]
            segment_id_counter += 1

        if duration - current_t > 1:
            rows.append([
                segment_id_counter, current_t, duration, current_t, duration,
                "", "", 0, duration - current_t, duration - current_t,
                "SILENCE", "yes", "", "", ""
            ])

        # --- Clean up the text ---
        usage = llm.Usage()
        with media.timed("refine_llm"):
            refined, kept_original = analyze.refine([rows[i][5] for i in spoken], usage, config.REFINE_CHUNK_LINES)
        for i, line in zip(spoken, refined):
            rows[i][6] = line  # the 'Refined' column
        if kept_original:
            logger.warning(f" {kept_original} of {len(spoken)} lines kept their original text")

        # --- Store the transcript ---
        _t_store = time.perf_counter()
        result = {"message": "Video processed successfully", "segments_count": len(segments),
                  "lines_kept_original": kept_original, "llm": asdict(usage)}
        if config.TRANSCRIPT_STORE == "sheets":
            transcript_id = store.create_sheet(store.sheets_api(), store.drive_api(), filename, rows, config.SHARE_WITH_EMAIL)
            result["spreadsheetId"] = transcript_id
            result["spreadsheet_url"] = f"https://docs.google.com/spreadsheets/d/{transcript_id}/edit"
        else:
            transcript_id = uid
            result["transcript_path"] = os.path.abspath(store.write_csv(config.data_path("transcripts"), uid, rows))
        store.save_record(config.data_path("transcripts"), transcript_id, config.TRANSCRIPT_STORE, filename)
        result["transcript_id"] = transcript_id
        media.record_timing("store_transcript", _t_store)

        media.record_timing("process_video_total", _t_total)
        stored = True
        return JSONResponse(result)

    except HTTPException:
        raise
    except llm.LLMError as e:
        raise jobs.llm_failure(e)
    except subprocess.TimeoutExpired:
        logger.exception("A video processing step timed out")
        raise HTTPException(status_code=500, detail="A video processing step took too long (MEDIA_TIMEOUT_SECONDS).")
    except Exception:
        logger.exception("Error in process_video endpoint")
        raise HTTPException(status_code=500, detail="Internal server error during video processing.")
    finally:
        leftovers = [audio_path] if stored else [audio_path, video_path]  # a failed upload leaves nothing behind
        for path in leftovers:
            if os.path.exists(path):
                os.remove(path)


@app.get("/fetch-segments")
def fetch_segments(transcript_id: str = None, sheetId: str = None):
    _, values = jobs.load_transcript(transcript_id or sheetId)
    return JSONResponse({"segments": [
        {'id': row[0], 'start': row[1], 'end': row[2], 'original': row[5], 'refined': row[6]}
        for row in values if len(row) > 6
    ]})


class CreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transcript_id: str = Field(validation_alias=AliasChoices("transcript_id", "sheetId"),
                               pattern=store.ID_PATTERN)
    query: str = Field("Analyze and create comprehensive introductions for key segments", max_length=2000)
    avatar_id: str = Field(config.DEFAULT_AVATAR_ID, max_length=100)
    voice_id: str = Field(config.DEFAULT_VOICE_ID, max_length=100)


@app.post("/create-narrated-video")
def create_narrated_video(request: CreateRequest):
    """Queue the narrated-video job and return {job_id, status_url} immediately (HTTP 202)."""
    if config.AVATAR_PROVIDER == "heygen" and not config.HEYGEN_API_KEY:
        raise HTTPException(status_code=500, detail="HeyGen API key not configured")
    job_id = jobs.submit(request.transcript_id, request.query, request.avatar_id, request.voice_id)
    return JSONResponse({"job_id": job_id, "status": "queued", "status_url": f"/jobs/{job_id}"}, status_code=202)


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job id")
    return JSONResponse(job)


# --- Legacy compatibility endpoint ---
@app.post("/create-highlight-video")
def create_highlight_video(sheetId: str, query: str = Body(..., embed=True)):
    """Legacy endpoint - now creates AI-driven dynamic length videos by default"""
    try:
        request = CreateRequest(transcript_id=sheetId, query=query)
    except ValidationError:
        raise HTTPException(status_code=422, detail="Invalid sheetId or query.")
    return create_narrated_video(request)


if config.AVATAR_PROVIDER == "heygen" and not config.HEYGEN_API_KEY:
    logger.warning("AVATAR_PROVIDER=heygen but HEYGEN_API_KEY is not set: video creation will return 500")
else:
    logger.info(f"Avatar provider: {config.AVATAR_PROVIDER}")


def serve() -> None:
    """Start the server with the settings from the environment."""
    import uvicorn
    config.check_settings()  # a network address needs API_KEY; Sheets needs SHARE_WITH_EMAIL
    if config.TRANSCRIPT_STORE == "sheets":
        store.google_services()  # fail fast if the service-account key is missing
    uvicorn.run(app, host=config.HOST, port=config.PORT)


if __name__ == "__main__":
    serve()
