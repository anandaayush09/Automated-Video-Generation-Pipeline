"""The create-video job: read the transcript, choose the moments, build the video. Also the queue.

Creating a video takes minutes, so a job is queued and the caller asks for its state. State is in memory
(one process, lost on restart) and one job runs at a time because HeyGen and Gemini are rate limited. The
timings in a job's result can include stages of an upload being processed at the same moment."""
import logging
import os
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from fastapi import HTTPException
from googleapiclient.errors import HttpError

from . import analyze, compose, config, llm, media, narrate, store

logger = logging.getLogger(__name__)


def llm_failure(e: Exception) -> HTTPException:
    """503 when the quota is used up, 502 for any other failure of the model."""
    return HTTPException(status_code=503 if isinstance(e, llm.QuotaExhausted) else 502, detail=str(e))


def load_transcript(transcript_id: str):
    """(record, data rows) for one transcript id."""
    record = store.load_record(config.data_path("transcripts"), transcript_id)
    if not record:
        raise HTTPException(status_code=404, detail="Unknown transcript id")
    try:
        if record["store"] == "sheets":
            return record, store.read_sheet(store.sheets_api(), transcript_id)
        return record, store.read_csv(config.data_path("transcripts"), transcript_id)
    except (HttpError, OSError) as e:
        logger.error(f"Failed to read transcript {transcript_id}: {e}")
        raise HTTPException(status_code=502, detail="Could not read the transcript.")


def run_create_video(sheet_id: str, query: str, avatar_id: str, voice_id: str, progress=None) -> dict:
    """The whole 'create narrated video' job. Raises HTTPException for client-visible problems."""
    progress = progress or (lambda stage: None)
    t0 = time.time()
    _t_create = time.perf_counter()
    logger.info(f"[DYNAMIC-STYLE] Starting video creation for transcript: {sheet_id}")

    # 1. Read the transcript
    progress("reading_transcript")
    with media.timed("fetch_transcript"):
        record, values = load_transcript(sheet_id)
    if not values:
        raise HTTPException(status_code=404, detail="No transcript data found")

    # Extract segments with refined text
    segments = []
    for row in values:
        if len(row) > 6 and row[6].strip():
            try:
                segments.append({'start': float(row[1]), 'end': float(row[2]), 'text': row[6].strip()})
            except (ValueError, IndexError):
                continue
    if not segments:
        raise HTTPException(status_code=400, detail="No valid segments found")

    # 2. Ask the model which segments to introduce, and how
    progress("analyzing")
    usage = llm.Usage()
    try:
        with media.timed("analyze_llm"):
            analyzed_segments = analyze.pick_segments(segments, query, usage)
    except (llm.LLMError, analyze.UnusableReply) as e:
        raise llm_failure(e)
    for i, seg in enumerate(analyzed_segments):
        logger.info(f"  {i+1}. {seg['estimated_duration']}s: {seg['topic_summary']}")

    # 3. Find the original video by the name we recorded at upload time
    filename = os.path.basename(record["video"])
    original_video_path = config.data_path("Original_videos", filename)
    if not os.path.isfile(original_video_path):
        raise HTTPException(status_code=404, detail="The uploaded video for this transcript is no longer there.")

    # 4. Output path
    output_dir = config.data_path("Final_videos")
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/ai_dynamic_{filename}"

    # 5. Generate the narrated video
    composer = compose.AvatarVideoComposer()
    final_video_path = composer.create_narrated_video(
        original_video=original_video_path,
        analyzed_segments=analyzed_segments,
        avatar_generator=narrate.make_avatar_generator(),
        output_path=output_path,
        avatar_id=avatar_id,
        voice_id=voice_id,
        progress=progress
    )

    media.record_timing("create_video_total", _t_create)
    t1 = time.time()
    logger.info(f"[DYNAMIC-STYLE] Complete! Total time: {t1-t0:.2f}s")
    used = composer.rendered  # what is really in the video, which can be fewer than were planned
    return {
        "message": "Narrated video created successfully!",
        "final_video_path": final_video_path,
        "segments_used": len(used),
        "segments_failed": len(analyzed_segments) - len(used),
        "total_intro_time_estimated": sum(seg['estimated_duration'] for seg in used),
        "processing_time_seconds": round(t1 - t0, 2),
        "llm": asdict(usage),
        "ai_analysis": [
            {
                "segment": i + 1,
                "topic": seg['topic_summary'],
                "estimated_duration": seg['estimated_duration'],
                "importance_score": seg['importance_score'],
                "script_preview": seg['avatar_description'][:150] + "..." if len(seg['avatar_description']) > 150 else seg['avatar_description'],
                "start_time": seg['start_time'],
                "end_time": seg['end_time'],
                "segment_duration": round(seg['end_time'] - seg['start_time'], 2)
            }
            for i, seg in enumerate(used)
        ]
    }


JOBS: dict = {}


_jobs_lock = threading.Lock()


_job_executor = ThreadPoolExecutor(max_workers=1)


MAX_JOBS_KEPT = 50  # finished jobs whose results stay readable


FINISHED = ("done", "failed")


def _set_job(job_id: str, **fields):
    with _jobs_lock:
        JOBS.get(job_id, {}).update(fields)


def _run_job(job_id: str, sheet_id: str, query: str, avatar_id: str, voice_id: str):
    _set_job(job_id, status="running", stage="starting", started_at=time.time())
    mark = len(media.TIMINGS)
    try:
        result = run_create_video(sheet_id, query, avatar_id, voice_id,
                                  progress=lambda stage: _set_job(job_id, stage=stage))
        _set_job(job_id, status="done", stage="done", result=result)
    except HTTPException as e:
        _set_job(job_id, status="failed", error=e.detail)
    except subprocess.TimeoutExpired:
        logger.exception("A video processing step timed out")
        _set_job(job_id, status="failed",
                 error=f"A video processing step took longer than {config.MEDIA_TIMEOUT_SECONDS} seconds.")
    except Exception as e:
        logger.exception("Error in create video job")
        _set_job(job_id, status="failed", error=str(e))
    finally:
        _set_job(job_id, finished_at=time.time(), timings=list(media.TIMINGS[mark:]))


def submit(transcript_id: str, query: str, avatar_id: str, voice_id: str) -> str:
    """Queue a job and return its id. Refuses with 429 when too many are already waiting."""
    job_id = uuid.uuid4().hex
    with _jobs_lock:
        if sum(job["status"] not in FINISHED for job in JOBS.values()) >= config.MAX_PENDING_JOBS:
            raise HTTPException(status_code=429, detail="Too many jobs are waiting. Try again when one has finished.")
        finished = [key for key, job in JOBS.items() if job["status"] in FINISHED]
        for key in finished[:max(0, len(finished) - MAX_JOBS_KEPT)]:  # never a job that has not run yet
            del JOBS[key]
        JOBS[job_id] = {"job_id": job_id, "status": "queued", "stage": "queued", "created_at": time.time()}
    _job_executor.submit(_run_job, job_id, transcript_id, query, avatar_id, voice_id)
    return job_id


def get(job_id: str) -> dict:
    """A copy of one job's state, or an empty dict for an unknown id."""
    with _jobs_lock:
        return dict(JOBS.get(job_id) or {})
