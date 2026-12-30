#!/usr/bin/env python3
"""Upload a video to the local backend, then ask it to build the avatar-narrated cut.

Usage: python client.py path/to/video.mp4 [--yes]   (start the server first: python main.py)
"""
import argparse
import os
import sys
import time

import requests
from dotenv import load_dotenv
from requests_toolbelt.multipart.encoder import MultipartEncoder

load_dotenv()
API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")
API_KEY = os.getenv("API_KEY", "")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
POLL_SECONDS = 2  # how often to ask the server for job progress
TIMEOUT = 30  # seconds for a short request
UPLOAD_TIMEOUT = 3600  # the upload request also transcribes, which can take a long while

# Instruction passed to Gemini when it picks segments and writes the narration.
NARRATION_QUERY = (
    "Identify the most important segments in the transcript and write narration that sounds like "
    "a friendly human presenter is guiding the viewer while watching the footage together.\n\n"
    "- Use casual, conversational language.\n"
    "- Refer directly to what's happening in the video at that moment.\n"
    "- Flow naturally into explanations without rigid structure.\n"
    "- Include small pauses, varied pacing, and occasional light commentary.\n"
    "- Make it feel spontaneous and reactive, not scripted."
)


def fail(msg: str, resp: requests.Response) -> None:
    print(f"{msg}: {resp.status_code}\n{resp.text}")
    sys.exit(1)


def upload_video(path: str) -> dict:
    """POST the video to /process-video; returns the reply, which names the transcript."""
    print(f"Uploading {path}")
    with open(path, "rb") as f:
        encoder = MultipartEncoder(fields={"file": (os.path.basename(path), f, "video/mp4")})
        resp = requests.post(f"{API_BASE}/process-video", data=encoder, timeout=(10, UPLOAD_TIMEOUT),
                             headers={**HEADERS, "Content-Type": encoder.content_type})
    if resp.status_code != 200:
        fail("Upload failed", resp)
    data = resp.json()
    if not data.get("transcript_id"):
        fail("No transcript id returned", resp)
    return data


def wait_for_review(data: dict) -> None:
    """Give the person a chance to correct the transcript before narration is written from it."""
    print(f"Transcript: {data.get('transcript_path') or data.get('spreadsheet_url')}")
    if sys.stdin.isatty():
        input("Edit the 'Refined' column if you like, save, then press Enter to continue... ")


def wait_for_job(job_id: str) -> dict:
    """Poll GET /jobs/{id} until the narrated video is done; exits on failure."""
    last_stage = None
    while True:
        resp = requests.get(f"{API_BASE}/jobs/{job_id}", headers=HEADERS, timeout=TIMEOUT)
        if resp.status_code != 200:
            fail("Job status request failed", resp)
        job = resp.json()
        if job.get("stage") != last_stage:
            last_stage = job.get("stage")
            print(f"  [{job['status']}] {last_stage}")
        if job["status"] == "done":
            return job["result"]
        if job["status"] == "failed":
            sys.exit(f"Video creation failed: {job.get('error')}")
        time.sleep(POLL_SECONDS)


def create_avatar_narration(transcript_id: str) -> str:
    """POST to /create-narrated-video, wait for the background job; returns the final video path."""
    print(f"Creating the narrated video (can take several minutes)")
    resp = requests.post(f"{API_BASE}/create-narrated-video", headers=HEADERS, timeout=TIMEOUT,
                         json={"transcript_id": transcript_id, "query": NARRATION_QUERY})
    if resp.status_code != 202:
        fail("Video creation failed", resp)
    return wait_for_job(resp.json()["job_id"]).get("final_video_path", "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a narrated cut of a video with the local server.")
    parser.add_argument("video", help="path to the video file")
    parser.add_argument("--yes", action="store_true", help="do not stop to review the transcript")
    args = parser.parse_args()
    if not os.path.isfile(args.video):
        sys.exit(f"No such file: {args.video}")
    data = upload_video(args.video)
    if not args.yes:
        wait_for_review(data)
    print(f"Done. Final video: {create_avatar_narration(data['transcript_id'])}")


if __name__ == "__main__":
    main()
