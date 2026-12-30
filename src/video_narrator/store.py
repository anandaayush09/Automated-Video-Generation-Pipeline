"""Where transcripts live: a CSV file on this computer (default) or a Google Sheet you choose to use.

Each transcript also has a small JSON record naming the uploaded video it came from, so a video is found by
transcript id and never by anything a sheet or a request says."""
import csv
import json
import logging
import os
import re
import threading
from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build

logger = logging.getLogger(__name__)

ID_PATTERN = r"^[A-Za-z0-9_-]{1,100}$"
HEADER = ["SegmentID", "Start", "End", "New Start", "New End", "Original", "Refined", "Pause at end(sec)",
          "Audio Length", "Video Length", "Flag", "Clone Voice", "Video Speed flag", "Out of sync",
          "Additional comments"]
# A spreadsheet program runs a cell that starts like this as a formula.
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def valid_id(transcript_id) -> bool:
    return bool(transcript_id) and re.fullmatch(ID_PATTERN, transcript_id) is not None


def _file(folder: str, transcript_id: str, extension: str) -> str:
    if not valid_id(transcript_id):
        raise ValueError("Invalid transcript id")
    return os.path.join(folder, transcript_id + extension)


def save_record(folder: str, transcript_id: str, store: str, video_name: str) -> None:
    os.makedirs(folder, exist_ok=True)
    video = video_name.replace("\\", "/").rsplit("/", 1)[-1]  # a file name only, on any system
    with open(_file(folder, transcript_id, ".json"), "w", encoding="utf-8") as f:
        json.dump({"store": store, "video": video}, f)


def load_record(folder: str, transcript_id: str):
    """The record for this id, or None."""
    if not valid_id(transcript_id):
        return None
    try:
        with open(_file(folder, transcript_id, ".json"), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def write_csv(folder: str, transcript_id: str, rows: list) -> str:
    """rows includes the header row. UTF-8 with a BOM, so spreadsheet programs read it correctly."""
    os.makedirs(folder, exist_ok=True)
    path = _file(folder, transcript_id, ".csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(
            [["'" + c if isinstance(c, str) and c.startswith(FORMULA_STARTS) else c for c in row] for row in rows])
    return path


def read_csv(folder: str, transcript_id: str) -> list:
    """The data rows, without the header."""
    with open(_file(folder, transcript_id, ".csv"), newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    return [[c[1:] if c[:1] == "'" and c[1:].startswith(FORMULA_STARTS) else c for c in row] for row in rows]


def create_sheet(sheets, drive, title: str, rows: list, share_with: str) -> str:
    """Create a sheet shared with one address only: never with "anyone who has the link"."""
    sheet_id = sheets.spreadsheets().create(
        body={"properties": {"title": title}, "sheets": []}, fields="spreadsheetId"
    ).execute()["spreadsheetId"]
    drive.permissions().create(
        fileId=sheet_id, sendNotificationEmail=False,
        body={"type": "user", "role": "writer", "emailAddress": share_with},
    ).execute()
    sheets.spreadsheets().values().update(
        spreadsheetId=sheet_id, range="A1", valueInputOption="RAW", body={"values": rows}
    ).execute()
    return sheet_id


def read_sheet(sheets, sheet_id: str) -> list:
    """The data rows, without the header."""
    return sheets.spreadsheets().values().get(spreadsheetId=sheet_id, range="A2:G").execute().get("values", [])


# Google Sheets/Drive clients are only needed with TRANSCRIPT_STORE=sheets and are created on first use.
# One pair per thread: the HTTP client underneath is not safe to share between threads.
_google = threading.local()


def google_services():
    if not hasattr(_google, "services"):
        _google.services = _build_google_services()
    return _google.services


def _build_google_services():
    key_path = os.getenv("GOOGLE_SA_KEY_PATH")
    if not key_path or not os.path.isfile(key_path):
        raise FileNotFoundError("Google Service Account key file not found or path is not set correctly.")
    with open(key_path) as f:
        sa_info = json.load(f)
    logger.info(f"\U0001f510 Loaded Google credentials from: {key_path}")
    scopes = ["https://www.googleapis.com/auth/spreadsheets", "https://www.googleapis.com/auth/drive"]
    credentials = Credentials.from_service_account_info(sa_info, scopes=scopes)
    return (build('sheets', 'v4', credentials=credentials, cache_discovery=False),
            build('drive', 'v3', credentials=credentials))


def sheets_api():
    return google_services()[0]


def drive_api():
    return google_services()[1]
