# Architecture

One program on one computer: a FastAPI server, a command-line client, and ffmpeg for the media work. Apart from downloading the speech model on first use, the only outside service needed by default is the Gemini API, and it receives transcript text only.

```mermaid
flowchart TD
    client[narrator client] -->|upload video| api[API]
    api --> audio[ffmpeg: audio] --> whisper[faster-whisper: transcript]
    whisper --> refine[language model: clean up each line]
    refine --> file[(transcript CSV you can edit)]
    client -->|create video| api
    api --> queue[job queue]
    queue --> pick[language model: choose moments, write introductions]
    file --> pick
    pick --> narrate[narrator clip per moment]
    queue --> cut[ffmpeg: cut each moment from the video]
    narrate --> join[ffmpeg: introduction + moment, then join all]
    cut --> join
    join --> out[(final video)]
```

## Modules
All in [src/video_narrator](../src/video_narrator).

| Module | Job |
|---|---|
| `api` | HTTP endpoints, upload checks, the upload-to-transcript steps |
| `jobs` | The create-video job and its queue |
| `config` | Every setting, and the checks that stop an unsafe start |
| `security` | Which requests are let in |
| `transcribe` | Speech to text |
| `llm` | The only code that calls a language model, and the offline stand-in |
| `analyze` | What is sent to the model and what is accepted back |
| `store` | Transcripts as CSV files or Google Sheets |
| `narrate`, `presenter` | The narrator clip: computer voice with a drawn face, or HeyGen |
| `compose`, `media` | Cutting, joining and running ffmpeg |
| `client` | The command-line client |

`analyze` and `llm` need no server, speech model or ffmpeg, so the [evaluation](../evals/README.md) imports them on their own. Prompts are files in [prompts/](../prompts).

## What is kept in `Data/`
| Folder | Contents |
|---|---|
| `Original_videos/` | Uploads |
| `transcripts/` | One CSV per upload (unless Sheets is used), and a small record naming its video |
| `avatar_cache/` | Narrator clips, reused when the script and narrator settings are the same |
| `temp_compositions/` | A folder per job, removed when the job ends |
| `Final_videos/` | Results |

## Where input is not trusted
- **Requests.** Other websites are refused, a network address needs `API_KEY`, uploads are limited in size and length, and request fields are checked. A video is found through the transcript's record, never through a name sent in a request.
- **Speech in a video.** It reaches the model marked as data, apart from the instructions. This lowers the risk of spoken instructions steering the model and does not remove it.
- **Model replies.** Each pick must name a real line, give a score from 1 to 10 and a script of limited length. Text that a spreadsheet would run as a formula is stored as plain text.

## When something fails
| Failure | What happens |
|---|---|
| The model reply cannot be used | One more try with the reason, then the job fails |
| Quota used up | No retry; the request or job fails saying so |
| A temporary model error | One retry |
| One narrator clip fails | The video is built from the others and the job result counts the failure |
| ffmpeg hangs | Stopped after `MEDIA_TIMEOUT_SECONDS` |
| An upload fails | Its video and audio are deleted |

## Choices
- **A fixed pipeline, not an agent.** The steps never change, so there is nothing for a model to decide about them.
- **No retrieval or vector store.** A whole transcript fits in one request.
- **CSV files by default.** They can be edited by hand and need no account.
- **A job queue in memory, one job at a time.** Enough for one person; jobs are lost on restart.
