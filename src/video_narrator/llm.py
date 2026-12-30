"""The one place that talks to a language model.

LLM_PROVIDER=gemini (default) calls the Gemini API. LLM_PROVIDER=mock answers on this computer with a
few fixed rules, so the whole pipeline runs without a key. It is for trying things out and for tests,
not for real narration."""
import functools
import json
import logging
import os
import re
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Settings are read when used, so values from the env file are seen however this module is imported.
DEFAULT_MODEL = "gemini-3.8-flash"  # model ids get retired; override with GEMINI_MODEL
PROVIDERS = ("gemini", "mock")
TIMEOUT_SECONDS = 90
TRANSIENT_CODES = {500, 502, 503, 504}


class LLMError(Exception):
    """A model call that failed. The message is safe to show to the person using the API."""


class QuotaExhausted(LLMError):
    pass


@dataclass
class Usage:
    """What the model calls of one request or job added up to."""
    model: str = ""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


def provider() -> str:
    return os.getenv("LLM_PROVIDER", "gemini").lower()


def model_name() -> str:
    return "mock" if provider() == "mock" else os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


def estimate_tokens(text: str) -> int:
    """Rough size before sending: about four characters per token in English."""
    return len(text) // 4 + 1


def generate(task: str, user: str, system: str = None, schema: dict = None, usage: Usage = None) -> str:
    """One reply. `system` holds the rules and `user` holds the data they apply to."""
    limit = int(os.getenv("MAX_REQUEST_TOKENS", "100000"))
    size = estimate_tokens((system or "") + user)
    if size > limit:
        raise LLMError(f"The request is about {size} tokens, above MAX_REQUEST_TOKENS ({limit}).")

    start = time.perf_counter()
    if provider() == "mock":
        text = _mock(task, user)
        tokens_in, tokens_out = size, estimate_tokens(text)
    elif provider() == "gemini":
        text, tokens_in, tokens_out = _gemini(user, system, schema)
    else:
        raise LLMError(f"Unknown LLM_PROVIDER {provider()!r}: use one of {', '.join(PROVIDERS)}.")
    seconds = time.perf_counter() - start

    logger.info(f"[LLM] task={task} model={model_name()} input_tokens={tokens_in} "
                f"output_tokens={tokens_out} seconds={seconds:.2f}")
    if usage is not None:
        usage.model = model_name()
        usage.calls += 1
        usage.input_tokens += tokens_in
        usage.output_tokens += tokens_out
        usage.seconds = round(usage.seconds + seconds, 3)
    return text


@functools.lru_cache(maxsize=1)
def _client(key: str):
    from google import genai
    from google.genai import types
    # vertexai=False keeps calls on the Gemini API whatever else is set up on the machine. One attempt
    # per call: the SDK's own retries hide quota errors for minutes.
    return genai.Client(api_key=key, vertexai=False, http_options=types.HttpOptions(
        timeout=TIMEOUT_SECONDS * 1000, retry_options=types.HttpRetryOptions(attempts=1)))


def _gemini(user: str, system: str, schema: dict) -> tuple:
    from google.genai import errors, types
    key = os.getenv("GOOGLE_GEMINI_API_KEY")
    if not key:
        raise LLMError("Set GOOGLE_GEMINI_API_KEY, or LLM_PROVIDER=mock to try the pipeline without a key.")
    config = types.GenerateContentConfig(
        system_instruction=system, response_mime_type="application/json" if schema else None,
        response_json_schema=schema)

    for attempt in (1, 2):
        try:
            response = _client(key).models.generate_content(model=model_name(), contents=user, config=config)
            break
        except errors.APIError as e:
            logger.error(f"Gemini call failed: {e}")
            if e.code == 429:
                raise QuotaExhausted("Gemini quota exhausted; retry later or set GEMINI_MODEL to another model.") from e
            if e.code not in TRANSIENT_CODES or attempt == 2:
                raise LLMError(f"The Gemini call failed (HTTP {e.code}).") from e
        except Exception as e:  # time-outs and dropped connections
            logger.error(f"Gemini call failed: {e}")
            if attempt == 2:
                raise LLMError(f"The Gemini call failed ({type(e).__name__}).") from e
        logger.warning("Retrying the Gemini call once")
        time.sleep(5)

    counts = response.usage_metadata
    tokens_in = (counts and counts.prompt_token_count) or 0
    tokens_out = ((counts and counts.candidates_token_count) or 0) + ((counts and counts.thoughts_token_count) or 0)
    return response.text or "", tokens_in, tokens_out


def _mock(task: str, user: str) -> str:
    """Stand-in replies: clean-up changes nothing; analysis picks the lines with the most words."""
    if task == "refine":
        return user
    lines = re.findall(r"^(\d+)\| (.*) \([\d.]+ s\)$", user, re.MULTILINE)
    longest = sorted(lines, key=lambda line: -len(line[1].split()))[:6]
    return json.dumps([{
        "segment_index": int(number),
        "importance_score": min(10, 1 + len(text.split()) // 3),
        "avatar_script": f"Coming up: {' '.join(text.split()[:8])}.",
        "topic_summary": " ".join(text.split()[:6]),
    } for number, text in longest])
