"""Speech to text with faster-whisper: the single place transcription settings live."""
import functools

from faster_whisper import BatchedInferencePipeline, WhisperModel

from . import config


@functools.lru_cache(maxsize=1)
def get_whisper_model() -> WhisperModel:
    # Loading the model takes seconds and ~hundreds of MB; do it once per process.
    return WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=config.WHISPER_THREADS)


def transcribe_audio(audio_path: str) -> list:
    """Whisper transcript as [{"start", "end", "text"}]; the single place transcription settings live.

    WHISPER_BATCH_SIZE > 1 switches to batched decoding (VAD chunking built in). without_timestamps=False
    keeps fine-grained segments (the batched default returns ~30 s blocks, too coarse to pick narration points)."""
    model = get_whisper_model()
    if config.WHISPER_BATCH_SIZE > 1:
        segments_generator, _ = BatchedInferencePipeline(model).transcribe(
            audio_path, language="en", batch_size=config.WHISPER_BATCH_SIZE, without_timestamps=False,
            # Without this, batched decoding looped ("I'm sorry" x56) and dropped a sentence in one
            # test video; 3 restored 96% word-sequence similarity with the sequential transcript.
            no_repeat_ngram_size=3)
    else:
        segments_generator, _ = model.transcribe(audio_path, no_speech_threshold=2.0, language="en")
    return [{"start": seg.start, "end": seg.end, "text": seg.text} for seg in segments_generator]
