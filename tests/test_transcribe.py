"""What the speech model needs from the locked libraries."""
import subprocess
from helpers import needs_ffmpeg


@needs_ffmpeg
def test_whisper_can_read_audio_with_the_locked_libraries(tmp_path):
    """The speech model is not run in tests, so a library that could not decode audio went unnoticed."""
    from faster_whisper.audio import decode_audio
    wav = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=duration=2", "-ar", "16000", "-ac", "1", str(wav)],
                   check=True, capture_output=True)
    assert len(decode_audio(str(wav))) == 32000
