"""Cutting the chosen clips and joining each one to its introduction."""
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import analyze, config, media

logger = logging.getLogger(__name__)


def build_transition_filter(width: int, height: int, fps: str) -> str:
    """Filter graph that joins [avatar][clip]. ffmpeg's concat filter needs identical size, frame
    rate, sample rate and channel layout, so both inputs are normalised first; HeyGen output is
    640x360 and fails to join a 720p or 1080p source otherwise."""
    norm_v = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
              f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps},setsar=1,format=yuv420p")
    norm_a = "aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo"
    return (f"[0:v]{norm_v}[v0];[1:v]{norm_v}[v1];[0:a]{norm_a}[a0];[1:a]{norm_a}[a1];"
            f"[v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa];[outa]afade=in:st=0:d=0.2[audio_out]")


def avatar_cache_path(script: str, avatar_id: str = None, voice_id: str = None) -> str:
    """Same script + avatar + voice + size gives the same render, so re-runs cost no HeyGen credits."""
    key = (f"{config.AVATAR_PROVIDER}|{script}|{avatar_id or config.DEFAULT_AVATAR_ID}|{voice_id or config.DEFAULT_VOICE_ID}|"
           f"{config.TTS_VOICE}|{config.TTS_RATE}|{config.AVATAR_STYLE}|{config.AVATAR_IMAGE}|640x360")
    return os.path.join(config.AVATAR_CACHE_DIR, hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".mp4")


class AvatarVideoComposer:
    def __init__(self):
        self.temp_dir = os.path.join(config.DATA_DIR, "temp_compositions")
        os.makedirs(self.temp_dir, exist_ok=True)

    def _make_avatar(self, i: int, segment_data: dict, avatar_generator, avatar_id, voice_id):
        """Render (or reuse from cache) one avatar intro. Returns None on failure: one bad render
        must not sink the whole video."""
        avatar_path = os.path.join(self.temp_dir, f"avatar_intro_{i}_{uuid.uuid4().hex[:8]}.mp4")
        script = segment_data['avatar_description']
        cached = avatar_cache_path(script, avatar_id, voice_id)
        try:
            if os.path.isfile(cached):
                shutil.copyfile(cached, avatar_path)
                logger.info(f"[COMPOSER] Avatar {i+1}: cache hit, no HeyGen render needed")
            else:
                logger.info(f"[COMPOSER] Generating avatar {i+1}: ~{segment_data['estimated_duration']}s")
                with media.timed("avatar_segment"):
                    handle = avatar_generator.submit(script, avatar_id=avatar_id, voice_id=voice_id,
                                                     estimated_duration=segment_data.get('estimated_duration'))
                    avatar_generator.wait_and_download(handle, avatar_path)
                os.makedirs(config.AVATAR_CACHE_DIR, exist_ok=True)
                shutil.copyfile(avatar_path, cached)  # before trimming alters avatar_path
            actual_duration = media.get_video_duration(avatar_path)
            logger.info(f"[COMPOSER] Avatar {i+1} ready: {actual_duration:.1f}s actual vs "
                        f"{segment_data.get('estimated_duration', 0)}s estimated")
            return {'path': avatar_path, 'duration': actual_duration,
                    'estimated_duration': segment_data.get('estimated_duration', 0),
                    'segment_data': segment_data}
        except Exception as e:
            logger.error(f"Failed to generate avatar video {i}: {e}")
            return None

    def _cut_segment(self, i: int, avatar_data: dict, original_video: str, original_duration: float):
        """Cut the clip for one narrated segment out of the original video."""
        segment_info = avatar_data['segment_data']
        segment_path = os.path.join(self.temp_dir, f"segment_{i}_{uuid.uuid4().hex[:8]}.mp4")

        # Clip bounds come from the segment itself (never index analyzed_segments by i: avatar_videos
        # can be shorter than analyzed_segments after HeyGen failures).
        buffer_start, buffer_end = segment_info['start_time'], segment_info['end_time']

        # Ensure minimum segment duration for visual flow
        duration = buffer_end - buffer_start
        if duration < analyze.MIN_CLIP_SECONDS:
            needed_extension = analyze.MIN_CLIP_SECONDS - duration
            buffer_start = max(0, buffer_start - needed_extension / 2)
            buffer_end = min(original_duration, buffer_end + needed_extension / 2)
            duration = buffer_end - buffer_start

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(buffer_start),
            "-i", original_video,
            "-t", str(duration),
            "-avoid_negative_ts", "make_zero",
            "-fflags", "+genpts",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100",  # consistent audio
            "-af", "afade=in:st=0:d=0.3,afade=out:st={}:d=0.3".format(max(0.0, duration - 0.3)),
            segment_path
        ]
        try:
            with media.timed("cut_segment"):
                media.run_media(cmd)
            audio_check = media.run_media([
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=duration", "-of", "csv=p=0", segment_path
            ], check=False)
            if audio_check.returncode == 0 and audio_check.stdout.strip():
                logger.info(f"[COMPOSER] Extracted segment {i+1}: {duration:.1f}s with audio")
                return {'path': segment_path, 'duration': duration, 'avatar_video': avatar_data, 'has_audio': True}
            logger.warning(f"[COMPOSER] Segment {i+1} missing audio, skipping")
        except Exception as e:
            logger.error(f"Failed to extract video segment {i}: {e}")
        return None

    def create_narrated_video(self, original_video: str, analyzed_segments: list,
                              avatar_generator, output_path: str,
                              avatar_id: str = None, voice_id: str = None,
                              progress=None) -> str:
        """Create the narrated video. Each job works in a folder of its own, removed afterwards whether
        the job worked or not."""
        shared_dir = self.temp_dir
        self.temp_dir = tempfile.mkdtemp(prefix="job_", dir=shared_dir)
        try:
            return self._build(original_video, analyzed_segments, avatar_generator, output_path,
                               avatar_id, voice_id, progress)
        finally:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = shared_dir

    def _build(self, original_video, analyzed_segments, avatar_generator, output_path,
               avatar_id, voice_id, progress) -> str:
        """Avatar renders in parallel, clips cut in parallel, then joined."""
        progress = progress or (lambda stage: None)
        logger.info(f"[COMPOSER] Creating narrated video with {len(analyzed_segments)} segments")

        # Step 1: avatar intros. Renders take minutes and are independent, so run them side by side.
        progress("generating_avatars")
        workers = max(1, min(config.AVATAR_CONCURRENCY, len(analyzed_segments)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self._make_avatar, i, seg, avatar_generator, avatar_id, voice_id)
                       for i, seg in enumerate(analyzed_segments)]
            avatar_videos = [f.result() for f in futures]
        avatar_videos = [a for a in avatar_videos if a]  # keeps timeline order
        if not avatar_videos:
            raise Exception("No avatar videos were generated successfully")
        logger.info(f"[COMPOSER] Generated {len(avatar_videos)} avatar videos")

        # Step 2: cut the matching clips from the original.
        progress("cutting_clips")
        original_duration = media.get_video_duration(original_video)
        with ThreadPoolExecutor(max_workers=config.CUT_WORKERS) as pool:
            futures = [pool.submit(self._cut_segment, i, a, original_video, original_duration)
                       for i, a in enumerate(avatar_videos)]
            video_segments = [f.result() for f in futures]
        video_segments = [s for s in video_segments if s]

        # Step 3: join avatar + clip pairs, then the pairs.
        progress("composing")
        return self._compose_final_video(video_segments, output_path, original_video)

    def _make_transition(self, i: int, segment: dict, dims: dict):
        """Trim the avatar's trailing silence, then join [avatar][clip] into one normalised file."""
        with media.timed("trim_avatar"):
            avatar_path = self._trim_avatar_audio_silence(segment['avatar_video']['path'])
        transition_path = os.path.join(self.temp_dir, f"transition_{i}_{uuid.uuid4().hex[:8]}.mp4")
        cmd = [
            "ffmpeg", "-y",
            "-i", avatar_path,
            "-i", segment['path'],
            "-filter_complex", build_transition_filter(dims['width'], dims['height'], dims['fps']),
            "-map", "[outv]", "-map", "[audio_out]",
            "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            transition_path
        ]
        try:
            with media.timed("transition_encode"):
                media.run_media(cmd)
            logger.info(f"[COMPOSER] Created transition segment {i+1}")
            return transition_path
        except Exception as e:
            logger.error(f"Failed to create transition segment {i}: {e}")
            return None

    def _compose_final_video(self, video_segments: list, output_path: str, original_video: str) -> str:
        """Join the avatar+clip pairs. Every pair is encoded with identical parameters, so the final
        step is a stream copy (no third re-encode)."""
        dims = media.probe_video(original_video)
        with ThreadPoolExecutor(max_workers=config.CUT_WORKERS) as pool:
            futures = [pool.submit(self._make_transition, i, seg, dims) for i, seg in enumerate(video_segments)]
            processed_segments = [f.result() for f in futures]
        # Running several encodes at once can exhaust memory: try each failed pair again on its own.
        processed_segments = [p or self._make_transition(i, seg, dims)
                              for i, (seg, p) in enumerate(zip(video_segments, processed_segments))]
        self.rendered = [s['avatar_video']['segment_data'] for s, p in zip(video_segments, processed_segments) if p]
        processed_segments = [p for p in processed_segments if p]
        if not processed_segments:
            raise Exception("No segments processed successfully")

        concat_file = os.path.join(self.temp_dir, f"concat_{uuid.uuid4().hex[:8]}.txt")
        with open(concat_file, 'w') as f:
            for segment_path in processed_segments:
                f.write(f"file '{os.path.abspath(segment_path)}'\n")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        base = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_file]
        unfinished = os.path.join(self.temp_dir, "final.mp4")  # moved into place only once complete
        copy_cmd = base + ["-c", "copy", "-movflags", "+faststart", unfinished]
        reencode_cmd = base + ["-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
                               "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
                               "-map", "0:v:0", "-map", "0:a:0", "-movflags", "+faststart", unfinished]
        try:
            with media.timed("final_concat"):
                try:
                    media.run_media(copy_cmd)
                except subprocess.CalledProcessError as e:
                    logger.warning(f"Stream-copy concat failed ({e.stderr[-200:]}); re-encoding instead")
                    media.run_media(reencode_cmd)
            shutil.move(unfinished, output_path)
            logger.info(f"[COMPOSER] Final video created: {output_path}")
            return output_path
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg composition failed: {e.stderr}")
            raise Exception(f"Video composition failed: {e.stderr}")

    def _trim_avatar_audio_silence(self, video_path: str) -> str:
        """Trim trailing silence from avatar video"""
        try:
            detect_cmd = [
                "ffmpeg", "-i", video_path,
                "-af", "silencedetect=noise=-30dB:duration=0.5",
                "-f", "null", "-", "-hide_banner"
            ]
            result = media.run_media(detect_cmd, check=False)
            starts = re.findall(r"silence_start: (-?[\d.]+)", result.stderr)
            ends = re.findall(r"silence_end: (-?[\d.]+)", result.stderr)
            # Only silence that lasts to the end is trimmed: the narrator may pause and then carry on.
            trailing = bool(starts) and (len(ends) < len(starts)
                                         or float(ends[-1]) >= media.get_video_duration(video_path) - 0.25)
            last_silence_start = float(starts[-1]) if trailing else 0.0

            if last_silence_start > 2.0:
                trimmed_path = video_path.replace('.mp4', '_trimmed.mp4')
                trim_cmd = [
                    "ffmpeg", "-y",
                    "-i", video_path,
                    "-t", str(last_silence_start + 0.5),
                    "-af", "afade=out:st={}:d=0.3".format(last_silence_start + 0.2),
                    "-c:v", "copy", "-c:a", "aac",
                    trimmed_path
                ]
                media.run_media(trim_cmd)
                os.remove(video_path)
                os.rename(trimmed_path, video_path)
                logger.info(f"[COMPOSER] Trimmed avatar video to {last_silence_start + 0.5:.1f}s")
        except Exception as e:
            logger.warning(f"Avatar trimming failed: {e}")
        return video_path
