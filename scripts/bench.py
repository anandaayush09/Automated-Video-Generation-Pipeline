"""Free benchmark of the local pipeline stages: no HeyGen credits, no Gemini calls.

For each video it times (1) audio extraction, (2) Whisper transcription, (3) clip cutting + composition
with a stored avatar clip standing in for HeyGen. Results go to Data/bench/results_<label>.json.

  python bench.py --label before                       # all videos in test_videos/
  python bench.py --label after --videos test_videos/basics.mp4
  python bench.py --label before --module-path Data/bench/baseline_code   # benchmark an older main.py
  python bench.py --compare before after               # per-stage % change

Run from the GenAI folder. Run once per code version; compare the two JSON files.
"""
import argparse
import glob
import json
import os
import platform
import shutil
import sys
import time
from collections import defaultdict

main = None  # imported in __main__ after --module-path is applied (lets us benchmark older code)

OUT_DIR = os.path.join("Data", "bench")
AVATAR = os.path.join(OUT_DIR, "avatar_sample.mp4")  # 640x360 stand-in for a HeyGen render
SEGMENT_POSITIONS = (0.2, 0.5, 0.8)  # where in the video the 3 fake "key segments" start
SEGMENT_SECONDS = 20.0


class FakeAvatarGenerator:
    """Stands in for HeyGenAvatarGenerator: copies the stored clip instead of calling the API."""

    def generate_avatar_video(self, script, output_path, avatar_id=None, voice_id=None, estimated_duration=None):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        shutil.copyfile(AVATAR, output_path)
        return output_path

    # Split API used by the parallel composer (same behaviour, no network).
    def submit(self, script, avatar_id=None, voice_id=None, estimated_duration=None):
        return {"script": script}

    def wait_and_download(self, handle, output_path):
        return self.generate_avatar_video(handle.get("script", ""), output_path)


def fake_segments(duration):
    segs = []
    for i, frac in enumerate(SEGMENT_POSITIONS):
        start = max(0.0, min(duration - SEGMENT_SECONDS, duration * frac))
        segs.append({
            "segment_index": i, "importance_score": 9 - i, "avatar_description": f"Bench narration {i}",
            "estimated_duration": 10, "script_complexity": "simple", "content_depth": "surface",
            "topic_summary": f"bench {i}", "why_important": "bench", "educational_value": "bench",
            "start_time": start, "end_time": start + SEGMENT_SECONDS, "original_text": "bench text here",
            "dynamic_length": True, "ai_optimized": True,
        })
    return segs


def sub_stage_totals(timings):
    totals = defaultdict(float)
    for stage, seconds in timings:
        totals[stage] += seconds
    return {k: round(v, 2) for k, v in totals.items()}


def bench_video(path):
    name = os.path.basename(path)
    duration = main.get_video_duration(path)
    row = {"video": name, "video_seconds": round(duration, 1)}
    wav = os.path.join(OUT_DIR, f"{name}.wav")

    t = time.perf_counter()
    main.extract_audio_with_ffmpeg(path, wav)
    row["extract_s"] = round(time.perf_counter() - t, 2)
    row["wav_mb"] = round(os.path.getsize(wav) / 1e6, 1)

    t = time.perf_counter()
    segments = main.transcribe_audio(wav)
    row["transcribe_s"] = round(time.perf_counter() - t, 2)
    row["segments"] = len(segments)
    row["words"] = sum(len(s["text"].split()) for s in segments)
    row["transcript"] = [s["text"].strip() for s in segments]
    os.remove(wav)

    main.TIMINGS.clear()
    cache = os.path.join(OUT_DIR, "avatar_cache_bench")
    shutil.rmtree(cache, ignore_errors=True)  # every video does the same work: no cache hits across videos
    main.AVATAR_CACHE_DIR = cache
    out = os.path.join(OUT_DIR, f"out_{name}")
    t = time.perf_counter()
    main.AvatarVideoComposer().create_narrated_video(
        original_video=path, analyzed_segments=fake_segments(duration),
        avatar_generator=FakeAvatarGenerator(), output_path=out)
    row["compose_s"] = round(time.perf_counter() - t, 2)
    row["compose_stages"] = sub_stage_totals(main.TIMINGS)
    row["out_seconds"] = round(main.get_video_duration(out), 1)
    row["out_mb"] = round(os.path.getsize(out) / 1e6, 1)
    row["total_s"] = round(row["extract_s"] + row["transcribe_s"] + row["compose_s"], 2)
    return row


def run(label, videos):
    t = time.perf_counter()
    main.get_whisper_model()  # load once, outside the timed stages
    load_s = round(time.perf_counter() - t, 2)
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for v in videos:
        print(f"== {v}", flush=True)
        row = bench_video(v)
        rows.append(row)
        print(f"   extract {row['extract_s']}s | transcribe {row['transcribe_s']}s ({row['segments']} segments) | "
              f"compose {row['compose_s']}s | total {row['total_s']}s", flush=True)
    result = {
        "label": label, "date": time.strftime("%Y-%m-%d %H:%M"), "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0], "machine": platform.platform(), "whisper_model_load_s": load_s,
        "videos": rows,
        "totals": {k: round(sum(r[k] for r in rows), 2) for k in ("video_seconds", "extract_s", "transcribe_s", "compose_s", "total_s")},
    }
    path = os.path.join(OUT_DIR, f"results_{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved {path}\nTOTALS {result['totals']}")


def pct(before, after):
    return "n/a" if not before else f"{100 * (after - before) / before:+.0f}%"


def compare(a, b):
    ra = json.load(open(os.path.join(OUT_DIR, f"results_{a}.json"), encoding="utf-8"))
    rb = json.load(open(os.path.join(OUT_DIR, f"results_{b}.json"), encoding="utf-8"))
    print(f"{a} ({ra['date']}) vs {b} ({rb['date']}), cpu_count {ra['cpu_count']}/{rb['cpu_count']}\n")
    print(f"{'video':44} {'stage':11} {a:>9} {b:>9} {'change':>8}")
    by_name = {r["video"]: r for r in rb["videos"]}
    for r in ra["videos"]:
        o = by_name.get(r["video"])
        if not o:
            continue
        for stage in ("extract_s", "transcribe_s", "compose_s", "total_s"):
            print(f"{r['video'][:44]:44} {stage[:-2]:11} {r[stage]:9.1f} {o[stage]:9.1f} {pct(r[stage], o[stage]):>8}")
        print(f"{'':44} {'segments':11} {r['segments']:9d} {o['segments']:9d} {pct(r['segments'], o['segments']):>8}")
    print()
    for stage in ("extract_s", "transcribe_s", "compose_s", "total_s"):
        x, y = ra["totals"][stage], rb["totals"][stage]
        print(f"TOTAL {stage[:-2]:11} {x:9.1f} {y:9.1f} {pct(x, y):>8}")
    video_s = ra["totals"]["video_seconds"]
    print(f"\nTranscription speed: {ra['totals']['transcribe_s'] / video_s:.2f}x real time before, "
          f"{rb['totals']['transcribe_s'] / video_s:.2f}x after (lower is faster)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    ap.add_argument("--module-path", help="folder containing the main.py to benchmark (default: this folder)")
    args = ap.parse_args()
    if args.module_path:
        sys.path.insert(0, os.path.abspath(args.module_path))
    if args.compare:
        compare(*args.compare)
    elif args.label:
        import main as _main
        main = _main
        run(args.label, args.videos or sorted(glob.glob(os.path.join("test_videos", "*.mp4"))))
    else:
        ap.error("give --label or --compare")
