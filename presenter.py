"""A drawn presenter for the local narrator: an original cartoon character, drawn in code, whose mouth
follows how loud the speech is and who blinks now and then. No real person, no downloads, no account."""
import array
import math
import os
import shutil

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 640, 360
FPS = 25
SAMPLE_RATE = 16000  # of the audio the mouth is read from
SMOOTH = 3  # draw this many times larger, then shrink: smooth edges
BLINK_EVERY = 90  # frames, a little under four seconds
BLINK_FRAMES = 3
SILENCE = 300  # root-mean-square of 16-bit samples below which the mouth stays shut

BACKGROUND, HALO = (31, 42, 68), (46, 60, 96)
SKIN, SHADE, HAIR = (238, 188, 150), (214, 160, 124), (58, 40, 32)
SHIRT, COLLAR = (42, 157, 143), (233, 241, 240)
EYE, DARK, LIPS, TONGUE = (255, 255, 255), (38, 30, 34), (122, 46, 58), (214, 108, 117)


def mouth_levels(audio: bytes) -> list:
    """One mouth opening (0 shut to 3 wide) per video frame, from 16-bit mono audio at SAMPLE_RATE."""
    samples = array.array("h")
    samples.frombytes(audio[:len(audio) // 2 * 2])
    step = SAMPLE_RATE // FPS
    loudness = []
    for start in range(0, len(samples), step):
        piece = samples[start:start + step]
        loudness.append(math.sqrt(sum(v * v for v in piece) / len(piece)))
    if not loudness:
        return []
    loud = sorted(loudness)[int(0.95 * (len(loudness) - 1))]  # one click must not set the scale
    levels = []
    for value in loudness:
        if value < SILENCE or value < 0.1 * loud:
            levels.append(0)
        else:
            levels.append(1 if value < 0.4 * loud else 2 if value < 0.7 * loud else 3)
    return levels


def is_blinking(frame: int) -> bool:
    return frame % BLINK_EVERY >= BLINK_EVERY - BLINK_FRAMES


def draw_frame(mouth: int, eyes_open: bool) -> Image.Image:
    image = Image.new("RGB", (WIDTH * SMOOTH, HEIGHT * SMOOTH), BACKGROUND)
    draw = ImageDraw.Draw(image)

    def box(left, top, right, bottom):
        return [left * SMOOTH, top * SMOOTH, right * SMOOTH, bottom * SMOOTH]

    def points(*pairs):
        return [(x * SMOOTH, y * SMOOTH) for x, y in pairs]

    draw.ellipse(box(170, 20, 470, 320), fill=HALO)
    draw.rounded_rectangle(box(196, 276, 444, 420), radius=70 * SMOOTH, fill=SHIRT)
    draw.rounded_rectangle(box(296, 232, 344, 292), radius=18 * SMOOTH, fill=SHADE)
    draw.polygon(points((290, 274), (320, 300), (296, 312)), fill=COLLAR)
    draw.polygon(points((350, 274), (320, 300), (344, 312)), fill=COLLAR)

    draw.ellipse(box(232, 156, 258, 190), fill=SKIN)  # ears
    draw.ellipse(box(382, 156, 408, 190), fill=SKIN)
    draw.ellipse(box(244, 72, 396, 262), fill=SKIN)
    draw.chord(box(238, 60, 402, 200), start=180, end=360, fill=HAIR)
    draw.ellipse(box(240, 96, 268, 158), fill=HAIR)
    draw.ellipse(box(372, 96, 398, 158), fill=HAIR)
    draw.ellipse(box(262, 80, 350, 136), fill=HAIR)  # a swept fringe

    for centre in (290, 350):
        draw.arc(box(centre - 18, 142, centre + 18, 166), start=215, end=325, fill=HAIR, width=4 * SMOOTH)
        if eyes_open:
            draw.ellipse(box(centre - 13, 160, centre + 13, 180), fill=EYE)
            draw.ellipse(box(centre - 6, 164, centre + 6, 176), fill=DARK)
            draw.ellipse(box(centre - 3, 166, centre + 1, 170), fill=EYE)
        else:
            draw.arc(box(centre - 13, 158, centre + 13, 176), start=20, end=160, fill=DARK, width=3 * SMOOTH)
    draw.arc(box(309, 178, 331, 204), start=20, end=110, fill=SHADE, width=3 * SMOOTH)  # nose

    if mouth == 0:
        draw.arc(box(296, 196, 344, 228), start=30, end=150, fill=LIPS, width=4 * SMOOTH)
    else:
        half_width, height = {1: (15, 9), 2: (19, 19), 3: (22, 29)}[mouth]
        draw.ellipse(box(320 - half_width, 214, 320 + half_width, 214 + height), fill=LIPS)
        if mouth == 3:
            draw.chord(box(308, 228, 332, 244), start=0, end=180, fill=TONGUE)
    return image.resize((WIDTH, HEIGHT), Image.LANCZOS)


def write_frames(levels: list, folder: str) -> str:
    """Write one numbered picture per video frame into folder; returns the pattern ffmpeg reads them by."""
    drawings = {}
    for frame, mouth in enumerate(levels or [0]):
        key = (mouth, not is_blinking(frame))
        if key not in drawings:
            drawings[key] = os.path.join(folder, f"drawing_{mouth}_{int(key[1])}.png")
            draw_frame(*key).save(drawings[key])
        shutil.copyfile(drawings[key], os.path.join(folder, f"frame_{frame:05d}.png"))
    return os.path.join(folder, "frame_%05d.png")
