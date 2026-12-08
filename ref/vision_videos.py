"""The video set of the vision references and goldens, as frame lists (PNG; the exact path: no decoder in between).

Drawn here, so they carry no license (ref/vision/videos/<name>/NNN.png, tracked):
  counter  a digit counting 1..8 on a coloured card, 8 frames (320x240)
  ball     a red ball crossing a grid left to right, 12 frames (480x320)
  slides   three text slides, 4 frames each (640x360)
  odd      7 frames (odd: the processor repeats the last one), a growing bar (200x150)
  long     48 frames of a clock hand turning, small (256x192): many temporal groups
From the public-domain photos of the KL set (vision_photos.py; out/vision-videos/<name>/, not tracked):
  pan      a window panning across earthrise, 16 frames (800x600)
  zoom     zooming into the canyon, 12 frames (960x640)
  sweep    a window sweeping the Great Wave, 10 frames (720x480)
And one H.264 file made from `ball` (ref/vision/videos/ball.mp4, tracked) for the decoder difference: an .mp4
decodes to other pixels in AVFoundation (ingot) and in cv2's FFmpeg (the reference), as JPEG does.

Usage: .venv-qwen4/bin/python vision_videos.py   (rewrites ref/vision/videos and out/vision-videos)
"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "vision", "videos")
OUT_PHOTO = os.path.join(HERE, "out", "vision-videos")
PHOTOS = os.path.join(HERE, "out", "vision-photos")


def font(size):
    return ImageFont.load_default(size=size)


def counter():
    cols = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7"]
    for i in range(8):
        im = Image.new("RGB", (320, 240), cols[i])
        d = ImageDraw.Draw(im)
        d.text((130, 70), str(i + 1), fill="white", font=font(96))
        yield im


def ball():
    for i in range(12):
        im = Image.new("RGB", (480, 320), "white")
        d = ImageDraw.Draw(im)
        for x in range(0, 480, 40):
            d.line((x, 0, x, 320), fill="#dddddd")
        for y in range(0, 320, 40):
            d.line((0, y, 480, y), fill="#dddddd")
        cx = 30 + i * 38
        d.ellipse((cx - 22, 138, cx + 22, 182), fill="#d62728")
        yield im


def slides():
    texts = [("Quarterly review", "Revenue up 12 %"), ("Next steps", "Hire two engineers"),
             ("Questions?", "Thank you")]
    for title, body in texts:
        for _ in range(4):
            im = Image.new("RGB", (640, 360), "#f4f4f4")
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 640, 70), fill="#1f3b70")
            d.text((24, 16), title, fill="white", font=font(36))
            d.text((40, 160), body, fill="black", font=font(40))
            yield im


def odd():
    for i in range(7):
        im = Image.new("RGB", (200, 150), "black")
        d = ImageDraw.Draw(im)
        d.rectangle((20, 60, 20 + (i + 1) * 22, 90), fill="#2ca02c")
        yield im


def long():
    for i in range(48):
        im = Image.new("RGB", (256, 192), "white")
        d = ImageDraw.Draw(im)
        d.ellipse((48, 16, 208, 176), outline="black", width=4)
        a = 2 * math.pi * i / 48 - math.pi / 2
        d.line((128, 96, 128 + 70 * math.cos(a), 96 + 70 * math.sin(a)), fill="#1f77b4", width=6)
        yield im


def window(photo, n, size, path):
    """n crops of `size` along `path(t)` = (cx, cy, scale) in [0, 1] of the photo, t from 0 to 1; Lanczos."""
    src = Image.open(os.path.join(PHOTOS, photo + ".png")).convert("RGB")
    W, H = src.size
    for i in range(n):
        cx, cy, s = path(i / (n - 1))
        w, h = W * s, W * s * size[1] / size[0]
        box = (cx * W - w / 2, cy * H - h / 2, cx * W + w / 2, cy * H + h / 2)
        yield src.resize(size, Image.LANCZOS, box=box)


def save(name, frames, root):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    paths = []
    for i, im in enumerate(frames):
        p = os.path.join(d, f"{i:03d}.png")
        im.save(p)
        paths.append(p)
    return paths


def mp4(name, paths, fps=2):
    """An H.264 .mp4 of the frames, written by cv2 through AVFoundation (macOS): a file both decoders read."""
    import cv2
    first = cv2.imread(paths[0])
    out = os.path.join(OUT, name + ".mp4")
    if os.path.exists(out):
        os.remove(out)
    w = cv2.VideoWriter(out, cv2.CAP_AVFOUNDATION, cv2.VideoWriter_fourcc(*"avc1"), fps,
                        (first.shape[1], first.shape[0]))
    for p in paths:
        w.write(cv2.imread(p))
    w.release()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, gen in [("counter", counter), ("ball", ball), ("slides", slides), ("odd", odd), ("long", long)]:
        paths = save(name, gen(), OUT)
        if name == "ball":
            mp4(name, paths)
    if os.path.isdir(PHOTOS):
        save("pan", window("earthrise", 16, (800, 600), lambda t: (0.3 + 0.4 * t, 0.5, 0.45)), OUT_PHOTO)
        save("zoom", window("canyon", 12, (960, 640), lambda t: (0.5, 0.55, 0.9 - 0.5 * t)), OUT_PHOTO)
        save("sweep", window("wave", 10, (720, 480), lambda t: (0.25 + 0.5 * t, 0.45, 0.5)), OUT_PHOTO)
    else:
        print(f"{PHOTOS} missing: run vision_photos.py first (the photo clips are skipped)")
    print("ok")
