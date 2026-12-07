"""The fixed image set of the vision references and goldens (ref/vision/*.png), drawn here so they carry no license:
a bar chart, a screenshot of text, a photo-like scene (gradients, shapes and noise), a tiny image (below min_pixels:
upscaled), a wide strip (aspect 8:1) and a transparent PNG (alpha composited over white). JPEG copies of the
first three (quality 90, the scene with EXIF orientation 6: shown rotated) measure the decoder difference: JPEG does
not decode to the same pixels in ImageIO and in PIL's libjpeg.

Usage: .venv-qwen4/bin/python vision_images.py   (rewrites ref/vision/; the PNGs are tracked)
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "vision")


def font(size):
    return ImageFont.load_default(size=size)


def chart():
    im = Image.new("RGB", (800, 500), "white")
    d = ImageDraw.Draw(im)
    d.text((240, 15), "Monthly sales (units)", fill="black", font=font(26))
    data = [("Jan", 120), ("Feb", 95), ("Mar", 160), ("Apr", 210), ("May", 180), ("Jun", 60)]
    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948"]
    x0, y0, bw = 90, 450, 90
    d.line((70, 60, 70, y0), fill="black", width=2); d.line((70, y0, 760, y0), fill="black", width=2)
    for v in range(0, 251, 50):
        y = y0 - v * 1.5
        d.text((25, y - 8), str(v), fill="black", font=font(14))
        d.line((66, y, 70, y), fill="black")
    for i, ((m, v), c) in enumerate(zip(data, colors)):
        x = x0 + i * 110
        d.rectangle((x, y0 - v * 1.5, x + bw, y0), fill=c)
        d.text((x + 28, y0 + 8), m, fill="black", font=font(16))
        d.text((x + 28, y0 - v * 1.5 - 22), str(v), fill="black", font=font(16))
    return im


def screenshot():
    im = Image.new("RGB", (1280, 720), (30, 30, 36))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1280, 34), fill=(52, 52, 60))
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse((14 + 24 * i, 10, 28 + 24 * i, 24), fill=c)
    d.text((560, 8), "build.log - Terminal", fill=(200, 200, 200), font=font(16))
    lines = [
        ("$ swift build -c release", (220, 220, 220)),
        ("Building for production...", (220, 220, 220)),
        ("[1/4] Compiling Ingot Vision.swift", (220, 220, 220)),
        ("[2/4] Compiling Ingot Prefill.swift", (220, 220, 220)),
        ("error: cannot find 'tokenCount' in scope", (240, 90, 90)),
        ("  --> Sources/Ingot/Vision.swift:42:17", (240, 90, 90)),
        ("warning: variable 'grid' was never mutated", (240, 200, 90)),
        ("Build failed after 12.4 seconds.", (240, 90, 90)),
        ("$ git status", (220, 220, 220)),
        ("On branch main, 3 files changed", (120, 200, 120)),
    ]
    for i, (t, c) in enumerate(lines):
        d.text((24, 60 + 34 * i), t, fill=c, font=font(22))
    return im


def scene():
    rng = np.random.default_rng(7)
    h, w = 768, 1024
    y = np.linspace(0, 1, h)[:, None]
    sky = np.stack([90 + 80 * y, 150 + 60 * y, 230 - 40 * y], -1) * np.ones((1, w, 1))
    img = sky.copy()
    ground = (np.arange(h)[:, None] > 500) * np.ones((1, w))
    img[ground > 0] = [70, 130, 60]
    noise = np.kron(rng.normal(0, 5, (h // 8, w // 8, 3)), np.ones((8, 8, 1)))  # blocky: a small PNG
    im = Image.fromarray(np.clip(img + noise, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.ellipse((780, 60, 900, 180), fill=(250, 220, 90))
    d.rectangle((200, 330, 460, 560), fill=(180, 60, 50))
    d.polygon([(180, 330), (330, 220), (480, 330)], fill=(110, 40, 30))
    d.rectangle((300, 450, 360, 560), fill=(90, 60, 40))
    d.rectangle((230, 370, 280, 420), fill=(200, 230, 250)); d.rectangle((380, 370, 430, 420), fill=(200, 230, 250))
    d.rectangle((640, 380, 660, 560), fill=(100, 70, 40)); d.ellipse((580, 280, 720, 420), fill=(40, 110, 40))
    return im


def table():
    im = Image.new("RGB", (900, 420), "white")
    d = ImageDraw.Draw(im)
    rows = [("Region", "Q1", "Q2", "Q3", "Q4"), ("North", "1,204", "1,310", "1,288", "1,502"),
            ("South", "980", "1,045", "1,120", "1,090"), ("East", "1,530", "1,498", "1,610", "1,705"),
            ("West", "760", "812", "905", "1,010"), ("Total", "4,474", "4,665", "4,923", "5,307")]
    for r, row in enumerate(rows):
        y = 20 + r * 64
        if r == 0:
            d.rectangle((20, y, 880, y + 64), fill=(220, 230, 245))
        for c, cell in enumerate(row):
            x = 20 + c * 172
            d.rectangle((x, y, x + 172, y + 64), outline=(120, 120, 120))
            d.text((x + 14, y + 20), cell, fill="black", font=font(22))
    return im


def code():
    im = Image.new("RGB", (1100, 560), (40, 42, 54))
    d = ImageDraw.Draw(im)
    src = ["def fib(n: int) -> int:", "    a, b = 0, 1", "    for _ in range(n):", "        a, b = b, a + b",
           "    return a", "", "print([fib(i) for i in range(10)])", "# expected: [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]"]
    for i, line in enumerate(src):
        d.text((20, 20 + 30 * i), f"{i + 1:2d}", fill=(98, 114, 164), font=font(20))
        d.text((70, 20 + 30 * i), line, fill=(248, 248, 242) if not line.startswith("#") else (98, 114, 164),
               font=font(20))
    return im


def document():
    im = Image.new("RGB", (1000, 1300), (252, 252, 250))
    d = ImageDraw.Draw(im)
    d.text((60, 50), "Meeting notes - 14 March", fill="black", font=font(34))
    body = ("Attendees: Ana, Bruno, Carla, Diego. The release is moved to 2 April because the migration tests "
            "failed on the staging cluster. Bruno will fix the index rebuild and rerun the suite by Friday. Carla "
            "owns the customer announcement; it must mention the 40 minute maintenance window starting at 06:00 UTC. "
            "Budget: the extra GPU hours cost 1,850 EUR, approved by Diego. Next meeting: 21 March at 10:30.")
    words, line, y = body.split(), "", 130
    for w in words:
        if len(line) + len(w) > 58:
            d.text((60, y), line, fill=(30, 30, 30), font=font(24)); y += 38; line = ""
        line += w + " "
    d.text((60, y), line, fill=(30, 30, 30), font=font(24))
    return im


def pie():
    im = Image.new("RGB", (700, 520), "white")
    d = ImageDraw.Draw(im)
    parts = [("Rent", 45, "#4e79a7"), ("Food", 25, "#f28e2b"), ("Transport", 15, "#e15759"), ("Other", 15, "#76b7b2")]
    a0 = 0
    for _name, v, c in parts:
        a1 = a0 + v * 3.6
        d.pieslice((40, 80, 420, 460), a0, a1, fill=c)
        a0 = a1
    d.text((200, 20), "Monthly budget", fill="black", font=font(28))
    for i, (name, v, c) in enumerate(parts):
        d.rectangle((460, 150 + 50 * i, 490, 180 + 50 * i), fill=c)
        d.text((505, 152 + 50 * i), f"{name} {v}%", fill="black", font=font(22))
    return im


def tiny():
    im = Image.new("RGB", (100, 60), (255, 255, 255))
    ImageDraw.Draw(im).ellipse((30, 10, 70, 50), fill=(0, 0, 200))
    return im


def strip():
    im = Image.new("RGB", (2000, 250), (245, 245, 235))
    d = ImageDraw.Draw(im)
    d.text((40, 90), "The quick brown fox jumps over the lazy dog 0123456789", fill=(20, 20, 20), font=font(56))
    return im


def transparent():
    im = Image.new("RGBA", (400, 300), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((50, 50, 200, 250), fill=(220, 30, 30, 255))
    d.ellipse((180, 80, 360, 260), fill=(30, 30, 220, 128))
    return im


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, f in [("chart", chart), ("screenshot", screenshot), ("scene", scene), ("tiny", tiny),
                    ("strip", strip), ("transparent", transparent), ("table", table), ("code", code),
                    ("document", document), ("pie", pie)]:
        im = f()
        im.save(os.path.join(OUT, f"{name}.png"), optimize=True)
        if name in ("chart", "screenshot", "scene"):
            exif = Image.Exif()
            if name == "scene":
                exif[0x0112] = 6  # Orientation: rotate 90 clockwise to display
            im.save(os.path.join(OUT, f"{name}.jpg"), quality=90, exif=exif.tobytes())
        print(name)
