"""Public-domain photos for the vision KL set (not tracked): downloaded from Wikimedia Commons at pinned files,
checked by SHA-256, and saved as PNG in out/vision-photos/ so ingot (ImageIO) and the reference (PIL) read the same
pixels (JPEG decoders differ). The big ones stay above 4 MP (they go through ingot serve's pixel cap); the others
are reduced to ≤ 1600 px on the long side with PIL's Lanczos (deterministic).

Usage: .venv-qwen4/bin/python -I vision_photos.py [DIR]
DIR: the original files already downloaded (for example with curl, when Wikimedia rate-limits urllib); still
checked by SHA-256.
"""
import hashlib
import os
import sys
import urllib.parse
import time
import urllib.error
import urllib.request

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "vision-photos")
BASE = "https://upload.wikimedia.org/wikipedia/commons/"
# name, path under commons, sha256, max long side (0: as is). NASA photos and an 1831 woodblock print: public domain.
PHOTOS = [
    ("earth", "9/97/The_Earth_seen_from_Apollo_17.jpg",
     "51049ed4e34514880bfbe39d34e2dd2c56e31f55919e7f4f0b34ef1698cb9f50", 0),
    ("earthrise", "a/a8/NASA-Apollo8-Dec24-Earthrise.jpg",
     "24fd2a4f833534ca6741ed96d03b028ac1d8fda2cd129ded4d208535f541d4da", 0),
    ("aldrin", "9/98/Aldrin_Apollo_11_original.jpg",
     "17c8216d846ff88b8e8ec8053418cae46028ee95d54c39e21c3b40de125110de", 1600),
    ("canyon", "a/aa/Dawn_on_the_S_rim_of_the_Grand_Canyon_%288645178272%29.jpg",
     "1ed5103af445bba7a83b49006b4a7d6911da90d00b7ed8d10da798cf5b6d38fa", 0),
    ("wave", "0/0d/Great_Wave_off_Kanagawa2.jpg",
     "9bf636031af28964ced1028bf72f57fa50a9b04f7e62549d61d75eb385f649cb", 1600),
]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, path, sha, side in PHOTOS:
        png = os.path.join(OUT, name + ".png")
        if os.path.exists(png):
            continue
        local = os.path.join(sys.argv[1], urllib.parse.unquote(os.path.basename(path))) if len(sys.argv) > 1 else ""
        req = urllib.request.Request(BASE + path, headers={"User-Agent": "ingot-vision-ref/1.0"})
        for attempt in range(6):  # Wikimedia answers 429 to quick successive downloads
            try:
                data = open(local, "rb").read() if os.path.exists(local) else urllib.request.urlopen(req, timeout=120).read()
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 5:
                    raise
                time.sleep(15 * (attempt + 1))
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise SystemExit(f"{name}: sha256 {got}, expected {sha}")
        tmp = os.path.join(OUT, name + ".jpg")
        open(tmp, "wb").write(data)
        im = Image.open(tmp).convert("RGB")
        if side and max(im.size) > side:
            s = side / max(im.size)
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
        im.save(png)
        os.remove(tmp)
        print(name, im.size)
