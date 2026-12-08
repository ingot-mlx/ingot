"""Test vectors of ingot's image preprocessing (Tests/IngotTests/VisionPrepTests.swift), from the reference's own code
(qwen4_vision_ref.py: PIL and mlx-vlm 0.8.3): smart_resize sizes, PIL bicubic resizes of seeded random images (SHA-256
of the uint8 output), alpha compositing over white, and mRoPE positions of prompts with images.

Usage: .venv-qwen4/bin/python -I vision_vectors.py   (rewrites vision_vectors.json; tracked)
"""
import hashlib
import json
import os
import sys

import numpy as np
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import _smart_resize_image
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qwen4_vision_ref import IMAGE_PAD, positions  # noqa: E402


def rand_image(seed, w, h, alpha=False):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 256, (h, w, 4 if alpha else 3), dtype=np.uint8)
    return a


def main():
    out = {"smart_resize": [], "resize": [], "composite": [], "mrope": []}
    for h, w, mn, mx in [(500, 800, 65536, 4194304), (720, 1280, 65536, 4194304), (60, 100, 65536, 4194304),
                         (250, 2000, 65536, 4194304), (3002, 3000, 65536, 4194304), (5640, 8242, 65536, 16777216),
                         (1414, 2121, 65536, 1003520), (17, 3400, 65536, 4194304), (48, 48, 65536, 4194304),
                         (1080, 1920, 65536, 262144)]:
        rh, rw = _smart_resize_image(h, w, factor=32, min_pixels=mn, max_pixels=mx)
        out["smart_resize"].append({"h": h, "w": w, "min": mn, "max": mx, "out": [rh, rw]})
    for seed, (w, h, W, H) in enumerate([(37, 23, 64, 96), (90, 60, 32, 24), (64, 16, 64, 40), (50, 40, 20, 80),
                                         (77, 3, 25, 9), (19, 31, 224, 352),
                                         # Pillow runs the vertical pass first when the height shrinks by more than
                                         # twice what the width does: wider and shorter, both shorter, and the tie.
                                         (70, 52, 72, 40), (90, 60, 80, 30), (90, 60, 80, 40)]):
        a = rand_image(seed, w, h)
        r = np.array(Image.fromarray(a).resize((W, H), resample=Image.BICUBIC))
        out["resize"].append({"seed": seed, "w": w, "h": h, "W": W, "H": H,
                              "input": a.reshape(-1).tolist(),
                              "input_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
                              "sha256": hashlib.sha256(r.tobytes()).hexdigest()})
    a = rand_image(100, 16, 16, alpha=True)
    im = Image.fromarray(a, "RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    c = np.array(Image.alpha_composite(bg, im).convert("RGB"))
    out["composite"] = {"rgba": a.reshape(-1).tolist(), "rgb": c.reshape(-1).tolist()}
    for layout in [[("t", 5), ("i", (1, 4, 6)), ("t", 7)], [("i", (1, 2, 2)), ("t", 3)],
                   [("t", 2), ("i", (1, 6, 2)), ("t", 1), ("i", (1, 2, 8)), ("t", 4)]]:
        ids, grids = [], []
        for kind, v in layout:
            if kind == "t":
                ids += [1] * v
            else:
                ids += [IMAGE_PAD] * (v[0] * v[1] * v[2])
                grids.append([v[0], v[1] * 2, v[2] * 2])
        p = positions(ids, grids)
        out["mrope"].append({"ids": ids, "grids": grids, "positions": p.tolist(),
                             "delta": int(p.max()) + 1 - len(ids)})
    json.dump(out, open(os.path.join(HERE, "vision_vectors.json"), "w"), separators=(",", ":"))
    print("ok")


if __name__ == "__main__":
    main()
