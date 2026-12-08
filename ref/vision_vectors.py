"""Test vectors of ingot's image preprocessing (Tests/IngotTests/VisionPrepTests.swift), from the reference's own code
(qwen4_vision_ref.py: PIL and mlx-vlm 0.8.3): smart_resize sizes, PIL bicubic resizes of seeded random images (SHA-256
of the uint8 output), alpha compositing over white, mRoPE positions of prompts with images, and the video path
(mlx-vlm's _smart_resize_video, load_video's frame indices, the groups' timestamps and Qwen3VLVideoProcessor's
patches of seeded random clips).

Usage: .venv-qwen4/bin/python -I vision_vectors.py   (rewrites vision_vectors.json; tracked)
"""
import hashlib
import json
import os
import sys

import numpy as np
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (Qwen3VLVideoProcessor, _smart_resize_image,
                                                         _smart_resize_video, _video_group_timestamps)
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qwen4_vision_ref import IMAGE_PAD, positions  # noqa: E402


def sample_indices(total, source_fps, fps, min_frames, max_frames, frame_factor=2):
    """mlx-vlm 0.8.3's load_video indices without the file (its fps branch, copied)."""
    import math
    lo = math.ceil(min_frames / frame_factor) * frame_factor
    hi = math.floor(min(max_frames, total) / frame_factor) * frame_factor
    n = total / source_fps * fps
    n = min(max(n, lo), hi, total)
    n = math.floor(n / frame_factor) * frame_factor
    return np.linspace(0, total - 1, n).round().astype(int).tolist()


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
        blocks, i = [], 0
        for kind, v in layout:
            if kind == "i":
                blocks.append((i, (v[0], v[1] * 2, v[2] * 2)))
                i += v[0] * v[1] * v[2]
            else:
                i += v
        p = positions(len(ids), blocks)
        out["mrope"].append({"ids": ids, "grids": grids, "positions": p.tolist(),
                             "delta": int(p.max()) + 1 - len(ids)})
    out["video_resize"] = []
    for t, h, w, mn, mx in [(8, 240, 320, 4096, 25165824), (7, 150, 200, 4096, 25165824), (48, 192, 256, 4096, 25165824),
                            (600, 1080, 1920, 4096, 25165824), (2, 4000, 6000, 4096, 25165824), (4, 40, 40, 4096, 25165824),
                            (16, 600, 800, 4096, 1048576)]:
        rh, rw = _smart_resize_video(t, h, w, temporal_factor=2, factor=32, min_pixels=mn, max_pixels=mx)
        out["video_resize"].append({"t": t, "h": h, "w": w, "min": mn, "max": mx, "out": [rh, rw]})
    out["video_sample"] = []
    for total, src, fps, mnf, mxf in [(12, 2.0, 2.0, 4, 768), (300, 30.0, 2.0, 4, 768), (299, 29.97, 2.0, 4, 768),
                                      (5, 25.0, 2.0, 4, 768), (100000, 30.0, 2.0, 4, 768), (90, 30.0, 1.0, 4, 16),
                                      (7, 1.0, 2.0, 4, 768)]:
        out["video_sample"].append({"total": total, "source_fps": src, "fps": fps, "min_frames": mnf,
                                    "max_frames": mxf, "indices": sample_indices(total, src, fps, mnf, mxf)})
    out["video_times"] = []
    for count, fps in [(8, 2.0), (7, 2.0), (48, 4.0), (3, 0.5)]:
        gt = (count + 1) // 2
        out["video_times"].append({"count": count, "fps": fps, "times": _video_group_timestamps(gt, 2, fps, None)})
    for idx, src in [([0, 13, 27, 40, 54, 67, 81], 29.97), ([0, 15, 30, 45], 30.0)]:
        gt = (len(idx) + 1) // 2
        meta = {"frames_indices": idx, "fps": src}
        out["video_times"].append({"indices": idx, "source_fps": src,
                                   "times": _video_group_timestamps(gt, 2, 2.0, meta)})
    out["video_patches"] = []
    for seed, (t, w, h) in enumerate([(3, 70, 50), (4, 96, 64), (2, 40, 40)]):
        frames = np.stack([rand_image(200 + seed * 10 + k, w, h) for k in range(t)])
        proc = Qwen3VLVideoProcessor(patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=4096,
                                     max_pixels=25165824)
        patches, thw = proc._process_one(frames.transpose(0, 3, 1, 2))
        out["video_patches"].append({"seed": seed, "t": t, "w": w, "h": h, "frames": frames.reshape(-1).tolist(),
                                     "grid": [int(x) for x in thw],
                                     "sha256": hashlib.sha256(patches.astype(np.float32).tobytes()).hexdigest()})
    json.dump(out, open(os.path.join(HERE, "vision_vectors.json"), "w"), separators=(",", ":"))
    print("ok")


if __name__ == "__main__":
    main()
