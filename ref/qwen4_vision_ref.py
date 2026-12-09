"""Reference for Qwen4 MoE with images (and Qwen3.6, the same tower): what ingot's vision path is compared against.

The parts and where each one comes from (pinned):
  - image loading: PIL (EXIF orientation applied, transparency composited over white, RGB uint8);
  - preprocessing: mlx-vlm 0.8.3's Qwen3VLImageProcessor (smart_resize to multiples of 32 between min and max pixels,
    PIL bicubic, (x/255 - 0.5)/0.5, the frame doubled in T, patches in 2x2 merge-block order: rows of 1536);
  - vision tower: mlx-vlm 0.8.3's Qwen3-VL VisionModel (what Qwen3.5/3.6/4 reuse) with the official bf16 weights;
  - language model: mlx-lm PR #2140 (qwen4_exp, through qwen4_ref.py, as every Qwen4 reference) with the image rows of
    the input embeddings replaced by the tower's output and its RoPE replaced by the interleaved 3-axis mRoPE
    ([11, 11, 10] over the 64 rotary dimensions) at the positions of transformers 5.26.0's `get_rope_index`
    (`positions` below): text advances by one, an image of llm grid (h, w) starting at s gets t = s, h = s + row,
    w = s + col, and the text after it continues at s + max(h, w). The QSA indexer's block keys take the rotation of
    the block's first token, as in transformers.

Run through qwen4_ref.py (the n-gram tables are read from the safetensors):
  .venv-qwen4/bin/python qwen4_ref.py qwen4_vision_ref.py MODE --model DIR --vision VIS --case CASE.json [...] ...
MODE:
  prompt  ids (each image's pad expanded), images (grid, first token, count), mRoPE positions and the uint8 resized
          image and fp32 patches of each image: what ingot's preprocessing must give bit for bit.
  tower   the tower's output per image (fp32 [tokens, 2048]).
  gen     greedy continuation (--n), as gen_ref.py.
  logits  logits of the last prompt row and --n forced steps (fp32 [n + 1, V]) for ingot-dev kl: the ids of --force,
          by default <out>/<case>_gen_f32.json (mode ref --f32 writes it; what ingot-dev vision --kl forces).
  ref     prompt + tower + gen, with the greedy's own logits (`<case>_logits*.npy`): what ingot-dev vision --kl
          reads. Several --case files in one process (the model loads once).
CASE.json: {"messages": [...OpenAI-style, image parts as {"type": "image", "image": "path"}...],
            "kwargs": {template kwargs}, "min_pixels": int, "max_pixels": int}
--tower-bits 8|4 quantizes the tower's linear layers (affine, group 64) as a precision study; --f32 runs every
activation (tower and language model) in fp32, and the tower on the CPU: MLX's fp32 matmuls on the GPU of this Mac
are not exact fp32 (relative error ~1e-4 against float64, 3e-7 on the CPU), which is the size of the differences
being measured in the tower.
--router (modes ref and logits): also each MoE layer's gate logits per row (`<case>_router*.npy`, fp32 [rows, L, E],
the rows of `<case>_logits*.npy`) for ingot-dev vision --kl --router-at.
--force-router FILE (mode logits): those rows' routers pick those experts, as logits_ref.py's --force-router (rows
1… the steps, 0 the prompt's last row, -k the row k before it).
"""
import argparse
import hashlib
import json
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (Qwen3VLImageProcessor, Qwen3VLVideoProcessor,
                                                         _timestamped_video_placeholder, _video_group_timestamps)
import mlx_vlm.models.qwen3_vl.vision as qwen3_vl_vision
from mlx_vlm.models.qwen3_vl.vision import VisionModel
from mlx_vlm.models.qwen4_moe.config import VisionConfig
from PIL import Image, ImageOps

from logits_ref import force_router, record_router

IMAGE_PAD, VIDEO_PAD = 248056, 248057  # Qwen4's; main() takes the model's own from its config.json
EOS = {248044, 248046}
MIN_PIXELS, MAX_PIXELS = 65536, 16777216  # preprocessor_config.json of Qwen/Qwen4-35B-A3B (and Qwen3.6)
VIDEO_MIN_PIXELS, VIDEO_MAX_PIXELS = 4096, 25165824  # its video_preprocessor_config.json: over the whole clip
VIDEO_WRAPPED = "<|vision_start|><|video_pad|><|vision_end|>"  # what the chat template writes for a video part


def load_rgb(path):
    """uint8 [H, W, 3]: EXIF orientation applied, alpha composited over white."""
    im = ImageOps.exif_transpose(Image.open(path))
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.array(im.convert("RGB"))


def preprocess(rgb, min_pixels, max_pixels):
    proc = Qwen3VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2,
                                 min_pixels=min_pixels, max_pixels=max_pixels)
    patches, thw = proc._process_one(np.transpose(rgb, (2, 0, 1)))
    h, w = thw[1] * 16, thw[2] * 16
    resized = Image.fromarray(rgb).resize((w, h), resample=Image.BICUBIC)
    return patches.astype(np.float32), thw, np.array(resized)


def positions(n, blocks, merge=2):
    """3 x n mRoPE positions (transformers' get_rope_index for one sequence): `blocks` are the (start, (t, h, w))
    of every vision block in prompt order, an image or one temporal group of a video (transformers splits a video's
    grid into t rows of (1, h, w), one block per "<t seconds>" marker)."""
    out, cur, i = [], 0, 0
    for start, (_t, h, w) in sorted(blocks):
        while i < start:
            out.append((cur, cur, cur)); cur += 1; i += 1
        lh, lw = h // merge, w // merge
        for r in range(lh):
            for c in range(lw):
                out.append((cur, cur + r, cur + c))
        i += lh * lw
        cur += max(lh, lw)
    while i < n:
        out.append((cur, cur, cur)); cur += 1; i += 1
    return np.array(out, dtype=np.int64).T


class MRoPE:
    """Interleaved mRoPE over the first `dims` dimensions (halves, as nn.RoPE's non-traditional), positions from
    POS[:, offset:offset + S] (rows before 0 or past the table: the 1D position, never read)."""
    POS = None
    SECTION = (11, 11, 10)

    def __init__(self, dims, base, scale=1.0):
        self.dims, self.base, self.scale = dims, base, scale
        half = dims // 2
        i = np.arange(half)
        axis = np.zeros(half, dtype=np.int64)
        axis[(i % 3 == 1) & (i < 3 * self.SECTION[1])] = 1
        axis[(i % 3 == 2) & (i < 3 * self.SECTION[2])] = 2
        self.axis = axis
        self.inv = (1.0 / (base ** (np.arange(0, dims, 2, dtype=np.float32) / dims))).astype(np.float32)

    def pos(self, offset, S):
        """[3, S] positions of rows offset..offset+S-1: the prompt's table, then (generated tokens) the row plus the
        prompt's delta (max position + 1 - prompt length); rows before 0 are in no block and never read."""
        rows = np.arange(offset, offset + S)
        if self.scale != 1.0:  # block keys: block b starts at row scale * b
            rows = (rows * self.scale).astype(np.int64)
        P = self.POS
        n = P.shape[1]
        after = rows + (int(P.max()) + 1 - n)
        return np.stack([np.where(rows < 0, rows, np.where(rows < n, P[a][np.clip(rows, 0, n - 1)], after))
                         for a in range(3)])

    def __call__(self, x, offset=0):
        S = x.shape[-2]
        p = self.pos(int(offset), S)  # [3, S]
        ang = p[self.axis].T.astype(np.float32) * self.inv[None]  # [S, half]
        cos, sin = mx.array(np.cos(ang)), mx.array(np.sin(ang))
        half = self.dims // 2
        xf = x.astype(mx.float32)
        x1, x2, rest = xf[..., :half], xf[..., half:self.dims], xf[..., self.dims:]
        out = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)
        return out.astype(x.dtype)


def patch_mrope(model):
    for layer in model.model.layers:
        a = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if a is None or not hasattr(a, "rope"):
            continue
        a.rope = MRoPE(a.rope.dims, a.rope.base)
        ix = a.indexer
        ix.rope = MRoPE(ix.rope.dims, ix.rope.base)
        ix.block_rope = MRoPE(ix.block_rope.dims, ix.block_rope.base, scale=ix.compress_ratio)


def load_tower(vis_path, bits, f32):
    cfg = json.load(open(os.path.join(os.path.dirname(vis_path), "config.json")))["vision_config"]
    vc = VisionConfig(**{k: v for k, v in cfg.items() if k in VisionConfig.__dataclass_fields__})
    tower = VisionModel(vc)
    w = {}
    for k, v in mx.load(vis_path).items():
        if not k.startswith("model.visual."):  # a toy keeps everything in one file
            continue
        k = k.replace("model.visual.", "")
        if k.endswith("patch_embed.proj.weight") and v.ndim == 5 and v.shape[1] == vc.in_channels:
            v = v.transpose(0, 2, 3, 4, 1)
        w[k] = v
    tower.load_weights(list(w.items()), strict=True)
    if bits:
        nn.quantize(tower, group_size=64, bits=bits,
                    class_predicate=lambda p, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0)
    tower.set_dtype(mx.float32 if f32 else mx.bfloat16)
    mx.eval(tower.parameters())
    return tower


def build(case, model_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    msgs, imgs, vids = [], [], []
    for m in case["messages"]:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if p.get("type") == "image":
                    imgs.append(p["image"]); parts.append({"type": "image"})
                elif p.get("type") == "video":
                    vids.append(p); parts.append({"type": "video"})
                else:
                    parts.append(p)
            m = dict(m, content=parts)
        msgs.append(m)
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **case.get("kwargs", {}))
    videos = [load_video_part(p, case) for p in vids]
    for v in videos:
        # One "<t.t seconds>" marker and vision block per temporal group, in the text before tokenizing (mlx-vlm's
        # processor); one pad per block here, expanded below.
        assert VIDEO_WRAPPED in text, "video parts and placeholders differ"
        text = text.replace(VIDEO_WRAPPED, _timestamped_video_placeholder(
            v["timestamps"], 1, "<|vision_start|>", "<|vision_end|>").replace("<|placeholder|>", "<|video_pad|>"), 1)
    ids = tok.encode(text, add_special_tokens=False)
    # The toys' tokenizer.json puts its added tokens on ids the padded vocabulary also uses, and the tokenizers
    # library moves them past it: back to the ids tokenizer.json gives them (no change for a real model).
    added = json.load(open(os.path.join(model_dir, "tokenizer.json")))["added_tokens"]
    remap = {tok.convert_tokens_to_ids(t["content"]): t["id"] for t in added}
    ids = [remap.get(t, t) for t in ids]
    mn, mxp = case.get("min_pixels", MIN_PIXELS), case.get("max_pixels", MAX_PIXELS)
    pre = [preprocess(load_rgb(p), mn, mxp) for p in imgs]
    # Expand each image's single pad into its token count, and each video group's into its own.
    out, k, spans, vk, vg = [], 0, [], 0, 0
    for t in ids:
        if t == IMAGE_PAD:
            thw = pre[k][1]
            n = thw[0] * thw[1] * thw[2] // 4
            spans.append((len(out), n)); out += [IMAGE_PAD] * n; k += 1
        elif t == VIDEO_PAD:
            v = videos[vk]
            n = v["thw"][1] * v["thw"][2] // 4
            v["spans"].append((len(out), n)); out += [VIDEO_PAD] * n
            vg += 1
            if vg == v["thw"][0]:
                vk, vg = vk + 1, 0
        else:
            out.append(t)
    assert k == len(pre), "image parts and pads differ"
    assert vk == len(videos) and vg == 0, "video groups and pads differ"
    return out, imgs, pre, spans, videos


def load_video_part(p, case):
    """A video part: {"video": "clip.mp4"} sampled as mlx-vlm's load_video does (cv2; fps, min/max frames), or
    {"video": [frame paths], "fps": F} (frames taken at F per second: the exact path, no decoder). Its frames resized
    and patched by mlx-vlm 0.8.3's Qwen3VLVideoProcessor, and the seconds of each temporal group."""
    from mlx_vlm.utils import load_video
    src = p["video"]
    if isinstance(src, str) and os.path.isdir(src):
        src = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith(".png"))
    if isinstance(src, list):
        frames = np.stack([load_rgb(f) for f in src]).transpose(0, 3, 1, 2)
        meta, fps, indices, source_fps = None, float(p.get("fps", 2.0)), list(range(len(src))), None
    else:
        frames, meta = load_video(src, fps=float(p.get("fps", 2.0)), max_frames=int(p.get("max_frames", 768)))
        fps, indices, source_fps = None, list(meta.frames_indices), float(meta.fps)
    mn = case.get("video_min_pixels", VIDEO_MIN_PIXELS)
    mxp = case.get("video_max_pixels", VIDEO_MAX_PIXELS)
    proc = Qwen3VLVideoProcessor(patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=mn, max_pixels=mxp)
    patches, thw = proc._process_one(frames)
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import _resize_video_frames
    resized = _resize_video_frames(frames, thw[1] * 16, thw[2] * 16).transpose(0, 2, 3, 1)
    stamps = _video_group_timestamps(thw[0], 2, fps or 2.0, meta)
    return {"src": src, "fps": fps, "source_fps": source_fps, "indices": indices, "patches": patches.astype(np.float32),
            "thw": [int(x) for x in thw], "resized": np.ascontiguousarray(resized), "timestamps": stamps, "spans": []}


def explicit_attention(q, k, v, scale, **_):
    """softmax(q·kᵀ·scale)·v in fp32, 1024 queries at a time: the fp32 reference's attention. mlx 0.32.5's fused
    scaled_dot_product_attention on the CPU returns wrong rows for some lengths (a 3000x3002 photo, 16128 patches:
    relative error 0.9 against this and against the GPU, and not the same between two runs)."""
    out = []
    for s in range(0, q.shape[2], 1024):
        a = (q[:, :, s:s + 1024] * scale) @ k.swapaxes(-1, -2)
        out.append(mx.softmax(a, axis=-1, precise=True) @ v)
        mx.eval(out[-1])
    return mx.concatenate(out, axis=2)


def run_tower(tower, patches, thw):
    """The tower's output for one image; fp32 towers run on the CPU (exact fp32, explicit attention)."""
    dt = tower.patch_embed.proj.weight.dtype
    dev = mx.cpu if dt == mx.float32 else mx.gpu
    fused = qwen3_vl_vision.ensure_fused_sdpa
    if dev == mx.cpu:
        qwen3_vl_vision.ensure_fused_sdpa = explicit_attention
    try:
        with mx.stream(dev):
            f = tower(mx.array(patches).astype(dt), mx.array([thw]))
            f = f[0] if isinstance(f, tuple) else f
            mx.eval(f)
    finally:
        qwen3_vl_vision.ensure_fused_sdpa = fused
    return f


def embeddings(model, tower, ids, pre, spans, videos=()):
    emb = model.model.embed_tokens(mx.array(ids)[None])
    feats = []
    for patches, thw, _ in pre:
        feats.append(run_tower(tower, patches, thw).astype(emb.dtype))
    for (s, n), f in zip(spans, feats):
        assert f.shape[0] == n
        emb[0, s:s + n] = f
    for v in videos:
        # The whole video through the tower at once (attention within each temporal group, as mlx-vlm's
        # cu_seqlens), its rows split by group into the groups' blocks.
        f = run_tower(tower, v["patches"], v["thw"]).astype(emb.dtype)
        o = 0
        for s, n in v["spans"]:
            emb[0, s:s + n] = f[o:o + n]; o += n
        assert o == f.shape[0]
    return emb, feats


def run_case(a, case_path, tower, model):
    os.makedirs(a.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(case_path))[0]
    case = json.load(open(case_path))
    ids, imgs, pre, spans, videos = build(case, os.path.expanduser(a.model))
    grids = [p[1] for p in pre]
    blocks = [(s, g) for (s, _n), g in zip(spans, grids)]
    blocks += [(s, (1, v["thw"][1], v["thw"][2])) for v in videos for s, _n in v["spans"]]
    MRoPE.POS = positions(len(ids), blocks)
    tag = ("_f32" if a.f32 else "") + (f"_t{a.tower_bits}" if a.tower_bits else "")
    if a.mode in ("prompt", "ref"):
        info = {"ids": ids, "min_pixels": case.get("min_pixels", MIN_PIXELS),
                "max_pixels": case.get("max_pixels", MAX_PIXELS), "images": [
            {"path": p, "grid_thw": g, "start": s, "tokens": n,
             "resized_sha256": hashlib.sha256(r.tobytes()).hexdigest(),
             "patches_sha256": hashlib.sha256(pt.tobytes()).hexdigest()}
            for p, (pt, g, r), (s, n) in zip(imgs, pre, spans)],
            "videos": [
            {"video": v["src"], "fps": v["fps"], "source_fps": v["source_fps"], "frames_indices": v["indices"],
             "grid_thw": v["thw"], "timestamps": v["timestamps"], "starts": [s for s, _n in v["spans"]],
             "tokens_per_group": v["spans"][0][1] if v["spans"] else 0,
             "video_min_pixels": case.get("video_min_pixels", VIDEO_MIN_PIXELS),
             "video_max_pixels": case.get("video_max_pixels", VIDEO_MAX_PIXELS),
             "resized_sha256": hashlib.sha256(v["resized"].tobytes()).hexdigest(),
             "patches_sha256": hashlib.sha256(v["patches"].tobytes()).hexdigest()} for v in videos],
            "positions": MRoPE.POS.tolist()}
        json.dump(info, open(os.path.join(a.out, f"{name}.json"), "w"))
        for i, (pt, _g, r) in enumerate(pre):
            np.save(os.path.join(a.out, f"{name}_img{i}_resized.npy"), r)
            np.save(os.path.join(a.out, f"{name}_img{i}_patches.npy"), pt)
        for i, v in enumerate(videos):
            np.save(os.path.join(a.out, f"{name}_vid{i}_resized.npy"), v["resized"])
            np.save(os.path.join(a.out, f"{name}_vid{i}_patches.npy"), v["patches"])
        print(name, len(ids), "tokens,", [(g, n) for g, (s, n) in zip(grids, spans)],
              [(v["thw"], v["timestamps"]) for v in videos], flush=True)
        if a.mode == "prompt":
            return
    if a.mode in ("tower", "ref"):
        for i, (pt, g, _) in enumerate(pre):
            f = run_tower(tower, pt, g)
            np.save(os.path.join(a.out, f"{name}_img{i}_tower{tag}.npy"), np.array(f.astype(mx.float32)))
        for i, v in enumerate(videos):
            f = run_tower(tower, v["patches"], v["thw"])
            np.save(os.path.join(a.out, f"{name}_vid{i}_tower{tag}.npy"), np.array(f.astype(mx.float32)))
        if a.mode == "tower":
            print(name, "tower", grids, flush=True)
            return
    emb, _ = embeddings(model, tower, ids, pre, spans, videos)
    mx.eval(emb)
    cache = make_prompt_cache(model)
    logits = None
    for s in range(0, len(ids), a.chunk):
        a.arm(s - (len(ids) - 1), len(ids[s:s + a.chunk]), len(ids))
        logits = model(mx.array(ids[s:s + a.chunk])[None], cache=cache, input_embeddings=emb[:, s:s + a.chunk])
        mx.eval(logits)
    # --router: the gate logits of each row next to its logits row (_router{tag}.npy, [rows, L, E]).
    routers = [a.take()] if a.take else []
    if a.mode in ("gen", "ref"):
        # Greedy; its logits (last prompt row and each step's) are those of forcing its own tokens.
        eos = EOS
        out, rows = [], [np.array(logits[0, -1].astype(mx.float32))]
        last = logits[0, -1]
        for _ in range(a.n):
            y = int(mx.argmax(last).item())
            out.append(y)
            if y in eos:
                break
            last = model(mx.array([[y]]), cache=cache)[0, -1]
            rows.append(np.array(last.astype(mx.float32)))
            if a.take:
                routers.append(a.take())
        json.dump({"ids": out}, open(os.path.join(a.out, f"{name}_gen{tag}.json"), "w"))
        if a.mode == "ref":
            np.save(os.path.join(a.out, f"{name}_logits{tag}.npy"), np.stack(rows[:len(out)]).astype(np.float32))
            if a.take:
                np.save(os.path.join(a.out, f"{name}_router{tag}.npy"),
                        np.stack(routers[:len(out)]).astype(np.float32))
        print(name, "gen", len(out), flush=True)
        return
    force = json.load(open(force_file(a, case_path)))["ids"][: a.n]
    rows = [np.array(logits[0, -1].astype(mx.float32))]
    for j, t in enumerate(force, 1):
        a.arm(j, 1, len(ids))
        rows.append(np.array(model(mx.array([[t]]), cache=cache)[0, -1].astype(mx.float32)))
        if a.take:
            routers.append(a.take())
    np.save(os.path.join(a.out, f"{name}_logits{tag}.npy"), np.stack(rows).astype(np.float32))
    if a.take:
        np.save(os.path.join(a.out, f"{name}_router{tag}.npy"), np.stack(routers).astype(np.float32))
    print(name, "logits", len(rows), flush=True)


def force_file(a, case_path):
    """Mode logits: the gen json whose ids are forced: --force, or <out>/<case>_gen_f32.json."""
    name = os.path.splitext(os.path.basename(case_path))[0]
    return a.force or os.path.join(a.out, f"{name}_gen_f32.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prompt", "tower", "gen", "logits", "ref"],
                    help="ref: prompt files, tower output, greedy and its logits in one pass")
    ap.add_argument("--model", required=True)
    ap.add_argument("--vision", required=True, help="safetensors with model.visual.* (config.json next to it)")
    ap.add_argument("--case", required=True, nargs="+")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--f32", action="store_true")
    ap.add_argument("--tower-bits", type=int, default=0)
    ap.add_argument("--force", help="gen json whose ids are forced (logits mode; default <out>/<case>_gen_f32.json)")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--router", action="store_true",
                    help="modes ref and logits: also the router gate logits per row (_router[_f32].npy)")
    ap.add_argument("--force-router", metavar="FILE",
                    help="mode logits: JSON {row: {layer: [experts]}}: those rows pick these experts (ingot's)")
    a = ap.parse_args()
    a.take, a.arm = None, lambda first, n, prompt: None
    if a.force_router and a.mode != "logits":
        ap.error("--force-router: mode logits only")
    if a.mode == "logits":
        for c in a.case:
            f = force_file(a, c)
            if not os.path.exists(f):
                ap.error(f"logits: no {f}" + ("" if a.force else " and no --force (mode ref --f32 writes it)"))
    global IMAGE_PAD, VIDEO_PAD, EOS
    cfg = json.load(open(os.path.join(os.path.expanduser(a.model), "config.json")))
    IMAGE_PAD = cfg.get("image_token_id", IMAGE_PAD)
    VIDEO_PAD = cfg.get("video_token_id", VIDEO_PAD)
    e = cfg.get("eos_token_id", cfg.get("text_config", {}).get("eos_token_id"))
    if e is not None:
        EOS = set(e) if isinstance(e, list) else {e}
    tower = model = None
    if a.mode != "prompt":
        tower = load_tower(os.path.expanduser(a.vision), a.tower_bits, a.f32)
    if a.mode in ("gen", "logits", "ref"):
        model, _ = load(os.path.expanduser(a.model))
        if a.f32:
            model.set_dtype(mx.float32)
        patch_mrope(model)
        if a.force_router:
            steps = len(json.load(open(force_file(a, a.case[0])))["ids"][: a.n])
            try:
                a.arm = force_router(model, json.load(open(a.force_router)), steps)
            except ValueError as e:
                ap.error(str(e))
        if a.router:
            a.take = record_router(model)
    for c in a.case:
        run_case(a, c, tower, model)


if __name__ == "__main__":
    main()
