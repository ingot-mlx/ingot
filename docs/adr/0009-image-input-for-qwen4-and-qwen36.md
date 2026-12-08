# 9. Image input for Qwen4 and Qwen3.6: their vision tower in bf16, mRoPE positions and image keys in the prefix cache

Status: Accepted

## Context

Qwen4-35B-A3B and Qwen3.6-35B-A3B ship the same vision tower (the Qwen3-VL ViT: 27 blocks of width 1152, 16 heads
of 72, 2D RoPE, learned positions, a 2×2 merger to the language model's hidden size) and the same interleaved 3-axis
mRoPE ([11, 11, 10] over the 64 rotary dimensions). The MLX conversions the engine runs drop the tower. Output stays
text; the input gains images in `ingot serve`'s OpenAI chat API.

## Decision

- **Weights:** the official bf16 tower, copied as it is into a variant of the calibrated model (`model-vision.safetensors`,
  `model.visual.*` names; mlx-calib's `vision` command) next to the unchanged language weights. bf16 because the tower
  is very sensitive: at 8 bits it alone already moves the next-token KL with images past 0.01.
- **Reference** (`ref/qwen4_vision_ref.py`): mlx-vlm 0.8.3 for the preprocessing and the tower, mlx-lm's `qwen4_exp`
  (ADR 8) for the language model with the image rows in its input embeddings and its RoPE replaced by mRoPE at the
  positions of transformers 5.26.0's `get_rope_index`. The fp32 tower runs on the CPU: MLX's fp32 matmuls on the GPU
  have a relative error of ~1e-4, the size of what is being measured.
- **Preprocessing** (`ImagePrep.swift`): the reference's byte for byte on PNG (ImageIO decoding, EXIF orientation,
  alpha over white as PIL, smart_resize, PIL's bicubic rewritten in fixed point). JPEG decodes differently in ImageIO
  and libjpeg; that difference is measured and capped in the CI instead of chasing it. Images go up to 4 MP by
  default (`--image-max-pixels`, up to the model's 16.7 MP): the only difference with the reference, logged when it
  applies.
- **Tower** (`VisionTower.swift`, `zv_vision.metal`): bf16 weights, fp32 residual stream, the matmuls on NAX with
  compensated half inputs (high and low halves, two passes) and q·k compensated in the attention; the matmuls and
  the MLP go through the rows in chunks of 4096. Its output is within ~3e-4 (relative) of the fp32 tower.
- **Prefill:** the tower's rows replace the image tokens' embeddings (the n-gram PLE still reads the pad ids, as
  transformers). Every rotating kernel reads the prompt's positions from one table (`RopePositions`, mp[0] = (mlen,
  delta)): a text prompt has (0, 0) and the same angles as before; with images, the prompt's 3-axis positions and
  `slot + delta` after it. The QSA block keys rotate with their first token's position, as transformers. The drafter
  keeps its 1D positions (verification makes it exact). Image rows only go through the prefill.
- **Prefix cache:** the engine's ids carry each image token as a key word (high bit set, derived from the SHA-256 of
  the image's preprocessed input): a different image never matches, the same one does, in the live state, snapshots
  and entries alike; the model reads them as the pad token. Cuts may fall inside an image (they are 64-aligned for
  exactness, and with a short question after it there is no aligned cut past the image): the prompt still has to read
  those images' rows, so the engine keeps the tower's output of the latest images (one image at the pixel cap, 32 MB
  at 4 MP, counted by the plan) and reuses it by key; the tower is deterministic, so this is bit-exact.
- **Video:** the reference is mlx-vlm 0.8.3's (Qwen3VLVideoProcessor, load_video, the processor's timestamps): a
  file sampled at 2 frames per second (4-768 frames, even, indices linspace(0, total − 1, n) rounded half to even), a
  smart_resize over the whole clip (T·h·w within 4096 – 25,165,824 pixels), every frame resized as an image, and the
  frames in temporal groups of two (an odd count repeats the last). The prompt gets one "<s.s seconds>" marker and one
  vision block per group, written into the rendered text before tokenizing as the processor does, and transformers'
  get_rope_index gives each group the positions of an image of t = 1. The tower's attention runs within each group
  (cu_seqlens per group) and its positions repeat per group, so each group is one tower input like an image (two
  frames instead of one doubled): the tower, the positions, the prefix cache's keys (one per group, flagged as video)
  and the kept rows treat it as an image, and the tower's work never exceeds one group's. Two differences, written in
  the CHANGELOG: a frame stays within the server's image cap (the processor would let a 2-frame clip take 12.6 MP per
  frame), and files are decoded by AVFoundation (cv2's FFmpeg in the reference: other pixels, measured); frame lists
  are exact.
- **Exactness** (ADR 2): bit-exact between ingot's paths with images (batched vs chained prefill, cache hit vs miss,
  serve vs ingot-dev), goldens for a fixed image set, and the mean next-token KL against the fp32 reference below
  0.01 over ~16 images × 64 forced tokens, with the p99, the maximum, the top-1 agreement and every position over 0.1
  with the reference's top-1 margin reported (some first tokens are ties that no tower short of bit-exact settles).

## Alternatives considered

- **8-bit or 4-bit tower:** 0.42 or 0.63 GB less, but past the KL budget on its own (chart: 0.018 at 8 bits).
- **mlx-vlm as the whole reference:** it has `qwen4_moe`, but its n-gram tables are laid out differently from the
  MLX checkpoint the engine and mlx-lm read.
- **Plain half inputs in the tower:** half the matmul time, 10 times the error (relative 2.5-5e-3).
- **Images in the verification path and joint rounds:** not needed (an image is hundreds of tokens) and the joint
  rounds would need one position delta per row; a model with a tower serves one conversation at a time.

## Consequences

- The tower takes 0.90 GB of weights and ~0.7 GB of work at 4 MP from the expert cache (`ingot plan` shows it).
- Every rotating kernel takes one more buffer (the position table); without images it is a 16-byte zero table.
- Video reuses the tower, the positions, the keys and the kept rows (up to one video at its cap, 100 MB at 12,288
  tokens); its prompt costs the same tokens as the model's processor gives.
