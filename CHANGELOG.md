# Changelog

All notable changes to ingot, newest first. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and ingot follows [Semantic Versioning](https://semver.org/)
in the 0.x series (see "Versions and releases" in `docs/development.md`).

## [Unreleased]

### Added

- Video input for the same models: `ingot serve` takes `video_url` content parts (a video file: MP4, MOV or whatever
  AVFoundation decodes; `data:` URLs, and files or http(s) when URLs are allowed) and `video` parts with a list of
  frame URLs and an `fps`. A file is sampled as the model's processor does (2 frames per second, between 4 and 768
  frames); each pair of frames is one block of the prompt with its time before it (`<1.2 seconds>`), and the tower
  runs one pair at a time. `--video-fps`, `--video-max-frames` and `--video-max-pixels` (the whole clip's pixels,
  default the model's 25,165,824) lower the model's limits; **a frame is also kept within `--image-max-pixels`**,
  which the model's processor does not do (a short clip at a high resolution), and the server logs every video its
  caps reduce. A video sent again resumes from the prefix cache and reuses the tower's rows, as an image does.
  AVFoundation decodes a file to slightly different pixels than the reference's decoder (mean |diff| 0.96 on an
  H.264 test clip); frame lists are exact.

- Image input for Qwen4-35B-A3B (and any Qwen3.5/3.6/4 checkpoint that carries its vision tower, `vision_config` and
  `model.visual.*`): `ingot serve` takes OpenAI `image_url` (and `input_image`) content parts in user and tool
  messages, as `data:` URLs or, when it listens on loopback (or with `--allow-image-urls`), `http(s)://`, `file://`
  URLs and absolute paths; `detail: "low"` caps an image at 512 × 512. `ingot run --image FILE[,FILE…]`. The output
  is still text. The tower runs in bf16 on the GPU (0.90 GB, counted by `ingot plan`, which says how much expert
  cache it takes); the same image sent again (another question, an agent's next turn) resumes from the prefix cache
  and reuses the tower's output of the last image instead of running the tower again (a 4 MP image takes ~25 s of
  tower on an M6), another image never does. The model is a checkpoint with the tower: mlx-calib's `vision`
  subcommand adds the official tower (bf16) to a calibrated text checkpoint, language weights unchanged. `--no-vision`
  loads the text model only.
- `--image-max-pixels N` (`ingot serve`, `ingot run`): images larger than N pixels are scaled down to it (default
  4,194,304, i.e. 4 MP). **This differs from the model's own preprocessing**, which goes up to 16.7 MP (16,384 image
  tokens and ~1 GB of tower work per image); the server logs a line for every image the cap reduces further than the
  model would. Raise it up to 16777216 to match the model exactly.
- `ingot-dev vision --model DIR --case FILE`: the image preprocessing and the vision tower of a Qwen3-VL-style
  checkpoint (Qwen4, Qwen3.6 with `vision_config` and `model.visual.*`) against `ref/qwen4_vision_ref.py` (mlx-vlm
  0.8.3): the resized pixels byte for byte and the tower's relative error against the fp32 tower. `ingot-dev vision
  --kl --cases …` gives the next-token KL against the fp32 reference with images; `--ref-tower` feeds the reference's
  own tower rows, leaving the language model's share.
- `ingot-dev kl --ref mlx|mlx-f32` and `ingot-dev vision --kl`: `--router-at P[,P…]` prints, at those decode
  positions of Qwen4 MoE, each layer's router top-k experts and logits for ingot and the fp32 reference, the first
  layer where the experts differ with the reference gap between the experts ingot exchanged (and the Kth − K+1th
  margin) against mlx-lm bf16's own router error, the first differing layer beyond that error, and the first layer
  where ingot's router error exceeds mlx-lm bf16's. The references come from `ref/logits_ref.py --router`
  and `ref/qwen4_vision_ref.py --router`; `ref/kl_npy.py --at P,…` gives mlx-lm bf16's own KL at those positions;
  `--force-router FILE` in both reference scripts forces chosen experts per row and layer, to tell a flip carried by
  earlier near-ties from one at its own layer, also on the prompt's rows (rows 0 and below, 0 the prompt's last);
  `--router-spec DIR` writes ingot's experts at every prompt row and step in `--force-router`'s format.
  `qwen4_vision_ref.py logits` forces `<out>/<case>_gen_f32.json` when `--force` is not given.

### Changed

- The vision tower is up to 3.9 times faster on large images (on an M6: 4 MP 23.4 → 6.0 s, 1.7 MP 4.8 → 1.6 s, 0.4 MP
  unchanged at 0.52 s). Its attention reads each key block once per 128 queries and pads the head to 80 instead of 96
  (both bit-identical), and the matmuls and q·k are compensated (high and low halves) only in images of up to 1 MP:
  past that the uncompensated tower keeps the next-token KL with images below mlx-vlm bf16's against the fp32
  reference. Images of up to 1 MP give the same rows as before.

### Fixed

- `ingot serve --port 0` printed port 0 in its `listening on` line; it now prints the port the system chose.
- Vision tower scratch: a tower whose output is wider than its MLP and merger (a toy's) overflowed a buffer on images
  of more than 4096 patches. Real checkpoints were not affected.
- `ingot serve` with experts on the SSD (Qwen4) no longer answers HTTP 500 with `kIOGPUCommandBufferCallbackErrorTimeout`
  when the SSD is busy: the GPU waited for a prompt's PLE rows, read from the SSD ahead of the first layers' experts,
  and macOS ends a command buffer whose wait for the CPU passes ~5 s. The prefill's rows are now read before the command
  buffer is committed (chained decode rounds, whose tokens come from the GPU, still have the GPU wait for theirs). Each
  request's log has a new line, `longest GPU wait for the CPU`, split into expert answers, PLE rows and reads ahead, and
  `ingot-dev gen --check` fails when it passes 1 s.

## [0.2.0] - 2026-12-06

### Added

- Qwen4 MoE (`qwen4_moe`): Qwen4-35B-A3B in its MLX 4-bit text form (`mlx-community/Qwen4-35B-A3B-4bit-text`), text
  generation in `ingot serve`, `ingot run` and `ingot plan`. It runs Flash-Next's architecture (hyper-connections,
  n-gram embeddings, sparse attention) from the MLX weights as they are: the experts go through the expert cache (all
  of them in memory on a 32 GB Mac when they fit) and the 11.5 GB of n-gram tables stay on the SSD behind a 0.5 GB
  CPU row cache. Images, video and the MTP head are not supported.
- Speculative decoding for Qwen4-35B-A3B with `RadixArk/Qwen4-35B-A3B-Dflash2` as its default drafter (download it
  with `hf download RadixArk/Qwen4-35B-A3B-Dflash2`, or run with `--drafter none`). Same tokens as without it; on a
  32 GB M6 decode goes from 50-54 to 77-90 tok/s (chat, 4K and 32K prompts). DFlash2 drafters with 16 query and 2 KV
  heads and a causal block are now supported.
- `ingot-dev gen --expert-preload`: with the SSD expert cache, loads every expert that fits before the prompts (the
  state `ingot serve` reaches after its startup preload).

### Changed

- Qwen4-35B-A3B: the recommended weights and the CI's real Qwen4 model are now
  [`ingot-mlx/Qwen4-35B-A3B-MLX-4bit-calib`](https://huggingface.co/ingot-mlx/Qwen4-35B-A3B-MLX-4bit-calib), a
  GPTQ-calibrated conversion with the same files as `mlx-community/Qwen4-35B-A3B-4bit-text` (which still runs): a
  quarter of its KL divergence against the bf16 model (0.121 against 0.510) at the same size and speed.
- Qwen4-35B-A3B runs its hyper-connections from the checkpoint's 4-bit weights instead of a copy widened to 8 bits at
  load (the same weights and the same results, bit for bit): half the bytes per decode round and 0.47 GB less GPU
  memory in use (the 8-bit copies and their load-time temporaries are gone). On a 32 GB M6, decode at 4K goes from 53
  to 57 tok/s without the drafter and from 87 to 90 tok/s with it, and prefill at 4K from 1500 to 1660 tok/s.
- With the SSD expert cache, a prompt's experts now stay in the cache when it has free slots for them, instead of
  being read again from the SSD on every prompt (nothing is evicted for them; a full cache works as before). When the
  cache holds all of a model's experts, as with Qwen4-35B-A3B on a 32 GB Mac, short prompts read twice as fast once
  their experts have been used: on an M6, prefill of a 513-token prompt goes from 676 to 1315 tok/s and of a 48-token
  one from 197 to 367 tok/s, and decode gains 1-2 %.
- `ingot serve`: after 10 minutes without requests, when the residency of the weights ends, the weights and the expert
  cache are also marked purgeable, so under memory pressure macOS drops them instead of swapping them out. The next
  request reads again from the checkpoint whatever was dropped, and a dropped expert cache starts empty and is
  preloaded again in the background. On a 32 GB M6 with Qwen4-35B-A3B, when another process took 12 GB while the
  server was idle and freed them before the next request, its first token came in 1.4-1.6 s instead of 16-19 s.

### Fixed

- Qwen4-35B-A3B (and Qwen3.8-Flash-Next, which shares the code): a long prompt could be read wrong when every expert
  it needs was already in the expert cache, for example after `ingot serve`'s startup preload. The n-gram rows of the
  next group of prefill chunks were fetched into buffers the previous group had not finished reading. Seen with a
  32K-token prompt on a 32 GB M6 (a 16K one did not show it); the prefill now waits for the GPU to be past them.

## [0.1.2] - 2026-11-03

### Changed

- `ingot serve` keeps the model's weights resident between requests: the first request after an idle pause no longer
  waits for macOS to make them resident again. On an M6 Mac mini with Qwen3.6 35B-A3B (4-bit), time to first token
  after 5 minutes idle drops from 1.64 s to 0.49 s, with the same decode speed. After 10 minutes without requests the
  residency ends and the memory goes back to the system (about 22 GB with that model); the next request takes about
  0.2 s more to make it resident again.

## [0.1.1] - 2026-11-01

### Changed

- `ingot serve` starts much faster with large models: weights are made resident while loading and read with
  aligned `pread` that bypasses the page cache. Qwen3.6 35B-A3B (4-bit) is ready in 7.3 s instead of 26.7 s on an
  M6 Mac mini with 32 GB, with the same tokens and the same memory. "ready in" now counts from the start of `serve`.

### Added

- Install with Homebrew: `brew install ingot-mlx/tap/ingot` (tap `ingot-mlx/homebrew-tap`, with a bottle for Apple
  silicon on macOS 27); `brew upgrade ingot` updates it. Building from source still works.

## [0.1.0] - 2026-10-31

First tagged release; changes since the initial public release of 2026-10-30.

### Changed

- Everything is now called ingot: the binaries are `ingot` and `ingot-dev` (were `lab` and `lab-dev`), the targets
  `Ingot`, `IngotServe`, `IngotCLI` and `IngotBench`, the environment variables `INGOT_MODELS` and
  `INGOT_SKIP_CHECK`, and the cache `~/.cache/ingot`. There is no backward compatibility. Flash-Next models converted
  before the rename need the `metal_lab` block of their `config.json` renamed to `ingot`.
- gpt-oss 20b loads z-lab's DFlash v1 drafter (`z-lab/gpt-oss-20b-DFlash`) by default; `--drafter none` turns it
  off, and the 120b runs without a drafter. Tokens are the same with and without the drafter.
- `ingot serve` and `ingot run` fail with the `hf download` line to fetch a family's default drafter when it is not
  in the Hugging Face cache, instead of starting without it.

### Added

- `ingot --version` and `ingot-dev --version`; `GET /health` returns the version (`{"status":"ok","version":"0.1.0"}`)
  and `ingot serve` prints it on its first line.
- DFlash v1 drafters with head 64, q/k/v/o biases and YaRN, used by gpt-oss 20b.

[Unreleased]: https://github.com/ingot-mlx/ingot/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/ingot-mlx/ingot/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/ingot-mlx/ingot/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/ingot-mlx/ingot/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ingot-mlx/ingot/releases/tag/v0.1.0
