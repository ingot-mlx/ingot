# Development

Notes for working on the engine: what the checks prove, goldens, references and the `ingot-dev` commands. The why of
each rule is in the [ADRs](adr/README.md); the help of every script is authoritative (`scripts/ci.sh --help`).
To build and use the engine, see the [README](../README.md).

## Build, test and CI

```sh
swift build -c release            # .build/release/ingot (use the engine) and .build/release/ingot-dev (exactness, benches)
swift test                        # unit tests; the GPU ones need the Metal device
scripts/ci.sh --toy [--deadcode]  # the CI of every change, toy models only
scripts/ci.sh --real dense,lfm    # only the named real models (tags of REAL_MODELS in scripts/ci/real.sh; all = every one)
             [--validate]         #   with Metal's debug layer and shader validation
```

- **`--toy`**: static checks (release build without warnings, SwiftLint `--strict`, swift-format,
  `ref/api-surface.txt`), `swift test`, the exactness regression of every toy model (token goldens and logit
  fingerprints, `reuse`, `prefixcache`, `splitcheck`, and negative controls that must fail) and the toys' fidelity
  against mlx-lm fp32. `ingot-dev toymodels` generates the toys from real configs into `~/.cache/ingot/toy`. It needs
  a Python with mlx-lm: `ref/.venv` (below) or `CI_REF_PY`; `--deadcode` adds Periphery.
- **`--real`**: for each named model, `ingot-dev gen --check` against its golden (and mlx-lm's greedy for models without
  a drafter), `reuse`, `prefixcache` with `ingot serve`'s defaults and the model's own extra steps. The model folders come
  from the `CI_MODEL_*` variables and a missing folder fails the run. Real goldens are machine-local.
- **GitHub Actions** (`.github/workflows/lint.yml`) only runs lint on Linux, without building: SwiftLint `--strict`, swift-format
  `lint --strict`, ruff on `ref/` and `scripts/` (`ruff.toml`) and shellcheck on `scripts/**/*.sh` (`.shellcheckrc`). The real
  CI above needs a Mac with an M5 and macOS 27: run `scripts/ci.sh --toy` locally before every merge.
- Tools: `brew install swiftlint` (swift-format ships with the toolchain; `brew install --build-from-source periphery`
  for `--deadcode`). Style lives in `.swift-format`, `.swiftlint.yml` and `.periphery.yml`.

## What each check proves

- **`swift test`** covers what the end-to-end checks cannot see: tokenizer and chat-template parity with transformers
  (vectors from `ref/tok_ref.py`, `ref/serve_ref.py`, `ref/tool_ref.py`), special tokens inside content, the streaming
  output and tool-call parsers, GPU sampling, GPU row choice against the CPU, the copy-from-context index, the memory
  planner, option defaults, the family specs read from real configs, MLX safetensors reading and that every kernel
  instance compiles.
- **Kernel cases** (`KernelCase*.swift`, with the GPU) compare kernels, through the engine's launchers, against a CPU
  reference on synthetic tensors, only where end-to-end exactness does not reach: families or shapes without a model on
  the machine, the lossy paths against their emulation, row invariance. Each case says in one line which bug it
  catches. `scripts/ci.sh --toy` runs them when the branch touches what they cover (`CI_KCASE=1` always).
- **Toy models** (`ingot-dev toymodels`): 4 layers with random weights built from the real `config.json` files in
  `ref/toy/real/`, one per tier-1 family, each checked against its real config (`toyMatchesReal`). Their goldens
  (`ref/golden/toy-*.json`) store the tokens of `--prompts 512,4K --n 128` and logit fingerprints, bit-exact.
- **Path checks** (`ingot-dev reuse`, `prefixcache`, `splitcheck`, `rowscheck`, `batchcheck`): different paths that must
  give the same bits (reusable state and snapshots against the step-by-step path, the prefix cache against reading the
  whole prompt, a prefill split at 64-aligned cuts against one pass, trimmed or k-row rounds against full ones, joint
  rounds against one conversation alone). When a bit-exact test fails it also prints by how much (max |Δlogit| and
  NMSE).
- **Negative controls:** `reuse`, `prefixcache` and `splitcheck` with the hidden `--perturb` flag must report FAILED;
  if they pass, the test is not looking. `CI_NEG_SELFTEST=1` runs them unperturbed and the CI has to fail.
- **Fidelity:** forced greedy of 64 positions against mlx-lm with fp32 activations, mean KL < 0.01 (toys in `--toy`,
  real models without a drafter in `--real` through mlx-lm's greedy).
- **Real goldens** (`ref/golden/<model folder>.json`): catch what changes every path at once (a loader or prefill bug).
  They are machine-local; `ref/golden/README.md` lists the checkpoints they were written from.

Every CI step leaves its duration in `.build/ci/timings.txt`.

## Goldens

A change that should keep tokens must keep every golden. If an exact change alters rounding on purpose (another
summation order), rewrite the goldens and say so in the commit:

```sh
TOY_WRITE_GOLDEN=1 scripts/ci.sh --toy                                               # toys
.build/release/ingot-dev gen --model M --prompts 512,4K --n 128 --pdir prompts-<x> \
    --golden ref/golden/<model folder>.json --write-golden                          # one real model
```

On another Mac, write your own real goldens: they only match with the same weights, prompt files and hardware.

## Versions and releases

ingot follows [Semantic Versioning](https://semver.org/) in the 0.x series; tags are `vX.Y.Z`, and the number without
the `v` lives in `Sources/Ingot/Version.swift` (`IngotVersion.current`, printed by `ingot --version`, `GET /health` and
the first line of `ingot serve`). Between releases, main reports the last release.

- **0.MINOR.0**: anything that breaks a user of the previous version: removing or renaming a line of
  `ref/api-surface.txt` (subcommand, option, HTTP field, `EngineOptions` field), changing tokens on purpose (goldens
  rewritten), an incompatible change of a file format or cache, dropping a family or raising a requirement. Also a
  large addition, such as a new family.
- **0.x.PATCH**: fixes and additions that break nothing.
- The objective sign of a break is the diff of `ref/api-surface.txt` since the last tag.
- 1.0.0 comes when the CLI and the HTTP API are considered stable.

`CHANGELOG.md` follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/): every change a user notices (CLI, HTTP,
formats, families, requirements, speed figures in the README) gets an entry under `## [Unreleased]` in the same
branch. A release is a normal pull request that bumps `IngotVersion.current` and turns `[Unreleased]` into
`## [X.Y.Z] - YYYY-MM-DD` with an empty `[Unreleased]` above it and the comparison links at the end; the signed tag
`vX.Y.Z` and the GitHub release, with that section as its notes, come after it is merged. `VersionTests` fails if the
version is not SemVer or has no section in the changelog.

To depend on the `Ingot` library with SwiftPM in 0.x, use `.upToNextMinor(from: "0.1.0")`: `from:` also accepts 0.2.0,
which may break.

## References (`ref/`)

Tokenized prompts and mlx-lm references come from the Python scripts in `ref/` (their output, `ref/out/`, is not
tracked):

```sh
cd ref && uv venv -p 3.13 .venv && uv pip install -p .venv/bin/python mlx mlx-lm numpy pillow
.venv/bin/python prompts.py --model <model dir> --out prompts-<x>   # tokenized prompts (chat, 512, 4K, 16K, 32K)
.venv/bin/python gen_ref.py --prompt 512 --n 200                    # mlx-lm's greedy, to compare against
```

Qwen4 MoE (`qwen4_moe`) has no released mlx-lm yet: its references (toy-qwen4-moe's fidelity in `--toy`, the real
model's greedy) run from a second venv with mlx-lm at PR #2140 through `ref/qwen4_ref.py` (`CI_REF_PY_QWEN4`):

```sh
cd ref && uv venv -p 3.13 .venv-qwen4 && uv pip install -p .venv-qwen4/bin/python mlx numpy pillow \
    "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@7b35ab57159442082a64f0a8282ea61b4940cd17"
.venv-qwen4/bin/python qwen4_ref.py gen_ref.py --model <dir> --pdir prompts-qwen4 --out gen-qwen4 --prompt 512
```

Images (ADR 9) are checked against `ref/qwen4_vision_ref.py`, which runs in the same venv with mlx-vlm 0.8.3 added
(its preprocessing and tower; the language model is still mlx-lm's): `uv pip install -p .venv-qwen4/bin/python
mlx-vlm==0.8.3`. Its `ref` mode writes, per case of `ref/cases-vision/` (messages with image parts), the prompt ids
and images, the uint8 resized image and fp32 patches (what `ingot-dev vision` compares byte for byte), the tower's
output (fp32, on the CPU: MLX's fp32 matmuls on the GPU are not exact) and the fp32 greedy with its logits:

```sh
.venv-qwen4/bin/python -I vision_photos.py          # public-domain photos of the KL set into out/vision-photos
.venv-qwen4/bin/python qwen4_ref.py qwen4_vision_ref.py ref --model <dir> --vision <dir>/model-vision.safetensors \
    --case cases-vision/chart.json cases-vision/multi.json --out out/vision-qwen4 --n 64 --f32
../.build/release/ingot-dev vision --model <dir> --case out/vision-qwen4/chart.json       # preprocessing and tower
../.build/release/ingot-dev vision --kl --model <dir> --cases out/vision-qwen4/chart.json,out/vision-qwen4/multi.json
```

Videos use the same script: a case's video part is `{"type": "video", "video": DIR_OR_LIST_OR_FILE, "fps": F}` (a
folder of PNG frames or a list of them at F per second, the exact path; or a file, sampled by cv2 as mlx-vlm's
load_video does). `vision_videos.py` draws the clips of `vision/videos/` (tracked, with an H.264 file) and pans over
the public-domain photos into `out/vision-videos/`; `ingot-dev vision --case` compares each video's resized frames,
patches and timestamps byte for byte, and `--kl` reads its groups as blocks:

```sh
.venv-qwen4/bin/python -I vision_videos.py
.venv-qwen4/bin/python qwen4_ref.py qwen4_vision_ref.py ref --model <dir> --vision <dir>/model-vision.safetensors \
    --case cases-vision/v-counter.json cases-vision/v-mixed.json --out out/vision-video-qwen4 --n 64 --f32
../.build/release/ingot-dev vision --model <dir> --case out/vision-video-qwen4/v-counter.json
```

The tower compensates its matmuls and q·k (high and low halves) only in images of up to 4096 patches (1 MP;
`VisionTower.Precision`): past that attention is most of its time and the uncompensated tower keeps the 16-image KL
below mlx-vlm bf16's floor on every large image. On the real Qwen4 tower the relative error against the fp32 tower is
1.4e-4 – 5.2e-4 in the compensated regime (chart 3.3e-4: keep it there) and 1.7e-3 – 3.8e-3 past 1 MP (keep it
≤ 4e-3); CI checks both regimes on the toy.

Large KL at a clear-margin position can be a router near-tie: Qwen4 picks 8 of 256 experts per layer, and when the
experts an implementation exchanges (one in the reference's top 8 for one outside it) are closer in the reference's
router logits than mlx-lm bf16's own error there, either choice is within that error. `--router-at P` (with the
references' `--router`) shows each layer's choice. Measured on Qwen4-35B-A3B (calibrated checkpoint, its own
references):

- `multi` (images), position 41: KL 0.502 with the reference's p = 0.990 (mlx-lm bf16's own KL there 0.0006). Ingot's
  experts first differ at layer 10 (exchanged gap 0.0010, mlx-lm bf16 error 0.0238, ingot's 0.0124). That flip
  costs nothing: the fp32 reference forced to ingot's layer-10 choice moves by KL < 1e-4. The KL is layer 24's flip:
  the reference ranks 58 (−4.5214) and 138 (−4.5221) 7th and 8th, 33 (−4.5282) and 144 (−4.5346) 9th and 10th
  (margin 0.0061; mlx-lm bf16 error 0.0325; ingot's router error 1.5e-3 relative against bf16's 1.7e-3). Ingot drops
  58 for 144 (a gap of 0.0132, also within bf16's error), mlx-lm bf16 drops 138 for 33. The fp32 reference forced to
  ingot's layer-24 choice alone gives KL 0.476 against itself and p 0.589 / 0.411, as ingot's 0.573 / 0.427; with
  ingot's choice in all 40 layers, KL 0.506. A near-tie, not an ingot error: no threshold changes.
- `chat` (text), positions 67 and 77: KL 0.019 and 0.023, as mlx-lm bf16's own (0.015 and 0.021); near-ties at
  layers 12 (exchanged gap 0.0094) and 21 (0.0049), no differing layer beyond bf16's error. The KL of 0.4 and 1.5
  reported there earlier came from `ref/out/gen-qwen4` references written on an older Qwen4 checkpoint
  (mlx-community's 4-bit text model), not the calibrated one.
- The flips beyond bf16's error at layers 13 and 22 below come after earlier near-ties and are drift, not an ingot
  error: the fp32 and bf16 references forced to ingot's experts in the earlier differing layers (`--force-router`) no
  longer differ there beyond bf16's error.
  - `chat` 55 (KL 0.123, mlx-lm bf16 0.104): near-ties at layers 6, 7 and 12, then layer 13 beyond bf16's error (gap
    0.0977, bf16 error 0.0605, ingot's 0.0920). Forcing row 55's layers 6, 7 and 12 swaps (121, 203) at layer 6 in
    fp32 (7 and 12 then follow by themselves) and (38, 99) at layer 12 in bf16. Layer 13 becomes a near-tie (gap
    0.0088, bf16 error 0.0536, ingot's 0.0346; relative error ingot 1.7e-3, bf16 3.3e-3, from 4.9e-3 and 3.8e-3),
    with no layer beyond bf16's error; ingot's KL against the forced reference 0.076, forced bf16's 0.113.
  - `multi` 6 (KL 0.819, mlx-lm bf16 0.225): a near-tie at layer 12, then layer 13 beyond bf16's error (gap 0.0797,
    bf16 error 0.0732, ingot's 0.0949). Forcing row 6's layer 12 swaps (239, 131) in both; layer 13 is then the same
    (relative error ingot 2.3e-3, bf16 3.7e-3, from 4.6e-3 and 3.8e-3). The KL does not fall (1.144, forced bf16's
    0.085): it comes from later layers, a near-tie at 20 and layer 39 beyond bf16's error, which stays with ingot's
    experts forced in rows 1 to 6, layers 0 to 38, all then the same (gap 0.465, bf16 error 0.230, ingot's 0.649; KL
    0.657, forced bf16's 0.132). It is drift from the prompt's rows: with ingot's experts also forced in the 751
    prompt rows and rows 1 to 5, all 40 layers (`--router-spec`; 1721 prompt row-layers swapped in fp32, 12331 in
    bf16), row 6's layer 39, left unforced, takes ingot's experts, every layer of rows 1 to 6 is the same (layer 39's
    relative error ingot 4.1e-4, bf16 2.1e-3) and the KL at 6 falls to 0.000 (forced bf16's 0.0005).
  - `chat` 35 (KL 0.001, mlx-lm bf16 0.0008): layer 22 is the first differing layer (gap 0.0467, bf16 error 0.0392,
    ingot's 0.0539) with layers 0 to 21 the same, but every earlier row has flips: near-ties, and two beyond bf16's
    error, row 11 layer 20 (gap 0.3185, bf16 error 0.2858, ingot's 0.2635) and row 18 layer 7 (gap 0.0362, bf16
    error 0.0149, ingot's 0.1502), both drift themselves: with ingot's experts forced in the earlier layers of rows 1
    to 11 (layers 0 to 19) and 1 to 18 (0 to 6), row 11's layer 20 is a near-tie (gap 0.0211, bf16 error 0.1571) and
    row 18's layer 7 the same. With ingot's experts forced in rows 1 to 35, layers 0 to 21 (51 swaps in fp32, 90 in
    bf16), layer 22 is the same (relative error ingot 4.6e-4, bf16 1.2e-3, from 2.2e-3 and 2.3e-3) and no layer
    differs beyond bf16's error; KL 0.000, forced bf16's 0.0006.

The scripts, in `ref/`:

- `prompts.py`: tokenized prompts (`chat`, `512`, `4K`, `16K`, `32K`) with a model's chat template into
  `out/prompts-<x>`; `--fixed-now` for templates that print the date.
- `gen_ref.py`: mlx-lm's greedy (`out/gen-<x>`), what `gen --check` compares models without a drafter against.
- `logits_ref.py [--f32]`, `prefix_ref.py`: logits for `ingot-dev kl --ref mlx|mlx-f32|mlx-prefix`.
  `logits_ref.py --router` (and `qwen4_vision_ref.py --router`) also records each MoE layer's gate logits per row,
  `<prompt>_router[_f32].npy` [rows, L, E], for `--router-at`. `--force-router FILE` (JSON `{row: {layer: [experts]}}`,
  rows 1… the steps, 0 the prompt's last row and -k the row k before it, which need `"prompt"`: the prompt's length;
  `qwen4_vision_ref.py` in mode `logits` only) makes those rows' routers pick those experts, swapping gate logits:
  the reference to run `--router-at` against, to tell drift from a flip at its own layer. `ingot-dev kl --ref mlx|mlx-f32` and `vision --kl` with `--router-spec DIR`
  write ingot's experts at every prompt row and step as such a file (`DIR/<prompt or case>_router_spec.json`).
  `qwen4_vision_ref.py logits` forces the ids of `--force`, by default `<out>/<case>_gen_f32.json` (what `vision --kl`
  forces; mode `ref --f32` writes it).
- `serve_check.py`: with `ingot serve` running, the same tokens as `ingot-dev gen` with the server's defaults.
- `tok_ref.py`, `serve_ref.py`, `tool_ref.py`: vectors for the tokenizer, template and tool-call tests.
- `kl_pair.py`, `toy_long_prompt.py`, `ttft_turn2.py`: by-hand tools: the KL between two logits files, a long prompt for the
  toy models, and the time to the first token of a second turn with `ingot serve` running.
- `qwen4_vision_ref.py`, `vision_images.py`, `vision_photos.py`, `vision_videos.py`, `vision_vectors.py`: images and
  videos (above); the image and video sets of `vision/` (drawn, no license) and the test vectors of
  `VisionPrepTests` and `VideoPrepTests`.
- Per-family references for pieces mlx-lm does not cover the same way (`lfm3_ref.py`, `yarn_ref.py`, `mxfp4_ref.py`,
  `flashnext/harness.py`, `qwen4_ref.py`: mlx-lm main's qwen4 with the n-gram tables read by rows from the file, …).

## ingot-dev gen

The exactness regression of any change, and the in-process benchmark:

```sh
.build/release/ingot-dev gen --model M --prompts 512,4K --n 128 --check                       # regression
.build/release/ingot-dev gen --model M --prompts 512,4K --n 128 --check --golden ref/golden/<model>.json
.build/release/ingot-dev gen --model M --prompts chat,512,4K,16K,32K --n 512 --jsonl f.jsonl --label run1   # measure
```

`--check` generates each prompt with and without the drafter at temperature 0 (without a drafter: normal against
chained decoding, and against mlx-lm's greedy when its reference exists) and exits with 1 if the tokens differ.
Generated ids go to `ref/out/gen/<prompt>_ingot_<mode>.json`.

| Option | What it does |
|---|---|
| `--model org/repo\|dir` | model (required) |
| `--prompts a,b,…` | names in `ref/out/<pdir>/<name>.json`, or paths to `.json` files with `ids` (default `chat`) |
| `--pdir dir` | prompt set under `ref/out/` (default: the family's) |
| `--n N` | tokens to generate (default 128) |
| `--mode both\|spec\|normal` | with and without the drafter, only with it, or only without it |
| `--check` | mode `both`, and fail if the tokens differ |
| `--golden f.json [--write-golden]` | compare with (or write) the model's golden; `--golden-strict` fails if the golden or the mlx-lm reference is missing; `--golden-logits` adds logit fingerprints |
| `--drafter org/repo\|dir\|none` | drafter (default: the model's `drafter/` folder or the family's) |
| `--nostop` | do not stop at the end token |
| `--expert-preload` | with the SSD expert cache, load every expert that fits before the prompts (the state `ingot serve` reaches after its startup preload) |
| `--profile` | the pieces of a round separately and a GPU timeline; without a drafter, the batching ceiling and the B = 1 round by piece (attention, short-conv and dense-FFN layers) |
| `--jsonl path --label label` | append one line per measurement |

## ingot-dev commands

`ingot-dev` with no command prints its usage. Every command that loads a model needs `--model`.

| Command | What it checks or measures |
|---|---|
| `gen` | generation with and without the drafter; `--check`, `--golden`, `--jsonl`, `--profile` (above) |
| `reuse` | state after a reply and snapshots equal to the step-by-step path; `--n A-B --cover N,N+1` searches the reply lengths that end in each rewind case |
| `prefixcache` | the cross-session prefix cache with `ingot serve`'s defaults (`--int8 0 --qk8 0` for the exact path) |
| `splitcheck` | prefill split at 64-aligned cuts (`--cuts`) equal to one pass |
| `rowscheck` | with a drafter, verification trimmed to k rows on the GPU equal to 8 rows; without one, k-row rounds equal to k one-row steps |
| `batchcheck` | joint decoding of N conversations equal to each alone (`--rows 2,4`, `--seed S` with sampling, `--reps R` to time it; `--serve` for `ingot serve`'s slot loop) |
| `shapes` | several toy shapes in one process, each against its golden |
| `toymodels` | generates the toy models (`--out DIR`, `--arch`, `--force`) |
| `kl` | KL against the exact path (default) or mlx-lm (`--ref mlx`, `mlx-f32`, `mlx-prefix`); with `--ref mlx\|mlx-f32` (and `vision --kl`), `--router-at P,…` reports at those decode positions the first layer where ingot's experts differ from the fp32 reference's top-k, the reference gap between the experts ingot exchanged (and the Kth − K+1th margin) against mlx-lm bf16's own router error (a near-tie within it), the first differing layer beyond that error, and each layer's top-k (Qwen4 MoE; reads `<prompt>_router_f32.npy` and `_router.npy`) |
| `rowscal` | calibrates the confidence-based verification rows on this Mac and writes `ingot-rows.json` |
| `fncheck`, `fnprof` | Flash-Next against its harness; per-piece kernel profile |
| `vision` | images: preprocessing byte for byte against the reference's prompt files (`--case`), the tower against its fp32 output (`--model`), a case through the engine (`--gen N`, `--messages FILE`, `--golden`), and the KL with images against the fp32 reference (`--kl --cases …`) |
| `visioncheck` | images through `ingot serve`'s request handling: split prefill inside an image, the prefix cache with the same and another image, an agent's turn 2 with a new image, and with/without the drafter, bit by bit |

## Verification rows

The DFlash2 rounds of a family with a calibration verify between 2 and 8 rows chosen on the GPU from the drafter's
calibrated confidence and the measured cost per row count. The calibration ships per family in
`Sources/Ingot/Calibration/rows-<family>.json`; a `ingot-rows.json` in the model folder takes precedence. A
family without one always verifies 8 rows. `ingot-dev rowscal --model M --out f` writes one for the current Mac.

## Environment variables

Nothing in the engine reads the environment except:

- `HF_HUB_CACHE`: the Hugging Face cache (default `~/.cache/huggingface/hub`).
- `INGOT_MODELS`: the models directory `ingot plan` walks without `--model`. With it, as in the CI, the tokenizer and
  template tests fail when a family's tokenizer is missing from the Hugging Face cache; without it they skip it.
- `INGOT_SKIP_CHECK=1`: skips the machine requirements check.

The CI's own variables (`CI_MODEL_*`, `CI_REF_PY`, `CI_KCASE`, …) are described in `scripts/ci.sh --help`.

## Weights in the GPU

Safetensors are mapped with `mmap`; each tensor is copied into an aligned buffer at load. Matrices sharing K are concatenated by rows (for example the GDN's
`qkv|z|b|a`, attention's `q|k|v` and the dense FFN's `gate|up`).
