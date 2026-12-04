# 8. Qwen4 MoE: Flash-Next's architecture from MLX safetensors, with the n-gram tables on the SSD

Status: Accepted

## Context

Qwen4-35B-A3B (`qwen4_moe`) has the architecture Ingot already runs for Qwen3.8-Flash-Next (`qwen4_exp`): 4-stream
hyper-connections, an n-gram embedding (PLE) in layer 1, sparse attention with an indexer (QSA) and a 256-expert top-8
MoE with a gated shared expert, at hidden 2048. Unlike Flash-Next, its community weights are ordinary MLX 4-bit
conversions (`mlx-community/Qwen4-35B-A3B-4bit-text`), and its reference is mlx-lm (`qwen4_exp` with the `qwen4_moe`
mapping of mlx-lm PR #2140). Its 31.3 GB do not fit a 32 GB Mac: 18.1 GB are experts and 11.5 GB are the n-gram
tables (16 tables of ~10M rows), of which each token reads 16 rows.

## Decision

- A family of its own (`ModelFamily.qwen4Moe`) that runs through FlashParts, reading the MLX checkpoint as it is, with
  no conversion (ADR 0006 still holds: MLX safetensors only):
  - experts: the 9 `switch_mlp` chunks of each expert are read from the safetensors into one record per cache slot
    (`ExpertStream`, packed layout), and 4-bit kernels (`fn_moe_*_q4`) do Flash-Next's tiles over those records;
  - n-gram tables: `FlashPLERows` reads each row from its head's three tensors (codes, scales and biases) into the
    same row cache Flash-Next uses; the hash constants are computed from the config as mlx-lm does (the checkpoint does
    not keep them; the original's stored ones are a test);
  - 4-bit hyper-connections are widened to 8 bits at load (the same weights) to use the fused HC kernels; the bf16
    router and the 4-bit indexer run as they ship.
- The experts always go through the expert cache, which the memory plan sizes (all of them when they fit); the n-gram
  tables never reach the GPU.
- Exactness as every family: a toy from the real config in `--toy` (goldens, path checks and fidelity against mlx-lm
  fp32) and the real model in `--real qwen4` against its golden and mlx-lm's greedy. Until a released mlx-lm has
  `qwen4_moe`, its references run from their own venv pinned to the PR (`ref/qwen4_ref.py`).

## Alternatives considered

- Converting the MLX checkpoint to Flash-Next's own format: Q2 experts would be a new quality loss, and a second copy
  of 31 GB on disk.
- Loading the n-gram tables into GPU memory: 11.5 GB for 16 rows per token, and the model would not fit 32 GB.
- A separate model class: Flash-Next's round and prefill hooks, snapshots and prefix cache already cover the
  architecture.

## Consequences

- One code path for both Qwen4-architecture models; the format branches (`FlashNextFormat.Kind`) are in the loaders and
  the expert kernels.
- Each n-gram row miss is three SSD reads instead of one.
- The reference needs mlx-lm main until a release ships `qwen4_moe`: a second Python environment for the CI.
- Speculative decoding with RadixArk's DFlash2 for Qwen4-35B-A3B (ADR 5). Its 0.49 GB come out of the expert
  cache. The model's MTP head, which the MLX conversion drops, was measured as a drafter outside the engine and not
  adopted: on the same text it accepts fewer tokens per round than the DFlash2 (1.8-2.6 against 1.8-4.1), and each of
  its drafts is a full sequential layer plus the whole lm_head.
