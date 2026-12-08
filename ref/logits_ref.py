"""mlx-lm reference logits to measure ingot's KL (ingot-dev kl --ref mlx): last prompt position and n steps
forced with mlx-lm's greedy (out/<gen>/<prompt>_mlx.json from gen_ref.py). Writes out/<gen>/<prompt>_logits.npy
(fp32 [n + 1, V], mlx-lm's bf16 output converted). With --f32, the model with every activation in fp32 (the
quantized weights do not change): precision reference to compare mlx-lm bf16 and ingot
(out/<gen>/<prompt>_logits_f32.npy). With --router, also each MoE layer's gate logits (fp32, the scores its top-k
selects on) per row into out/<gen>/<prompt>_router[_f32].npy [n + 1, L, E], for ingot-dev kl --router-at.

Usage:
  .venv/bin/python logits_ref.py --model ~/Models/LFM2.5-24B-A2B-MLX-4bit-calib --pdir prompts-lfm --gen gen-lfm --prompt 512 --n 64
"""
import argparse
import json
import os

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.utils import load
from mlx_lm.models.cache import make_prompt_cache

from moe_ref import resolve, HERE


class _KeepLastRow(nn.Module):
    """A layer's router gate that keeps its output's last row (fp32) of the last call."""

    def __init__(self, gate):
        super().__init__()
        self.inner = gate
        self.row = None

    def __call__(self, x):
        y = self.inner(x)
        self.row = y.reshape(-1, y.shape[-1])[-1].astype(mx.float32)
        return y


def record_router(model):
    """Wraps the router gate (`mlp.gate`) of each layer of `model.layers` that has one; returns take(): the last row
    of each wrapped gate's last call, np.ndarray [L, E]."""
    kept = []
    for layer in model.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and "gate" in mlp:
            mlp.gate = _KeepLastRow(mlp.gate)
            kept.append(mlp.gate)

    def take():
        mx.eval([k.row for k in kept])
        return np.stack([np.array(k.row) for k in kept])

    return take


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pdir", default="prompts-lfm")
    ap.add_argument("--gen", default="gen-lfm")
    ap.add_argument("--prompt", default="512")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--f32", action="store_true", help="fp32 activations (precision reference): _logits_f32.npy")
    ap.add_argument("--router", action="store_true", help="also the router gate logits per row: _router[_f32].npy")
    a = ap.parse_args()
    ids = json.load(open(os.path.join(HERE, "out", a.pdir, f"{a.prompt}.json")))["ids"]
    force = json.load(open(os.path.join(HERE, "out", a.gen, f"{a.prompt}_mlx.json")))["ids"][: a.n]
    model, _ = load(resolve(a.model))
    if a.f32:
        model.set_dtype(mx.float32)
    take = record_router(model) if a.router else None
    cache = make_prompt_cache(model)
    for s in range(0, len(ids), a.chunk):
        logits = model(mx.array(ids[s: s + a.chunk])[None], cache=cache)
        mx.eval(logits)
    rows = [np.array(logits[0, -1].astype(mx.float32))]
    routers = [take()] if take else []
    for t in force:
        logits = model(mx.array([[t]]), cache=cache)
        rows.append(np.array(logits[0, -1].astype(mx.float32)))
        if take:
            routers.append(take())
    out = np.stack(rows).astype(np.float32)
    tag = '_f32' if a.f32 else ''
    np.save(os.path.join(HERE, "out", a.gen, f"{a.prompt}_logits{tag}.npy"), out)
    if take:
        np.save(os.path.join(HERE, "out", a.gen, f"{a.prompt}_router{tag}.npy"), np.stack(routers).astype(np.float32))
    print(f"{a.prompt}: {out.shape}")


if __name__ == "__main__":
    main()
