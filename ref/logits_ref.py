"""mlx-lm reference logits to measure ingot's KL (ingot-dev kl --ref mlx): last prompt position and n steps
forced with mlx-lm's greedy (out/<gen>/<prompt>_mlx.json from gen_ref.py). Writes out/<gen>/<prompt>_logits.npy
(fp32 [n + 1, V], mlx-lm's bf16 output converted). With --f32, the model with every activation in fp32 (the
quantized weights do not change): precision reference to compare mlx-lm bf16 and ingot
(out/<gen>/<prompt>_logits_f32.npy). With --router, also each MoE layer's gate logits (fp32, the scores its top-k
selects on) per row into out/<gen>/<prompt>_router[_f32].npy [n + 1, L, E], for ingot-dev kl --router-at. With
--force-router FILE ({row: {layer: [experts]}}), those rows' routers pick those experts (ingot's, from the report's
DIFF lines): the counterfactual reference that tells a flip carried by earlier near-tie flips from one at its layer.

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


class _ForceTopK(nn.Module):
    """A layer's router gate whose top-k, while `want` (a set of k experts) is set, becomes `want`: each expert of its
    top-k outside `want` swaps its logit with one of `want` outside the top-k, both in descending logit order (the
    weights move by the margin)."""

    def __init__(self, gate, k, row, layer):
        super().__init__()
        self.inner, self.k, self.layer, self.row = gate, k, layer, row
        self.want = None

    def __call__(self, x):
        y = self.inner(x)
        if self.want is None:
            return y
        last = np.array(y.reshape(-1, y.shape[-1])[-1].astype(mx.float32))
        top = set(np.argsort(-last, kind="stable")[: self.k].tolist())
        outs = sorted(top - self.want, key=lambda e: -last[e])
        ins = sorted(self.want - top, key=lambda e: -last[e])
        for a, b in zip(outs, ins):
            ya, yb = y[..., a], y[..., b]
            y[..., a] = yb
            y[..., b] = ya
        swapped = f"swapped {list(zip(outs, ins))}" if outs else "already ingot's"
        # A wanted expert tied with an unwanted one after the swap: the router's argpartition may keep either, so the
        # wanted one goes one step above it (in y's dtype).
        last = np.array(y.reshape(-1, y.shape[-1])[-1].astype(mx.float32))
        rest = max(last[e] for e in range(len(last)) if e not in self.want)
        tied = [e for e in sorted(self.want) if last[e] <= rest]
        step = max(abs(float(rest)), 1.0) * float(mx.finfo(y.dtype).eps)
        for e in tied:
            y[..., e] = (mx.array(rest, dtype=y.dtype) + step).astype(y.dtype)
        if tied:
            swapped += f", tie broken for {tied}"
        print(f"row {self.row[0]} layer {self.layer}: {swapped}", flush=True)
        return y


def force_router(model, spec, rows):
    """--force-router: wraps the router gate of each layer `spec` ({row: {layer: [experts]}}, rows 1…`rows`) names;
    returns arm(r), to call before row r's forward: it sets the wanted experts of row r (none for rows outside
    `spec`)."""
    spec = {int(r): {int(l): set(e) for l, e in ls.items()} for r, ls in spec.items()}
    row, gates = [0], {}
    for r, ls in spec.items():
        if not 1 <= r <= rows:
            raise ValueError(f"--force-router: row {r} not in 1…{rows}")
        for l, want in ls.items():
            mlp = model.layers[l].mlp
            if len(want) != mlp.top_k:
                raise ValueError(f"--force-router: row {r} layer {l}: want {mlp.top_k} distinct experts")
            if l not in gates:
                mlp.gate = gates[l] = _ForceTopK(mlp.gate, mlp.top_k, row, l)

    def arm(r):
        row[0] = r
        for l, g in gates.items():
            g.want = spec.get(r, {}).get(l)

    return arm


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
    ap.add_argument("--force-router", metavar="FILE",
                    help="JSON {row: {layer: [experts]}}: those rows pick these experts (ingot's)")
    a = ap.parse_args()
    ids = json.load(open(os.path.join(HERE, "out", a.pdir, f"{a.prompt}.json")))["ids"]
    force = json.load(open(os.path.join(HERE, "out", a.gen, f"{a.prompt}_mlx.json")))["ids"][: a.n]
    model, _ = load(resolve(a.model))
    if a.f32:
        model.set_dtype(mx.float32)
    arm = lambda r: None
    if a.force_router:
        try:
            arm = force_router(model, json.load(open(a.force_router)), len(force))
        except ValueError as e:
            ap.error(str(e))
    take = record_router(model) if a.router else None
    cache = make_prompt_cache(model)
    for s in range(0, len(ids), a.chunk):
        logits = model(mx.array(ids[s: s + a.chunk])[None], cache=cache)
        mx.eval(logits)
    rows = [np.array(logits[0, -1].astype(mx.float32))]
    routers = [take()] if take else []
    for j, t in enumerate(force, 1):
        arm(j)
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
