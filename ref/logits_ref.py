"""mlx-lm reference logits to measure ingot's KL (ingot-dev kl --ref mlx): last prompt position and n steps
forced with mlx-lm's greedy (out/<gen>/<prompt>_mlx.json from gen_ref.py). Writes out/<gen>/<prompt>_logits.npy
(fp32 [n + 1, V], mlx-lm's bf16 output converted). With --f32, the model with every activation in fp32 (the
quantized weights do not change): precision reference to compare mlx-lm bf16 and ingot
(out/<gen>/<prompt>_logits_f32.npy). With --router, also each MoE layer's gate logits (fp32, the scores its top-k
selects on) per row into out/<gen>/<prompt>_router[_f32].npy [n + 1, L, E], for ingot-dev kl --router-at. With
--force-router FILE ({row: {layer: [experts]}, "prompt": length}; rows 1… the steps, 0 the prompt's last row, -k the
row k before it, which need "prompt"), those rows' routers pick those experts (ingot's: ingot-dev --router-spec writes
them): the counterfactual reference that tells a flip carried by earlier near-tie flips from one at its layer.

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
    """A layer's router gate whose top-k, on each row of the call that `want` ({row offset in the call: (row,
    experts)}) names, becomes those k experts: each expert of the row's top-k outside them swaps its logit with one of
    them outside the top-k, both in descending logit order (the weights move by the margin). Other rows pass as they
    are."""

    def __init__(self, gate, k, layer):
        super().__init__()
        self.inner, self.k, self.layer = gate, k, layer
        self.want = {}

    def __call__(self, x):
        y = self.inner(x)
        if not self.want:
            return y
        shape, E = y.shape, y.shape[-1]
        flat = y.reshape(-1, E)
        rows = np.array(flat.astype(mx.float32))
        perm = np.tile(np.arange(E), (len(rows), 1))
        raise_to = np.zeros(rows.shape, dtype=np.float32)
        raised = np.zeros(rows.shape, dtype=bool)
        eps = float(mx.finfo(y.dtype).eps)
        for o, (row, want) in sorted(self.want.items()):
            last = rows[o]
            top = set(np.argsort(-last, kind="stable")[: self.k].tolist())
            outs = sorted(top - want, key=lambda e: -last[e])
            ins = sorted(want - top, key=lambda e: -last[e])
            for a, b in zip(outs, ins):
                perm[o, a], perm[o, b] = b, a
            swapped = f"swapped {list(zip(outs, ins))}" if outs else "already ingot's"
            # A wanted expert tied with an unwanted one after the swap: the router's argpartition may keep either, so
            # the wanted one goes one step above it (in y's dtype).
            after = last[perm[o]]
            rest = max(after[e] for e in range(E) if e not in want)
            tied = [e for e in sorted(want) if after[e] <= rest]
            step = max(abs(float(rest)), 1.0) * eps
            v = float((mx.array(rest, dtype=y.dtype) + step).astype(y.dtype).astype(mx.float32).item())
            for e in tied:
                raise_to[o, e], raised[o, e], after[e] = v, True, v
            if tied:
                swapped += f", tie broken for {tied}"
            got = set(np.argsort(-after, kind="stable")[: self.k].tolist())
            if got != want:
                raise RuntimeError(f"row {row} layer {self.layer}: forcing left top-k {sorted(got)}")
            print(f"row {row} layer {self.layer}: {swapped}", flush=True)
        flat = mx.take_along_axis(flat, mx.array(perm.astype(np.int32)), axis=-1)
        flat = mx.where(mx.array(raised), mx.array(raise_to).astype(y.dtype), flat)
        return flat.reshape(shape)


def force_router(model, spec, rows):
    """--force-router: wraps the router gate of each layer `spec` ({row: {layer: [experts]}}, and "prompt": the prompt's
    length, which rows ≤ 0 need) names. Rows 1…`rows` are the decode steps; 0 is the prompt's last row (logits row 0)
    and -k the row k before it. Returns arm(first, n, prompt), to call before a forward over rows first…first + n − 1
    of a prompt of `prompt` rows: it sets each gate's wanted experts on those rows (none for rows outside `spec`)."""
    spec = dict(spec)
    plen = spec.pop("prompt", None)
    spec = {int(r): {int(l): set(e) for l, e in ls.items()} for r, ls in spec.items()}
    if plen is None and any(r <= 0 for r in spec):
        raise ValueError('--force-router: rows ≤ 0 need "prompt", the prompt\'s length (--router-spec writes it)')
    gates = {}
    for r, ls in spec.items():
        if r > rows:
            raise ValueError(f"--force-router: row {r} not in …{rows} (0 and below: the prompt's rows, 0 its last)")
        for l, want in ls.items():
            mlp = model.layers[l].mlp
            if len(want) != mlp.top_k:
                raise ValueError(f"--force-router: row {r} layer {l}: want {mlp.top_k} distinct experts")
            if l not in gates:
                mlp.gate = gates[l] = _ForceTopK(mlp.gate, mlp.top_k, l)

    def arm(first, n, prompt):
        if plen is not None and prompt != plen:
            raise ValueError(f"--force-router: the spec is for a prompt of {plen} rows, this one has {prompt}")
        for l, g in gates.items():
            g.want = {r - first: (r, ls[l]) for r, ls in spec.items() if first <= r < first + n and l in ls}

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
                    help="JSON {row: {layer: [experts]}} (rows ≤ 0: the prompt's, 0 its last): those rows pick these experts")
    a = ap.parse_args()
    ids = json.load(open(os.path.join(HERE, "out", a.pdir, f"{a.prompt}.json")))["ids"]
    force = json.load(open(os.path.join(HERE, "out", a.gen, f"{a.prompt}_mlx.json")))["ids"][: a.n]
    model, _ = load(resolve(a.model))
    if a.f32:
        model.set_dtype(mx.float32)
    arm = lambda first, n, prompt: None
    if a.force_router:
        try:
            arm = force_router(model, json.load(open(a.force_router)), len(force))
        except ValueError as e:
            ap.error(str(e))
    take = record_router(model) if a.router else None
    cache = make_prompt_cache(model)
    for s in range(0, len(ids), a.chunk):
        arm(s - (len(ids) - 1), len(ids[s: s + a.chunk]), len(ids))
        logits = model(mx.array(ids[s: s + a.chunk])[None], cache=cache)
        mx.eval(logits)
    rows = [np.array(logits[0, -1].astype(mx.float32))]
    routers = [take()] if take else []
    for j, t in enumerate(force, 1):
        arm(j, 1, len(ids))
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
