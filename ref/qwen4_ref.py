"""Reference for the qwen4_moe family (Qwen4-35B-A3B, toy-qwen4-moe): mlx-lm 0.32.2 has no qwen4_moe. Its model is
mlx-lm's qwen4_exp with the `qwen4_moe` mapping of mlx-lm PR #2140 (head 7b35ab5), which only exists on mlx-lm's main
layout (mlx_lm.layers, since #2082), so this family's references run from their own venv (docs/development.md):

  uv venv -p 3.13 ref/.venv-qwen4
  uv pip install -p ref/.venv-qwen4/bin/python mlx numpy pillow \\
      "mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@7b35ab57159442082a64f0a8282ea61b4940cd17"

The scripts here import `create_attention_mask` from mlx_lm.models.base (0.32.2); on the main layout it lives in
mlx_lm.layers.attention, so this wrapper puts it back where they look for it, checks that qwen4_moe resolves to
qwen4_exp and runs the wrapped script unchanged (gen_ref.py, logits_ref.py, or another wrapper).

The n-gram tables (16 × ~10M rows, 11.5 GB at 4 bits in Qwen4-35B-A3B) would not fit next to the rest of the model on
a 32 GB Mac, and each position reads only 16 of their rows. So `load_model` is wrapped: the model loads lazily, each
table's QuantizedEmbedding is replaced by `MmapRows`, which takes the rows from the safetensors file (numpy memmap) and
dequantizes them with the same `mx.dequantize` call as QuantizedEmbedding (in the dtype of the PLE layer's scales, so
`set_dtype(float32)` reaches it as it would reach the table), and only then is the rest evaluated. The same values as
mlx-lm with the tables in memory; on the toy both give the same logits.

Usage (same arguments as the wrapped script):
  .venv-qwen4/bin/python qwen4_ref.py gen_ref.py --model ~/.cache/ingot/toy/toy-qwen4-moe --pdir prompts-toy ...
  .venv-qwen4/bin/python qwen4_ref.py logits_ref.py --f32 --model ... --gen ...
"""
import glob
import json
import os
import runpy
import struct
import sys

import mlx.core as mx
import mlx_lm.models.base as base
import mlx_lm.utils as mlu
import numpy as np
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.utils import MODEL_REMAPPING

HERE = os.path.dirname(os.path.abspath(__file__))


def _headers(path):
    """name -> (file, dtype, shape, absolute offset) of every tensor in the model folder's safetensors."""
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = (f, v["dtype"], v["shape"], 8 + n + v["data_offsets"][0])
    return out


class MmapRows:
    """A 4-bit QuantizedEmbedding whose weight, scales and biases stay in the file: rows gathered from memmaps."""

    def __init__(self, hdr, prefix, ref, group_size, bits, mode):
        def mm(name, np_dtype):
            f, _, shape, off = hdr[prefix + name]
            return np.memmap(f, dtype=np_dtype, mode="r", offset=off, shape=tuple(shape))

        self.w, self.s, self.b = mm("weight", np.uint32), mm("scales", np.uint16), mm("biases", np.uint16)
        self.ref, self.group_size, self.bits, self.mode = ref, group_size, bits, mode

    def __call__(self, x):
        idx = np.array(x).astype(np.int64)
        dt = self.ref.scales.dtype

        def rows(a, t):
            return mx.array(a[idx.reshape(-1)].reshape(*idx.shape, a.shape[-1])).view(t)

        return mx.dequantize(
            rows(self.w, mx.uint32), scales=rows(self.s, mx.bfloat16).astype(dt),
            biases=rows(self.b, mx.bfloat16).astype(dt), group_size=self.group_size, bits=self.bits, mode=self.mode)


_load_model = mlu.load_model


def _load_model_mmap_ngrams(model_path, lazy=False, *args, **kwargs):
    model, config = _load_model(model_path, True, *args, **kwargs)
    if config.get("model_type") in ("qwen4_moe", "qwen4_exp"):
        hdr = _headers(str(model_path))
        for i, layer in enumerate(model.model.layers):
            if layer.ple is None:
                continue
            ne = layer.ple.ple_embedding
            tables = []
            for h, t in enumerate(ne.ngram_embedding):
                prefix = next(p for p in (f"model.layers.{i}.ple.ple_embedding.ngram_embedding.{h}.",
                                          f"language_model.model.layers.{i}.ple.ple_embedding.ngram_embedding.{h}.")
                              if p + "weight" in hdr)
                tables.append(MmapRows(hdr, prefix, layer.ple.key_proj, t.group_size, t.bits, t.mode))
            ne.ngram_embedding = tables
    if not lazy:
        mx.eval(model.parameters())
    return model, config


mlu.load_model = _load_model_mmap_ngrams

if not hasattr(base, "create_attention_mask"):
    base.create_attention_mask = create_attention_mask
if MODEL_REMAPPING.get("qwen4_moe") != "qwen4_exp":
    sys.exit("qwen4_ref.py: this mlx-lm does not map qwen4_moe to qwen4_exp (install mlx-lm at 7b35ab5, see above)")

if __name__ == "__main__":
    script = os.path.join(HERE, sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    sys.path.insert(0, HERE)
    runpy.run_path(script, run_name="__main__")
