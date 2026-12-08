"""Mean KL between two logits files from logits_ref.py (by default, mlx-lm fp32 ‖ mlx-lm bf16 of one prompt): the
own noise of mlx-lm in bf16, which the fidelity of the toys (ci.sh --toy) used as the fidelity ceiling when the routing of the toy MoE
is unstable (see the fidelity function in scripts/ci/fidelity.sh).

--at P[,P…] also prints the KL at those rows (row j = after j forced steps).

Usage:
  ref/.venv/bin/python ref/kl_npy.py --gen ci-fid-moe --prompt 512 [--at 41,5]
"""
import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def logp(v):
    v = v.astype(np.float64)
    m = v.max(axis=-1, keepdims=True)
    return v - (np.log(np.exp(v - m).sum(axis=-1, keepdims=True)) + m)


def rows(s):
    """--at: P[,P…] as ints; a bad item is a usage error."""
    out = []
    for x in s.split(","):
        if x:
            try:
                out.append(int(x))
            except ValueError:
                raise argparse.ArgumentTypeError(f"{x} is not a row") from None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--prompt", default="512")
    ap.add_argument("--at", type=rows, default=[], help="rows whose KL is also printed, P[,P…]")
    a = ap.parse_args()
    base = os.path.join(HERE, "out", a.gen, a.prompt)
    p, q = logp(np.load(base + "_logits_f32.npy")), logp(np.load(base + "_logits.npy"))
    # qwen4_vision_ref.py's ref mode keeps the greedy's rows (n), its logits mode the n + 1 forced ones.
    p, q = p[:len(q)], q[:len(p)]
    kls = np.where(p > -30, np.exp(p) * (p - q), 0).sum(axis=-1)
    if any(not 0 <= r < len(kls) for r in a.at):
        ap.error(f"--at: rows 0…{len(kls) - 1}")
    print(f"{a.prompt}: KL(mlx-lm fp32 ‖ mlx-lm bf16) mean over {len(kls)} positions {kls.mean():.5f}, "
          f"median {np.median(kls):.5f}, max {kls.max():.4f}")
    for r in a.at:
        print(f"KL at {r}: {kls[r]:.4f}")


if __name__ == "__main__":
    main()
