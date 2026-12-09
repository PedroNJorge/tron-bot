"""Write a trained TronNet checkpoint as the flat float32 file read by engine/net.c.

    python tools/export_net.py checkpoints/theta0/best_v1.pt            # writes best_v1.bin next to it
    python tools/export_net.py checkpoints/theta0/best_v1.pt out.bin

Layout (all little-endian): four uint32 (magic, version, number of floats, number of
features), then for each layer its weights and its biases. Convolution weights are
stored as [ky][kx][in][out], linear weights as [in][out], and the trunk's input
rows are reordered for the channels-last layout the C code uses.
"""

import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch

MAGIC, VERSION = 0x4E4F5254, 1  # "TRON"


def _conv(sd, name):
    w = sd[name + ".weight"].numpy()
    if w.shape[2] == 1:  # 1 x 1 convolution: [out, in, 1, 1] -> [in][out]
        w = w[:, :, 0, 0].T
    else:  # [out, in, ky, kx] -> [ky][kx][in][out]
        w = w.transpose(2, 3, 1, 0)
    return [w, sd[name + ".bias"].numpy()]


def export(checkpoint, output=None):
    checkpoint = Path(checkpoint)
    output = Path(output) if output else checkpoint.with_suffix(".bin")
    sd = {k: v.detach().cpu().float() for k, v in torch.load(checkpoint, map_location="cpu", weights_only=True).items()}
    parts = []
    for name in ("full.0", "full.2", "full.4", "full.6", "full.8", "full.10", "full.12",
                 "near.0", "near.2", "near.4", "near.6"):
        parts += _conv(sd, name)

    w = sd["trunk.0.weight"].numpy()  # [64, 1040]
    n_features = w.shape[1] - 1024
    rows = []
    for block in (w[:, :512], w[:, 512:1024]):
        # PyTorch flattens as [channel][y][x]; the C code uses [y][x][channel]
        rows.append(block.reshape(64, 8, 64).transpose(2, 1, 0).reshape(512, 64))
    rows.append(w[:, 1024:].T)
    parts += [np.concatenate(rows), sd["trunk.0.bias"].numpy()]
    parts += [sd["policy.weight"].numpy().T, sd["policy.bias"].numpy()]
    parts += [sd["value.weight"].numpy().T, sd["value.bias"].numpy()]

    flat = np.concatenate([np.ascontiguousarray(p, np.float32).ravel() for p in parts])
    temporary = output.with_name(f"{output.name}.{os.getpid()}.tmp")  # several processes may export at once
    with open(temporary, "wb") as f:
        f.write(struct.pack("<4I", MAGIC, VERSION, flat.size, n_features))
        flat.astype("<f4").tofile(f)
    os.replace(temporary, output)
    return output


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    print(export(*sys.argv[1:]))
