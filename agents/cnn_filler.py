import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np

from conversion import State, to_state

MOVES = ("forward", "left", "right")
WEIGHTS = Path(__file__).resolve().parent.parent / "cnngenetic.npz"
DEFAULT_ARCH = "local_global"
DEFAULT_BOARD_SIZE = 128

lib = ct.CDLL(str(Path(__file__).resolve().parent.parent / "libtron.so"))
lib.choose_filler_move.argtypes = [ct.POINTER(State)]
lib.choose_filler_move.restype = ct.c_int
lib.player_area_has_opponent.argtypes = [ct.POINTER(State)]
lib.player_area_has_opponent.restype = ct.c_int


def _resolve_arch(arch, board_size):
    if arch == "baseline":
        from learning.baseline_encoding import encode_input
        from learning.networks.baseline import build_cnn
        return encode_input, build_cnn, 128
    if arch == "local_global":
        from learning.encoding import encode_input
        from learning.networks.local_global import build_cnn
        return encode_input, build_cnn, board_size
    raise ValueError(f"unknown arch: {arch}")


def _crop_center(inputs, size):
    if inputs.shape[0] == size and inputs.shape[1] == size:
        return inputs
    center = inputs.shape[0] // 2
    start = center - size // 2
    end = start + size
    return inputs[start:end, start:end]


@cache
def _model():
    with np.load(WEIGHTS, allow_pickle=False) as data:
        arch = str(data["arch"]) if "arch" in data.files else DEFAULT_ARCH
        board_size = int(data["board_size"]) if "board_size" in data.files else DEFAULT_BOARD_SIZE
        weights = [np.array(data[f"arr_{i}"], dtype=np.float32) for i in range(len([k for k in data.files if k.startswith("arr_")]))]
    encode_input, build_cnn, input_size = _resolve_arch(arch, board_size)
    model = build_cnn()
    model(np.zeros((1, input_size, input_size, 2 if arch == "local_global" else 5), dtype=np.float32), training=False)
    model.set_weights(weights)
    return model, encode_input, input_size


def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    if not lib.player_area_has_opponent(ct.byref(state)):
        return MOVES[lib.choose_filler_move(ct.byref(state))]

    model, encode_input, input_size = _model()
    inputs = _crop_center(encode_input(board, position, opponent_heads), input_size)
    center = inputs.shape[0] // 2
    legal = [
        inputs[center - 1, center, 0] == 0,
        inputs[center, center - 1, 0] == 0,
        inputs[center, center + 1, 0] == 0,
    ]
    if not any(legal):
        return MOVES[0]

    out = model(inputs[None], training=False)
    policy = np.asarray(out["policy"], dtype=np.float32)[0]
    return MOVES[int(np.argmax(np.where(legal, policy, -np.inf)))]
