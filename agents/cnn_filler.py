import ctypes as ct
from functools import cache
from pathlib import Path

import numpy as np

from conversion import State, to_state
from learning.encoding import encode_input
from learning.inference import load_weights, predict

WEIGHTS = Path(__file__).resolve().parent.parent / "cnngenetic.npz"
MOVES = ("forward", "left", "right")

lib = ct.CDLL(str(Path(__file__).resolve().parent.parent / "libtron.so"))
lib.choose_filler_move.argtypes = [ct.POINTER(State)]
lib.choose_filler_move.restype = ct.c_int
lib.player_area_has_opponent.argtypes = [ct.POINTER(State)]
lib.player_area_has_opponent.restype = ct.c_int


@cache
def _weights():
    return load_weights(WEIGHTS)


def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    if not lib.player_area_has_opponent(ct.byref(state)):
        return MOVES[lib.choose_filler_move(ct.byref(state))]

    inputs = encode_input(board, position, opponent_heads)
    center = inputs.shape[0] // 2
    legal = [
        inputs[center - 1, center, 0] == 0,
        inputs[center, center - 1, 0] == 0,
        inputs[center, center + 1, 0] == 0,
    ]
    if not any(legal):
        return MOVES[0]

    policy, _ = predict(inputs, _weights())
    return MOVES[int(np.argmax(np.where(legal, policy, -np.inf)))]
