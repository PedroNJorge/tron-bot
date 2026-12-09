"""Apply the gate-race rule after a base agent chooses its move."""

import ctypes as ct
from functools import wraps
from pathlib import Path

from conversion import State, to_state

lib = ct.CDLL(str(Path(__file__).resolve().parent.parent / "libtron.so"))
lib.choose_bottleneck_move.argtypes = [ct.POINTER(State), ct.c_int]
lib.choose_bottleneck_move.restype = ct.c_int
MOVES = ("forward", "left", "right")


def with_bottleneck(agent):
    @wraps(agent)
    def play(board, position, opponent_heads):
        base_move = MOVES.index(agent(board, position, opponent_heads))
        state = to_state(board, position, opponent_heads)
        return MOVES[lib.choose_bottleneck_move(ct.byref(state), base_move)]

    return play
