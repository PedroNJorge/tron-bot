"""The fitted opponent rule (agents/mcts.c) played as an agent: its most probable move."""

import ctypes as ct
from pathlib import Path

from conversion import State, to_state

lib = ct.CDLL(str(Path(__file__).resolve().parent.parent / "libtron.so"))
lib.choose_rule_move.argtypes = [ct.POINTER(State)]
lib.choose_rule_move.restype = ct.c_int

MOVES = ("forward", "left", "right")


def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    return MOVES[lib.choose_rule_move(ct.byref(state))]
