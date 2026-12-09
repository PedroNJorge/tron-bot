"""Open-loop MCTS agent. The search runs in C (agents/mcts.c).

Leaf values are random for now (smoke test), so this is not a strong player.
"""

import ctypes as ct
import os
from pathlib import Path

from conversion import State, to_state

lib = ct.CDLL(str(Path(__file__).resolve().parent.parent / "libtron.so"))
lib.choose_mcts_move.argtypes = [ct.POINTER(State), ct.c_int]
lib.choose_mcts_move.restype = ct.c_int

MOVES = ("forward", "left", "right")

# Search time per move. The tournament limit is 1500 ms; keep a wide margin.
TIME_MS = int(os.environ.get("MCTS_TIME_MS", "1000"))


def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    return MOVES[lib.choose_mcts_move(ct.byref(state), TIME_MS)]
