import ctypes as ct
from pathlib import Path

from conversion import State, to_state

lib = ct.CDLL(str(Path(__file__).resolve().parent.parent / "libtron.so"))
lib.choose_articulated_territory_move.argtypes = [ct.POINTER(State)]
lib.choose_articulated_territory_move.restype = ct.c_int

MOVES = ("forward", "left", "right")


def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    return MOVES[lib.choose_articulated_territory_move(ct.byref(state))]
