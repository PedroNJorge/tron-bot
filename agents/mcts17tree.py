import ctypes as ct
from pathlib import Path

from conversion import State, to_state

lib = ct.CDLL(str(Path(__file__).resolve().parent.parent / "libtron.so"))
lib.choose_mcts17tree_move.argtypes = [ct.POINTER(State)]
lib.choose_mcts17tree_move.restype = ct.c_int

MOVES = ("forward", "left", "right")

def play(board, position, opponent_heads):
    global lib
    state = to_state(board, position, opponent_heads)
    return MOVES[lib.choose_mcts17tree_move(ct.byref(state))]

