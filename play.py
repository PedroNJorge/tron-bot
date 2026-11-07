import ctypes as ct
from pathlib import Path

from conversion import State, to_state

game = ct.CDLL(str(Path(__file__).resolve().parent / "libtron.so"))

MOVES = ("forward", "left", "right")

def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    return "forward"