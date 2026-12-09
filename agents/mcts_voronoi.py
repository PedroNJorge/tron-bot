import ctypes as ct
from pathlib import Path

from conversion import State, to_state

lib = ct.CDLL(str(Path(__file__).resolve().parent.parent / "libtron.so"))
lib.choose_mcts_voronoi_move.argtypes = [ct.POINTER(State)]
lib.choose_mcts_voronoi_move.restype = ct.c_int
lib.choose_chambers_edges_parity_move.argtypes = [ct.POINTER(State)]
lib.choose_chambers_edges_parity_move.restype = ct.c_int
lib.player_area_has_opponent.argtypes = [ct.POINTER(State)]
lib.player_area_has_opponent.restype = ct.c_int
MOVES = ("forward", "left", "right")


def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    if not lib.player_area_has_opponent(ct.byref(state)):
        return MOVES[lib.choose_chambers_edges_parity_move(ct.byref(state))]
    return MOVES[lib.choose_mcts_voronoi_move(ct.byref(state))]
