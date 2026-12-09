import ctypes as ct
from operator import index

from agents.chambers_edges_parity import MOVES, lib
from conversion import MAX_P, State, to_state

lib.choose_chambers_minimax_move_with_opponents.argtypes = [
    ct.POINTER(State), ct.c_int, ct.c_int
]
lib.choose_chambers_minimax_move_with_opponents.restype = ct.c_int
lib.choose_chambers_minimax_move_mode.argtypes = [
    ct.POINTER(State), ct.c_int, ct.c_int, ct.c_int
]
lib.choose_chambers_minimax_move_mode.restype = ct.c_int


def play(board, position, opponent_heads, *, depth=2, n_opponents=1, full_rooms=False):
    n_opponents = index(n_opponents)
    if not 1 <= n_opponents < MAX_P:
        raise ValueError(f"n_opponents must be between 1 and {MAX_P - 1}")
    state = to_state(board, position, opponent_heads)
    move = lib.choose_chambers_minimax_move_mode(
        ct.byref(state), depth, n_opponents, bool(full_rooms)
    )
    return MOVES[move]
