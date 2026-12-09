"""Chamber Edges Parity without the crossing-only battlefront cell estimate."""

import ctypes as ct

from agents.chambers_edges_parity import MOVES, lib
from conversion import State, to_state

lib.choose_chambers_full_rooms_move.argtypes = [ct.POINTER(State)]
lib.choose_chambers_full_rooms_move.restype = ct.c_int


def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    return MOVES[lib.choose_chambers_full_rooms_move(ct.byref(state))]
