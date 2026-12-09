"""Python access to the C encoder and simulator in libtron.so (run `make`)."""

import ctypes as ct
from pathlib import Path

import numpy as np

from conversion import MAX_P, State, to_state

ROOT = Path(__file__).resolve().parent.parent

BITS, HEADS, FEATURES = 128 * 128 // 8, MAX_P - 1, 16
MOVES = ("forward", "left", "right")
TURN = (0, 3, 1)  # added to the heading, modulo 4

lib = ct.CDLL(str(ROOT / "libtron.so"))
P = ct.POINTER(State)
lib.tron_view.argtypes = [P, ct.c_int, P]
lib.tron_view.restype = None
lib.tron_encode.argtypes = [P, ct.c_void_p, ct.c_void_p, ct.c_void_p]
lib.tron_encode.restype = None
lib.state_advance.argtypes = [P]
lib.state_advance.restype = None
lib.choose_chambers_edges_parity_move.argtypes = [P]
lib.choose_chambers_edges_parity_move.restype = ct.c_int


def encode(state):
    """(occupied bits, opponent head cells, global features) for player 0."""
    bits = np.empty(BITS, np.uint8)
    heads = np.empty(HEADS, np.int16)
    features = np.empty(FEATURES, np.float32)
    lib.tron_encode(ct.byref(state), bits.ctypes.data, heads.ctypes.data, features.ctypes.data)
    return bits, heads, features


def view(state, player):
    out = State()
    lib.tron_view(ct.byref(state), player, ct.byref(out))
    return out


def alive(state):
    return [i for i in range(MAX_P) if state.playern >> i & 1]


def set_move(state, player, move):
    word = state.players[player]
    heading = ((word >> 16 & 3) + TURN[move]) & 3
    state.players[player] = (word & 0xFFFF) | (heading << 16)


def free_moves(state, player=0):
    word = state.players[player]
    row, column, heading = word & 127, word >> 8 & 127, word >> 16 & 3
    out = []
    for move in range(3):
        d = (heading + TURN[move]) & 3
        out.append(not state.board[(row + (1, 0, -1, 0)[d]) & 127][(column + (0, -1, 0, 1)[d]) & 127])
    return out


def final_values(death_turns):
    """Value of every rider: 1 - 2 (rank - 1) / (riders - 1), ties share ranks."""
    death = np.asarray(death_turns)
    rank = np.array([1 + (death > d).sum() + ((death == d).sum() - 1) / 2 for d in death])
    return (1 - 2 * (rank - 1) / (len(death) - 1)).astype(np.float32)
