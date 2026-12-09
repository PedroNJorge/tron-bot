"""Minimax agent: thin ctypes wrapper around choose_minimax_move() in C.

play() must never raise and must always return a legal-looking move string,
because a timeout or exception makes the engine play "forward" for us.
If libtron.so cannot be loaded or the call fails, a pure-Python safe move is used.
"""
import ctypes as ct
import os
from pathlib import Path

from agents.moves import possible_moves
from conversion import State, to_state

MOVES = ("forward", "left", "right")

# Search budget in milliseconds. The limit is 1500 ms; keep a safety margin.
# Experiments override it with the TRON_BUDGET_MS environment variable.
DEFAULT_BUDGET_MS = 1000
BUDGET_MS = int(os.environ.get("TRON_BUDGET_MS", DEFAULT_BUDGET_MS))

# EXPERIMENTAL (step 6, before time control exists): TRON_FIXED_DEPTH > 0 plays a fixed-depth search against the
# TRON_FIXED_K nearest opponents instead of the dispatcher. Off by default; the cost grows as (3 * 3^k)^depth.
FIXED_DEPTH = int(os.environ.get("TRON_FIXED_DEPTH", 0))
FIXED_K = int(os.environ.get("TRON_FIXED_K", 1))
# Search tunables (defaults live in minimax.c): opponents modelled, distance at which an opponent counts, depth cap.
K_MAX = int(os.environ.get("TRON_K_MAX", -1))
NEAR = int(os.environ.get("TRON_NEAR", -1))
MAX_DEPTH = int(os.environ.get("TRON_MAX_DEPTH", -1))
FILL_MS = int(os.environ.get("TRON_FILL_MS", -1))  # endgame filler time per move; 0 = chambers agent

try:
    _lib = ct.CDLL(str(Path(__file__).resolve().parent.parent.parent / "libtron.so"))
    _lib.choose_minimax_move.argtypes = [ct.POINTER(State), ct.c_int]
    _lib.choose_minimax_move.restype = ct.c_int
    _lib.choose_minimax_fixed.argtypes = [ct.POINTER(State), ct.c_int, ct.c_int]
    _lib.choose_minimax_fixed.restype = ct.c_int
    _lib.minimax_configure.argtypes = [ct.c_int, ct.c_int, ct.c_int]
    _lib.minimax_configure.restype = None
    _lib.minimax_last_depth.restype = ct.c_int
    _lib.minimax_last_ms.restype = ct.c_double
    _lib.minimax_configure(K_MAX, NEAR, MAX_DEPTH)  # negative = keep the C default
    _lib.minimax_configure_fill.argtypes = [ct.c_int]
    _lib.minimax_configure_fill.restype = None
    _lib.minimax_configure_fill(FILL_MS)
except Exception:  # missing .so, wrong architecture, symbol not found
    _lib = None


def _fallback(board, position):
    """Pure-Python legal move: first of forward/left/right that is free."""
    row, column = int(position[0]), int(position[1])
    dy = (1, 0, -1, 0)
    dx = (0, -1, 0, 1)
    height, width = board.shape
    for move, direction in possible_moves(position):
        if not board[(row + dy[direction]) % height][(column + dx[direction]) % width]:
            return move
    return "forward"


def play(board, position, opponent_heads):
    try:
        if _lib is None:
            return _fallback(board, position)
        state = to_state(board, position, opponent_heads)
        if FIXED_DEPTH > 0:
            move = _lib.choose_minimax_fixed(ct.byref(state), FIXED_DEPTH, FIXED_K)
        else:
            move = _lib.choose_minimax_move(ct.byref(state), BUDGET_MS)
        if move in (0, 1, 2):
            return MOVES[move]
    except Exception:
        pass
    try:
        return _fallback(board, position)
    except Exception:
        return "forward"