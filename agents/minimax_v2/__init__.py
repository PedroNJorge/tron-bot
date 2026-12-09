import ctypes as ct
import os
from pathlib import Path

from agents.moves import possible_moves
from conversion import State, to_state

MOVES = ("forward", "left", "right")
DEFAULT_BUDGET_MS = 1000
BUDGET_MS = int(os.environ.get("TRON_BUDGET_MS", DEFAULT_BUDGET_MS))
FIXED_DEPTH = int(os.environ.get("TRON_FIXED_DEPTH", 0))
FIXED_K = int(os.environ.get("TRON_FIXED_K", 1))
K_MAX = int(os.environ.get("TRON_K_MAX", -1))
NEAR = int(os.environ.get("TRON_NEAR", -1))
MAX_DEPTH = int(os.environ.get("TRON_MAX_DEPTH", -1))
WEIGHTS = [int(v) if v.strip() else -1 for v in os.environ.get("TRON_W", "-1,-1,-1,-1,-1").split(",")]
FILL_MS = int(os.environ.get("TRON_FILL_MS", -1))

try:
    _lib = ct.CDLL(str(Path(__file__).resolve().parent.parent.parent / "libtron.so"))
    _lib.choose_minimax_move.argtypes = [ct.POINTER(State), ct.c_int]
    _lib.choose_minimax_move.restype = ct.c_int
    _lib.choose_minimax_fixed.argtypes = [ct.POINTER(State), ct.c_int, ct.c_int]
    _lib.choose_minimax_fixed.restype = ct.c_int
    _lib.minimax_last_depth.restype = ct.c_int
    _lib.minimax_last_ms.restype = ct.c_double
    for _name, _args, _values in (
        ("minimax_configure", 3, (K_MAX, NEAR, MAX_DEPTH)),
        ("minimax_configure_fill", 1, (FILL_MS,)),
        ("minimax_configure_weights", 5, tuple(WEIGHTS)),
    ):
        try:
            _fn = getattr(_lib, _name)
            _fn.argtypes = [ct.c_int] * _args
            _fn.restype = None
            _fn(*_values)
        except Exception:
            pass
except Exception:
    _lib = None


def _fallback(board, position):
    """First of forward/left/right that is free."""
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