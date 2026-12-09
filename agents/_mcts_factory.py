"""Builds an MCTS player with its own network and tree, so several weight files can share one process.

The time budget counts from the moment play() is called (conversion included), so the answer is
back before MCTS_TIME_MS milliseconds (default 1300; the limit is 1500).
"""

import ctypes as ct
import os
import time
from pathlib import Path

from conversion import State, to_state
from learning.features import MOVES, ROOT

NODES, RIDERS = 200_000, 16
lib = ct.CDLL(str(ROOT / "libtron.so"))
lib.net_load.argtypes = [ct.c_char_p]
lib.net_load.restype = ct.c_void_p
lib.mcts_create.argtypes = [ct.c_int, ct.c_float, ct.c_uint64, ct.c_int]
lib.mcts_create.restype = ct.c_void_p
lib.mcts_reset.argtypes = [ct.c_void_p, ct.POINTER(State)]
lib.mcts_set_opponents.argtypes = [ct.c_void_p, ct.c_int]
lib.mcts_run_net.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
lib.mcts_run_net.restype = ct.c_int
lib.mcts_best_move.argtypes = [ct.c_void_p]
lib.mcts_best_move.restype = ct.c_int
lib.voronoi_closed_pocket.argtypes = [ct.POINTER(State)]
lib.voronoi_closed_pocket.restype = ct.c_int
lib.voronoi_fill_move.argtypes = [ct.POINTER(State)]
lib.voronoi_fill_move.restype = ct.c_int


def make_player(weights, default_ms=1300, pocket=True):
    path = Path(weights)
    if not path.is_absolute():
        path = ROOT / path
    net = lib.net_load(str(path).encode())
    if not net:
        raise FileNotFoundError(f"cannot load network weights from {path}")
    tree = lib.mcts_create(NODES, float(os.environ.get("MCTS_CPUCT", "2.0")), 1, RIDERS)
    lib.mcts_set_opponents(tree, 1 if os.environ.get("MCTS_OPPONENTS", "fitted") == "fitted" else 0)

    def play(board, position, opponent_heads):
        start = time.perf_counter()
        try:
            state = to_state(board, position, opponent_heads)
            if pocket and lib.voronoi_closed_pocket(ct.byref(state)):
                return MOVES[lib.voronoi_fill_move(ct.byref(state))]  # closed pocket: fill it, no search
            budget = float(os.environ.get("MCTS_TIME_MS", default_ms))
            left = int(budget - (time.perf_counter() - start) * 1000 - 5)  # 5 ms for the return
            lib.mcts_reset(tree, ct.byref(state))
            lib.mcts_run_net(tree, net, max(left, 1), 0)
            return MOVES[lib.mcts_best_move(tree)]
        except Exception:
            return "forward"

    return play
