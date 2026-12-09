"""Open-loop MCTS with the network, both in C (agents/mcts.c, engine/net.c).

Same search as agents/mcts_net.py, but PyTorch is only needed once, to turn a .pt
checkpoint into the .bin weight file (tools/export_net.py). At play time Python
only passes the state in and reads the move out.

Environment variables:
    TRON_WEIGHTS    weight file (.bin)
    TRON_MODEL      checkpoint (.pt); exported next to itself as .bin when needed
    (default)       checkpoints/theta0/best.bin, or best.pt exported to it
    MCTS_TIME_MS    search time per move (default 1000; the limit is 1500)
    MCTS_SIMS       stop after this many simulations (default: time only)
    MCTS_CPUCT      exploration constant (default 2.0)
    MCTS_OPPONENTS  fitted (default) or uniform: how the tree models the opponents
"""

import ctypes as ct
import os
import sys
from pathlib import Path

from conversion import State, to_state
from learning.features import MOVES, ROOT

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
lib.mcts_root_stats.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.POINTER(ct.c_float)]

NODES, RIDERS = 200_000, 16
_net = _tree = None
last = {}  # statistics of the latest search


def weights_path():
    """The .bin file to use, exporting a .pt checkpoint first when there is no fresh .bin."""
    explicit = os.environ.get("TRON_WEIGHTS")
    if explicit:
        return Path(explicit)
    checkpoint = Path(os.environ.get("TRON_MODEL", ROOT / "checkpoints" / "theta0" / "best.pt"))
    weights = checkpoint.with_suffix(".bin")
    if checkpoint.exists() and (not weights.exists() or weights.stat().st_mtime < checkpoint.stat().st_mtime):
        sys.path.insert(0, str(ROOT / "tools"))
        from export_net import export  # needs PyTorch, only for this step

        export(checkpoint, weights)
    return weights


def _load():
    global _net, _tree
    if _net is None:
        path = weights_path()
        net = lib.net_load(str(path).encode())
        if not net:
            raise FileNotFoundError(f"cannot load network weights from {path}")
        tree = lib.mcts_create(NODES, float(os.environ.get("MCTS_CPUCT", "2.0")), 1, RIDERS)
        if not tree:
            raise MemoryError("mcts_create failed")
        model = os.environ.get("MCTS_OPPONENTS", "fitted")
        if model not in ("fitted", "uniform"):
            raise ValueError("MCTS_OPPONENTS must be fitted or uniform")
        lib.mcts_set_opponents(tree, 1 if model == "fitted" else 0)
        _net, _tree = net, tree
    return _net, _tree


# Load when the module is imported, not on the first move.
_load()


def search(state, time_ms, max_sims=0):
    """Run the search from `state` (a C State, us = player 0); returns the move."""
    net, tree = _load()
    lib.mcts_reset(tree, ct.byref(state))
    sims = lib.mcts_run_net(tree, net, int(time_ms), int(max_sims))
    visits, available, q = (ct.c_int * 3)(), (ct.c_int * 3)(), (ct.c_float * 3)()
    lib.mcts_root_stats(tree, visits, available, q)
    last.update(sims=sims, visits=list(visits), q=list(q))
    return lib.mcts_best_move(tree)


def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    time_ms = int(os.environ.get("MCTS_TIME_MS", "1000"))
    return MOVES[search(state, time_ms, int(os.environ.get("MCTS_SIMS", "0")))]
