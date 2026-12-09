"""Open-loop MCTS (agents/mcts.c) whose leaves are evaluated by the theta_0 network.

The C code owns the tree; this file only evaluates leaves:

    mcts_select  -> a leaf state          (C)
    encode + net -> prior, value          (here)
    mcts_backup  -> store them, update    (C)

Environment variables:
    MCTS_TIME_MS   search time per move (default 1000; the limit is 1500)
    MCTS_SIMS      stop after this many simulations (default: time only)
    MCTS_CPUCT     exploration constant (default 2.0)
    MCTS_OPPONENTS fitted (default) or uniform: how the tree models the opponents
    TRON_MODEL     checkpoint (default checkpoints/theta0/best.pt)
"""

import ctypes as ct
import os
import time

import numpy as np
import torch

from conversion import State, to_state
from learning.features import MOVES, ROOT, encode
from learning.model import TronNet, make_board

torch.set_num_threads(1)

lib = ct.CDLL(str(ROOT / "libtron.so"))
lib.mcts_create.argtypes = [ct.c_int, ct.c_float, ct.c_uint64, ct.c_int]
lib.mcts_create.restype = ct.c_void_p
lib.mcts_destroy.argtypes = [ct.c_void_p]
lib.mcts_reset.argtypes = [ct.c_void_p, ct.POINTER(State)]
lib.mcts_select.argtypes = [ct.c_void_p, ct.POINTER(State)]
lib.mcts_select.restype = ct.c_int
lib.mcts_backup.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float), ct.c_float]
lib.mcts_set_opponents.argtypes = [ct.c_void_p, ct.c_int]
lib.mcts_best_move.argtypes = [ct.c_void_p]
lib.mcts_best_move.restype = ct.c_int
lib.mcts_root_stats.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int),
                                ct.POINTER(ct.c_float)]

NODES, RIDERS = 200_000, 16
_net = _tree = None
last = {}  # statistics of the latest search, for debugging and the arena


def _load():
    global _net, _tree
    if _net is None:
        path = os.environ.get("TRON_MODEL", str(ROOT / "checkpoints" / "theta0" / "best.pt"))
        _net = TronNet()
        _net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        _net.eval()
        _tree = lib.mcts_create(NODES, float(os.environ.get("MCTS_CPUCT", "2.0")), 1, RIDERS)
        if not _tree:
            raise MemoryError("mcts_create failed")
        model = os.environ.get("MCTS_OPPONENTS", "fitted")
        if model not in ("fitted", "uniform"):
            raise ValueError("MCTS_OPPONENTS must be fitted or uniform")
        lib.mcts_set_opponents(_tree, 1 if model == "fitted" else 0)
    return _net, _tree


@torch.inference_mode()
def evaluate(net, state):
    """(prior over the three moves, value) for player 0 of a C state."""
    bits, heads, features = encode(state)
    board = make_board(torch.from_numpy(bits)[None], torch.from_numpy(heads)[None])
    logits, value = net(board, torch.from_numpy(features)[None])
    free = torch.from_numpy(features[[0, 4, 8]] > 0.5)[None]
    if free.any():
        logits = logits.masked_fill(~free, -1e9)
    return torch.softmax(logits, 1)[0].numpy().astype(np.float32), float(value)


def search(state, time_ms, max_sims=0):
    """Run the search from `state` (a C State, us = player 0); returns the move."""
    net, tree = _load()
    lib.mcts_reset(tree, ct.byref(state))
    leaf = State()
    deadline = time.perf_counter() + time_ms / 1000
    sims = -1  # the first evaluation is the root, not a simulation
    while time.perf_counter() < deadline and (not max_sims or sims < max_sims):
        status = lib.mcts_select(tree, ct.byref(leaf))
        if status == 1:
            prior, value = evaluate(net, leaf)
            lib.mcts_backup(tree, prior.ctypes.data_as(ct.POINTER(ct.c_float)), value)
        elif status < 0:
            raise RuntimeError("mcts_select called with an evaluation pending")
        sims += 1
    visits, available, q = (ct.c_int * 3)(), (ct.c_int * 3)(), (ct.c_float * 3)()
    lib.mcts_root_stats(tree, visits, available, q)
    last.update(sims=max(sims, 0), visits=list(visits), q=list(q))
    return lib.mcts_best_move(tree)


def play(board, position, opponent_heads):
    state = to_state(board, position, opponent_heads)
    time_ms = int(os.environ.get("MCTS_TIME_MS", "1000"))
    return MOVES[search(state, time_ms, int(os.environ.get("MCTS_SIMS", "0")))]
