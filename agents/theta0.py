"""Plays the network without search. TRON_MODEL selects the checkpoint."""

import os

import numpy as np
import torch

from learning.features import MOVES, ROOT, encode, to_state
from learning.model import TronNet, make_board

torch.set_num_threads(1)
_net = None


def load():
    global _net
    if _net is None:
        path = os.environ.get("TRON_MODEL", str(ROOT / "checkpoints" / "theta0" / "best.pt"))
        _net = TronNet()
        _net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        _net.eval()
    return _net


@torch.inference_mode()
def evaluate(state):
    """(policy probabilities, value) for player 0 of a C state."""
    bits, heads, features = encode(state)
    board = make_board(torch.from_numpy(bits)[None], torch.from_numpy(heads)[None])
    logits, value = load()(board, torch.from_numpy(features)[None])
    free = torch.from_numpy(features[[0, 4, 8]] > 0.5)
    if free.any():
        logits = logits.masked_fill(~free[None], -1e9)
    return torch.softmax(logits, 1)[0].numpy(), float(value)


def play(board, position, opponent_heads):
    policy, _ = evaluate(to_state(np.asarray(board), position, opponent_heads))
    return MOVES[int(policy.argmax())]
