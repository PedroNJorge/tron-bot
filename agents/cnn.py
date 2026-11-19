from functools import cache
from pathlib import Path

import numpy as np

from learning.encoding import encode_input
from learning.inference import load_weights, predict

WEIGHTS = Path(__file__).resolve().parent.parent / 'models' / 'baseline.npz'
MOVES = ('forward', 'left', 'right')


@cache
def _weights():
    return load_weights(WEIGHTS)


def play(board, position, opponent_heads):
    inputs = encode_input(board, position, opponent_heads)
    center = inputs.shape[0] // 2
    legal = [
        inputs[center - 1, center, 0] == 0,
        inputs[center, center - 1, 0] == 0,
        inputs[center, center + 1, 0] == 0,
    ]
    if not any(legal):
        return MOVES[0]

    policy, _ = predict(inputs, _weights())
    return MOVES[int(np.argmax(np.where(legal, policy, -np.inf)))]
