from pathlib import Path

import numpy as np
from tensorflow import keras

import learning.layers  # Registers CircularPadding2D.
from learning.baseline_encoding import encode_input

MOVES = ('forward', 'left', 'right')

model = keras.models.load_model(
    Path(__file__).resolve().parent.parent / 'models' / 'baseline.keras',
    compile=False,
)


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

    logits = model(inputs[None], training=False)['policy'].numpy()[0]
    return MOVES[int(np.argmax(np.where(legal, logits, -np.inf)))]
