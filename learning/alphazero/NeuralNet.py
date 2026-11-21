"""Keras wrapper for the existing local/global CNN and self-play targets."""

from pathlib import Path

import numpy as np
from tensorflow import keras

import learning.layers  # Registers CircularPadding2D.

MODEL_PATH = Path(__file__).resolve().parents[2] / 'models' / 'cnn_local_global.keras'


class NeuralNet:
    def __init__(self, game):
        self.action_size = game.getActionSize()
        self.model = keras.models.load_model(MODEL_PATH, compile=False)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss={
                'policy': keras.losses.CategoricalCrossentropy(from_logits=True),
                'value': 'mse',
            },
            loss_weights={'policy': 1.0, 'value': 0.25},
        )

    def train(self, examples, epochs=10, batch_size=32):
        """Train on (canonical_board, MCTS_policy, rank_value) at one board size.

        Only the current batch is stacked in memory. Return per-epoch losses.
        """
        if not examples:
            raise ValueError('Expected self-play examples')
        if epochs < 1 or batch_size < 1:
            raise ValueError('Epochs and batch size must be positive')

        rng = np.random.default_rng()
        history = []
        for _ in range(epochs):
            indices = rng.permutation(len(examples))
            self.model.reset_metrics()
            for start in range(0, len(indices), batch_size):
                selected = indices[start:start + batch_size]
                boards, policies, values = zip(*(examples[i] for i in selected))
                inputs = np.asarray(boards, dtype=np.float32)
                targets = {
                    'policy': np.asarray(policies, dtype=np.float32),
                    'value': np.asarray(values, dtype=np.float32).reshape(-1, 1),
                }
                if targets['policy'].shape != (len(selected), self.action_size):
                    raise ValueError('Expected one action-probability vector per board')
                losses = self.model.train_on_batch(inputs, targets, return_dict=True)
            history.append({name: float(value) for name, value in losses.items()})
        return history

    def predict(self, board):
        """Return action probabilities and a scalar value for a canonical board.

        Legal-action masking belongs to the search, not the network.
        """
        inputs = np.asarray(board, dtype=np.float32)
        outputs = self.model(inputs[None], training=False)
        policy = keras.ops.softmax(outputs['policy'], axis=-1).numpy()[0]
        value = float(outputs['value'].numpy()[0, 0])
        return policy, value

    def save_checkpoint(self, folder, filename):
        """Save a full .keras checkpoint, including Adam state."""
        path = Path(folder) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)

    def load_checkpoint(self, folder, filename):
        """Restore a checkpoint saved by this wrapper, including Adam state."""
        self.model = keras.models.load_model(Path(folder) / filename)
