"""NumPy inference for the CNN exported by tools/train_cnn.ipynb."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def load_weights(path):
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != 12:
            raise ValueError('Expected 12 weight arrays from the three-convolution CNN')
        return [data[f'arr_{i}'] for i in range(12)]


def _conv(inputs, kernel, bias):
    padded = np.pad(inputs, ((1, 1), (1, 1), (0, 0)), mode='wrap')
    windows = sliding_window_view(padded, (3, 3), axis=(0, 1))
    output = np.einsum('hwcij,ijco->hwo', windows, kernel, optimize=True) + bias
    return np.maximum(output, 0)


def _pool(inputs):
    height, width, channels = inputs.shape
    return inputs.reshape(height // 2, 2, width // 2, 2, channels).max(axis=(1, 3))


def predict(inputs, weights):
    """Return three policy logits and one value for an encoded board."""
    x = np.asarray(inputs, dtype=np.float32)
    if x.shape != (128, 128, 5):
        raise ValueError('Expected a 128x128x5 encoded board')

    x = _conv(x, weights[0], weights[1])
    x = _pool(_conv(x, weights[2], weights[3]))
    x = _pool(_conv(x, weights[4], weights[5]))
    x = np.maximum(x.reshape(-1) @ weights[6] + weights[7], 0)
    policy = x @ weights[8] + weights[9]
    value = float(np.tanh(x @ weights[10] + weights[11])[0])
    return policy, value
