"""Batched teacher-game records for either CNN encoder."""

import numpy as np
import tensorflow as tf


def make_dataset(files, encoder, input_shape, batch_size=32, shuffle=False):
    rng = np.random.default_rng(42)
    batch_count = 0
    for path in files:
        with np.load(path, allow_pickle=False) as game:
            batch_count += (len(game['moves']) + batch_size - 1) // batch_size

    def batches():
        paths = list(files)
        if shuffle:
            rng.shuffle(paths)

        for path in paths:
            with np.load(path, allow_pickle=False) as game:
                boards = game['boards']
                heads = game['heads']
                turns = game['board_indices']
                players = game['player_ids']
                moves = game['moves']
                ranks = game['ranks']

            indices = np.arange(len(moves))
            if shuffle:
                rng.shuffle(indices)

            for start in range(0, len(indices), batch_size):
                selected = indices[start:start + batch_size]
                inputs = []
                for i in selected:
                    positions = heads[turns[i]]
                    player = players[i]
                    opponents = positions[np.arange(len(positions)) != player]
                    inputs.append(encoder(boards[turns[i]], positions[player], opponents))

                values = 1 - 2 * (ranks[selected] - 1) / (heads.shape[1] - 1)
                yield np.stack(inputs), {
                    'policy': moves[selected].astype(np.int32),
                    'value': values.astype(np.float32)[:, None],
                }

    dataset = tf.data.Dataset.from_generator(
        batches,
        output_signature=(
            tf.TensorSpec((None, *input_shape), tf.float32),
            {
                'policy': tf.TensorSpec((None,), tf.int32),
                'value': tf.TensorSpec((None, 1), tf.float32),
            },
        ),
    )
    return dataset.apply(tf.data.experimental.assert_cardinality(batch_count)).prefetch(1)
