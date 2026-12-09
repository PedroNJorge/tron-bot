"""Keras layers shared by the baseline and local/global networks."""

import keras
from keras import layers


@keras.saving.register_keras_serializable(package='tron')
class CircularPadding2D(layers.Layer):
    def __init__(self, padding=1, **kwargs):
        super().__init__(**kwargs)
        self.padding = padding

    def call(self, inputs):
        p = self.padding
        x = keras.ops.concatenate([inputs[:, -p:, :, :], inputs, inputs[:, :p, :, :]], axis=1)
        return keras.ops.concatenate([x[:, :, -p:, :], x, x[:, :, :p, :]], axis=2)

    def compute_output_shape(self, shape):
        batch, height, width, channels = shape
        height = None if height is None else height + 2 * self.padding
        width = None if width is None else width + 2 * self.padding
        return (batch, height, width, channels)

    def get_config(self):
        return {**super().get_config(), 'padding': self.padding}
