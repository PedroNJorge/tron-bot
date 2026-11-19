"""Keras CNN shared by supervised and self-play training."""

import keras
from keras import layers


@keras.saving.register_keras_serializable(package='tron')
class CircularPadding2D(layers.Layer):
    def call(self, inputs):
        x = keras.ops.concatenate([inputs[:, -1:, :, :], inputs, inputs[:, :1, :, :]], axis=1)
        return keras.ops.concatenate([x[:, :, -1:, :], x, x[:, :, :1, :]], axis=2)

    def compute_output_shape(self, shape):
        batch, height, width, channels = shape
        return (batch, height + 2, width + 2, channels)


def build_cnn(filters=(16, 32, 16), hidden=16):
    def conv(x, channels):
        x = CircularPadding2D()(x)
        return layers.Conv2D(channels, 3, strides=1, padding='valid', activation='relu')(x)

    inputs = keras.Input(shape=(128, 128, 5), name='board')
    x = conv(inputs, filters[0])
    x = conv(x, filters[1])
    x = layers.MaxPooling2D(pool_size=2)(x)
    x = conv(x, filters[2])
    x = layers.MaxPooling2D(pool_size=2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(hidden, activation='relu')(x)
    policy = layers.Dense(3, name='policy')(x)
    value = layers.Dense(1, activation='tanh', name='value')(x)
    return keras.Model(inputs, {'policy': policy, 'value': value}, name='tron_cnn')
