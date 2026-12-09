"""Original 128x128, five-channel baseline architecture."""

import keras
from keras import layers

from learning.layers import CircularPadding2D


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
