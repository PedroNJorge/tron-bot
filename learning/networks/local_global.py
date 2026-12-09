"""Two-channel CNN with local detail and global average pooling."""

import keras
from keras import layers

from learning.layers import CircularPadding2D


def build_cnn():
    def conv(x, channels, name):
        x = CircularPadding2D(name=f'{name}_padding')(x)
        x = layers.Conv2D(channels, 3, use_bias=False, name=name)(x)
        x = layers.BatchNormalization(name=f'{name}_bn')(x)
        return layers.ReLU(name=f'{name}_relu')(x)

    inputs = keras.Input(shape=(None, None, 2), name='board')
    features = conv(inputs, 16, 'conv1')
    features = conv(features, 32, 'conv2')

    local = layers.CenterCrop(16, 16, name='local_crop')(features)
    local = layers.Flatten(name='local_features')(local)

    context = conv(features, 64, 'conv3')
    context = layers.GlobalAveragePooling2D(name='global_features')(context)

    x = layers.Concatenate(name='features')([local, context])
    x = layers.Dense(64, activation='relu', name='hidden')(x)
    policy = layers.Dense(3, name='policy')(x)
    value = layers.Dense(1, activation='tanh', name='value')(x)
    return keras.Model(inputs, {'policy': policy, 'value': value}, name='tron_local_global')
