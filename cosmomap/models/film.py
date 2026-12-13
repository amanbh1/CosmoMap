"""Feature-wise linear modulation (FiLM; Perez et al. 2018) of 3D feature maps."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="cosmomap")
class FiLM3D(layers.Layer):
    """``y = (1 + gamma(c)) * x + beta(c)`` per channel, for ``x`` of shape (B, D, H, W, C).

    gamma and beta are linear maps of the conditioning embedding ``c``, initialised small so
    that each block starts close to the identity.
    """

    def build(self, input_shape) -> None:
        feature_shape, cond_shape = input_shape
        channels = int(feature_shape[-1])
        init = tf.keras.initializers.RandomNormal(stddev=0.1)
        # Same dtype policy as this layer, so a model saved under mixed precision reloads.
        self.gamma = layers.Dense(channels, kernel_initializer=init, dtype=self.dtype_policy, name="gamma")
        self.beta = layers.Dense(channels, kernel_initializer=init, dtype=self.dtype_policy, name="beta")
        self.gamma.build(cond_shape)
        self.beta.build(cond_shape)
        super().build(input_shape)

    def call(self, inputs):
        x, cond = inputs
        gamma = tf.cast(self.gamma(cond), x.dtype)[:, None, None, None, :]
        beta = tf.cast(self.beta(cond), x.dtype)[:, None, None, None, :]
        return x * (1.0 + gamma) + beta

    def compute_output_shape(self, input_shape):
        return input_shape[0]
