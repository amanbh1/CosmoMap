from __future__ import annotations

import numpy as np
import tensorflow as tf

from cosmomap.config import Config


def keras_metrics(config: Config) -> list:
    """RMSE, MAE and R^2 of the predicted means (standardised units), for ``model.compile``."""
    n = config.n_out

    def _err(y_true, y_pred):
        return tf.cast(y_true, tf.float32) - tf.cast(y_pred, tf.float32)[..., :n]

    def rmse(y_true, y_pred):
        return tf.sqrt(tf.reduce_mean(tf.square(_err(y_true, y_pred))))

    def mae(y_true, y_pred):
        return tf.reduce_mean(tf.abs(_err(y_true, y_pred)))

    def r2(y_true, y_pred):
        y = tf.cast(y_true, tf.float32)
        return 1.0 - tf.reduce_sum(tf.square(_err(y_true, y_pred))) / (tf.reduce_sum(tf.square(y - tf.reduce_mean(y))) + 1e-8)

    return [rmse, mae, r2]


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, np.float64), np.asarray(y_pred, np.float64)
    return float(1.0 - np.mean((y_true - y_pred) ** 2) / np.var(y_true))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, np.float64) - y_pred) ** 2)))


def coverage(error: np.ndarray, sigma: np.ndarray, n_sigma: float) -> float:
    """Fraction of voxels with ``|error| < n_sigma * sigma``."""
    return float(np.mean(np.abs(error) < n_sigma * sigma))
