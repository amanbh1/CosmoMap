"""Simulation-level split and the ``tf.data`` pipeline of training patches.

Training patches are random periodic crops with one of the 48 symmetries of the cube, which
are exact symmetries of the data because the velocity input is a magnitude. The validation
loss during training uses the central patch of each box; full boxes are predicted with
:func:`cosmomap.predict.predict_box`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import tensorflow as tf

from cosmomap.config import Config
from cosmomap.data.container import CamelsData
from cosmomap.data.normalization import Normalization, cond_vector, normalize_field


def split_simulations(
    sim_ids: np.ndarray, split: Sequence[float], seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample indices of the train, validation and test simulations.

    Whole simulations are assigned, so the redshifts of one simulation share a split.
    """
    sim_ids = np.asarray(sim_ids)
    perm = np.random.default_rng(seed).permutation(np.unique(sim_ids))
    a = int(len(perm) * split[0])
    b = a + int(len(perm) * split[1])
    idx = np.arange(len(sim_ids))
    return tuple(idx[np.isin(sim_ids, part)] for part in (perm[:a], perm[a:b], perm[b:]))


def crop_periodic(box: np.ndarray, start: Sequence[int], size: int) -> np.ndarray:
    idx = [np.arange(s, s + size) % box.shape[a] for a, s in enumerate(start)]
    return box[np.ix_(*idx)]


def cube_symmetry(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random axis permutation and reflections of the three leading axes."""
    x = np.transpose(x, (*rng.permutation(3), *range(3, x.ndim)))
    for axis in range(3):
        if rng.integers(2):
            x = np.flip(x, axis)
    return np.ascontiguousarray(x)


def _patches(
    data: CamelsData, indices: np.ndarray, config: Config, norm: Normalization, training: bool
) -> Iterator[tuple[dict[str, np.ndarray], np.ndarray]]:
    rng = np.random.default_rng(config.train.seed)
    p, r = config.data.patch_size, data.resolution
    names = config.data.fields_in + config.data.fields_out
    while True:
        for i in rng.permutation(indices) if training else indices:
            start = rng.integers(0, r, 3) if training else [(r - p) // 2] * 3
            x = np.stack([normalize_field(crop_periodic(data.fields[f][i], start, p), norm["fields"][f]) for f in names], -1)
            if training:
                x = cube_symmetry(x, rng)
            cond = cond_vector(data.params[i], float(data.z[i]), norm, config.data.include_redshift_in_cond)
            yield {"image": x[..., : config.n_in], "cosmo": cond}, x[..., config.n_in :]
        if not training:
            return


def make_dataset(
    data: CamelsData, indices: Sequence[int], config: Config, norm: Normalization, training: bool
) -> tf.data.Dataset:
    """Batches of patches: endless random crops for training, one central crop per box otherwise."""
    p = config.data.patch_size
    if p > data.resolution:
        raise ValueError(f"patch_size ({p}) exceeds the box resolution ({data.resolution})")
    indices = np.asarray(indices)
    signature = (
        {
            "image": tf.TensorSpec((p, p, p, config.n_in), tf.float32),
            "cosmo": tf.TensorSpec((config.n_cond,), tf.float32),
        },
        tf.TensorSpec((p, p, p, config.n_out), tf.float32),
    )
    ds = tf.data.Dataset.from_generator(
        lambda: _patches(data, indices, config, norm, training), output_signature=signature
    )
    # Declare the length, so Keras knows when an epoch of either dataset ends.
    ds = ds.repeat() if training else ds.apply(tf.data.experimental.assert_cardinality(len(indices)))
    return ds.batch(config.train.batch_size).prefetch(tf.data.AUTOTUNE)
