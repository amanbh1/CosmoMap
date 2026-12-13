import numpy as np
import pytest
import tensorflow as tf
from tensorflow import keras

import cosmomap.models  # noqa: F401  (registers FiLM3D for loading)
from cosmomap.config import Config
from cosmomap.data import make_dataset, make_synthetic_camels
from cosmomap.models import build_model


def _first_batch(config, fit_all):
    data = make_synthetic_camels(config, n_sims=2, seed=0)
    return next(iter(make_dataset(data, np.arange(data.n_samples), config, fit_all(data, config), training=False)))[0]


def test_forward_pass_shape(tiny_config, fit_all):
    out = build_model(tiny_config)(_first_batch(tiny_config, fit_all), training=False)
    p = tiny_config.data.patch_size
    assert tuple(out.shape[1:]) == (p, p, p, tiny_config.out_channels)


def test_prediction_depends_on_the_conditioning(tiny_config, fit_all):
    inputs = _first_batch(tiny_config, fit_all)
    model = build_model(tiny_config)
    shifted = dict(inputs, cosmo=inputs["cosmo"] + 5.0)
    assert not np.allclose(model(inputs, training=False), model(shifted, training=False))


def test_paper_network_size():
    assert build_model(Config()).count_params() == 11_056_772


def test_patch_divisibility_guard(tiny_config):
    tiny_config.data.patch_size = 9
    with pytest.raises(ValueError):
        build_model(tiny_config)


@pytest.mark.skipif(not tf.config.list_physical_devices("GPU"), reason="float16 3D convolutions need a GPU")
def test_mixed_precision_save_reload(tiny_config, fit_all, tmp_path):
    """A model saved under mixed_float16 reloads under float32 and runs its FiLM layers."""
    inputs = _first_batch(tiny_config, fit_all)
    keras.mixed_precision.set_global_policy("mixed_float16")
    try:
        build_model(tiny_config).save(tmp_path / "m.keras")
    finally:
        keras.mixed_precision.set_global_policy("float32")
    out = keras.models.load_model(tmp_path / "m.keras")(inputs, training=False)
    assert out.shape[-1] == tiny_config.out_channels
