import numpy as np
import pytest
from tensorflow import keras

from cosmomap.predict import predict_box, tile, untile


@pytest.mark.parametrize("window,core", [(8, 4), (8, 8), (12, 4)])
def test_tiles_cover_the_box_once(window, core):
    box = np.random.default_rng(0).standard_normal((16, 16, 16, 2)).astype(np.float32)
    windows, origins = tile(box, window, core)
    assert windows.shape == ((16 // core) ** 3, window, window, window, 2)
    assert np.array_equal(untile(windows, origins, 16, core), box)


def test_windows_wrap_periodically():
    box = np.arange(8**3, dtype=np.float32).reshape(8, 8, 8, 1)
    windows, origins = tile(box, 8, 4)
    assert origins[0] == (0, 0, 0)
    assert windows[0][0, 0, 0, 0] == box[-2, -2, -2, 0]  # a margin of 2 reaches across the boundary


def test_tiling_guard():
    with pytest.raises(ValueError):
        tile(np.zeros((16, 16, 16, 1)), 8, 5)


def test_predict_box_with_a_local_model():
    """For a voxel-wise model, tiled prediction equals the model applied to the whole box."""
    image = keras.Input((None, None, None, 2), name="image")
    cosmo = keras.Input((3,), name="cosmo")
    shift = keras.layers.Reshape((1, 1, 1, 4))(keras.layers.Dense(4)(cosmo))
    out = keras.layers.Conv3D(4, 1)(image) + shift
    model = keras.Model({"image": image, "cosmo": cosmo}, out)
    box = np.random.default_rng(1).standard_normal((16, 16, 16, 2)).astype(np.float32)
    cond = np.array([0.3, -1.0, 2.0], np.float32)
    whole = model({"image": box[None], "cosmo": cond[None]}).numpy()[0]
    assert np.allclose(predict_box(model, box, cond, window=8), whole, atol=1e-6)
