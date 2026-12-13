import numpy as np
import pytest

from cosmomap.data import (
    cond_vector,
    fit_normalization,
    load_camels,
    load_normalization,
    make_dataset,
    make_synthetic_camels,
    normalize_field,
    save_normalization,
    split_simulations,
    to_log10,
)
from cosmomap.data.dataset import crop_periodic, cube_symmetry
from cosmomap.data.normalization import fit_field_stats


def test_synthetic_shapes(tiny_config):
    data = make_synthetic_camels(tiny_config, n_sims=3, seed=0)
    r, n = tiny_config.data.resolution, 3 * len(tiny_config.data.redshifts)
    assert data.n_samples == n and data.n_sims == 3 and data.resolution == r
    for f in tiny_config.data.fields_in + tiny_config.data.fields_out:
        assert data.fields[f].shape == (n, r, r, r)
        assert (data.fields[f] > tiny_config.data.log_floors[f]).all()  # the floors lie below the data
    assert data.params.shape == (n, 6) and data.z.tolist() == [0.0, 1.0] * 3


def test_batches(tiny_config, fit_all):
    data = make_synthetic_camels(tiny_config, n_sims=3, seed=0)
    norm, p, bs = fit_all(data, tiny_config), tiny_config.data.patch_size, tiny_config.train.batch_size
    val = make_dataset(data, np.arange(data.n_samples), tiny_config, norm, training=False)
    assert int(val.cardinality()) == int(np.ceil(data.n_samples / bs))  # known length: no "ran out of data"
    inputs, targets = next(iter(val))
    assert inputs["image"].shape == (bs, p, p, p, 2) and inputs["cosmo"].shape == (bs, 7)
    assert targets.shape == (bs, p, p, p, 2)
    train = make_dataset(data, np.arange(data.n_samples), tiny_config, norm, training=True)
    y = np.concatenate([t.numpy() for _, t in train.take(8)])
    assert np.isfinite(y).all() and abs(y.mean()) < 1.0 and 0.2 < y.std() < 3.0


def test_split_assigns_whole_simulations(tiny_config):
    data = make_synthetic_camels(tiny_config, n_sims=10, seed=0)
    parts = split_simulations(data.sim_ids, tiny_config.data.train_val_test_split, seed=3)
    sims = [set(data.sim_ids[p].tolist()) for p in parts]
    assert not (sims[0] & sims[1] or sims[0] & sims[2] or sims[1] & sims[2])
    assert sum(len(p) for p in parts) == data.n_samples
    assert [len(s) for s in sims] == [6, 2, 2]


def test_field_normalisation():
    rng = np.random.default_rng(0)
    x = (10.0 ** (-7 + 0.5 * rng.standard_normal((4, 8, 8, 8)))).astype(np.float32)
    s = fit_field_stats({"ne": x}, [0, 1, 2], {"ne": 1e-12})["ne"]
    assert s["mean"] == pytest.approx(float(np.log10(x[:3]).mean()), abs=1e-4)
    assert s["std"] == pytest.approx(float(np.log10(x[:3]).std()), abs=1e-4)
    assert np.allclose(to_log10(normalize_field(x[3], s), s), np.log10(x[3]), atol=1e-4)
    # a box ten times denser stays one dex higher: amplitudes are not normalised away
    assert np.allclose(normalize_field(10 * x[0], s) - normalize_field(x[0], s), 1 / s["std"], atol=1e-4)
    assert np.isfinite(normalize_field(np.zeros((2, 2, 2)), s)).all()  # the floor guards against zeros
    with pytest.raises(ValueError):
        fit_field_stats({"ne": x}, [], {"ne": 1e-12})


def test_constants_come_from_the_training_boxes_at_z0(tiny_config, tmp_path):
    data = make_synthetic_camels(tiny_config, n_sims=6, seed=0)
    train = np.arange(6)  # three simulations, z = 0 and 1
    norm = fit_normalization(data, train, tiny_config.data.log_floors)
    at_z0 = [0, 2, 4]
    assert norm["fields"]["T"]["mean"] == pytest.approx(float(np.log10(data.fields["T"][at_z0]).mean()), abs=1e-4)
    assert np.allclose(norm["params"]["mean"], data.params[train].mean(0))
    data.fields["T"][6:] *= 1000.0  # held-out boxes change: the constants must not
    data.params[6:] *= 10.0
    assert fit_normalization(data, train, tiny_config.data.log_floors) == norm
    save_normalization(norm, tmp_path / "n.json")
    assert load_normalization(tmp_path / "n.json") == norm
    with pytest.raises(FileNotFoundError):
        load_normalization(tmp_path / "missing.json")


def test_conditioning_vector():
    norm = {"params": {"mean": [0.3, 0.8], "std": [0.1, 0.2]}}
    assert np.allclose(cond_vector(np.array([0.4, 0.8]), 2.0, norm), [1.0, 0.0, 1 / 0.7071])
    assert np.allclose(cond_vector(np.array([0.4, 0.8]), 0.0, norm, include_z=False), [1.0, 0.0])


def test_periodic_crop_wraps():
    box = np.arange(4**3).reshape(4, 4, 4)
    patch = crop_periodic(box, (3, 0, 2), 2)
    assert patch[0, 0, 0] == box[3, 0, 2] and patch[1, 1, 1] == box[0, 1, 3]
    assert np.array_equal(crop_periodic(box, (0, 0, 0), 4), box)


def test_cube_symmetries_keep_channels_aligned():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((6, 6, 6))
    x = np.stack([a, 2 * a + 1, a**2], -1)  # channels are voxel-wise functions of channel 0
    seen = set()
    for _ in range(500):
        y = cube_symmetry(x, rng)
        assert np.allclose(y[..., 1], 2 * y[..., 0] + 1) and np.allclose(y[..., 2], y[..., 0] ** 2)
        seen.add(y[..., 0].tobytes())
    assert len(seen) == 48


def test_load_camels(tiny_config, tmp_path):
    rng = np.random.default_rng(0)
    n_sims, r = 3, 8
    tiny_config.data.data_root, tiny_config.data.resolution, tiny_config.data.max_sims = str(tmp_path), r, 2
    params = rng.uniform(0.2, 1.0, (n_sims, 7))  # the public table has a seventh column
    np.savetxt(tmp_path / "params_LH_IllustrisTNG.txt", params)
    grids = {}
    for f in ("Mcdm", "Vcdm", "T", "ne"):
        for z in tiny_config.data.redshifts:
            grids[(f, z)] = rng.uniform(1.0, 2.0, (n_sims, r, r, r)).astype(np.float32)
            np.save(tmp_path / f"Grids_{f}_IllustrisTNG_LH_{r}_z={z:.1f}.npy", grids[(f, z)])
    data = load_camels(tiny_config)
    assert data.sim_ids.tolist() == [0, 0, 1, 1] and data.z.tolist() == [0.0, 1.0, 0.0, 1.0]
    assert np.array_equal(data.fields["T"][3], grids[("T", 1.0)][1])
    assert np.allclose(data.params[3], params[1, :6])
    tiny_config.data.cosmo_params = ["sigma_8", "Omega_m"]
    assert np.allclose(load_camels(tiny_config).params[0], params[0, [1, 0]])
