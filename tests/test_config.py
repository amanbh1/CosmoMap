from pathlib import Path

import pytest

from cosmomap.config import Config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_defaults_follow_the_paper():
    c = Config()
    assert c.data.patch_size == 64 and c.data.redshifts == [0.0]
    assert c.data.cosmo_params == ["Omega_m", "sigma_8", "A_SN1", "A_AGN1", "A_SN2", "A_AGN2"]
    assert c.n_cond == 7  # six parameters and the redshift
    assert c.n_in == 2 and c.n_out == 2 and c.out_channels == 4
    assert (c.loss.w_mse, c.loss.w_nll, c.loss.w_mae, c.loss.w_huber, c.loss.lambda_variance) == (1, 0, 0, 0, 0)
    assert (c.train.batch_size, c.train.epochs, c.train.steps_per_epoch) == (4, 30, 1000)
    assert c.train.learning_rate == 2e-4 and c.train.weight_decay == 1e-5
    assert c.data.log_floors == {"Mcdm": 1e6, "Vcdm": 1.0, "T": 10.0, "ne": 1e-12}
    assert c.data.split_seed == 2025


def test_default_yaml_equals_defaults():
    loaded, default = Config.from_yaml(CONFIGS / "default.yaml"), Config()
    assert loaded.model == default.model and loaded.loss == default.loss
    for name in vars(default.train):
        if name != "output_dir":
            assert getattr(loaded.train, name) == getattr(default.train, name), name
    for name in ("redshifts", "fields_in", "fields_out", "cosmo_params", "patch_size", "include_redshift_in_cond",
                 "log_floors", "train_val_test_split", "split_seed"):
        assert getattr(loaded.data, name) == getattr(default.data, name), name


def test_sigma_yaml_is_the_composite_loss_on_the_same_network():
    c = Config.from_yaml(CONFIGS / "sigma.yaml")
    assert (c.loss.w_nll, c.loss.w_mse, c.loss.w_mae, c.loss.w_huber, c.loss.lambda_variance) == (
        0.408, 0.150, 0.134, 0.207, 0.01,
    )
    assert c.model == Config().model


@pytest.mark.parametrize("name", ["default.yaml", "sigma.yaml", "synthetic.yaml"])
def test_shipped_configs_load(name):
    c = Config.from_yaml(CONFIGS / name)
    assert c.data.patch_size % 2**c.model.depth == 0
    assert c.data.resolution % (c.data.patch_size // 2) == 0  # the tiling of full boxes


def test_yaml_roundtrip(tmp_path):
    c = Config()
    c.to_yaml(tmp_path / "config.yaml")
    assert Config.from_yaml(tmp_path / "config.yaml") == c


def test_unknown_keys_ignored():
    c = Config.from_dict({"data": {"patch_size": 32, "nonsense": 1}, "extra": True})
    assert c.data.patch_size == 32
