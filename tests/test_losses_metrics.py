from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from cosmomap.config import Config
from cosmomap.losses import CosmoMapLoss, make_loss
from cosmomap.metrics import coverage, r2_score, rmse
from cosmomap.xray import EMISSIVITY_CONST, compute_emissivity

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _batch(seed=0, shape=(2, 4, 4, 4, 2)):
    rng = np.random.default_rng(seed)
    y, mu = rng.standard_normal(shape).astype(np.float32), rng.standard_normal(shape).astype(np.float32)
    return y, mu, (0.5 * rng.standard_normal(shape)).astype(np.float32)


def test_default_loss_is_mean_squared_error():
    """CosmoMap: MSE of the predicted means; the variance channels do not enter."""
    y, mu, log_var = _batch()
    loss = make_loss(Config())
    value = float(loss(y, np.concatenate([mu, log_var], -1)))
    assert value == pytest.approx(float(np.mean((y - mu) ** 2)), rel=1e-5)
    assert float(loss(y, np.concatenate([mu, log_var + 3.0], -1))) == pytest.approx(value, rel=1e-6)


def test_composite_loss_matches_the_paper():
    """CosmoMap-sigma: 0.408 NLL + 0.150 MSE + 0.134 MAE + 0.207 Huber + 0.01 <s^2>."""
    y, mu, log_var = _batch(1)
    e = y - mu
    nll = 0.5 * np.mean(e**2 * np.exp(-log_var) + log_var)
    huber = np.mean(np.where(np.abs(e) < 1, 0.5 * e**2, np.abs(e) - 0.5))
    expected = 0.408 * nll + 0.150 * np.mean(e**2) + 0.134 * np.mean(np.abs(e)) + 0.207 * huber + 0.01 * np.mean(np.exp(log_var))
    loss = make_loss(Config.from_yaml(CONFIGS / "sigma.yaml"))
    assert float(loss(y, np.concatenate([mu, log_var], -1))) == pytest.approx(float(expected), rel=1e-5)


def test_likelihood_is_minimised_by_the_true_variance():
    rng = np.random.default_rng(0)
    e = 0.5 * rng.standard_normal((1, 16, 16, 16, 1)).astype(np.float32)
    loss = CosmoMapLoss(n_out=1, w_nll=1.0, w_mse=0.0)
    values = {s: float(loss(e, np.concatenate([np.zeros_like(e), np.full_like(e, np.log(s**2))], -1))) for s in (0.25, 0.5, 1.0)}
    assert values[0.5] < values[0.25] and values[0.5] < values[1.0]


def test_loss_without_variance_head_skips_the_likelihood_terms():
    y, mu, _ = _batch(2)
    loss = CosmoMapLoss(n_out=2, heteroscedastic=False, w_nll=0.408, lambda_variance=0.01)
    assert float(loss(y, mu)) == pytest.approx(float(np.mean((y - mu) ** 2)), rel=1e-5)


def test_loss_serialisation_roundtrip():
    loss = make_loss(Config.from_yaml(CONFIGS / "sigma.yaml"))
    y, mu, log_var = _batch(3)
    pred = np.concatenate([mu, log_var], -1)
    assert float(CosmoMapLoss.from_config(loss.get_config())(y, pred)) == pytest.approx(float(loss(y, pred)), rel=1e-6)


def test_metrics_known_answers():
    rng = np.random.default_rng(0)
    t = rng.standard_normal(100_000)
    assert r2_score(t, t) == 1.0 and rmse(t, t) == 0.0
    assert r2_score(t, np.zeros_like(t)) == pytest.approx(-t.mean() ** 2 / t.var(), abs=1e-12)
    assert rmse(t, t + 0.3) == pytest.approx(0.3)
    e = rng.standard_normal(100_000)  # unit Gaussian errors with sigma = 1
    assert coverage(e, np.ones_like(e), 1.0) == pytest.approx(0.683, abs=0.005)
    assert coverage(e, np.ones_like(e), 1.96) == pytest.approx(0.950, abs=0.005)


def test_keras_metrics_use_the_mean_channels(tiny_config):
    from cosmomap.metrics import keras_metrics

    y, mu, log_var = _batch(4)
    m_rmse, m_mae, m_r2 = keras_metrics(tiny_config)
    pred = tf.constant(np.concatenate([mu, log_var], -1))
    assert float(m_rmse(y, pred)) == pytest.approx(rmse(y, mu), rel=1e-5)
    assert float(m_mae(y, pred)) == pytest.approx(float(np.mean(np.abs(y - mu))), rel=1e-5)
    assert float(m_r2(y, pred)) == pytest.approx(r2_score(y, mu), rel=1e-4)


def test_emissivity_formula():
    assert compute_emissivity(np.array([2.0]), np.array([4.0]))[0] == pytest.approx(EMISSIVITY_CONST * 4.0 * 2.0)
