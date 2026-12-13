"""End to end on synthetic data: train, then evaluate the saved model on full boxes."""

import json
import warnings

import numpy as np
from tensorflow import keras

from cosmomap.data import load_normalization, make_synthetic_camels, split_simulations
from cosmomap.evaluate import evaluate
from cosmomap.train import NORMALIZATION_FILE, build_optimizer, learning_rate_schedule, train


def test_train_and_evaluate(tiny_config, tmp_path):
    out = tmp_path / "run"
    tiny_config.train.output_dir = str(out)
    tiny_config.train.epochs = 2
    tiny_config.loss.w_nll, tiny_config.loss.lambda_variance = 0.408, 0.01  # train the variance channels too
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, history = train(tiny_config, synthetic=True, n_sims=10)
    assert not [w for w in caught if "ran out of data" in str(w.message)]
    assert np.isfinite(history.history["loss"]).all() and len(history.history["val_loss"]) == 2
    for name in ("config.yaml", "split.json", NORMALIZATION_FILE, "best_model.keras", "final_model.keras"):
        assert (out / name).exists(), name

    data = make_synthetic_camels(tiny_config, n_sims=10, seed=tiny_config.train.seed)
    train_idx, _, test_idx = split_simulations(data.sim_ids, [0.6, 0.2, 0.2], tiny_config.data.split_seed)
    assert json.loads((out / "split.json").read_text())["test"] == sorted(set(data.sim_ids[test_idx].tolist()))
    norm = load_normalization(out / NORMALIZATION_FILE)
    at_z0 = train_idx[data.z[train_idx] == 0]
    assert abs(norm["fields"]["T"]["mean"] - float(np.log10(data.fields["T"][at_z0]).mean())) < 1e-3

    best = keras.models.load_model(out / "best_model.keras", compile=False)
    report = evaluate(tiny_config, best, data, test_idx, norm, mc_passes=2)
    assert len(report["boxes"]) == len(test_idx)
    for z in ("0.0", "1.0"):
        s = report["summary"][z]
        assert np.isfinite([s["T"]["rmse"], s["ne"]["r2"], s["T"]["cores_r2"], s["log_lum_ratio"]["median"]]).all()
        assert 0.0 <= s["ne"]["cov68"] <= s["ne"]["cov95"] <= 1.0
    json.dumps(report)


def test_learning_rate_schedule(tiny_config):
    """One epoch of linear warm-up to the peak rate, then cosine decay to 2 per cent of it."""
    tiny_config.train.epochs, tiny_config.train.warmup_epochs, tiny_config.train.learning_rate = 30, 1, 2e-4
    assert isinstance(build_optimizer(tiny_config, steps_per_epoch=1000), keras.optimizers.AdamW)
    sched = learning_rate_schedule(tiny_config, steps_per_epoch=1000)
    assert float(sched(0)) == np.float32(2e-5)
    assert abs(float(sched(1000)) - 2e-4) < 1e-9
    assert abs(float(sched(30_000)) - 0.02 * 2e-4) < 1e-9
    assert float(sched(500)) < float(sched(1000)) > float(sched(15_000)) > float(sched(29_000))
    tiny_config.train.lr_schedule = "constant"
    assert learning_rate_schedule(tiny_config, steps_per_epoch=1000) == 2e-4
