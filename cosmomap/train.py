"""Train CosmoMap.

    cosmomap-train --config configs/synthetic.yaml --synthetic   # demo, no data needed
    cosmomap-train --config configs/default.yaml                 # CAMELS

A run directory holds the config, the split, the normalisation constants, the checkpoint
with the lowest validation loss (``best_model.keras``), the last-epoch model and the logs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras

from cosmomap.config import Config
from cosmomap.data import (
    CamelsData,
    fit_normalization,
    load_camels,
    make_dataset,
    make_synthetic_camels,
    save_normalization,
    split_simulations,
)
from cosmomap.losses import make_loss
from cosmomap.metrics import keras_metrics
from cosmomap.models import build_model

NORMALIZATION_FILE = "normalization.json"


def learning_rate_schedule(config: Config, steps_per_epoch: int):
    """Linear warm-up from a tenth of the peak rate, then cosine decay to 2 per cent of it."""
    tc = config.train
    if tc.lr_schedule != "cosine":
        return tc.learning_rate
    warmup = tc.warmup_epochs * steps_per_epoch
    decay = max(1, tc.epochs * steps_per_epoch - warmup)
    if warmup == 0:
        return keras.optimizers.schedules.CosineDecay(tc.learning_rate, decay, alpha=0.02)
    return keras.optimizers.schedules.CosineDecay(
        tc.learning_rate / 10, decay, alpha=0.02, warmup_target=tc.learning_rate, warmup_steps=warmup
    )


def build_optimizer(config: Config, steps_per_epoch: int) -> keras.optimizers.Optimizer:
    tc = config.train
    return keras.optimizers.AdamW(
        learning_rate=learning_rate_schedule(config, steps_per_epoch),
        weight_decay=tc.weight_decay,
        clipnorm=tc.grad_clip_norm,
    )


def load_data(config: Config, synthetic: bool, n_sims: int) -> CamelsData:
    return make_synthetic_camels(config, n_sims, config.train.seed) if synthetic else load_camels(config)


def train(config: Config, synthetic: bool = False, n_sims: int = 16):
    keras.utils.set_random_seed(config.train.seed)
    if config.train.mixed_precision:
        keras.mixed_precision.set_global_policy("mixed_float16")

    data = load_data(config, synthetic, n_sims)
    train_idx, val_idx, test_idx = split_simulations(
        data.sim_ids, config.data.train_val_test_split, config.data.split_seed
    )
    out_dir = Path(config.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.to_yaml(out_dir / "config.yaml")
    split = {k: np.unique(data.sim_ids[v]).tolist() for k, v in zip(("train", "val", "test"), (train_idx, val_idx, test_idx), strict=True)}
    (out_dir / "split.json").write_text(json.dumps(split))
    norm = fit_normalization(data, train_idx, config.data.log_floors)
    save_normalization(norm, out_dir / NORMALIZATION_FILE)

    steps = config.train.steps_per_epoch or max(1, len(train_idx) // config.train.batch_size)
    model = build_model(config)
    model.compile(optimizer=build_optimizer(config, steps), loss=make_loss(config), metrics=keras_metrics(config))
    model.summary()
    history = model.fit(
        make_dataset(data, train_idx, config, norm, training=True),
        validation_data=make_dataset(data, val_idx, config, norm, training=False),
        epochs=config.train.epochs,
        steps_per_epoch=steps,
        callbacks=[
            keras.callbacks.ModelCheckpoint(str(out_dir / "best_model.keras"), monitor="val_loss", save_best_only=True),
            keras.callbacks.CSVLogger(str(out_dir / "training_log.csv")),
            keras.callbacks.TerminateOnNaN(),
        ],
        verbose=2,
    )
    model.save(out_dir / "final_model.keras")
    (out_dir / "history.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in history.history.items()}))
    print(f"saved the run to {out_dir}")
    return model, history


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train the CosmoMap 3D U-Net.")
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--synthetic", action="store_true", help="train on synthetic data")
    ap.add_argument("--n-sims", type=int, default=16, help="number of synthetic simulations")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args(argv)

    config = Config.from_yaml(args.config)
    if args.epochs is not None:
        config.train.epochs = args.epochs
    if args.output_dir is not None:
        config.train.output_dir = args.output_dir
    train(config, synthetic=args.synthetic, n_sims=args.n_sims)


if __name__ == "__main__":
    main()
