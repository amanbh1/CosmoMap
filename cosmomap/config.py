"""Configuration of a training run, read from and written to YAML.

The defaults are the CosmoMap model of the paper. ``configs/sigma.yaml`` switches to the
composite likelihood loss of CosmoMap-sigma.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class DataConfig:
    data_root: str = "data/camels"
    max_sims: int | None = None  # load only the first max_sims simulations (None: all)
    redshifts: list[float] = field(default_factory=lambda: [0.0])
    fields_in: list[str] = field(default_factory=lambda: ["Mcdm", "Vcdm"])
    fields_out: list[str] = field(default_factory=lambda: ["T", "ne"])
    cosmo_params: list[str] = field(
        default_factory=lambda: ["Omega_m", "sigma_8", "A_SN1", "A_AGN1", "A_SN2", "A_AGN2"]
    )
    resolution: int = 128  # voxels per side of a 25 h^-1 Mpc box
    box_size_mpc_h: float = 25.0
    patch_size: int = 64  # training sub-volume and inference window
    include_redshift_in_cond: bool = True
    log_floors: dict[str, float] = field(
        default_factory=lambda: {"Mcdm": 1e6, "Vcdm": 1.0, "T": 10.0, "ne": 1e-12}
    )
    train_val_test_split: list[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])
    # With all 1000 simulations loaded, seed 2025 gives the split of the paper.
    split_seed: int = 2025


@dataclass
class ModelConfig:
    base_filters: int = 64  # 64 -> 128 -> 256 channels
    depth: int = 3
    convs_per_block: int = 1
    bottleneck_convs: int = 2
    groups: int = 8  # group normalisation
    cond_hidden: int = 192
    dropout: float = 0.1
    # Predict a log-variance per field as well. The MSE-trained model keeps these
    # channels (untrained) so that both variants have the same architecture.
    heteroscedastic: bool = True


@dataclass
class LossConfig:
    """Loss weights; the defaults give the mean squared error (CosmoMap)."""

    w_nll: float = 0.0
    w_mse: float = 1.0
    w_mae: float = 0.0
    w_huber: float = 0.0
    huber_delta: float = 1.0
    lambda_variance: float = 0.0


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 4
    learning_rate: float = 2e-4  # peak
    lr_schedule: str = "cosine"  # "cosine" or "constant"
    warmup_epochs: int = 1
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0  # Keras clipnorm: applied to each gradient tensor
    seed: int = 0
    mixed_precision: bool = True
    steps_per_epoch: int | None = 1000  # None: one pass over the training samples
    output_dir: str = "outputs"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def n_cond(self) -> int:
        return len(self.data.cosmo_params) + int(self.data.include_redshift_in_cond)

    @property
    def n_in(self) -> int:
        return len(self.data.fields_in)

    @property
    def n_out(self) -> int:
        return len(self.data.fields_out)

    @property
    def out_channels(self) -> int:
        return self.n_out * (2 if self.model.heteroscedastic else 1)

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        p = self.data.patch_size
        return (p, p, p, self.n_in)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, default_flow_style=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return _build(cls, data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with Path(path).open() as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})


def _build(dc_type: type, data: dict[str, Any]) -> Any:
    """Instantiate nested dataclasses from a dict, ignoring unknown keys."""
    hints = get_type_hints(dc_type)
    kwargs: dict[str, Any] = {}
    for f in fields(dc_type):
        if f.name not in data:
            continue
        value, ftype = data[f.name], hints.get(f.name, f.type)
        kwargs[f.name] = _build(ftype, value) if is_dataclass(ftype) and isinstance(value, dict) else value
    return dc_type(**kwargs)
