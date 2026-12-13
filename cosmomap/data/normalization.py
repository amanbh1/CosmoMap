"""Normalisation with constants fixed from the training simulations.

Each field is standardised in log space, x' = (log10(max(X, floor)) - mean) / std, with one
mean and standard deviation per field from the training simulations at the lowest loaded
redshift (z = 0 in the paper). The six parameters are standardised with their training-set
mean and standard deviation, and the redshift as (z - 1) / 0.7071, the mean and standard
deviation of the five CAMELS snapshots. A run saves these constants and uses them for
every split, so no statistic of a test box enters its prediction.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np

from cosmomap.data.container import CamelsData

Z_MEAN, Z_STD = 1.0, 0.7071


class FieldStats(TypedDict):
    mean: float
    std: float
    floor: float


class ParamStats(TypedDict):
    mean: list[float]
    std: list[float]


class Normalization(TypedDict):
    fields: dict[str, FieldStats]
    params: ParamStats


def fit_field_stats(
    fields: Mapping[str, np.ndarray], indices: Sequence[int], floors: Mapping[str, float]
) -> dict[str, FieldStats]:
    """Mean and standard deviation of log10 of each field over the samples ``indices``."""
    if len(indices) == 0:
        raise ValueError("cannot fit the normalisation on an empty set of samples")
    stats: dict[str, FieldStats] = {}
    for name, arr in fields.items():
        floor = float(floors[name])
        n, total, total_sq = 0, 0.0, 0.0
        for i in indices:  # one box at a time, to keep memory flat
            x = np.log10(np.maximum(arr[int(i)].astype(np.float64), floor))
            n += x.size
            total += float(x.sum())
            total_sq += float(np.square(x).sum())
        mean = total / n
        std = float(np.sqrt(max(total_sq / n - mean**2, 0.0)))
        stats[name] = {"mean": mean, "std": std if std > 0 else 1.0, "floor": floor}
    return stats


def fit_normalization(
    data: CamelsData, train_idx: Sequence[int], floors: Mapping[str, float]
) -> Normalization:
    train_idx = np.asarray(train_idx)
    at_z0 = train_idx[data.z[train_idx] == data.z[train_idx].min()]
    params = data.params[train_idx].astype(np.float64)
    std = params.std(0)
    return {
        "fields": fit_field_stats(data.fields, at_z0, floors),
        "params": {"mean": params.mean(0).tolist(), "std": np.where(std > 0, std, 1.0).tolist()},
    }


def normalize_field(x: np.ndarray, s: FieldStats) -> np.ndarray:
    return ((np.log10(np.maximum(x, s["floor"])) - s["mean"]) / s["std"]).astype(np.float32)


def to_log10(x_std: np.ndarray, s: FieldStats) -> np.ndarray:
    """Standardised values to log10 of the physical field."""
    return (np.asarray(x_std, np.float32) * s["std"] + s["mean"]).astype(np.float32)


def cond_vector(params: np.ndarray, z: float, norm: Normalization, include_z: bool = True) -> np.ndarray:
    p = norm["params"]
    v = (np.asarray(params, np.float64) - p["mean"]) / p["std"]
    if include_z:
        v = np.append(v, (z - Z_MEAN) / Z_STD)
    return v.astype(np.float32)


def save_normalization(norm: Normalization, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(norm, indent=2))


def load_normalization(path: str | Path) -> Normalization:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no normalisation constants at {path}; training writes them")
    return json.loads(path.read_text())
