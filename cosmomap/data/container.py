from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CamelsData:
    """Simulation boxes in physical units.

    ``fields[name]`` has shape ``(N, R, R, R)``, one sample per simulation and redshift,
    ordered simulation by simulation. ``params`` ``(N, n_params)`` holds the raw CAMELS
    parameters of each sample, ``z`` its redshift and ``sim_ids`` its simulation index.
    """

    fields: dict[str, np.ndarray]
    params: np.ndarray
    z: np.ndarray
    sim_ids: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.sim_ids)
        if self.params.shape[0] != n or self.z.shape[0] != n:
            raise ValueError("params, z and sim_ids must have one entry per sample")
        for name, arr in self.fields.items():
            if arr.ndim != 4 or arr.shape[0] != n or len(set(arr.shape[1:])) != 1:
                raise ValueError(f"field '{name}' must have shape ({n}, R, R, R); got {arr.shape}")

    @property
    def n_samples(self) -> int:
        return len(self.sim_ids)

    @property
    def n_sims(self) -> int:
        return len(np.unique(self.sim_ids))

    @property
    def resolution(self) -> int:
        return next(iter(self.fields.values())).shape[1]
