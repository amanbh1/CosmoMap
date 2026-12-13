"""Loader for the 3D grids of the CAMELS Multifield Dataset.

Expects, under ``data.data_root``, the files of the public release::

    Grids_<field>_IllustrisTNG_LH_<R>_z=<z>.npy   (1000, R, R, R) per field and redshift
    params_LH_IllustrisTNG.txt                    Omega_m sigma_8 A_SN1 A_AGN1 A_SN2 A_AGN2 ...

The simulations are read into memory, so use a subset (``data.max_sims``) unless you have
the RAM: the full set at one redshift is about 34 GB. The scripts in ``paper_experiments/``
use memory-mapped float16 copies instead.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cosmomap.config import Config
from cosmomap.data.container import CamelsData

PARAM_FILE = "params_LH_IllustrisTNG.txt"
PARAM_COLUMNS = ("Omega_m", "sigma_8", "A_SN1", "A_AGN1", "A_SN2", "A_AGN2")


def grid_path(root: Path, field: str, z: float, resolution: int) -> Path:
    return root / f"Grids_{field}_IllustrisTNG_LH_{resolution}_z={z:.1f}.npy"


def load_camels(config: Config) -> CamelsData:
    dc = config.data
    root = Path(dc.data_root).expanduser()
    table = np.atleast_2d(np.loadtxt(root / PARAM_FILE, dtype=np.float32))
    params = table[:, [PARAM_COLUMNS.index(p) for p in dc.cosmo_params]]
    n_sims = len(params) if dc.max_sims is None else min(dc.max_sims, len(params))

    grids = {
        (f, z): np.load(grid_path(root, f, z, dc.resolution), mmap_mode="r")
        for f in dc.fields_in + dc.fields_out
        for z in dc.redshifts
    }
    samples = [(s, z) for s in range(n_sims) for z in dc.redshifts]
    fields = {
        f: np.stack([np.asarray(grids[(f, z)][s], np.float32) for s, z in samples])
        for f in dc.fields_in + dc.fields_out
    }
    sims = np.array([s for s, _ in samples], np.int32)
    zs = np.array([z for _, z in samples], np.float32)
    return CamelsData(fields=fields, params=params[sims], z=zs, sim_ids=sims)
