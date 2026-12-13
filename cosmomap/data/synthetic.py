"""Small synthetic boxes for tests and the demo; not a physical model.

The fields have roughly the magnitudes of the CAMELS grids: a lognormal dark matter density
from a Gaussian random field, a velocity magnitude loosely tied to it, an electron density
that follows the density, and a temperature that scales as rho^(2/3) and with A_AGN1.
"""

from __future__ import annotations

import numpy as np

from cosmomap.config import Config
from cosmomap.data.container import CamelsData

PARAM_RANGES: dict[str, tuple[float, float]] = {
    "Omega_m": (0.1, 0.5),
    "sigma_8": (0.6, 1.0),
    "A_SN1": (0.25, 4.0),
    "A_AGN1": (0.25, 4.0),
    "A_SN2": (0.5, 2.0),
    "A_AGN2": (0.5, 2.0),
}


def gaussian_random_field(r: int, rng: np.random.Generator, n_index: float = -3.0) -> np.ndarray:
    """Zero-mean, unit-variance field with power spectrum P(k) ~ k^n_index."""
    k = np.fft.fftfreq(r) * r
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    kk[0, 0, 0] = 1.0
    amp = kk ** (n_index / 2.0)
    amp[0, 0, 0] = 0.0
    field = np.fft.ifftn(np.fft.fftn(rng.standard_normal((r, r, r))) * amp).real
    return ((field - field.mean()) / field.std()).astype(np.float32)


def make_synthetic_camels(config: Config, n_sims: int = 8, seed: int = 0) -> CamelsData:
    rng = np.random.default_rng(seed)
    r, zs, names = config.data.resolution, config.data.redshifts, list(config.data.cosmo_params)
    params = np.stack([rng.uniform(*PARAM_RANGES[p], size=n_sims) for p in names], 1).astype(np.float32)
    omega_m = params[:, names.index("Omega_m")] if "Omega_m" in names else np.full(n_sims, 0.3)
    a_agn = params[:, names.index("A_AGN1")] if "A_AGN1" in names else np.ones(n_sims)

    boxes: dict[str, list[np.ndarray]] = {"Mcdm": [], "Vcdm": [], "T": [], "ne": []}
    for s in range(n_sims):
        for z in zs:
            delta = gaussian_random_field(r, rng)
            log_rho = (0.6 + 0.5 * omega_m[s]) * delta / (1.0 + z)
            noise = rng.standard_normal((2, r, r, r))
            boxes["Mcdm"].append(10.0 ** (10.0 + log_rho))
            boxes["Vcdm"].append(10.0 + 100.0 * np.abs(gaussian_random_field(r, rng, -5.0) + 0.3 * delta))
            boxes["ne"].append(10.0 ** (0.9 * log_rho - 7.0 + 0.15 * noise[0]))
            boxes["T"].append(10.0 ** (5.0 + 0.66 * log_rho + 0.1 * (a_agn[s] - 1.0) + 0.1 * noise[1]))

    sims = np.repeat(np.arange(n_sims), len(zs)).astype(np.int32)
    return CamelsData(
        fields={f: np.stack(boxes[f]).astype(np.float32) for f in config.data.fields_in + config.data.fields_out},
        params=params[sims],
        z=np.tile(np.asarray(zs, np.float32), n_sims),
        sim_ids=sims,
    )
