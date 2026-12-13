"""Bremsstrahlung X-ray emissivity, eps_X = A n_e^2 T^(1/2) with A = 1.42e-27 erg s^-1 cm^3 K^-1/2.

Computed from voxel-averaged fields it ignores sub-voxel clumping, so it serves to compare
predicted and simulated gas rather than as an absolute luminosity.
"""

from __future__ import annotations

import numpy as np

EMISSIVITY_CONST = 1.42e-27


def compute_emissivity(ne: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    return EMISSIVITY_CONST * np.square(np.asarray(ne, np.float64)) * np.sqrt(np.asarray(temperature, np.float64))
