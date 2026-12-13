"""Full-box prediction by periodic tiling.

A box is covered with periodic windows of the training patch size, and the central ``core``
voxels of each window are kept (the paper uses 64^3 windows with a 32^3 core). Windows of the
training size keep the group-normalisation statistics consistent with training.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def tile(box: np.ndarray, window: int, core: int) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Periodic windows of a ``(R, R, R, C)`` box whose cores tile it; returns windows and core origins."""
    r, margin = box.shape[0], (window - core) // 2
    if r % core or (window - core) % 2:
        raise ValueError(f"core {core} must divide the box ({r}) and leave an even margin in window {window}")
    origins = [(x, y, z) for x in range(0, r, core) for y in range(0, r, core) for z in range(0, r, core)]
    windows = [box[np.ix_(*[np.arange(o - margin, o - margin + window) % r for o in origin])] for origin in origins]
    return np.stack(windows), origins


def untile(outputs: np.ndarray, origins: list[tuple[int, int, int]], r: int, core: int) -> np.ndarray:
    margin = (outputs.shape[1] - core) // 2
    box = np.empty((r, r, r, outputs.shape[-1]), np.float32)
    for out, (x, y, z) in zip(outputs, origins, strict=True):
        box[x : x + core, y : y + core, z : z + core] = out[margin : margin + core, margin : margin + core, margin : margin + core]
    return box


def predict_box(
    model: tf.keras.Model,
    box: np.ndarray,
    cond: np.ndarray,
    window: int,
    core: int | None = None,
    batch_size: int = 8,
    training: bool = False,
) -> np.ndarray:
    """Network output for a normalised input box ``(R, R, R, n_in)``; ``training=True`` keeps dropout on."""
    core = core or window // 2
    windows, origins = tile(box, window, core)
    outputs = []
    for i in range(0, len(windows), batch_size):
        x = windows[i : i + batch_size]
        c = np.repeat(cond[None], len(x), 0)
        outputs.append(tf.cast(model({"image": x, "cosmo": c}, training=training), tf.float32).numpy())
    return untile(np.concatenate(outputs), origins, box.shape[0], core)


def predict_with_uncertainty(
    model: tf.keras.Model, box: np.ndarray, cond: np.ndarray, n_out: int, window: int, mc_passes: int = 8
) -> dict[str, np.ndarray]:
    """Mean, and the aleatoric and epistemic (Monte Carlo dropout) variances, in standardised units."""
    out = predict_box(model, box, cond, window)
    mean, aleatoric = out[..., :n_out], np.exp(np.clip(out[..., n_out:], -10, 10))
    if mc_passes > 0:
        passes = np.stack([predict_box(model, box, cond, window, training=True)[..., :n_out] for _ in range(mc_passes)])
        epistemic = passes.var(0)
    else:
        epistemic = np.zeros_like(mean)
    return {"mean": mean, "aleatoric": aleatoric, "epistemic": epistemic}
