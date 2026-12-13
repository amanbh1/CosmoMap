# Where the method lives in the code

The paper has the full description and all results. The scripts in `paper_experiments/`
produced them; the `cosmomap/` package implements the same method in a form that is
easier to reuse.

| Step | Paper scripts | Package |
|---|---|---|
| Normalisation: $x' = (\log_{10}\max(X, X_{\rm floor}) - \mu_X)/\sigma_X$, constants from training simulations at $z=0$ | `prep.py`, `common.py` | `cosmomap/data/normalization.py` |
| Conditioning: the six parameters standardised over the training set, and $(z-1)/0.7071$ | `common.cond_vector` | `cosmomap/data/normalization.py` |
| Simulation-level split, 800 / 100 / 100, seed 2025 | `common.split` | `cosmomap/data/dataset.py` |
| Training patches: random periodic $64^3$ crops and the 48 symmetries of the cube | `train.py` | `cosmomap/data/dataset.py` |
| FiLM, $h \to (1 + \gamma(c))\,h + \beta(c)$, the conditioning MLP and the residual blocks | imported from the package | `cosmomap/models/` |
| U-Net with 64, 128 and 256 channels, group normalisation, 11,056,772 parameters | `model.py` | `cosmomap/models/unet3d.py` |
| CosmoMap loss: mean squared error. CosmoMap-σ loss: $0.408\,{\rm NLL} + 0.150\,{\rm MSE} + 0.134\,{\rm MAE} + 0.207\,{\rm Huber} + 0.01\,\langle s^2\rangle$ | `train.py` | `cosmomap/losses.py` |
| AdamW, one-epoch warm-up, cosine decay, gradient clipping, mixed precision; checkpoint with the lowest validation loss | `train.py` | `cosmomap/train.py` |
| Inference: periodic $64^3$ windows, central $32^3$ kept | `predict.py` | `cosmomap/predict.py` |
| Uncertainty: predicted variance plus Monte Carlo dropout (8 passes) | `predict.py` | `cosmomap/predict.py` |
| Per-box metrics: $R^2$, RMSE, bias, density regimes, luminosity ratio, interval coverage | `metrics.py` | `cosmomap/evaluate.py` |
| Power spectra and emissivity-weighted statistics | `metrics.py` | |
| Baselines: binned lookup and gradient-boosted trees | `baselines.py` | |
| Inference schemes: other windows and the full-box periodic network | `predict.py`, `model_periodic.py` | |
| Scaling relations, bright structures, profiles, parameter-space robustness | `validation_extra.py`, `structure_purity.py` | |
| Parameter recovery from summary statistics | `param_recovery.py` | |
| Calibration of the uncertainties | `calib.py`, `pair_calib.py`, `regime_calib.py`, `env_recalib.py` | |
| Gravity-only inputs | `grid_velocity.py`, `kernels.py` | |
| Mock X-ray lightcones | `lightcone.py` | |

The bremsstrahlung emissivity used throughout is $\epsilon_X = 1.42\times10^{-27}\,n_e^2\,T^{1/2}$
(`cosmomap/xray.py`).
