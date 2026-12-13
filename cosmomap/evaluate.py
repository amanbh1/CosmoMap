"""Score a trained model on the test simulations, box by box, as in the paper.

Each test box is predicted whole by periodic tiling. Per box we compute R^2, RMSE and bias
of log10 T and log10 n_e, R^2 in six regimes of dark matter density (percentiles of the
box's own density), the ratio of predicted to true box-integrated X-ray emissivity, and,
for a model trained with a likelihood term, the coverage of its 68 and 95 per cent
intervals. The summary averages over boxes (median and scatter for the luminosity ratio).

    cosmomap-evaluate --config outputs/synthetic/config.yaml --synthetic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras

import cosmomap.models  # noqa: F401  (registers the custom layers for loading)
from cosmomap.config import Config
from cosmomap.data import (
    CamelsData,
    Normalization,
    cond_vector,
    load_camels,
    load_normalization,
    make_synthetic_camels,
    normalize_field,
    split_simulations,
    to_log10,
)
from cosmomap.metrics import coverage, r2_score, rmse
from cosmomap.predict import predict_with_uncertainty
from cosmomap.train import NORMALIZATION_FILE
from cosmomap.xray import compute_emissivity

REGIMES = [("deep_voids", 0, 10), ("voids", 10, 30), ("sheets", 30, 50), ("filaments", 50, 80),
           ("outskirts", 80, 95), ("cores", 95, 100)]


def score_box(config: Config, data: CamelsData, i: int, out: dict, norm: Normalization, uncertain: bool) -> dict:
    fstats = norm["fields"]
    truth = {f: np.log10(np.maximum(data.fields[f][i], fstats[f]["floor"])) for f in config.data.fields_out}
    rho = data.fields["Mcdm"][i]
    pct = np.argsort(np.argsort(rho, axis=None)).reshape(rho.shape) / rho.size * 100
    rec: dict = {"sim": int(data.sim_ids[i]), "z": float(data.z[i])}
    pred = {}
    for c, f in enumerate(config.data.fields_out):
        t, p = truth[f], to_log10(out["mean"][..., c], fstats[f])
        pred[f] = p
        e = p - t
        r = {"r2": r2_score(t, p), "rmse": rmse(t, p), "bias": float(e.mean())}
        for name, lo, hi in REGIMES:
            m = (pct >= lo) & (pct < hi) if hi < 100 else pct >= lo
            r[f"{name}_r2"] = r2_score(t[m], p[m])
        if uncertain:
            sigma = np.sqrt(out["aleatoric"][..., c] + out["epistemic"][..., c]) * fstats[f]["std"]
            r["cov68"], r["cov95"] = coverage(e, sigma, 1.0), coverage(e, sigma, 1.96)
        rec[f] = r
    if {"T", "ne"} <= set(truth):
        lum_true = compute_emissivity(10.0 ** truth["ne"], 10.0 ** truth["T"]).sum()
        lum_pred = compute_emissivity(10.0 ** pred["ne"], 10.0 ** pred["T"]).sum()
        rec["log_lum_ratio"] = float(np.log10(lum_pred / lum_true))
    return rec


def summarise(records: list[dict], fields: list[str]) -> dict:
    summary = {}
    for z in sorted({r["z"] for r in records}):
        rs = [r for r in records if r["z"] == z]
        s = {f: {k: float(np.mean([r[f][k] for r in rs])) for k in rs[0][f]} for f in fields}
        if "log_lum_ratio" in rs[0]:
            lum = [r["log_lum_ratio"] for r in rs]
            s["log_lum_ratio"] = {"median": float(np.median(lum)), "box_scatter": float(np.std(lum))}
        summary[f"{z:.1f}"] = s
    return summary


def evaluate(config: Config, model: keras.Model, data: CamelsData, indices, norm: Normalization, mc_passes: int = 8) -> dict:
    uncertain = config.model.heteroscedastic and config.loss.w_nll > 0
    records = []
    for i in indices:
        box = np.stack([normalize_field(data.fields[f][i], norm["fields"][f]) for f in config.data.fields_in], -1)
        cond = cond_vector(data.params[i], float(data.z[i]), norm, config.data.include_redshift_in_cond)
        out = predict_with_uncertainty(
            model, box, cond, config.n_out, config.data.patch_size, mc_passes if uncertain else 0
        )
        records.append(score_box(config, data, int(i), out, norm, uncertain))
    return {"summary": summarise(records, config.data.fields_out), "boxes": records}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate a trained CosmoMap model on the test simulations.")
    ap.add_argument("--config", required=True, help="config.yaml of the training run")
    ap.add_argument("--model", default=None, help="saved model (default: best_model.keras of the run)")
    ap.add_argument("--synthetic", action="store_true", help="evaluate on synthetic data")
    ap.add_argument("--n-sims", type=int, default=16, help="number of synthetic simulations")
    ap.add_argument("--mc-passes", type=int, default=8, help="Monte Carlo dropout passes for likelihood-trained models")
    args = ap.parse_args(argv)

    config = Config.from_yaml(args.config)
    run_dir = Path(args.config).parent
    norm = load_normalization(run_dir / NORMALIZATION_FILE)
    model = keras.models.load_model(args.model or run_dir / "best_model.keras", compile=False)
    data = make_synthetic_camels(config, args.n_sims, config.train.seed) if args.synthetic else load_camels(config)
    _, _, test_idx = split_simulations(data.sim_ids, config.data.train_val_test_split, config.data.split_seed)

    report = evaluate(config, model, data, test_idx, norm, args.mc_passes)
    (run_dir / "evaluation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"], indent=1))
    print(f"wrote {run_dir / 'evaluation.json'}")


if __name__ == "__main__":
    main()
