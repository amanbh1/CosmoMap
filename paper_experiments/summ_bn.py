"""Batch-normalisation CosmoMap against group normalisation, across inference schemes (Table B1).

    python summ_bn.py
"""
import json

import numpy as np

from common import RUNS

RUNS_BY_SCHEME = [
    ("group norm, 64^3 windows", "mse_z0_s0"),
    ("group norm, 96^3 windows", "test_c32m32_mse_z0_s0"),
    ("group norm, 128^3 windows", "test_margin32"),
    ("group norm, full box", "test_periodic"),
    ("batch norm, 64^3 windows", "bn_mse_z0_s0"),
    ("batch norm, 96^3 windows", "test_c32m32_bn_mse_z0_s0"),
    ("batch norm, 128^3 windows", "test_c64m32_bn_mse_z0_s0"),
    ("batch norm, full box", "test_periodic_bn_mse_z0_s0"),
]
KEYS = ("T.r2", "ne.r2", "T.cores_r2", "eps.top1_T_r2")

for label, run in RUNS_BY_SCHEME:
    path = RUNS / run / "metrics.json"
    if not path.exists():
        print(f"{label:28s} (missing {run})")
        continue
    m = json.loads(path.read_text())
    s = m["summary"]["0.0"]
    log_l = np.log10([r["eps"]["L_ratio"] for r in m["records"] if r["z"] == 0.0])
    print(f"{label:28s} log L median {np.median(log_l):+.3f} sd {np.std(log_l):.3f}",
          {k: round(s[k][0], 4) for k in KEYS})
