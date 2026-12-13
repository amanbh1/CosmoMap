"""Surface brightness profile ratio pred/truth by radius (validation_extra.json profiles), for the outskirts comment."""
import json
import numpy as np
from common import RUNS
v = json.load(open(RUNS / "validation_extra.json"))
profiles = v["profiles"]
truth = np.array(profiles["truth"])
for model in [k for k in profiles if k != "truth"]:
    log_ratio = np.log10(np.maximum(np.array(profiles[model]), 1e-300) / np.maximum(truth, 1e-300))
    median, lo, hi = np.median(log_ratio, 0), *np.percentile(log_ratio, [16, 84], 0)
    print(model)
    for r, m, a, b in zip(v["r_mid"], median, lo, hi):
        print(f"  r={r:6.2f} median {m:+.3f} [{a:+.3f}, {b:+.3f}]")
