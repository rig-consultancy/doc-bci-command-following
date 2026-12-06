"""POST HOC (internal review 2, point 1): patient-cluster bootstrap CI for the pooled false-alarm rate of O4.B2.

The 740 tests (37 recordings x 20 label sets) are not independent: tests on the same recording share the EEG. The
Wilson interval treats them as independent and is conditional on these 37 recordings. Here whole recordings are
resampled with replacement (10,000 bootstrap samples, percentile interval), so the interval also reflects variation
between patients. Run: ../.venv/bin/python posthoc_cluster_ci.py -> tables/b2_cluster_ci.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N_BOOT, SEED = 10_000, 20261206

rep = pd.read_csv(HERE.parent / "outputs" / "o4_B2_repeated_labels.csv")
rep = rep[rep.evaluable.astype(str) == "True"]
per = rep.assign(fa=rep.p < 0.05).groupby("patient").fa.agg(["sum", "size"])
k, n = per["sum"].to_numpy(), per["size"].to_numpy()
rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(per), size=(N_BOOT, len(per)))
boot = k[idx].sum(1) / n[idx].sum(1)
lo, hi = np.percentile(boot, [2.5, 97.5])
out = pd.DataFrame([dict(recordings=len(per), tests=int(n.sum()), false_alarms=int(k.sum()), rate=k.sum() / n.sum(),
                         cluster_boot_lo=lo, cluster_boot_hi=hi, n_boot=N_BOOT, seed=SEED)])
out.to_csv(HERE / "tables" / "b2_cluster_ci.csv", index=False)
print(out.round(4).to_string(index=False))
