"""Figure 4 (POST HOC): false-alarm rate in task-free DoC EEG for random and blocked pseudo-commands, trial-wise vs
block-wise permutation (O4.B1, exact block-wise p from O4.B2) and the random design over 20 label sets (O4.B2).
The 20-set bar uses the patient-cluster bootstrap CI (posthoc_cluster_ci.py); the others use Wilson CIs.
Run: ../.venv/bin/python make_fig4.py -> figures/fig4_false_alarms.pdf/.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType, not Type 3 (IEEE PDF eXpress)
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"
b1 = json.loads((OUT / "o4_B1_summary.json").read_text())
b2 = json.loads((OUT / "o4_B2_summary.json").read_text())
import pandas as pd  # noqa: E402

cl = pd.read_csv(HERE / "tables" / "b2_cluster_ci.csv").iloc[0]  # 20 label sets: CI resamples whole recordings


def wilson(k, n):
    z = norm.ppf(0.975)
    c, h = (k + z * z / 2) / (n + z * z), z * (k * (n - k) / n + z * z / 4) ** 0.5 / (n + z * z)
    return max(c - h, 0), c + h


groups = ["Random\n1 set", "Random\n20 sets", "Blocks\nof 5", "Blocks\nof 10", "Blocks\nof 50"]
trial = [(b1["random_trialwise"]["n_false_alarms"], 37), (b2["pooled"]["k"], b2["pooled"]["n"]),
         (b1["block5_trialwise"]["n_false_alarms"], 37), (b1["block10_trialwise"]["n_false_alarms"], 37),
         (b1["block50_trialwise"]["n_false_alarms"], 37)]
block = [None, None, (b2["block5_exact"]["k"], 37), (b2["block10_exact"]["k"], 37), None]

fig, ax = plt.subplots(figsize=(3.4, 1.95), dpi=300)
x = np.arange(len(groups))
for xs, data, c, lab in ((x - 0.18, trial, "#c00000", "trial-wise permutation"),
                         (x + 0.18, block, "#1f4e79", "block-wise permutation (exact)")):
    first = True
    for xi, kn in zip(xs, data, strict=True):
        if kn is None:
            continue
        k, n = kn
        lo, hi = (cl.cluster_boot_lo, cl.cluster_boot_hi) if n == cl.tests else wilson(k, n)
        r = k / n
        ax.bar(xi, 100 * r, 0.34, color=c, label=lab if first else None)
        ax.errorbar(xi, 100 * r, yerr=[[100 * (r - lo)], [100 * (hi - r)]], color="black", lw=0.8, capsize=2)
        if k == 0:
            ax.text(xi, 0.6, "0", ha="center", fontsize=7, color=c)
        first = False
ax.text(4 + 0.18, 1.0, "n/a", ha="center", fontsize=7)
ax.axhline(5, color="#7f7f7f", ls="--", lw=0.8)
ax.axhline(10, color="#7f7f7f", ls=":", lw=0.8)
ax.text(4.62, 5, "5%", fontsize=7, color="#7f7f7f", ha="left", va="center", clip_on=False)
ax.text(4.62, 10, "10%", fontsize=7, color="#7f7f7f", ha="left", va="center", clip_on=False)
ax.set_xticks(x, groups, fontsize=7)
ax.set_ylabel("False alarms (%), 95% CI", fontsize=7.5)
ax.set_ylim(0, 45)
ax.set_xlim(-0.55, 4.55)
ax.tick_params(axis="y", labelsize=7)
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"fig4_false_alarms.{ext}")
