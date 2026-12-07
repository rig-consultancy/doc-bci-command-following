"""Figure 2 for the conference paper: test AUC per person (same data and style as the O4 publication Fig. 3,
without the in-figure title line; the caption explains the markers). Data: ../outputs/final.
Run: ../.venv/bin/python make_fig2.py -> figures/fig2_detection.pdf/.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType, not Type 3 (IEEE PDF eXpress)
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
F = HERE.parent / "outputs" / "final"
BLUE, RED, GREEN, GREY = "#4C72B0", "#C44E52", "#55A868", "#7f7f7f"
SETS = [("OpenBMI\nC3/C4", "o4_05_cf_healthy_primary_C3C4.csv", BLUE),
        ("OpenBMI\n6 ch", "o4_07_cf_healthy_secondary_6ch.csv", BLUE),
        ("OpenBMI\n20 ch", "o4_05_cf_healthy_reference_20ch.csv", BLUE),
        ("BCI IV-2a\nC3/C4", "o4_07_bciiv2a_primary_C3C4.csv", GREEN),
        ("DoC\nC3/C4", "o4_06_doc_null.csv", RED),
        ("DoC\n6 ch", "o4_07_doc_null_secondary_6ch.csv", RED)]  # fmt: skip

fig, ax = plt.subplots(figsize=(4.5, 2.2))
rng = np.random.default_rng(1)
for i, (_lab, name, c) in enumerate(SETS):
    d = pd.read_csv(F / name)
    d = d[d.evaluable.astype(str) == "True"]
    pos = d.p < 0.05
    ax.boxplot(d.auc, positions=[i], widths=0.5, showfliers=False, whis=(0, 100), zorder=1,
               medianprops=dict(color="black", lw=1.2), boxprops=dict(color="#b0b0b0"),
               whiskerprops=dict(color="#b0b0b0"), capprops=dict(color="#b0b0b0"))
    x = i + rng.uniform(-0.18, 0.18, len(d))
    ax.scatter(x[~pos], d.auc[~pos], s=8, facecolors="none", edgecolors=c, lw=0.7)
    ax.scatter(x[pos], d.auc[pos], s=8, color=c)
    ax.text(i, 1.02, f"{pos.sum()}/{len(d)}", ha="center", va="bottom", fontsize=7)
ax.axhline(0.5, color=GREY, ls="--", lw=0.8)
from matplotlib.lines import Line2D  # noqa: E402

leg = [Line2D([], [], marker="o", ls="", color="black", ms=4, label="detected (p < 0.05); k/n above"),
       Line2D([], [], marker="o", ls="", mfc="none", mec="black", ms=4, label="not detected"),
       Line2D([], [], color="black", lw=1.2, label="median (box IQR, whiskers range)"),
       Line2D([], [], color=GREY, ls="--", lw=0.8, label="chance (AUC 0.5)")]
ax.legend(handles=leg, fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0),
          handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1)
ax.set_xticks(range(len(SETS)), [s[0] for s in SETS], fontsize=7)
ax.set_ylabel("Test AUC per person", fontsize=8)
ax.tick_params(axis="y", labelsize=7)
ax.set_ylim(0.2, 1.32)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.spines[["top", "right"]].set_visible(False)
for ext in ("pdf", "png"):
    fig.savefig(HERE / "figures" / f"fig2_detection.{ext}", dpi=300, bbox_inches="tight")
