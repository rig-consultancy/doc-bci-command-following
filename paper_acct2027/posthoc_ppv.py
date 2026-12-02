"""POST HOC: how trustworthy is a single positive or negative test result? (not in the frozen O4 protocol)

Bayes' rule with the measured rates: sensitivity from healthy OpenBMI participants (an optimistic proxy for patients)
and the false-alarm rate from task-free DoC EEG, for a range of CMD prevalences (reported 10.7-25 %).
  PPV = s*p / (s*p + f*(1-p)),   NPV = (1-f)*(1-p) / ((1-f)*(1-p) + (1-s)*p)
Worst case: false-alarm rate at the upper Wilson 95 % limit.
Run: ../.venv/bin/python posthoc_ppv.py -> tables/ppv_npv.csv, figures/fig3_ppv.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
F = HERE.parent / "outputs" / "final"


def rate(name):
    d = pd.read_csv(F / name)
    d = d[d["evaluable"].astype(str) == "True"]
    return int((d["p"] < 0.05).sum()), len(d)


def wilson_hi(k, n):
    z = norm.ppf(0.975)
    return ((k + z * z / 2) + z * (k * (n - k) / n + z * z / 4) ** 0.5) / (n + z * z)


def ppv(s, f, p):
    return s * p / (s * p + f * (1 - p))


def npv(s, f, p):
    return (1 - f) * (1 - p) / ((1 - f) * (1 - p) + (1 - s) * p)


s2, s6 = (k / n for k, n in (rate("o4_05_cf_healthy_primary_C3C4.csv"), rate("o4_07_cf_healthy_secondary_6ch.csv")))
k2, n2 = rate("o4_06_doc_null.csv")
k6, n6 = rate("o4_07_doc_null_secondary_6ch.csv")
f2, f6, f2_hi = k2 / n2, k6 / n6, wilson_hi(k2, n2)
scen = {"C3/C4": (s2, f2), "6 ch": (s6, f6), "C3/C4, worst case": (s2, f2_hi)}

rows = []
for p in [0.10, 0.15, 0.25]:
    for name, (s, f) in scen.items():
        rows.append(dict(prevalence=p, montage=name, sensitivity=round(s, 4), false_alarm=round(f, 4),
                         ppv=round(ppv(s, f, p), 4), npv=round(npv(s, f, p), 4)))
out = pd.DataFrame(rows)
(HERE / "tables").mkdir(exist_ok=True)
out.to_csv(HERE / "tables" / "ppv_npv.csv", index=False)
print(out.to_string(index=False))

p = np.linspace(0.02, 0.5, 200)
fig, ax = plt.subplots(figsize=(3.5, 3.0), dpi=300)
style = {"C3/C4": ("#1f4e79", "-"), "6 ch": ("#548235", "--"), "C3/C4, worst case": ("#c00000", ":")}
for name, (s, f) in scen.items():
    c, ls = style[name]
    ax.plot(p * 100, ppv(s, f, p), color=c, ls=ls, lw=1.4, label=f"PPV, {name}")
ax.plot(p * 100, npv(s2, f2, p), color="#7f7f7f", lw=1.2, label="NPV, C3/C4")
ax.axvspan(10.7, 25, color="#d9d9d9", alpha=0.5, lw=0)
ax.text(17.8, 0.05, "reported\nCMD rates", ha="center", fontsize=6.5)
ax.set_xlabel("Prevalence of command-following (%)", fontsize=8)
ax.set_ylabel("Predictive value", fontsize=8)
ax.set_ylim(0, 1)
ax.set_xlim(2, 50)
ax.tick_params(labelsize=7)
ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig3_ppv.pdf")
fig.savefig(HERE / "figures" / "fig3_ppv.png")
