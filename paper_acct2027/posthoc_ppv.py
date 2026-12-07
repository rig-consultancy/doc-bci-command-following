"""POST HOC: how trustworthy is a single positive or negative test result? (not in the frozen O4 protocol)

Bayes' rule with the measured rates: sensitivity from healthy OpenBMI participants (an optimistic proxy for patients)
and the false-alarm rate from task-free DoC EEG, for a range of CMD prevalences (reported 10.7-25 %).
  PPV = s*p / (s*p + f*(1-p)),   NPV = (1-f)*(1-p) / ((1-f)*(1-p) + (1-s)*p)
Pessimistic scenario: false-alarm rate at the upper Wilson 95 % limit. Scenario-based, not clinically validated.
Patient-sensitivity scenarios (review 1, point 7b): s = 20, 30, 40, 50 % instead of the healthy proxy.
Run: ../.venv/bin/python posthoc_ppv.py -> tables/ppv_npv.csv, figures/fig3_ppv.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType, not Type 3 (IEEE PDF eXpress)
matplotlib.rcParams["ps.fonttype"] = 42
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
scen = {"C3/C4": (s2, f2), "6 ch": (s6, f6), "C3/C4, upper CI": (s2, f2_hi)}

rows = []
for p in [0.10, 0.15, 0.25]:
    for name, (s, f) in scen.items():
        rows.append(dict(prevalence=p, montage=name, sensitivity=round(s, 4), false_alarm=round(f, 4),
                         ppv=round(ppv(s, f, p), 4), npv=round(npv(s, f, p), 4)))
out = pd.DataFrame(rows)
(HERE / "tables").mkdir(exist_ok=True)
out.to_csv(HERE / "tables" / "ppv_npv.csv", index=False)
print(out.to_string(index=False))

srows = []
for s in [0.2, 0.3, 0.4, 0.5, s2]:
    for name, f in (("measured", f2), ("upper CI", f2_hi)):
        for p in [0.10, 0.15, 0.25]:
            srows.append(dict(sensitivity=round(s, 4), false_alarm_case=name, false_alarm=round(f, 4), prevalence=p,
                              ppv=round(ppv(s, f, p), 4), npv=round(npv(s, f, p), 4)))
sp = pd.DataFrame(srows)
sp.to_csv(HERE / "tables" / "ppv_patient_sensitivity.csv", index=False)
print(sp[sp.prevalence == 0.15].to_string(index=False))

s = np.linspace(0.1, 0.6, 200)
fig, ax = plt.subplots(figsize=(3.5, 2.8), dpi=300)
for p, c in ((0.25, "#1f4e79"), (0.15, "#2e75b6"), (0.10, "#9dc3e6")):
    ax.plot(s * 100, ppv(s, f2, p), color=c, lw=1.4, label=f"PPV, prevalence {p:.0%}")
ax.plot(s * 100, ppv(s, f2_hi, 0.15), color="#c00000", ls=":", lw=1.4,
        label=f"PPV, 15%, false alarms {f2_hi:.1%}")
ax.plot(s * 100, npv(s, f2, 0.15), color="#7f7f7f", lw=1.2, label="NPV, prevalence 15%")
ax.axvline(s2 * 100, color="#404040", ls="--", lw=0.8)
ax.text(s2 * 100 + 0.8, 0.04, "healthy\nsensitivity", fontsize=6.5)
ax.set_xlabel("Assumed sensitivity in patients (%)", fontsize=8)
ax.set_ylabel("Predictive value", fontsize=8)
ax.set_ylim(0, 1)
ax.set_xlim(10, 60)
ax.tick_params(labelsize=7)
ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "figures" / "fig3_ppv.pdf")
fig.savefig(HERE / "figures" / "fig3_ppv.png")
