"""O4.04: Module 1 monitoring evaluation (no real repeated recordings exist).

Protocol module1_monitoring.monitoring_evaluation:
- Null false-change rate: share of patients whose |second - first| exceeds MDC95, where each patient's MDC95 is
  estimated from the OTHER 37 patients (leave-one-patient-out), so no patient sets its own threshold. Wilson 95 % CI.
- Detection curve: a known true change of 0.5, 1, 1.5, 2 and 3 x MDC95 (full-sample value from O4.03) is added to each
  patient's second-half value; detected if |second + change - first| > that patient's leave-one-out MDC95.
  Increases and decreases are reported separately; a decrease is only simulated where the result stays > 0
  (relative power cannot be negative). Uncertainty: 1000 bootstrap resamples of patients (clarification K6).
Diagnosis labels are not used.

Run:  PYTHONPATH=. .venv/bin/python -m src.o4.step04_monitoring
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.o4 import common
from src.o4.common import Gate
from src.o4.step03_reliability import error_stats

P = common.PROTOCOL
FIG = common.ROOT / "figures"
MULTIPLES = [0.5, 1.0, 1.5, 2.0, 3.0]
N_SIM = 1000


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(0.5 + level / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def lopo_mdc(y: np.ndarray) -> np.ndarray:
    """MDC95 for each patient estimated from all other patients."""
    idx = np.arange(len(y))
    return np.array([error_stats(y[idx != i])["mdc95"] for i in idx])


def detected(first: np.ndarray, second: np.ndarray, change: float, mdc: np.ndarray) -> np.ndarray:
    return np.abs(second + change - first) > mdc


def detection_table(y: np.ndarray, mdc_i: np.ndarray, unit: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    first, second = y[:, 0], y[:, 1]
    rows = []
    for m in MULTIPLES:
        for direction, sign in (("increase", 1.0), ("decrease", -1.0)):
            change = sign * m * unit
            feasible = second + change > 0
            hit = detected(first, second, change, mdc_i)[feasible]
            n = int(feasible.sum())
            boot = [hit[rng.integers(0, n, n)].mean() for _ in range(N_SIM)] if n else [np.nan]
            rows.append(dict(multiple_of_mdc95=m, change=change, direction=direction, n_feasible=n,
                             n_detected=int(hit.sum()), proportion=hit.mean() if n else np.nan,
                             boot_low=np.quantile(boot, 0.025), boot_high=np.quantile(boot, 0.975)))  # fmt: skip
    return pd.DataFrame(rows)


def figure(tab: pd.DataFrame, false_rate: float, path) -> None:
    FIG.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for direction, colour in (("increase", "#4C72B0"), ("decrease", "#C44E52")):
        t = tab[tab.direction == direction]
        ax.errorbar(t.multiple_of_mdc95, t.proportion, yerr=[t.proportion - t.boot_low, t.boot_high - t.proportion],
                    marker="o", capsize=3, color=colour, label=f"true {direction}")  # fmt: skip
    ax.axhline(false_rate, color="grey", ls=":", label=f"false-change rate with no change ({false_rate:.1%})")
    ax.axhline(0.8, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("size of the true change (x MDC95)")
    ax.set_ylabel("proportion of patients flagged as changed")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Module 1: detecting a real change between two recordings")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> str:
    g = Gate("O4.04", "Module 1: monitoring evaluation", requires="O4.03")
    seed = P["settings"]["seed"]
    pairs = pd.read_csv(common.OUT / "o4_03_split_night_pairs.csv")
    y = pairs[["first", "second"]].to_numpy(dtype=float)
    unit = json.loads((common.STATE / "O4_03.json").read_text())["results"]["linear"]["mdc95"]
    g.check(
        f"{common.N_PRIMARY} patient pairs and the O4.03 MDC95 available",
        len(y) == common.N_PRIMARY and unit > 0,
        f"n={len(y)}, MDC95={unit}",
    )

    mdc_i = lopo_mdc(y)
    false_flag = np.abs(y[:, 1] - y[:, 0]) > mdc_i
    k, n = int(false_flag.sum()), len(y)
    lo, hi = wilson(k, n)
    g.check(
        "leave-one-out MDC never uses the patient's own data (spread > 0)",
        np.ptp(mdc_i) > 0,
        f"range {mdc_i.min():.5f}-{mdc_i.max():.5f}",
    )
    g.check("null false-change rate near the 5 % target (Wilson CI contains 0.05)", lo <= 0.05 <= hi,
            f"{k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]", "review")  # fmt: skip

    tab = detection_table(y, mdc_i, unit, seed)
    inc = tab[tab.direction == "increase"].set_index("multiple_of_mdc95")["proportion"]
    g.check("detection rises with change size (increases)", bool(np.all(np.diff(inc.to_numpy()) >= 0)))
    g.check(
        "decreases feasible for at least one patient at every size", bool((tab.n_feasible > 0).all()), tab.n_feasible.tolist()
    )

    pairs.assign(mdc95_lopo=mdc_i, false_change_flag=false_flag).to_csv(common.OUT / "o4_04_null_false_change.csv", index=False)
    tab.to_csv(common.OUT / "o4_04_detection_curve.csv", index=False)
    figure(tab, k / n, FIG / "O4_04_detection_curve.png")

    first80 = {d: (t[t.proportion >= 0.8].multiple_of_mdc95.min() if (t.proportion >= 0.8).any() else None)
               for d, t in tab.groupby("direction")}  # fmt: skip
    g.results |= dict(
        mdc95_unit=unit,
        mdc95_lopo_range=[round(float(mdc_i.min()), 6), round(float(mdc_i.max()), 6)],
        null_false_change=dict(
            k=k,
            n=n,
            rate=round(k / n, 4),
            wilson95=[round(lo, 4), round(hi, 4)],
            patients=pairs.loc[false_flag, "patient"].tolist(),
        ),  # fmt: skip
        detection=tab.round(4).to_dict(orient="records"),
        smallest_multiple_with_80pct_detection=first80,
    )
    g.notes.append("Simulated changes are added to real half-night pairs; between-day noise is not represented.")
    return g.finish()


if __name__ == "__main__":
    main()
