"""O4.03: Module 1 reliability. ICC, measurement error (SEM) and smallest real change (MDC95) of the index.

Data: O2 split-night values of the index (first and second half of the same night), 37 primary patients
(protocol module1_monitoring.reliability). Diagnosis labels are not used.
- ICC(2,1) absolute agreement (primary) and ICC(3,1) consistency, two-way ANOVA (Shrout & Fleiss 1979;
  McGraw & Wong 1996); 95 % CI from 2000 bootstrap resamples of patients (percentile).
- SEM = SD of all first- and second-half values pooled x sqrt(1 - ICC(2,1)); MDC95 = 1.96 x sqrt(2) x SEM.
- Bland-Altman bias and 95 % limits of agreement (second - first).
- Log scale: also computed on log(index); it "applies" when |difference| rises with the mean (Spearman p < 0.05,
  clarification K5).
Caveat (protocol): two halves of one night give a LOWER bound on between-recording noise.

Run:  PYTHONPATH=. .venv/bin/python -m src.o4.step03_reliability
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.o4 import common
from src.o4.common import Gate

P = common.PROTOCOL
INDEX = P["module1_monitoring"]["index"]
FIG = common.ROOT / "figures"
Z = 1.959963984540054


def icc(y: np.ndarray) -> tuple[float, float]:
    """ICC(2,1) and ICC(3,1) for an n x k matrix (rows = subjects, columns = measurements)."""
    y = np.asarray(y, dtype=float)
    n, k = y.shape
    grand = y.mean()
    ss_rows = k * ((y.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((y.mean(axis=0) - grand) ** 2).sum()
    ss_err = ((y - grand) ** 2).sum() - ss_rows - ss_cols
    msr, msc, mse = ss_rows / (n - 1), ss_cols / (k - 1), ss_err / ((n - 1) * (k - 1))
    icc21 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc31 = (msr - mse) / (msr + (k - 1) * mse)
    return float(icc21), float(icc31)


def error_stats(y: np.ndarray) -> dict:
    """ICCs, SEM, MDC95 and Bland-Altman statistics for an n x 2 matrix (first, second)."""
    icc21, icc31 = icc(y)
    sd_pooled = float(np.std(y.ravel(), ddof=1))
    sem = sd_pooled * np.sqrt(max(0.0, 1.0 - icc21))
    d = y[:, 1] - y[:, 0]
    bias, sd_d = float(d.mean()), float(d.std(ddof=1))
    return dict(icc21=icc21, icc31=icc31, sd_pooled=sd_pooled, sem=float(sem), mdc95=float(Z * np.sqrt(2) * sem),
                ba_bias=bias, ba_loa_low=bias - Z * sd_d, ba_loa_high=bias + Z * sd_d)  # fmt: skip


def bootstrap(y: np.ndarray, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(y)
    return pd.DataFrame([error_stats(y[rng.integers(0, n, n)]) for _ in range(n_boot)])


def figure(y: np.ndarray, st: dict, path) -> None:
    FIG.mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    lim = [0, y.max() * 1.08]
    a.scatter(y[:, 0], y[:, 1], s=20, color="#4C72B0")
    a.plot(lim, lim, color="grey", lw=1)
    a.set_xlim(lim), a.set_ylim(lim)
    a.set_xlabel("first half of the night"), a.set_ylabel("second half of the night")
    a.set_title(f"A  Relative alpha C3-C4, ICC(2,1) = {st['icc21']:.3f}")
    m, d = y.mean(axis=1), y[:, 1] - y[:, 0]
    b.scatter(m, d, s=20, color="#4C72B0")
    for v, ls in ((st["ba_bias"], "-"), (st["ba_loa_low"], "--"), (st["ba_loa_high"], "--")):
        b.axhline(v, color="grey", ls=ls, lw=1)
    for v in (st["mdc95"], -st["mdc95"]):
        b.axhline(v, color="#C44E52", ls=":", lw=1.4)
    b.set_xlabel("mean of the two halves"), b.set_ylabel("second - first")
    b.set_title("B  Bland-Altman; red dotted = +/- MDC95")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> str:
    g = Gate("O4.03", "Module 1: reliability, SEM and MDC95", requires="O4.02")
    s = P["settings"]
    sn = pd.read_csv(common.upstream("objective2") / P["inputs"]["objective2"]["split_night"])
    sn = sn[sn["key"] == INDEX].set_index("patient")
    prim = pd.read_csv(common.OUT / "o4_02_patient_index.csv")["patient"]
    sn = sn.loc[prim]
    y = sn[["first", "second"]].to_numpy(dtype=float)
    g.check(f"{common.N_PRIMARY} patients with both halves", y.shape == (common.N_PRIMARY, 2) and np.isfinite(y).all(), y.shape)
    g.check("all index values positive (log scale possible)", bool((y > 0).all()))

    st = error_stats(y)
    boot = bootstrap(y, s["bootstrap_resamples"], s["seed"])
    ci = boot.quantile([0.025, 0.975])
    ylog = np.log(y)
    st_log = error_stats(ylog)
    rho, p_scale = spearmanr(y.mean(axis=1), np.abs(y[:, 1] - y[:, 0]))
    log_applies = bool(p_scale < 0.05)

    # consistency with the Objective-2 split-night reliability table (same data, independent code)
    o2_rel_path = common.upstream("objective2") / "outputs/o2_10_reliability_split_night.csv"
    o2_rel = pd.read_csv(o2_rel_path).drop_duplicates("key").set_index("key").loc[INDEX]
    g.check(
        "ICC(2,1) reproduces the O2 value",
        abs(st["icc21"] - o2_rel["icc21"]) < 1e-9,
        f"{st['icc21']:.6f} vs {o2_rel['icc21']:.6f}",
    )
    g.check(
        "ICC(3,1) reproduces the O2 value",
        abs(st["icc31"] - o2_rel["icc31"]) < 1e-9,
        f"{st['icc31']:.6f} vs {o2_rel['icc31']:.6f}",
    )
    g.check("MDC95 is positive and below the cohort range", 0 < st["mdc95"] < y.max() - y.min(), round(st["mdc95"], 5))
    within = np.abs(y[:, 1] - y[:, 0]) <= st["mdc95"]
    g.check("about 95 % of half-night differences lie within MDC95 (in-sample, descriptive)",
            0.85 <= within.mean() <= 1.0, f"{within.mean():.3f}", "review")  # fmt: skip

    grp = pd.read_csv(common.OUT / "o4_02_group_summary.csv").set_index("group")
    group_gap = float(grp.loc["VS_UWS", "median"] - grp.loc["MCS", "median"])
    rows = []
    for name, val in st.items():
        rows.append(dict(scale="linear", statistic=name, estimate=val, ci_low=ci.loc[0.025, name], ci_high=ci.loc[0.975, name]))
    for name, val in st_log.items():
        rows.append(dict(scale="log", statistic=name, estimate=val, ci_low=np.nan, ci_high=np.nan))
    pd.DataFrame(rows).to_csv(common.OUT / "o4_03_reliability.csv", index=False)
    sn.reset_index()[["patient", "first", "second"]].assign(diff=y[:, 1] - y[:, 0], within_mdc95=within).to_csv(
        common.OUT / "o4_03_split_night_pairs.csv", index=False
    )
    figure(y, st, FIG / "O4_03_reliability.png")

    g.results |= dict(
        n=len(y),
        linear={k: round(v, 6) for k, v in st.items()},
        linear_ci95={k: [round(ci.loc[0.025, k], 6), round(ci.loc[0.975, k], 6)] for k in st},
        log={k: round(v, 6) for k, v in st_log.items()},
        log_mdc95_as_ratio=round(float(np.exp(st_log["mdc95"])), 4),
        heteroscedasticity_spearman=[round(float(rho), 3), round(float(p_scale), 4)],
        log_scale_applies=log_applies,
        mdc95_percent_of_cohort_median=round(100 * st["mdc95"] / float(np.median(y.mean(axis=1))), 1),
        group_median_gap_VS_minus_MCS=round(group_gap, 5),
        mdc95_over_group_gap=round(st["mdc95"] / group_gap, 2),
        n_within_mdc95=int(within.sum()),
        o2_reliability_file_sha256=common.sha256(o2_rel_path),
    )
    g.notes.append("Within-night halves: a LOWER bound on between-recording noise (protocol caveat).")
    return g.finish()


if __name__ == "__main__":
    main()
