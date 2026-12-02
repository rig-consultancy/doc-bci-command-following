"""O4.02: Module 1, the EEG slowing index and each patient's position in the cohort (descriptive, no model fitted).

Per patient (protocol module1_monitoring.per_patient_output):
- index value (relative alpha, C3-C4) from the frozen O2 matrix (clarification K3);
- cohort percentile among the 37 primary patients, computed without the diagnosis (mid-rank, clarification K4);
- descriptive group distributions (median, IQR) for MCS and VS/UWS; no predicted class is ever assigned;
- out-of-fold O3 probabilities from the handover: baseline B1 and the primary model with its 2.5-97.5 % repeat range;
- flag "EEG does not separate the groups for this patient" when the primary-model repeat range contains 0.5.

Run:  PYTHONPATH=. .venv/bin/python -m src.o4.step02_index_position
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.o4 import common
from src.o4.common import Gate

P = common.PROTOCOL
INDEX = P["module1_monitoring"]["index"]
FIG = common.ROOT / "figures"


def midrank_percentile(x: np.ndarray) -> np.ndarray:
    """Percentile = 100 x (mid-rank - 0.5) / n; ties share their average rank. Uses no labels."""
    x = np.asarray(x, dtype=float)
    return 100.0 * (rankdata(x, method="average") - 0.5) / len(x)


def no_separation(lo: pd.Series, hi: pd.Series, threshold: float = 0.5) -> pd.Series:
    """True when the probability range [lo, hi] contains the threshold (EEG does not separate the groups)."""
    return (lo <= threshold) & (hi >= threshold)


def group_summary(values: pd.Series, groups: pd.Series) -> pd.DataFrame:
    rows = []
    for name, v in [("all", values), *values.groupby(groups)]:
        rows.append(dict(group=name, n=len(v), median=v.median(), q1=v.quantile(0.25), q3=v.quantile(0.75),
                         min=v.min(), max=v.max()))  # fmt: skip
    return pd.DataFrame(rows)


def figure(df: pd.DataFrame, path) -> None:
    FIG.mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
    rng = np.random.default_rng(P["settings"]["seed"])
    for i, (g, colour) in enumerate([("VS_UWS", "#4C72B0"), ("MCS", "#DD8452")]):
        v = df.loc[df.group == g, "index_value"]
        a.boxplot(v, positions=[i], widths=0.5, showfliers=False)
        a.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=colour, alpha=0.8, zorder=3)
    a.set_xticks([0, 1], ["VS/UWS (n=26)", "MCS (n=11)"])
    a.set_ylabel("relative alpha power, C3-C4 (whole night)")
    a.set_title("A  Index by group (descriptive)")
    d = df.sort_values("p_mcs_oof_mean").reset_index(drop=True)
    colours = np.where(d.group == "MCS", "#DD8452", "#4C72B0")
    b.hlines(d.index, d.p_mcs_repeat_p2_5, d.p_mcs_repeat_p97_5, color=colours, lw=1.4)
    b.scatter(d.p_mcs_oof_mean, d.index, color=colours, s=18, zorder=3)
    b.axvline(0.5, color="grey", ls="--", lw=1)
    b.set_yticks(d.index, d.patient, fontsize=6)
    b.set_xlabel("out-of-fold P(MCS), primary O3 model: mean and 2.5-97.5 % repeat range")
    b.set_title("B  Ranges crossing 0.5: EEG does not separate")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> str:
    g = Gate("O4.02", "Module 1: index and cohort position", requires="O4.01")
    inp = P["inputs"]
    o2 = pd.read_parquet(common.upstream("objective2") / inp["objective2"]["feature_matrix"])
    ho = pd.read_csv(common.upstream("objective3") / inp["objective3"]["handover"]).set_index("patient")
    probs = ["p_mcs_oof_mean", "p_mcs_repeat_p2_5", "p_mcs_repeat_p97_5", "p_mcs_B1_oof"]
    df = ho[["group", *probs]].join(o2[[INDEX]].rename(columns={INDEX: "index_value"}))
    df["cohort_percentile"] = midrank_percentile(df["index_value"].to_numpy())
    df["eeg_does_not_separate"] = no_separation(df["p_mcs_repeat_p2_5"], df["p_mcs_repeat_p97_5"])
    df = df.reset_index()

    g.check(
        f"{common.N_PRIMARY} patients with an index value",
        len(df) == common.N_PRIMARY and df["index_value"].notna().all(),
        len(df),
    )
    g.check("percentiles lie in (0, 100)", bool(df.cohort_percentile.between(0, 100, inclusive="neither").all()))
    order_ok = (np.diff(df.sort_values("index_value").cohort_percentile.to_numpy()) >= 0).all()
    g.check("percentile increases with the index value", bool(order_ok))
    rho = spearmanr(df["index_value"], df["p_mcs_B1_oof"]).statistic
    g.check(
        "direction: lower relative alpha goes with higher B1 P(MCS) (as in O3)", rho < 0, f"Spearman rho = {rho:.3f}", "review"
    )

    summ = group_summary(df.set_index("patient")["index_value"], df.set_index("patient")["group"])
    q = summ.set_index("group")
    lo, hi = max(q.loc["MCS", "q1"], q.loc["VS_UWS", "q1"]), min(q.loc["MCS", "q3"], q.loc["VS_UWS", "q3"])
    df["inside_both_group_iqrs"] = df["index_value"].between(lo, hi) if lo <= hi else False
    g.check(
        "group summaries have n 11 MCS and 26 VS/UWS",
        q.loc["MCS", "n"] == common.N_MCS and q.loc["VS_UWS", "n"] == common.N_VS_UWS,
    )

    df.to_csv(common.OUT / "o4_02_patient_index.csv", index=False)
    summ.to_csv(common.OUT / "o4_02_group_summary.csv", index=False)
    figure(df, FIG / "O4_02_index_position.png")
    g.check("figure written", (FIG / "O4_02_index_position.png").exists())

    n_flag = int(df.eeg_does_not_separate.sum())
    g.results |= dict(
        n=len(df),
        spearman_index_vs_B1=round(float(rho), 3),
        group_summary=summ.round(4).to_dict(orient="records"),
        overlap_zone_both_iqrs=[round(lo, 4), round(hi, 4)] if lo <= hi else None,
        n_inside_both_group_iqrs=int(df.inside_both_group_iqrs.sum()),
        n_eeg_does_not_separate=n_flag,
        n_eeg_does_not_separate_by_group=df.groupby("group").eeg_does_not_separate.sum().astype(int).to_dict(),
    )
    # Descriptive only: ranges that do not cross 0.5, and whether their side matches the dataset label.
    sep = df[~df.eeg_does_not_separate]
    matches = (sep.p_mcs_oof_mean > 0.5) == (sep.group == "MCS")
    g.results |= dict(
        n_range_not_crossing=len(sep),
        n_not_crossing_side_matches_label=int(matches.sum()),
        not_crossing_side_opposite_label=sep.loc[~matches, "patient"].tolist(),
    )
    g.notes.append("Objective-3 repository received documentation-only correction C4 (commit b18a0d6); all O3 input "
                   "files keep their SHA-256, so the O4 protocol inputs are unaffected.")  # fmt: skip
    return g.finish()


if __name__ == "__main__":
    main()
