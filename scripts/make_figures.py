"""Publication figures for Objective 4, drawn only from outputs/ and state/ (no new analysis).

Fig1 framework overview; Fig2 Module 1 (index by group, split-night agreement, detection curve);
Fig3 Module 2 (healthy AUC by montage and dataset, DoC null AUC, sensitivity vs false-alarm summary);
Fig4 cross-session personalisation (if O4.08 exists). Saved as PNG (300 dpi) and PDF in figures/publication/.
Usage: PYTHONPATH=. .venv/bin/python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT, ST, FIG = ROOT / "outputs", ROOT / "state", ROOT / "figures" / "publication"
BLUE, ORANGE, RED, GREY = "#4C72B0", "#DD8452", "#C44E52", "#7F7F7F"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def box(ax, xy, w, h, text, colour):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02", fc=colour, ec="black", lw=0.8, alpha=0.9))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=7.5)


def fig1():
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    ax.set_xlim(-0.3, 10), ax.set_ylim(0, 5), ax.axis("off")
    inputs = "Inputs (frozen)\nO2 EEG features\nO3 out-of-fold probabilities\nsplit-night values"
    box(ax, (-0.2, 3.4), 3.0, 1.3, inputs, "#EAEAF2")
    box(
        ax,
        (-0.2, 0.4),
        3.0,
        1.6,
        "Motor-imagery EEG\n'imagine left / right hand'\n(healthy: OpenBMI, BCI IV-2a;\nDoC: none available)",
        "#EAEAF2",
    )
    box(
        ax, (3.3, 3.2), 3.0, 1.6, "M1 Monitoring\nrelative alpha C3-C4\ncohort position, ICC, MDC95\n'has it changed?'", "#C7D7EE"
    )
    box(
        ax,
        (3.3, 0.3),
        3.0,
        1.8,
        "M2 Command-following\nCSP + shrinkage LDA (C3/C4)\npermutation p < 0.05\nfalse alarms on DoC null EEG",
        "#F6D5BE",
    )
    box(
        ax,
        (7.0, 1.4),
        2.9,
        2.4,
        "M3 Report (rules R0-R3)\nprespecified wording\nno diagnosis\nalways-printed limits\nlanguage + number audits",
        "#D5E8D4",
    )
    for x0, y0, x1, y1 in [(2.8, 4.05, 3.3, 4.0), (2.8, 1.2, 3.3, 1.2), (6.3, 4.0, 7.0, 3.2), (6.3, 1.2, 7.0, 2.0)]:
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1))
    ax.text(8.45, 0.9, "clinician decides\n(CRS-R)", ha="center", fontsize=8, style="italic", color=GREY)
    save(fig, "Fig1_framework")


def fig2():
    idx = pd.read_csv(OUT / "o4_02_patient_index.csv")
    pairs = pd.read_csv(OUT / "o4_03_split_night_pairs.csv")
    det = pd.read_csv(OUT / "o4_04_detection_curve.csv")
    r3 = json.loads((ST / "O4_03.json").read_text())["results"]["linear"]
    fa = json.loads((ST / "O4_04.json").read_text())["results"]["null_false_change"]["rate"]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.6))
    rng = np.random.default_rng(20261020)
    for i, (g, c, _lab) in enumerate([("VS_UWS", BLUE, "VS/UWS"), ("MCS", ORANGE, "MCS")]):
        v = idx.loc[idx.group == g, "index_value"]
        axs[0].boxplot(v, positions=[i], widths=0.5, showfliers=False)
        axs[0].scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=10, color=c, zorder=3)
    axs[0].set_xticks(
        [0, 1], [f"VS/UWS\n(n={int((idx.group == 'VS_UWS').sum())})", f"MCS\n(n={int((idx.group == 'MCS').sum())})"]
    )
    axs[0].set_ylabel("relative alpha, C3-C4")
    axs[0].set_title("A  Index (descriptive)", loc="left", fontsize=9)
    m, d = pairs[["first", "second"]].mean(axis=1), pairs.second - pairs["first"]
    axs[1].scatter(m, d, s=10, color=BLUE)
    for v, ls in ((r3["ba_bias"], "-"), (r3["ba_loa_low"], "--"), (r3["ba_loa_high"], "--")):
        axs[1].axhline(v, color=GREY, ls=ls, lw=0.8)
    for v in (r3["mdc95"], -r3["mdc95"]):
        axs[1].axhline(v, color=RED, ls=":", lw=1.2)
    axs[1].set_xlabel("mean of night halves"), axs[1].set_ylabel("second - first")
    axs[1].set_title(f"B  ICC {r3['icc21']:.3f}, MDC95 {r3['mdc95']:.4f}", loc="left", fontsize=9)
    for direction, c in (("increase", BLUE), ("decrease", RED)):
        t = det[det.direction == direction]
        axs[2].errorbar(t.multiple_of_mdc95, t.proportion, yerr=[t.proportion - t.boot_low, t.boot_high - t.proportion],
                        marker="o", ms=3, capsize=2, color=c, label=direction)  # fmt: skip
    axs[2].axhline(fa, color=GREY, ls=":", lw=1, label=f"no change: {fa:.1%}")
    axs[2].set_xlabel("true change (x MDC95)"), axs[2].set_ylabel("flagged as changed")
    axs[2].set_ylim(0, 1.03), axs[2].legend(fontsize=7, frameon=False)
    axs[2].set_title("C  Detecting change", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "Fig2_module1_monitoring")


def fig3():
    sets = [("OpenBMI\nC3/C4", OUT / "o4_05_cf_healthy_primary_C3C4.csv", BLUE),
            ("OpenBMI\n6 ch", OUT / "o4_07_cf_healthy_secondary_6ch.csv", BLUE),
            ("OpenBMI\n20 ch", OUT / "o4_05_cf_healthy_reference_20ch.csv", BLUE),
            ("BCI IV-2a\nC3/C4", OUT / "o4_07_bciiv2a_primary_C3C4.csv", "#55A868"),
            ("DoC null\nC3/C4", OUT / "o4_06_doc_null.csv", RED),
            ("DoC null\n6 ch", OUT / "o4_07_doc_null_secondary_6ch.csv", RED)]  # fmt: skip
    fig, ax = plt.subplots(figsize=(7.1, 3.0))
    rng = np.random.default_rng(1)
    for i, (_lab, p, c) in enumerate(sets):
        d = pd.read_csv(p)
        d = d[d.evaluable.astype(bool)]
        pos = d.p < 0.05
        x = i + rng.uniform(-0.18, 0.18, len(d))
        ax.scatter(x[~pos], d.auc[~pos], s=9, facecolors="none", edgecolors=c, lw=0.7)
        ax.scatter(x[pos], d.auc[pos], s=9, color=c)
        ax.text(i, 1.02, f"{pos.sum()}/{len(d)}\n({pos.mean():.0%})", ha="center", va="bottom", fontsize=7)
    ax.axhline(0.5, color=GREY, ls="--", lw=0.8)
    ax.set_xticks(range(len(sets)), [s[0] for s in sets], fontsize=7.5)
    ax.set_ylabel("test AUC per person")
    ax.set_ylim(0.2, 1.12)
    title = "Filled = 'command-following detected' (permutation p < 0.05); in DoC null data a filled point is a false alarm"
    ax.set_title(title, fontsize=8, loc="left")
    save(fig, "Fig3_module2_command_following")


def fig4():
    if not (OUT / "o4_08_cross_session.csv").exists():
        return
    w = pd.read_csv(OUT / "o4_05_cf_healthy_primary_C3C4.csv").set_index("participant")
    cs = pd.read_csv(OUT / "o4_08_cross_session.csv").set_index("participant")
    cu = pd.read_csv(OUT / "o4_08_cumulative.csv").set_index("participant")
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for i, (_lab, d) in enumerate([("same day", w), ("earlier day", cs), ("earlier + same day", cu)]):
        ax.boxplot(d.accuracy, positions=[i], widths=0.5, showfliers=False)
        ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)), d.accuracy, s=7, color=BLUE, alpha=0.7)
        ax.text(i, 1.0, f"{(d.p < 0.05).sum()}/{len(d)} detected", ha="center", fontsize=7)
    ax.set_xticks(range(3), ["same day", "earlier day", "earlier +\nsame day"])
    ax.set_ylabel("test accuracy (OpenBMI session 2)")
    ax.axhline(0.5, color=GREY, ls="--", lw=0.8)
    save(fig, "Fig4_cross_session")


if __name__ == "__main__":
    fig1(), fig2(), fig3(), fig4()
    print(sorted(p.name for p in FIG.glob("*.png")))
