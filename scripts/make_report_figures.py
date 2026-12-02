"""Explanatory figures for the step-by-step report (figures/report/R*.png), drawn from outputs/, state/ and the
preprocessed epoch cache. No new analysis: the two worked examples re-fit the same detector with the same seeds.
Usage: PYTHONPATH=. .venv/bin/python scripts/make_report_figures.py
"""

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.o4 import mi
from src.o4.step05_cf_healthy import CACHE, load_cached, participant_seed
from src.o4.step06_false_alarms import doc_null

ROOT = Path(__file__).resolve().parents[1]
OUT, ST, FIG = ROOT / "outputs", ROOT / "state", ROOT / "figures" / "report"
BLUE, ORANGE, RED, GREEN, GREY = "#4C72B0", "#DD8452", "#C44E52", "#55A868", "#7F7F7F"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def st(i):
    return json.loads((ST / f"O4_{i:02d}.json").read_text())


def r01_timeline():
    steps = [("O4.00", "Protocol freeze", "approved"), ("O4.01", "Input check", "approved"),
             ("O4.02", "M1 index & position", "approved"), ("O4.03", "M1 reliability, MDC95", "approved"),
             ("O4.04", "M1 monitoring test", "approved"), ("O4.05", "M2 healthy sensitivity", "blanket"),
             ("O4.06", "M2 false alarms (safety)", "blanket"), ("O4.07", "M2 replication, montages", "blanket"),
             ("O4.08", "M2 day-to-day calibration", "blanket"), ("O4.09", "M3 rule engine", "blanket"),
             ("O4.10", "M3 reports & audits", "blanket"), ("O4.11", "Robustness", "blanket"),
             ("O4.12", "Final freeze & documents", "blanket")]  # fmt: skip
    status = {i: (st(i)["status"] if i else "FROZEN") for i in range(13)}
    col = {"PASS": GREEN, "FROZEN": GREEN, "REVIEW": ORANGE, "FAIL": RED}
    module = ["plan", "plan", "M1", "M1", "M1", "M2", "M2", "M2", "M2", "M3", "M3", "all", "all"]
    mcol = {"plan": "#EAEAF2", "M1": "#C7D7EE", "M2": "#F6D5BE", "M3": "#D5E8D4", "all": "#EEEEEE"}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (sid, name, how) in enumerate(steps):
        y = 12 - i
        ax.barh(y, 1, left=0, color=mcol[module[i]], edgecolor="black", lw=0.5)
        ax.text(0.03, y, f"{sid}  {name}", va="center", fontsize=8)
        ax.scatter(1.08, y, s=60, color=col[status[i]], zorder=3)
        ax.text(
            1.14,
            y,
            f"{status[i]}  ({'approved by user' if how == 'approved' else 'blanket authorization'})",
            va="center",
            fontsize=7.5,
        )
    ax.set_xlim(0, 2.1), ax.set_ylim(-0.7, 12.7), ax.axis("off")
    ax.set_title("Objective 4: the 13 steps, their module and outcome", loc="left")
    save(fig, "R01_steps_overview")


def r05_participants():
    p = pd.read_csv(OUT / "o4_05_cf_healthy_primary_C3C4.csv").set_index("participant")
    r = pd.read_csv(OUT / "o4_05_cf_healthy_reference_20ch.csv").set_index("participant")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
    d = p.sort_values("auc").reset_index()
    a.bar(range(len(d)), d.auc, color=np.where(d.p < 0.05, BLUE, "#BBBBBB"))
    a.axhline(0.5, color=GREY, ls="--", lw=0.8)
    a.set_xlabel("54 healthy participants (sorted)"), a.set_ylabel("test AUC, C3/C4")
    a.set_title("A  Blue = command-following detected (p < 0.05)", loc="left", fontsize=9)
    both = p.join(r, rsuffix="_ref")
    c = np.select([(both.p < 0.05) & (both.p_ref < 0.05), both.p_ref < 0.05, both.p < 0.05], [GREEN, ORANGE, BLUE], GREY)
    b.scatter(both.accuracy, both.accuracy_ref, c=c, s=16)
    b.plot([0.3, 1], [0.3, 1], color=GREY, lw=0.8)
    b.set_xlabel("accuracy with C3/C4"), b.set_ylabel("accuracy with 20 channels")
    b.set_title("B  green both, orange only 20 ch, grey neither", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "R05_healthy_participants")


def worked_examples():
    """Same detector, same seeds: one healthy participant (s01) and one DoC null recording (P01)."""
    seed = 20261020
    d = load_cached(CACHE / "s01.npz", ["C3", "C4"])
    (Xtr, ytr, _), (Xte, yte, _) = d["train"], d["test"]
    model = mi.make_detector("csp_lda").fit(Xtr, ytr)
    f_te = model.named_steps["csp"].transform(Xte)
    s = model.decision_function(Xte) * (1 if list(model.classes_).index("right") == 1 else -1)
    rng = np.random.default_rng(participant_seed(seed, "s01"))
    ranks, pos = rankdata(s), yte == "right"
    null = np.array([mi.auc_from_ranks(ranks, rng.permutation(pos)) for _ in range(1000)])
    obs = mi.auc_from_ranks(ranks, pos)
    win = pd.read_parquet(Path("/Users/sulaxan/Raji/objective2_eeg_features/outputs/o2_03_doc_windows.parquet"))
    edf = Path("/Users/sulaxan/Raji/objective1_eeg_harmonization/data/raw/mendeley_doc/Patient 1_VS.edf")
    doc = doc_null(edf, win, ["C3", "C4"], seed + 500_000 + 1, 1000)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for lab, c in (("left", BLUE), ("right", ORANGE)):
        m = yte == lab
        axs[0].scatter(f_te[m, 0], f_te[m, 1], s=10, color=c, label=f"imagined {lab} hand")
    axs[0].set_xlabel("CSP feature 1 (log variance)"), axs[0].set_ylabel("CSP feature 2")
    axs[0].legend(fontsize=7, frameon=False)
    axs[0].set_title("A  Healthy s01: test trials separate", loc="left", fontsize=9)
    axs[1].hist(null, bins=30, color="#BBBBBB")
    axs[1].axvline(obs, color=RED, lw=2)
    axs[1].set_xlabel("AUC under shuffled labels (1000x)"), axs[1].set_ylabel("count")
    axs[1].set_title(f"B  s01: observed AUC {obs:.2f}, p = {(1 + (null >= obs).sum()) / 1001:.3f}", loc="left", fontsize=9)
    axs[2].bar(["healthy s01", "DoC P01\n(no task)"], [obs, doc["auc"]], color=[BLUE, RED])
    axs[2].axhline(0.5, color=GREY, ls="--", lw=0.8)
    axs[2].set_ylim(0, 1), axs[2].set_ylabel("test AUC")
    axs[2].set_title(f"C  DoC null: AUC {doc['auc']:.2f}, p = {doc['p']:.2f}", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "R05b_worked_example")
    return dict(s01_auc=round(float(obs), 4), s01_p=round(float((1 + (null >= obs).sum()) / 1001), 4),
                P01_doc_auc=doc["auc"], P01_doc_p=doc["p"])  # fmt: skip


def r06_doc_null():
    d = pd.read_csv(OUT / "o4_06_doc_null.csv")
    d = d[d.evaluable.astype(bool)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    a.hist(d.p, bins=np.linspace(0, 1, 21), color="#BBBBBB", edgecolor="white")
    a.hist(d.p[d.p < 0.05], bins=np.linspace(0, 1, 21), color=RED)
    a.set_xlabel("permutation p-value per DoC recording"), a.set_ylabel("recordings")
    a.set_title("A  With no task, p-values spread evenly; red = false alarm", loc="left", fontsize=9)
    h = pd.read_csv(OUT / "o4_05_cf_healthy_primary_C3C4.csv")
    b.hist([h.auc, d.auc], bins=np.linspace(0.3, 1, 22), color=[BLUE, RED], label=["healthy (real commands)", "DoC (no task)"])
    b.axvline(0.5, color=GREY, ls="--", lw=0.8)
    b.set_xlabel("test AUC"), b.legend(fontsize=7, frameon=False)
    b.set_title("B  DoC null AUCs cluster at chance", loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, "R06_false_alarms")


def r07_montages():
    r5, r7 = st(5)["results"], st(7)["results"]
    rows = [("OpenBMI 2 ch", r5["primary_C3C4"]), ("OpenBMI 6 ch", r7["openbmi_montages"]["secondary_6ch"]),
            ("OpenBMI 20 ch", r5["reference_20ch"]), ("BCI IV-2a 2 ch", r7["bciiv2a"]["primary_C3C4"]),
            ("BCI IV-2a 22 ch", r7["bciiv2a"]["reference_22ch"])]  # fmt: skip
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, (lab, r) in enumerate(rows):
        lo, hi = r["sensitivity_wilson95"]
        ax.errorbar(r["sensitivity"], i, xerr=[[r["sensitivity"] - lo], [hi - r["sensitivity"]]], fmt="o",
                    color=BLUE if "OpenBMI" in lab else GREEN, capsize=3)  # fmt: skip
        ax.text(1.02, i, f"{r['n_detected']}/{r['n_evaluable']}", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]), ax.invert_yaxis()
    ax.set_xlim(0, 1.1), ax.set_xlabel("share of healthy people detected (95 % CI)")
    ax.set_title("More channels detect more aware people", loc="left")
    save(fig, "R07_montages")


def r08_cross_session():
    w = pd.read_csv(OUT / "o4_05_cf_healthy_primary_C3C4.csv").set_index("participant")
    c = pd.read_csv(OUT / "o4_08_cross_session.csv").set_index("participant")
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.scatter(w.accuracy, c.loc[w.index, "accuracy"], s=14, color=BLUE)
    ax.plot([0.3, 1], [0.3, 1], color=GREY, lw=0.8)
    ax.set_xlabel("accuracy, trained same day"), ax.set_ylabel("accuracy, trained on earlier day")
    ax.set_title("Calibration carries over between days", loc="left", fontsize=9)
    save(fig, "R08_cross_session")


def r09_decision_table():
    dt = pd.read_csv(OUT / "o4_09_decision_table.csv")
    rules = ["R0_quality", "R1_no_separation", "R2_change", "R2b_no_change", "R2c_first", "R3_cf_detected",
             "R3b_cf_not_detected", "R3c_cf_not_assessed"]  # fmt: skip
    m = np.array([[r in f.split(";") for r in rules] for f in dt.fired], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.imshow(m, aspect="auto", cmap="Greens", vmin=0, vmax=1.3)
    ax.set_xticks(range(len(rules)), [r.split("_", 1)[0] for r in rules])
    labels = [f"{q}, {'crosses' if c else 'clear'}, {ch}, {cf.replace('_', ' ')}" for q, c, ch, cf in
              zip(dt.quality, dt.range_crosses_05, dt.change, dt.command_following, strict=True)]  # fmt: skip
    ax.set_yticks(range(len(dt)), labels, fontsize=5.5)
    ax.set_title("All 36 input combinations (rows) and the statements they produce (green)", loc="left", fontsize=9)
    save(fig, "R09_decision_table")


def r10_rules():
    d = pd.read_csv(OUT / "o4_10_rule_distribution.csv").set_index("set")
    names = {
        "A_baseline": "A baseline",
        "B_followup_no_change": "B no real change",
        "C_followup_simulated_change": "C real change",
    }
    cols = [("R1_no_separation", "R1 does not separate", GREY), ("R2_change", "R2 changed", RED),
            ("R2b_no_change", "R2b no change", BLUE), ("R2c_first", "R2c baseline", GREEN)]  # fmt: skip
    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(d))
    for j, (c, lab, colr) in enumerate(cols):
        ax.bar(x + (j - 1.5) * 0.2, d[c], width=0.2, color=colr, label=lab)
    ax.set_xticks(x, [names[i] for i in d.index]), ax.set_ylabel("reports (of 37)")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.set_title("What the 111 reports said", loc="left")
    save(fig, "R10_report_statements")


def r11_robustness():
    d = pd.read_csv(OUT / "o4_11_m2_doc_null_variants.csv")
    prim = st(6)["results"]["doc_all"]
    rows = [("primary", prim["rate"], prim["wilson95"])] + [
        (v, r, json.loads(w)) for v, r, w in zip(d.variant, d.rate, d.wilson95, strict=True)
    ]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, (_lab, r, (lo, hi)) in enumerate(rows):
        ax.errorbar(r, i, xerr=[[r - lo], [hi - r]], fmt="o", color=RED if i == 0 else GREY, capsize=3)
    ax.axvline(0.05, color=BLUE, ls=":", label="nominal 5 %")
    ax.axvline(0.10, color=RED, ls="--", label="stop rule 10 %")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5), ax.invert_yaxis()
    ax.set_xlabel("false-alarm rate in task-free DoC EEG (95 % CI)"), ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_title("Safety holds in every robustness variant", loc="left")
    save(fig, "R11_robustness_false_alarms")


def r12_example_report():
    pdf = OUT / "o4_10_reports" / "B_followup_no_change.pdf"
    subprocess.run(["pdftoppm", "-png", "-r", "110", "-f", "1", "-l", "1", str(pdf), str(FIG / "R12_example_report")], check=True)
    for p in FIG.glob("R12_example_report-*.png"):
        p.rename(FIG / "R12_example_report.png")


if __name__ == "__main__":
    r01_timeline(), r05_participants(), r06_doc_null(), r07_montages(), r08_cross_session()
    r09_decision_table(), r10_rules(), r11_robustness(), r12_example_report()
    ex = worked_examples()
    (OUT / "o4_report_worked_example.json").write_text(json.dumps(ex, indent=1))
    print(ex, sorted(p.name for p in FIG.glob("*.png")))
