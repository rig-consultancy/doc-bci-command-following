"""Check Objective 4 against its frozen protocol: every required step, output, endpoint, robustness variant and report
property must have evidence in outputs/ or state/. Prints one line per requirement; exit code 1 if any is missing.

Usage: PYTHONPATH=. .venv/bin/python scripts/verify_completeness.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT, ST = ROOT / "outputs", ROOT / "state"
P = yaml.safe_load((ROOT / "config/o4_protocol.yaml").read_text())
results: list[tuple[str, bool, str]] = []


def req(name: str, ok: bool, evidence: str = "") -> None:
    results.append((name, bool(ok), evidence))


def state(i: int) -> dict:
    return json.loads((ST / f"O4_{i:02d}.json").read_text())


def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name)


# Steps
for sid in P["steps"]:
    i = int(sid.split(".")[1])
    rev = (ROOT / f"docs/review/O4_{i:02d}.md").exists()
    st = (ST / f"O4_{i:02d}.json").exists() or i == 0
    req(f"step {sid}: state record and review note", rev and st, f"docs/review/O4_{i:02d}.md")

# Module 1
idx = csv("o4_02_patient_index.csv")
need = {"index_value", "cohort_percentile", "p_mcs_oof_mean", "p_mcs_repeat_p2_5", "p_mcs_repeat_p97_5", "p_mcs_B1_oof",
        "eeg_does_not_separate"}  # fmt: skip
req(
    "M1 per-patient outputs (value, percentile, O3 probabilities + range, no-separation flag) for 37",
    need <= set(idx.columns) and len(idx) == 37,
    "o4_02_patient_index.csv",
)
req(
    "M1 group distributions (median, IQR)",
    {"median", "q1", "q3"} <= set(csv("o4_02_group_summary.csv").columns),
    "o4_02_group_summary.csv",
)
rel = csv("o4_03_reliability.csv")
lin = set(rel.loc[rel.scale == "linear", "statistic"])
req(
    "M1 ICC(2,1), ICC(3,1), SEM, MDC95, Bland-Altman with bootstrap CIs",
    {"icc21", "icc31", "sem", "mdc95", "ba_bias", "ba_loa_low", "ba_loa_high"} <= lin
    and rel.loc[rel.scale == "linear", "ci_low"].notna().all(),
    "o4_03_reliability.csv",
)
req("M1 log-scale values", (rel.scale == "log").any(), "o4_03_reliability.csv")
r4 = state(4)["results"]
req(
    "M1 null false-change rate with Wilson CI (leave-one-patient-out MDC)",
    "wilson95" in r4["null_false_change"] and len(r4["mdc95_lopo_range"]) == 2,
    "state/O4_04.json",
)
det = csv("o4_04_detection_curve.csv")
req(
    "M1 detection curve at 0.5, 1, 1.5, 2, 3 x MDC95",
    sorted(det.multiple_of_mdc95.unique()) == [0.5, 1.0, 1.5, 2.0, 3.0],
    "o4_04_detection_curve.csv",
)

# Module 2
r5, r6, r7, r8 = state(5)["results"], state(6)["results"], state(7)["results"], state(8)["results"]
req(
    "M2 safety primary: DoC false-alarm rate with Wilson CI",
    r6["doc_all"]["rate"] is not None and "wilson95" in r6["doc_all"],
    "state/O4_06.json",
)
req("M2 stop rule DoC false alarms <= 10 %", r6["doc_all"]["rate"] <= 0.10, f"{r6['doc_all']['rate']}")
req("M2 safety secondary: healthy shuffled-label false alarms", "healthy_shuffled" in r6, "state/O4_06.json")
req(
    "M2 sensitivity + accuracy + AUC in OpenBMI (primary montage)",
    {"sensitivity", "mean_accuracy", "mean_auc"} <= set(r5["primary_C3C4"]),
    "state/O4_05.json",
)
req(
    "M2 leakage alarm: primary mean accuracy <= 0.90",
    r5["primary_C3C4"]["mean_accuracy"] <= 0.90,
    f"{r5['primary_C3C4']['mean_accuracy']}",
)
req(
    "M2 montages: primary, secondary (6 ch), reference (20 ch)",
    "reference_20ch" in r5 and "secondary_6ch" in r7["openbmi_montages"],
    "O4.05, O4.07",
)
req("M2 replication: BCI IV-2a session T -> E", r7["bciiv2a"]["primary_C3C4"]["n"] == 9, "state/O4_07.json")
req("M2 cross-session personalisation (OpenBMI 1 -> 2)", {"cross_session", "cumulative"} <= set(r8), "state/O4_08.json")

# Module 3
dt = csv("o4_09_decision_table.csv")
req("M3 decision table: 36 combinations, all as expected", len(dt) == 36 and dt.ok.all(), "o4_09_decision_table.csv")
fired = set(";".join(dt.fired).split(";"))
req("M3 every protocol rule fires at least once", fired == set(P["module3_report"]["rules"]), str(sorted(fired)))
reports = sorted((OUT / "o4_10_reports").glob("*/*.md"))
always = P["module3_report"]["always_printed"]
req(
    "M3 111 reports, each with all always-printed limits",
    len(reports) == 111 and all(all(a in r.read_text() for a in always) for r in reports),
    f"{len(reports)} reports",
)
r10 = {c["name"]: c["ok"] for c in state(10)["checks"]}
req(
    "M3 0 forbidden phrases and every number traced",
    r10["0 forbidden phrases in all reports"] and r10["every number in every report is traced"],
    "state/O4_10.json",
)
req("M3 PDFs (one page per patient)", all(v for k, v in r10.items() if k.startswith("PDF")), "outputs/o4_10_reports/*.pdf")
req("M3 rule distribution across patients", (OUT / "o4_10_rule_distribution.csv").exists(), "o4_10_rule_distribution.csv")
req(
    "M3 DECIDE-AI mapping (38 checklist rows)",
    r10[next(k for k in r10 if k.startswith("DECIDE-AI"))],
    "docs/submission/DECIDE_AI_mapping.md",
)

# Robustness
m1 = set(csv("o4_11_m1_variants.csv").variant)
req(
    "Robustness M1: ICC(3,1), log scale, without 3 extremes, slowing ratio",
    {"ICC(3,1)", "log scale (MDC as ratio)", "without 3 largest differences", "index = slowing_ratio__C3-C4"} <= m1,
    "o4_11_m1_variants.csv",
)
h = set(csv("o4_11_m2_healthy_variants.csv").variant)
req("Robustness M2 healthy: secondary detector, epoch 0.5-3.5 s, rejection 100/200 uV", len(h) == 4, str(sorted(h)))
d = set(csv("o4_11_m2_doc_null_variants.csv").variant)
req("Robustness M2 DoC: detector, epoch, rejection, 100/400 trials, first/second half", len(d) == 8, str(sorted(d)))
req("Robustness M3: doubled MDC95", "m3" in state(11)["results"], "state/O4_11.json")

# Reporting and freeze
r12 = state(12)
req(
    "Final outputs frozen with SHA-256",
    (OUT / "final/SHA256SUMS").exists() and r12["status"] == "PASS",
    "outputs/final/SHA256SUMS",
)
for doc in ("docs/OBJECTIVE4_REPORT.md", "docs/FRAMEWORK_CARD.md", "docs/manuscript/O4_MANUSCRIPT.md", "docs/manuscript/O4_Manuscript.docx",
            "docs/thesis/CHAPTER_O4.md", "docs/thesis/CHAPTER_O4.docx"):  # fmt: skip
    req(f"deliverable exists: {doc}", (ROOT / doc).exists(), doc)
for i in range(1, 5):
    req(f"publication figure {i}", any((ROOT / "figures/publication").glob(f"Fig{i}_*.png")), "figures/publication/")
trace = P["objective_wording"]["proposal_traceability"]
req("every objective element mapped to steps/modules", all(trace.values()) and len(trace) == 7, str(list(trace)))

w = max(len(n) for n, _, _ in results)
for n, ok, ev in results:
    print(f"{'OK  ' if ok else 'MISS'} {n:<{w}}  [{ev}]")
miss = sum(not ok for _, ok, _ in results)
print(f"\n{len(results) - miss}/{len(results)} requirements met")
sys.exit(1 if miss else 0)
