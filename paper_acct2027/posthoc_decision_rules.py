"""POST HOC comparison of decision rules for 'command-following detected' (not in the frozen O4 protocol).

Uses only the saved per-person results in ../outputs/final (no re-analysis of EEG). For each person the test
accuracy and the number of test trials give the number of correct trials k = round(accuracy * n_test).
Rules compared:
  R-naive : test accuracy > 50 %                         (theoretical chance level, no statistics)
  R-binom : one-sided binomial test of k/n vs 0.5, p < 0.05 (assumes independent trials)
  R-perm  : one-sided label-permutation test of the AUC, p < 0.05 (prespecified primary rule)
Run: ../.venv/bin/python posthoc_decision_rules.py  -> tables/decision_rules.csv
"""
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent / "outputs" / "final"
SETS = [
    ("OpenBMI healthy", "C3/C4", "o4_05_cf_healthy_primary_C3C4.csv", "detection"),
    ("OpenBMI healthy", "6 ch", "o4_07_cf_healthy_secondary_6ch.csv", "detection"),
    ("OpenBMI healthy", "20 ch", "o4_05_cf_healthy_reference_20ch.csv", "detection"),
    ("BCI IV-2a healthy", "C3/C4", "o4_07_bciiv2a_primary_C3C4.csv", "detection"),
    ("DoC task-free", "C3/C4", "o4_06_doc_null.csv", "false alarm"),
    ("DoC task-free", "6 ch", "o4_07_doc_null_secondary_6ch.csv", "false alarm"),
]
rows = []
for data, montage, fname, meaning in SETS:
    d = pd.read_csv(FINAL / fname)
    d = d[d["evaluable"].astype(str) == "True"]
    k = (d["accuracy"] * d["n_test"]).round().astype(int)
    p_binom = [binomtest(int(a), int(n), 0.5, alternative="greater").pvalue for a, n in zip(k, d["n_test"])]
    rows.append({
        "data": data, "montage": montage, "meaning": meaning, "n": len(d),
        "naive_acc_gt_50": int((d["accuracy"] > 0.5).sum()),
        "binomial_p_lt_05": int((pd.Series(p_binom, index=d.index) < 0.05).sum()),
        "permutation_p_lt_05": int((d["p"] < 0.05).sum()),
    })
out = pd.DataFrame(rows)
(HERE / "tables").mkdir(exist_ok=True)
out.to_csv(HERE / "tables" / "decision_rules.csv", index=False)
print(out.to_string(index=False))
