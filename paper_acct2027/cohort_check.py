"""Published DoC cohort (Nekrasova et al. 2020, Sleep Med X, PMC8041117, Table 1) vs the dataset file names.

tables/nekrasova2020_table1.csv was transcribed from the PMC full-text XML (Europe PMC, 2026-12-06).
Checks whether the paper's case numbers can be linked to the recordings (Patient_<n>_<state>.edf) by comparing the
diagnosis for the same number. Run: ../.venv/bin/python cohort_check.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.o4 import common  # noqa: E402

t = pd.read_csv(HERE / "tables" / "nekrasova2020_table1.csv")
files = {int(re.search(r"(\d+)", f.name).group(1)): f.name.rsplit("_", 1)[-1][:-4] for f in common.doc_edfs()}
paper = dict(zip(t.case, t.state, strict=True))
agree = sum(paper[i] == s for i, s in files.items() if i in paper)
both = sum(i in paper for i in files)
print(f"published cohort: n={len(t)}, female={int((t.sex == 'f').sum())}, age {t.age.min()}-{t.age.max()} "
      f"(mean {t.age.mean():.1f}), aetiology {t.aetiology.value_counts().to_dict()}, "
      f"months since injury median {t.months_since_injury.median()} ({t.months_since_injury.min()}-"
      f"{t.months_since_injury.max()})")
print(f"diagnosis agrees for {agree} of {both} numbers present in both -> case numbers cannot be linked to files")
