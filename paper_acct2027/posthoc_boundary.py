"""Internal review 3, point 3: train/test boundary in the DoC null design (no EEG needed).

Recomputes the O4.06 segment onsets (same seeds) and reports, per evaluable recording, the gap between the end of the
last training segment and the start of the first test segment. Epochs are 0.5-2.5 s inside 4-s segments; the 251-tap
filter applied forward and backward reaches 1 s, so epochs of adjacent segments share at most the resampling filter's
reach (about 0.08 s per side; measured by posthoc_filter_support.py). Run: OMP_NUM_THREADS=1 ../.venv/bin/python posthoc_boundary.py -> tables/train_test_boundary.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.o4 import common  # noqa: E402
from src.o4.step01_verify_inputs import edf_patient_id  # noqa: E402
from src.o4.step06_false_alarms import DOC_FS_WINDOWS, N_TRIALS, PRIMARY, SEG_S, clean_windows, pseudo_trials  # noqa: E402

s = common.PROTOCOL["settings"]
win = pd.read_parquet(common.upstream("objective2") / "outputs/o2_03_doc_windows.parquet")
ev = set(pd.read_csv(common.OUT / "o4_06_doc_null.csv").query("evaluable == True").patient)
rows = []
for f in common.doc_edfs():
    pid = edf_patient_id(f.name)
    if pid not in ev:
        continue
    w = clean_windows(win, pid, PRIMARY)
    rng = np.random.default_rng(s["seed"] + 500_000 + int(pid[1:]))
    on, _ = pseudo_trials(w.start.to_numpy() / DOC_FS_WINDOWS, rng, N_TRIALS)
    half = N_TRIALS // 2
    rows.append(dict(patient=pid, gap_s=round(float(on[half] - (on[half - 1] + SEG_S)), 3)))
d = pd.DataFrame(rows).sort_values("patient")
d.to_csv(HERE / "tables" / "train_test_boundary.csv", index=False)
print(len(d), "recordings; adjacent at the boundary:", int((d.gap_s < 1e-6).sum()), "; median gap", d.gap_s.median())
