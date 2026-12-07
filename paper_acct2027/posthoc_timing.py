"""Internal review 4, points 3 and 4: timing of the DoC pseudo-trials (no EEG needed).

Recomputes the O4.06 / O4.B1 segment onsets (same seeds, so identical onsets) for every evaluable recording and reports:
- gaps between consecutive 4-s segments (onset-to-onset minus 4 s) within the training and the test phase;
- the time spanned by one block of b = 5, 10, 50 consecutive trials (first onset to last offset), as in O4.B1;
- where the segments lie in the night (first/last onset as a fraction of the recording, span in hours);
- the gap between the last training and the first test segment, and the number of recordings in which the two
  analysis epochs (0.5-2.5 s after segment onset) are closer than the filter reach (2 x 1.0 s for the 251-tap FIR
  applied forward and backward at 250 Hz).
Recording length = EDF header (number of data records x record duration); windows_end_h = end of the last 30-s
window of the recording in the O2 window table (the segments can only come from these windows).

Run: OMP_NUM_THREADS=1 ../.venv/bin/python posthoc_timing.py
  -> tables/pseudo_trial_timing.csv (per recording), tables/pseudo_trial_timing_summary.csv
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

BLOCKS = (5, 10, 50)
EPOCH = (0.5, 2.5)  # s after segment onset
FILTER_REACH_S = 1.0  # 251 taps at 250 Hz: +-125 samples = 0.5 s per pass; forward + backward -> +-1.0 s


def block_spans(onsets: np.ndarray, b: int) -> np.ndarray:
    """Seconds from the first onset to the last offset of each block of b consecutive trials, per phase."""
    half = len(onsets) // 2
    out = []
    for ph in (onsets[:half], onsets[half:]):
        for i in range(0, half, b):
            blk = ph[i:i + b]
            out.append(blk[-1] + SEG_S - blk[0])
    return np.array(out)


def main() -> pd.DataFrame:
    s = common.PROTOCOL["settings"]
    win = pd.read_parquet(common.upstream("objective2") / "outputs/o2_03_doc_windows.parquet")
    ev = set(pd.read_csv(common.OUT / "o4_06_doc_null.csv").query("evaluable == True").patient)
    rows = []
    for f in common.doc_edfs():
        pid = edf_patient_id(f.name)
        if pid not in ev:
            continue
        w = clean_windows(win, pid, PRIMARY)
        with open(f, "rb") as fh:
            h = fh.read(256)
        rec_s = int(h[236:244]) * float(h[244:252])
        win_end_s = win.loc[win.patient == pid, "stop"].max() / DOC_FS_WINDOWS
        rng = np.random.default_rng(s["seed"] + 500_000 + int(pid[1:]))
        on, _ = pseudo_trials(w.start.to_numpy() / DOC_FS_WINDOWS, rng, N_TRIALS)
        half = N_TRIALS // 2
        gaps = np.concatenate([np.diff(on[:half]), np.diff(on[half:])]) - SEG_S
        bt = on[half] - (on[half - 1] + SEG_S)
        epoch_sep = (on[half] + EPOCH[0]) - (on[half - 1] + EPOCH[1])  # between the two boundary epochs
        r = dict(patient=pid, recording_h=rec_s / 3600, windows_end_h=win_end_s / 3600,
                 first_frac=on[0] / rec_s, last_frac=(on[-1] + SEG_S) / rec_s,
                 span_h=(on[-1] + SEG_S - on[0]) / 3600, gap_median_s=np.median(gaps), gap_min_s=gaps.min(),
                 gap_max_s=gaps.max(), frac_gaps_zero=np.mean(gaps < 1e-6), boundary_gap_s=bt,
                 boundary_epoch_sep_s=epoch_sep, boundary_within_filter=epoch_sep < 2 * FILTER_REACH_S)
        for b in BLOCKS:
            sp = block_spans(on, b)
            r[f"block{b}_median_min"] = np.median(sp) / 60
        rows.append(r)
    d = pd.DataFrame(rows).sort_values("patient").round(4)
    d.to_csv(HERE / "tables" / "pseudo_trial_timing.csv", index=False)
    summ = d.drop(columns=["patient"]).astype(float).describe(percentiles=[0.5]).T[["min", "50%", "max"]]
    summ.round(4).to_csv(HERE / "tables" / "pseudo_trial_timing_summary.csv")
    print(summ.round(3).to_string())
    return d


if __name__ == "__main__":
    main()
