"""Internal review 5: effective temporal support of the preprocessing (resampling + zero-phase FIR) and the
worst-case signal shared by the two epochs at the DoC train-test boundary. No EEG needed (impulse / white noise).

The preprocessing is linear, so the influence of one raw sample on the output is its impulse response:
- band-pass: 251-tap FIR at 250 Hz applied forward and backward -> +-1.0 s;
- resample_poly 128 -> 250 Hz (up 125, down 64) adds the reach of its anti-aliasing filter (10 x max(up, down) taps on
  each side at 16 kHz = 0.078 s).
Worst case at the boundary: the last training epoch (0.5-2.5 s of its segment) and the first test epoch of the next,
adjacent segment are 2.0 s apart. We measure the share of the test epoch's variance that comes from raw EEG the
training epoch also depends on (white-noise input).

Run: ../.venv/bin/python posthoc_filter_support.py -> tables/filter_support.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.o4 import mi  # noqa: E402

FS = 250
UP, DOWN = 125, 64  # 128 -> 250 Hz


def reach(fs_in: int, tol: float) -> float:
    """Largest |time offset| (s) at which a raw unit impulse changes the output by more than tol x peak."""
    n = fs_in * 60
    k = n // 2
    x = np.zeros((n, 1))
    x[k, 0] = 1.0
    y = mi.preprocess_continuous(x, fs_in)[:, 0]
    idx = np.where(np.abs(y) > tol * np.abs(y).max())[0]
    return max(k / fs_in - idx[0] / FS, idx[-1] / FS - k / fs_in)


def shared_share(fs_in: int = 128, seed: int = 0) -> tuple[float, float]:
    """Variance share of the first test epoch [4.5, 6.5] s that comes from raw EEG the last training epoch
    [0.5, 2.5] s can also depend on (raw before 2.5 s + theoretical reach)."""
    theo = 1.0 + 10 * max(UP, DOWN) / (fs_in * UP)
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((fs_in * 20, 1))
    full = mi.preprocess_continuous(raw, fs_in)[int(4.5 * FS):int(6.5 * FS), 0]
    shared = raw.copy()
    shared[int((2.5 + theo) * fs_in):, 0] = 0
    part = mi.preprocess_continuous(shared, fs_in)[int(4.5 * FS):int(6.5 * FS), 0]
    return theo, float(np.var(part) / np.var(full))


def main() -> pd.DataFrame:
    theo, share = shared_share()
    rows = [dict(item="reach DoC 128 Hz, tol 1e-6 (s)", value=reach(128, 1e-6)),
            dict(item="reach DoC 128 Hz, tol 1e-12 (s)", value=reach(128, 1e-12)),
            dict(item="reach OpenBMI 1000 Hz, tol 1e-12 (s)", value=reach(1000, 1e-12)),
            dict(item="theoretical reach DoC (s)", value=theo),
            dict(item="max shared raw EEG between boundary epochs 2.0 s apart (s)", value=2 * theo - 2.0),
            dict(item="variance share of test epoch from shared raw EEG", value=share)]
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "tables" / "filter_support.csv", index=False)
    print(d.to_string(index=False))
    return d


if __name__ == "__main__":
    main()
