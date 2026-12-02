"""Helpers of O4.02 (synthetic data only)."""

import numpy as np
import pandas as pd

from src.o4 import step02_index_position as s02


def test_midrank_percentile_is_label_free_and_handles_ties():
    p = s02.midrank_percentile(np.array([3.0, 1.0, 2.0, 2.0]))
    assert np.allclose(p, [87.5, 12.5, 50.0, 50.0])


def test_no_separation_flags_ranges_containing_threshold():
    lo, hi = pd.Series([0.1, 0.55, 0.0, 0.2]), pd.Series([0.9, 0.9, 0.49, 0.5])
    assert s02.no_separation(lo, hi).tolist() == [True, False, False, True]


def test_group_summary_counts():
    v = pd.Series([1.0, 2.0, 3.0, 4.0])
    g = pd.Series(["MCS", "MCS", "VS_UWS", "VS_UWS"])
    out = s02.group_summary(v, g).set_index("group")
    assert out.loc["all", "n"] == 4 and out.loc["MCS", "median"] == 1.5
