"""Helpers of O4.04 (synthetic data only)."""

import numpy as np
from scipy.stats import binomtest

from src.o4 import step04_monitoring as s04


def test_wilson_known_values():
    ref = binomtest(2, 38).proportion_ci(method="wilson")
    assert np.allclose(s04.wilson(2, 38), (ref.low, ref.high))
    assert s04.wilson(0, 10)[0] == 0.0


def test_lopo_mdc_excludes_own_patient():
    rng = np.random.default_rng(1)
    t = rng.normal(5, 1, 20)
    y = np.c_[t, t + rng.normal(0, 0.2, 20)]
    y_out = y.copy()
    y_out[0, 1] += 50  # an extreme patient 0 must not change its own threshold
    assert np.isclose(s04.lopo_mdc(y)[0], s04.lopo_mdc(y_out)[0])
    assert not np.isclose(s04.lopo_mdc(y)[1], s04.lopo_mdc(y_out)[1])


def test_detected_rule():
    first, second, mdc = np.array([1.0, 1.0]), np.array([1.0, 1.1]), np.array([0.5, 0.5])
    assert s04.detected(first, second, 0.6, mdc).tolist() == [True, True]
    assert s04.detected(first, second, 0.0, mdc).tolist() == [False, False]


def test_detection_table_skips_infeasible_decreases():
    y = np.c_[np.full(5, 0.01), np.full(5, 0.01)]
    tab = s04.detection_table(y, np.full(5, 0.001), unit=0.02, seed=0)
    assert (tab[tab.direction == "decrease"].n_feasible == 0).all()
    assert (tab[tab.direction == "increase"].proportion == 1).all()
