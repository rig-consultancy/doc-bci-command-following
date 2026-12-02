"""ICC, SEM and MDC helpers of O4.03 (published example and synthetic data)."""

import numpy as np

from src.o4 import step03_reliability as s03

# Shrout & Fleiss (1979), Table 2: 6 targets x 4 judges; ICC(2,1) = 0.29, ICC(3,1) = 0.71
SF = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]])


def test_icc_matches_shrout_fleiss_example():
    icc21, icc31 = s03.icc(SF)
    assert round(icc21, 2) == 0.29 and round(icc31, 2) == 0.71


def test_perfect_agreement_gives_icc_one_and_zero_mdc():
    x = np.linspace(1, 5, 10)
    st = s03.error_stats(np.c_[x, x])
    assert np.isclose(st["icc21"], 1) and np.isclose(st["mdc95"], 0, atol=1e-6) and st["ba_bias"] == 0


def test_systematic_shift_lowers_icc21_but_not_icc31():
    x = np.linspace(1, 5, 20)
    icc21, icc31 = s03.icc(np.c_[x, x + 1.0])
    assert np.isclose(icc31, 1) and icc21 < 0.9


def test_mdc_formula():
    rng = np.random.default_rng(0)
    t = rng.normal(0, 1, 200)
    y = np.c_[t + rng.normal(0, 0.3, 200), t + rng.normal(0, 0.3, 200)]
    st = s03.error_stats(y)
    assert np.isclose(st["mdc95"], 1.959963984540054 * np.sqrt(2) * st["sd_pooled"] * np.sqrt(1 - st["icc21"]))


def test_bootstrap_is_seeded():
    y = np.c_[np.arange(1, 11.0), np.arange(1, 11.0) + np.r_[0.1, -0.1].repeat(5)]
    a, b = s03.bootstrap(y, 20, 1), s03.bootstrap(y, 20, 1)
    assert a.equals(b)
