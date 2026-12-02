"""Module-2 building blocks on synthetic EEG (no real data)."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.o4 import mi


def synthetic(n=80, n_ch=2, t=500, effect=1.0, seed=0):
    """Two classes; class 'right' has more 10-Hz power on channel 0, 'left' on channel 1."""
    rng = np.random.default_rng(seed)
    y = np.array(["left", "right"] * (n // 2))
    tt = np.arange(t) / mi.FS
    X = rng.normal(0, 1, (n, n_ch, t))
    for i, lab in enumerate(y):
        ch = 0 if lab == "right" else 1
        X[i, ch] += effect * np.sin(2 * np.pi * 10 * tt + rng.uniform(0, 6.28))
    return X, y


def test_auc_from_ranks_matches_sklearn():
    rng = np.random.default_rng(3)
    s, y = rng.normal(size=50), rng.integers(0, 2, 50).astype(bool)
    from scipy.stats import rankdata

    assert np.isclose(mi.auc_from_ranks(rankdata(s), y), roc_auc_score(y, s))


@pytest.mark.parametrize("det", ["csp_lda", "bandpower_lr"])
def test_detector_finds_a_real_effect(det):
    Xtr, ytr = synthetic(seed=1)
    Xte, yte = synthetic(seed=2)
    r = mi.evaluate(Xtr, ytr, Xte, yte, det, 200, np.random.default_rng(0))
    assert r["auc"] > 0.9 and r["p"] < 0.05


def test_random_labels_give_chance_and_about_5pct_positives():
    """Leakage guard: no effect -> AUC about 0.5 and about 5 % 'detected' (protocol settings.leakage_guards)."""
    rng = np.random.default_rng(11)
    aucs, pos = [], 0
    for k in range(100):
        Xtr, ytr = synthetic(effect=0.0, seed=100 + k)
        Xte, yte = synthetic(effect=0.0, seed=500 + k)
        r = mi.evaluate(Xtr, ytr, Xte, yte, "csp_lda", 200, rng)
        aucs.append(r["auc"])
        pos += r["p"] < 0.05
    assert abs(np.mean(aucs) - 0.5) < 0.03
    assert pos <= 12  # binomial(100, 0.05): P(X > 12) < 0.001


def test_csp_two_channels_gives_two_features():
    X, y = synthetic()
    assert mi.CSP().fit(X, y).transform(X).shape == (80, 2)
    X6, y6 = synthetic(n_ch=6)
    assert mi.CSP(3).fit(X6, y6).transform(X6).shape == (80, 6)


def test_epochs_and_rejection():
    x = np.zeros((10 * mi.FS, 2))
    x[3 * mi.FS + 200, 0] = 500.0  # spike inside the second epoch
    ep = mi.epochs(x, np.array([0.0, 2.6]))
    assert ep.shape == (2, 2, 500)
    assert mi.keep_mask(ep).tolist() == [True, False]
    with pytest.raises(ValueError):
        mi.epochs(x, np.array([9.0]))


def test_bandpass_keeps_alpha_removes_slow_drift():
    t = np.arange(20 * mi.FS) / mi.FS
    x = (np.sin(2 * np.pi * 10 * t) + 5 * np.sin(2 * np.pi * 1 * t))[:, None]
    y = mi.bandpass(x)[mi.FS : -mi.FS, 0]
    assert 0.9 < y.std() * np.sqrt(2) < 1.1


def test_pseudo_trials_are_non_overlapping_balanced_and_seeded():
    from src.o4 import step06_false_alarms as s06

    starts = np.arange(0, 3000, 30.0)  # 100 windows of 30 s
    on, lab = s06.pseudo_trials(starts, np.random.default_rng(5))
    assert len(on) == 200 and np.all(np.diff(on) >= 4.0)
    assert (lab[:100] == "left").sum() == 50 and (lab[100:] == "left").sum() == 50
    on2, lab2 = s06.pseudo_trials(starts, np.random.default_rng(5))
    assert np.array_equal(on, on2) and np.array_equal(lab, lab2)


def test_clean_windows_require_both_channels():
    import pandas as pd

    from src.o4 import step06_false_alarms as s06

    w = pd.DataFrame(dict(patient="P01", derivation=["C3", "C3", "C4", "C4"], unit=[1, 2, 1, 3],
                          start=[0, 3840, 0, 7680], clip_excluded=False))  # fmt: skip
    assert s06.clean_windows(w, "P01", ["C3", "C4"]).unit.tolist() == [1]
