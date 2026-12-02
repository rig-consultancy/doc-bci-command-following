"""Module 2 motor-imagery building blocks: preprocessing, CSP + shrinkage LDA, band-power + LR, permutation test.

Everything that learns (CSP filters, LDA, scaler, LR) is fitted on the training trials of one person only.
Preprocessing is label-blind (filtering, epoching, detrending, amplitude rejection).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import eigh
from scipy.signal import detrend, filtfilt, firwin, resample_poly, welch
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FS = 250  # Hz after resampling (protocol module2.preprocessing)
BAND = (8.0, 30.0)
NUMTAPS = 251  # 1-s FIR at 250 Hz, Hamming window, applied forward-backward (zero phase); clarification K7
EPOCH = (0.5, 2.5)  # s after the cue
REJECT_UV = 150.0  # peak-to-peak, any channel of the montage in use


def bandpass(x: np.ndarray, fs: float = FS, band=BAND, numtaps: int = NUMTAPS) -> np.ndarray:
    """Zero-phase FIR band-pass along the first axis (time)."""
    b = firwin(numtaps, band, pass_zero=False, fs=fs)
    return filtfilt(b, [1.0], x, axis=0)


def preprocess_continuous(x: np.ndarray, fs_in: int) -> np.ndarray:
    """Continuous (time x channel) microvolt data -> resampled to 250 Hz and band-passed 8-30 Hz.

    OpenBMI (1000 Hz) is decimated by 4; DoC EEG (128 Hz) is up-sampled by 125/64 (same pipeline for both).
    """
    g = math.gcd(FS, int(fs_in))
    return bandpass(resample_poly(x, FS // g, int(fs_in) // g, axis=0))


def epochs(x: np.ndarray, onsets_s: np.ndarray, epoch=EPOCH, fs: int = FS) -> np.ndarray:
    """Cut trials (trial x channel x time) from continuous time x channel data; linear detrend per trial."""
    a, n = int(round(epoch[0] * fs)), int(round((epoch[1] - epoch[0]) * fs))
    starts = np.round(np.asarray(onsets_s) * fs).astype(int) + a
    if starts.min() < 0 or starts.max() + n > len(x):
        raise ValueError("an epoch extends beyond the recording")
    ep = np.stack([x[s : s + n].T for s in starts])
    return detrend(ep, axis=-1, type="linear")


def keep_mask(ep: np.ndarray, threshold: float = REJECT_UV) -> np.ndarray:
    """Label-blind amplitude rule: keep a trial unless any channel exceeds `threshold` peak-to-peak."""
    return np.ptp(ep, axis=-1).max(axis=-1) <= threshold


class CSP(BaseEstimator, TransformerMixin):
    """Common spatial patterns -> log-variance features.

    Two channels give two filters in total; otherwise `n_per_class` filters are taken from each end of the spectrum.
    """

    def __init__(self, n_per_class: int = 3):
        self.n_per_class = n_per_class

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("CSP needs exactly two classes")
        covs = []
        for c in self.classes_:
            xc = X[y == c]
            cs = [t @ t.T / np.trace(t @ t.T) for t in xc]
            covs.append(np.mean(cs, axis=0))
        vals, vecs = eigh(covs[0], covs[0] + covs[1])
        n_ch = X.shape[1]
        k = 1 if n_ch == 2 else min(self.n_per_class, n_ch // 2)
        idx = np.r_[np.arange(k), np.arange(n_ch - k, n_ch)]
        self.filters_ = vecs[:, idx].T
        self.eigenvalues_ = vals[idx]
        return self

    def transform(self, X):
        z = np.einsum("fc,nct->nft", self.filters_, X)
        return np.log(z.var(axis=-1))


class BandPower(BaseEstimator, TransformerMixin):
    """Log band power per channel in mu (8-13 Hz) and beta (13-30 Hz) (secondary detector)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        f, p = welch(X, fs=FS, nperseg=min(FS, X.shape[-1]), axis=-1)
        mu = p[..., (f >= 8) & (f < 13)].mean(-1)
        beta = p[..., (f >= 13) & (f <= 30)].mean(-1)
        return np.log(np.concatenate([mu, beta], axis=1))


def make_detector(name: str = "csp_lda"):
    if name == "csp_lda":
        return make_pipeline(CSP(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    if name == "bandpower_lr":
        return make_pipeline(BandPower(), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    raise ValueError(name)


def scores(model, X) -> np.ndarray:
    return model.decision_function(X)


def auc_from_ranks(ranks: np.ndarray, pos: np.ndarray) -> float:
    n1 = int(pos.sum())
    n0 = len(pos) - n1
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def permutation_test(score: np.ndarray, y_pos: np.ndarray, n_perm: int, rng: np.random.Generator) -> tuple[float, float]:
    """One-sided test of AUC > 0.5 with the detector fixed; test labels permuted. p = (1 + #perm >= obs) / (n + 1)."""
    ranks = rankdata(score)
    pos = np.asarray(y_pos, dtype=bool)
    obs = auc_from_ranks(ranks, pos)
    null = np.array([auc_from_ranks(ranks, rng.permutation(pos)) for _ in range(n_perm)])
    return float(obs), float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def evaluate(Xtr, ytr, Xte, yte, detector: str, n_perm: int, rng: np.random.Generator, positive="right") -> dict:
    """Fit on the training phase, score the test phase, permutation-test the test AUC."""
    model = make_detector(detector).fit(Xtr, ytr)
    pos_col = list(model.classes_).index(positive)
    s = scores(model, Xte) * (1 if pos_col == 1 else -1)
    auc, p = permutation_test(s, np.asarray(yte) == positive, n_perm, rng)
    acc = float(np.mean(model.predict(Xte) == np.asarray(yte)))
    return dict(accuracy=acc, auc=auc, p=p)
