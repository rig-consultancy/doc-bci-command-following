"""Tests for the exact block-wise permutation test (O4.B2)."""

from itertools import combinations

import numpy as np
import pytest

from src.o4 import mi
from src.o4.stepB2_robust_null import exact_block_p


def test_exact_p_matches_brute_force():
    rng = np.random.default_rng(0)
    block = np.repeat(np.arange(8), 5)
    blab = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=bool)
    y = blab[block]
    score = rng.normal(size=40) + 0.8 * y
    obs, p, n = exact_block_p(score, y, block)
    assert n == 70  # C(8, 4)
    ranks = np.argsort(np.argsort(score)) + 1.0
    null = [mi.auc_from_ranks(ranks, np.isin(block, c)) for c in combinations(range(8), 4)]
    assert obs == pytest.approx(mi.auc_from_ranks(ranks, y))
    assert p == pytest.approx(np.mean(np.array(null) >= obs - 1e-12))


def test_exact_p_lower_bound_and_unequal_blocks():
    block = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 3])  # unequal block sizes after rejection
    y = np.isin(block, [0, 2])
    score = np.where(y, 10.0, 0.0) + np.arange(10) * 1e-3
    obs, p, n = exact_block_p(score, y, block)
    assert obs == pytest.approx(1.0) and n == 6 and p == pytest.approx(1 / 6)


def test_mixed_block_rejected():
    with pytest.raises(ValueError):
        exact_block_p(np.arange(4.0), np.array([True, False, True, True]), np.array([0, 0, 1, 1]))
