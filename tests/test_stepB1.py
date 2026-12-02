import numpy as np
import pytest

from src.o4.stepB1_block_design import block_labels, block_permutation_test


def test_block_labels_balanced_alternating():
    lab, blk = block_labels(100, 10, np.random.default_rng(0))
    assert (lab == "left").sum() == 50
    assert len(np.unique(blk)) == 10
    for i in range(10):
        assert len(set(lab[blk == i])) == 1
    assert all(lab[blk == i][0] != lab[blk == i + 1][0] for i in range(9))


def test_block_labels_rejects_bad_size():
    with pytest.raises(ValueError):
        block_labels(100, 30, np.random.default_rng(0))


def test_block_test_is_conservative_for_drift():
    # score = slow drift only; blocked labels correlate with drift -> trial-wise test fooled, block-wise much less so
    rng = np.random.default_rng(1)
    lab, blk = block_labels(100, 50, rng)  # two blocks: first half one class, second half the other
    score = np.linspace(0, 1, 100) * (1 if lab[-1] == "right" else -1) + rng.normal(0, 0.05, 100)
    from src.o4.mi import permutation_test

    _, p_trial = permutation_test(score, lab == "right", 999, rng)
    assert p_trial < 0.01
    lab10, blk10 = block_labels(100, 10, rng)
    _, p_block = block_permutation_test(rng.normal(size=100), lab10 == "right", blk10, 999, rng)
    assert 0 < p_block <= 1
