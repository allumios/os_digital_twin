import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from nested_sets import (alpha, frequencies, invert, peel, shape_misfit,
                         shape_ratios, stiffness_set)
from run_nested_sets import split_p

M = np.full(3, 5.36)
K = np.array([52e3, 57e3, 67e3])


def test_alpha_solves_eq_7():
    from math import comb
    n, j, b = 30, 6, 0.01
    a = alpha(n, j, b)
    left = b / (n + 1) * sum(comb(m, j) * a**(m - j) for m in range(j, n + 1))
    assert np.isclose(left, comb(n, j) * a**(n - j), rtol=1e-6)


def test_alpha_limits():
    assert alpha(5, 5) == 0
    assert alpha(200, 6) > alpha(50, 6) > alpha(14, 6) > alpha(14, 9)


def test_peel_is_nested_and_uses_every_point():
    y = np.random.default_rng(0).standard_normal((60, 3))
    lv = peel(y)
    assert sum(v['support'] for v in lv) == 60
    for a, b in zip(lv, lv[1:]):
        assert (a['lo'] <= b['lo']).all() and (a['hi'] >= b['hi']).all()
        assert a['alpha'] >= b['alpha']


def test_invert_returns_the_stiffness_and_the_second_root():
    f = frequencies(K, M)
    assert np.allclose(invert(f, M)[0], K, rtol=1e-6)
    k2 = invert(f, M, start=(155e3, 32e3, 41e3))[0]
    assert k2[0] > 2 * K[0] and np.allclose(frequencies(k2, M), f)


def test_true_stiffness_is_in_the_set():
    f = frequencies(K, M)
    lo, hi, _ = stiffness_set({'lo': f[0] * 0.999, 'hi': f[0] * 1.001}, M)
    assert (lo < K).all() and (K < hi).all()


def test_shape_check_accepts_right_and_rejects_wrong_model():
    s = shape_ratios(K, M)
    assert shape_misfit([K], s - 0.01, s + 0.01, M)[0] == 0
    k2 = invert(frequencies(K, M), M, start=(155e3, 32e3, 41e3))
    assert shape_misfit(k2, s - 0.01, s + 0.01, M)[0] > 0.1


def test_split_p():
    assert np.isclose(split_p(np.arange(5.), np.arange(4.) + 9), 2 / 126)
    assert split_p(np.arange(5.), np.arange(4.)) is None
