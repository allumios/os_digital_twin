"""Checks of the storey balance against frames with an exact answer. Run: python -m pytest tests"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import coverage_study as cs
import storey_balance as sb
from decay_modes import FS, fit_decay

K = np.array([57e3, 63e3, 66e3])
BASE = (1.2e-6, -1.5e-7, -1.2e-7)
CAL = {'eps': np.full(3, 0.02), 'sd': np.full((3, 3), 0.002), 'dof': np.array([4.0, 6.0, 4.0])}


def shear_frame(k=K, m=sb.M_MID, base=BASE, tests=3, gain=sb.GAIN):
    """Exact modes of a shear frame on a compliant table, as the sensors would show them."""
    out = []
    for n, c in enumerate(base):
        k1 = 1 / (1 / k[0] + c)
        A = np.array([[k1 + k[1], -k[1], 0], [-k[1], k[1] + k[2], -k[2]], [0, -k[2], k[2]]])
        lam, y = np.linalg.eigh(A / np.sqrt(np.outer(m, m)))
        v = y[:, n] / np.sqrt(m)
        phi = np.r_[c * lam[n] * (m * v).sum(), v] * gain
        out.append([('', np.sqrt(lam[n]) / (2 * np.pi), phi / phi[sb.REF[n]])] * tests)
    return out


def test_two_equal_storeys_by_hand():
    # golden-ratio frame: w^2 = k/m (3 - sqrt 5)/2, shape 1 : 1.618; the third storey carries its floor rigidly
    k, m = np.array([5e4, 5e4, 1e12]), np.array([6.0, 3.0, 3.0])
    f = sb.frequencies(k, m)[0]
    assert f == pytest.approx(np.sqrt(5e4 / 6 * (3 - np.sqrt(5)) / 2) / (2 * np.pi), rel=1e-6)


def test_every_mode_returns_the_same_stiffness():
    for a in sb.apparent_stiffness(shear_frame()):
        assert a.mean(0) == pytest.approx(K, rel=1e-9)
    k, eps = sb.model_tolerance(shear_frame())
    assert k == pytest.approx(K, rel=1e-5)
    assert eps == pytest.approx(np.zeros(3), abs=1e-6)


def test_ignoring_the_table_shifts_k1_only():
    modes = shear_frame()
    k = sb.apparent_stiffness([[(s, f, np.r_[0.0, p[1:]]) for s, f, p in t] for t in modes])[0].mean(0)
    assert k[0] < 0.95 * K[0]
    assert k[1:] == pytest.approx(K[1:], rel=1e-9)


def test_set_holds_the_truth_at_every_corner_of_the_mass_budget():
    for s in np.array(np.meshgrid(*[sb.SENSOR] * 3)).reshape(3, -1).T:
        for c in sb.CLAMPS:
            modes = shear_frame(m=sb.PLATE + sb.COLUMNS + c + s, gain=sb.GAIN * np.array([1, 1.005, 0.995, 1.005]))
            lo, hi = sb.stiffness_set(modes, CAL)
            assert (lo <= K).all() and (K <= hi).all()


def test_sets_are_nested():
    modes = shear_frame()
    sets = [sb.stiffness_set(modes, CAL, a) for a in (1.0, 0.3, 0.05, 0.01)]
    for (lo, hi), (lo2, hi2) in zip(sets, sets[1:]):
        assert (lo2 <= lo).all() and (hi <= hi2).all()


def test_set_bounds_every_gain_in_the_box():
    # the gain error is linearised inside the set; exact gains must not leave it by more than 0.1 %
    data = sb.load_modes()
    cal = sb.calibrate([data[s] for s in sb.CALIBRATION])
    lo, hi = sb.stiffness_set(data['Jan1'], cal)
    rng = np.random.default_rng(0)
    for g in rng.uniform(-1, 1, (40, 3)) * sb.GAIN_TOL:
        modes = [[(s, f, p / np.r_[1, 1 + g]) for s, f, p in t] for t in data['Jan1']]
        a, b = sb.stiffness_set(modes, cal, gain_tol=0)
        assert (a >= 0.999 * lo).all() and (b <= 1.001 * hi).all()


def test_empty_set_when_no_stiffness_fits():
    modes = shear_frame()
    s, f, p = modes[0][0]
    modes[0] = [(s, 1.3 * f, p)] * 3
    lo, hi = sb.stiffness_set(modes, CAL)
    assert (lo > hi).all()


def test_frequency_range_holds_the_exact_frequencies():
    lo, hi = sb.frequency_range(shear_frame(), CAL)
    f = sb.frequencies(K, sb.M_MID, BASE)
    assert ((lo < f) & (f < hi)).all()


def test_simulated_frame_without_extras_is_a_shear_frame():
    # rigid joints: the static storey stiffness is the one put in
    x = cs.frame_flexibility(K, 1e9) @ sb.M_MID
    assert sb._above(sb.M_MID) / np.diff(np.r_[0, x]) == pytest.approx(K, rel=1e-6)


def test_decay_fit_recovers_frequency_damping_and_shape():
    t = np.arange(int(2 * FS)) / FS
    f, z = np.array([7.13, 20.93, 30.37]), np.array([0.024, 0.009, 0.0046])
    shape = np.array([[0.03, 0.44, 0.81, 1.0], [-0.016, 1.0, 0.47, -0.87], [0.003, -0.75, 1.0, -0.45]])
    w = 2 * np.pi * f
    x = sum(a * np.outer(np.exp(-zz * ww * t) * np.cos(ww * np.sqrt(1 - zz ** 2) * t + 0.4), s)
            for a, zz, ww, s in zip((0.5, 0.35, 0.2), z, w, shape))
    x += np.random.default_rng(0).normal(0, 2e-3, x.shape)
    fr, ze, amp = fit_decay(x)
    assert fr == pytest.approx(f, rel=2e-4)
    assert ze == pytest.approx(z, rel=0.02)
    for n in range(3):
        assert (amp[n] / amp[n][sb.REF[n]]).real == pytest.approx(shape[n], abs=2e-3)
