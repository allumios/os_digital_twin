"""Prediction of the floor response against direct time integration of the same frame."""
import os
import sys
import numpy as np
from scipy.signal import lti, lsim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MASSES
from forward_model import solve_eigen
from run_response import FS, compare, response

K = np.array([59e3, 65e3, 70e3])
Z = 0.01


def table(seconds=8.0):
    t = np.arange(int(seconds * FS)) / FS
    return t, np.sin(2 * np.pi * 2.5 * t) * np.sin(2 * np.pi * 0.25 * t)**2


def test_slow_motion_moves_the_frame_rigidly():
    t = np.arange(int(40 * FS)) / FS
    a = np.sin(2 * np.pi * 0.1 * t) * np.sin(np.pi * t / 40)**2
    assert np.allclose(response(K, Z, a), a[:, None], atol=2e-3)


def test_against_time_integration():
    """M u'' + C u' + K u = -M 1 a, solved in time, absolute acceleration u'' + a."""
    k1, k2, k3 = K
    Km = np.array([[k1 + k2, -k2, 0], [-k2, k2 + k3, -k3], [0, -k3, k3]])
    f, phi = solve_eigen(K, MASSES)
    phi = phi / np.sqrt(MASSES @ phi**2)
    Mm = np.diag(MASSES)
    C = Mm @ phi @ np.diag(2 * Z * 2 * np.pi * f) @ phi.T @ Mm
    Mi = np.linalg.inv(Mm)
    A = np.block([[np.zeros((3, 3)), np.eye(3)], [-Mi @ Km, -Mi @ C]])
    system = lti(A, np.r_[np.zeros(3), -np.ones(3)][:, None], np.c_[-Mi @ Km, -Mi @ C], np.zeros((3, 1)))
    t, a = table()
    fine = np.linspace(0, t[-1], 16 * (len(t) - 1) + 1)
    y = lsim(system, np.interp(fine, t, a), fine)[1][::16]
    c = compare(response(K, Z, a), y)
    assert (c['error'] < 1e-3).all()


def test_wrong_stiffness_is_seen():
    t, a = table()
    c = compare(response(K * 0.9, Z, a), response(K, Z, a))
    assert (c['error'] > 0.0).all() and not np.allclose(c['rms'], 1, atol=1e-3)
