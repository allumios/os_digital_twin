"""Eigenvalue solver, choice of the solution and TMCMC against an exact posterior."""
import os
import sys
import numpy as np
import pytest
from scipy.stats import t as student_t

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bayesian_updating import log_lik, shapes_agree, tmcmc
from config import K_HI, K_LO, MAC_MIN, MASSES, TMCMC_BETA, TMCMC_STEPS
from forward_model import solve_eigen, solve_eigen_batch

M = np.array(MASSES)
K_A = np.array([51.5e3, 55.7e3, 67.9e3])
F_A, PHI_A = solve_eigen(K_A, M)
PHI_A = PHI_A.T                                     # one shape per row
U = np.array([0.003, 0.013, 0.013])
DOF = np.array([3, 3, 3])


def jacobian(k):
    """df/dk from the mode shapes, shape (N, mode, storey)"""
    f, phi = solve_eigen_batch(k, M)                # modal masses are 1
    drift = np.diff(phi, axis=1, prepend=0.0)
    return f, np.swapaxes(drift**2, 1, 2) / (8 * np.pi**2 * f[:, :, None])


def solve_for_k(f, k):
    """Newton iteration from k to the stiffnesses that give the frequencies f."""
    for _ in range(40):
        fk, J = jacobian(k)
        step = np.linalg.solve(J, (f - fk)[:, :, None])[:, :, 0]
        k = k + np.clip(step, -0.2 * k, 0.2 * k)
    return k


def second_solution():
    k = solve_for_k(F_A[None], np.array([[155e3, 31e3, 40e3]]))
    assert np.allclose(solve_eigen_batch(k, M)[0], F_A)
    return k


def test_batch_solver_matches_the_original():
    k = np.random.default_rng(0).uniform(2e4, 1.5e5, (50, 3))
    f, phi = solve_eigen_batch(k, M)
    for i in range(50):
        fi, phii = solve_eigen(k[i], M)
        assert np.allclose(f[i], fi)
        assert np.allclose(np.abs(phi[i] / np.abs(phi[i]).max(axis=0)), np.abs(phii))


def test_uniform_frame_has_the_known_solution():
    f, _ = solve_eigen_batch([[6e4, 6e4, 6e4]], [5.0] * 3)
    exact = 2 * np.sqrt(6e4 / 5) * np.sin((2 * np.arange(1, 4) - 1) * np.pi / 14) / (2 * np.pi)
    assert np.allclose(f[0], exact)


def test_shapes_leave_one_of_two_solutions():
    """Both solutions give the same frequencies, only the shapes tell them apart."""
    kb = second_solution()
    assert not np.allclose(kb[0], K_A, rtol=0.1)
    assert shapes_agree(K_A[None], M, PHI_A, MAC_MIN)[0]
    assert not shapes_agree(kb, M, PHI_A, MAC_MIN)[0]


def test_tmcmc_matches_the_exact_posterior(capsys):
    """
    Three frequencies and three stiffnesses: the posterior is known by a change of
    variables. Frequencies are drawn from the likelihood and weighted by |dk/df|.
    """
    rng = np.random.default_rng(1)
    f = F_A + U * student_t.rvs(DOF[0], size=(20000, 3), random_state=rng)
    k = solve_for_k(f, np.repeat(K_A[None], len(f), axis=0))
    w = 1 / np.abs(np.linalg.det(jacobian(k)[1]))
    w *= np.abs(solve_eigen_batch(k, M)[0] - f).max(axis=1) < 1e-6
    w *= shapes_agree(k, M, PHI_A, MAC_MIN)

    def exact_quantiles(x, q):
        i = np.argsort(x)
        c = np.cumsum(w[i])
        return np.interp(np.array(q) * c[-1], c, x[i])

    # upper bound raised to 200 kN/m: the second solution now lies inside the box
    runs = [tmcmc(lambda th: log_lik(th, M, F_A, U, DOF), [K_LO] * 3, [K_HI + 5e4] * 3,
                  ns=2000, beta=TMCMC_BETA, seed=s, steps=TMCMC_STEPS,
                  support=lambda th: shapes_agree(th, M, PHI_A, MAC_MIN))[0] for s in range(3)]
    q = [0.025, 0.5, 0.975]
    for i in range(3):
        lo, mid, hi = exact_quantiles(k[:, i], q)
        for run in runs:
            a, b, c = np.quantile(run[:, i], q)
            assert b == pytest.approx(mid, abs=0.1 * (hi - lo))
            assert (c - a) / (hi - lo) == pytest.approx(1, abs=0.25)
