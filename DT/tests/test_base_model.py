"""
Checks of the moving-base model. Run from the DT folder:  python -m pytest tests
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from base_model import (REF, fixed_base_frequency, solve_moving_base,
                        solve_with_table, stiffness_from_shape)
from base_updating import (MODELS, fit, joint_fit, pack, posterior,
                           summary)
from forward_model import solve_eigen

M = np.full(3, 5.36)
H = np.array([0.197, 0.3748, 0.5526])
K = np.array([58e3, 60.6e3, 60.1e3])
P = np.array([0.04, 0.02, -0.01])


def synthetic(k=(60e3, 60e3, 60e3), p=P, c_rock=0.0, seed=None):
    """Nine modal values of a known frame, with noise if a seed is given."""
    f, _, u = solve_moving_base(k, M, p, H, c_rock)
    d = {'y': pack(f, u.real), 'p': np.array(p), 'masses': M, 'heights': H,
         'sd': np.r_[0.001 * f, np.full(6, 0.004)], 'sd_p': np.full(3, 0.002),
         'sd_gain': 0.01}
    if seed is not None:
        rng = np.random.default_rng(seed)
        g = 1 + d['sd_gain'] * rng.standard_normal(3)
        u = u.real * g[:, None]
        d['y'] = (pack(f, u / u[REF, range(3)])
                  + d['sd'] * rng.standard_normal(9))
        d['p'] = p / g[list(REF)] + d['sd_p'] * rng.standard_normal(3)
    return d


def test_still_base_gives_the_original_model():
    f, zeta, u = solve_moving_base(K, M)
    f0, u0 = solve_eigen(K, M)
    assert np.allclose(f, f0, rtol=1e-10)
    assert np.allclose(zeta, 0)
    assert np.allclose(u.real, u0 / u0[REF, range(3)], atol=1e-10)


def test_uniform_frame_against_closed_form():
    # w_n = 2 sqrt(k/m) sin((2n - 1) pi / 14) for three equal storeys
    f, _, _ = solve_moving_base([5e4] * 3, M)
    n = np.arange(1, 4)
    exact = 2 * np.sqrt(5e4 / 5.36) * np.sin((2 * n - 1) * np.pi / 14)
    assert np.allclose(f, exact / (2 * np.pi), rtol=1e-10)


@pytest.mark.parametrize('m_table, k_table, c_table',
                         [(400, 5e6, 0), (150, 2e7, 0), (60, 3e5, 1.1e4)])
@pytest.mark.parametrize('c_rock', [0.0, 3e-6])
def test_measured_base_agrees_with_table_as_dof(m_table, k_table, c_table,
                                                c_rock):
    # take the base motion of the 4-DOF system, feed it to the 3-DOF one:
    # frequencies, damping and shapes must be the same
    f4, z4, v = solve_with_table(K, M, m_table, k_table, c_table, H, c_rock)
    share = np.abs(v[3]) * np.sqrt(m_table) / np.linalg.norm(v[:3], axis=0)
    frame = np.sort(np.argsort(share)[:3])
    ratio = [v[3, j] / v[r, j] for j, r in zip(frame, REF)]
    f, z, u = solve_moving_base(K, M, ratio, H, c_rock)
    assert np.allclose(f, f4[frame], rtol=1e-9)
    assert np.allclose(z, z4[frame], atol=1e-9)
    assert np.allclose(u, v[:3, frame] / v[REF, frame], atol=1e-8)


def test_one_storey_limit_gives_series_springs():
    # upper storeys rigid, table massless: storey, table and rocking springs
    # act in series,  1/k = 1/k1 + 1/k_table + c_rock * h^2
    k1, kt, c = 5e4, 4e5, 3e-6
    f, _, _ = solve_with_table([k1, 1e9, 1e9], M, 1e-3, kt, 0, H, c)
    flex = 1 / k1 + 1 / kt + c * np.mean(H)**2
    assert f[0] == pytest.approx(np.sqrt(1 / flex / M.sum()) / 2 / np.pi,
                                 rel=2e-3)


def test_lagging_base_adds_damping():
    _, z, _ = solve_moving_base(K, M, [0.04 - 0.03j, 0, 0])
    assert z[0] > 0.01 and abs(z[1]) < 1e-12


def test_hand_checks():
    f, _, u = solve_moving_base(K, M, P)
    f0, _, _ = solve_moving_base(K, M)
    for n in range(3):
        k = stiffness_from_shape(f[n], u[:, n], M, P[n])
        assert np.allclose(k, K, rtol=1e-8)
        assert fixed_base_frequency(f[n], P[n], u[:, n], M) == pytest.approx(
            f0[n], rel=2e-3)


def test_fixed_base_twin_shifts_k1_down_and_k3_up():
    # equal storeys on a moving base, read by the original three-frequency twin
    from scipy.optimize import fsolve
    f, _, _ = solve_moving_base([6e4] * 3, M, [0.038, 0, 0])
    k = fsolve(lambda q: solve_eigen(q * 1e3, M)[0] - f, [55, 57, 62]) * 1e3
    assert k[0] < 0.95 * 6e4 and k[2] > 1.04 * 6e4


def test_fit_recovers_known_stiffness():
    r = fit('table+rock', synthetic(c_rock=3e-6))
    assert np.allclose(r['theta'][:3], 6e4, rtol=1e-4)
    assert r['theta'][3] == pytest.approx(3e-6, rel=1e-2)
    assert fit('fixed', synthetic(c_rock=3e-6))['p'] < 1e-6


def test_chi_square_and_intervals_are_calibrated():
    # 200 noisy data sets: mean chi2 = dof, 95 % intervals cover about 95 %
    chi, hit = [], []
    for s in range(200):
        r = fit('table', synthetic(seed=s))
        sd = np.sqrt(np.diag(r['cov']))
        chi.append(r['chi2'])
        hit.append(np.abs(r['theta'] - 6e4) < 1.96 * sd)
    assert np.mean(chi) == pytest.approx(6, abs=0.8)
    assert 0.91 < np.mean(hit) < 0.98


def test_importance_sampling_against_the_linear_result():
    r = fit('table', synthetic(seed=1))
    post = posterior(r, synthetic(seed=1), n=4000)
    mean, sd, _ = summary(post)
    assert post['ess'] > 1500
    assert np.allclose(mean, r['theta'], rtol=2e-3)
    assert np.allclose(sd, np.sqrt(np.diag(r['cov'])), rtol=0.1)


def test_joint_fit_finds_a_shared_mass_ratio():
    # two states with different k1, same unequal floor masses
    m = M * [1, 1.05, 1.06]
    states = []
    for k1 in (6.0e4, 5.6e4):
        f, _, u = solve_moving_base([k1, 6e4, 6e4], m, P)
        states.append({**synthetic(), 'y': pack(f, u.real)})
    r = joint_fit('table+mass', states)
    assert np.allclose(r['extra'], [1.05, 1.06], atol=1e-3)
    assert np.allclose(r['k'][:, 0], [6.0e4, 5.6e4], rtol=1e-3)


def test_frequency_dependence_is_recovered():
    # each mode sees its own stiffness, k = k20 * (f / 20)^b
    f, u = np.zeros(3), np.zeros((3, 3))
    for n, fn in enumerate((7.1, 20.9, 30.4)):
        g, _, v = solve_moving_base(K * (fn / 20)**0.04, M, P)
        f[n], u[:, n] = g[n], v[:, n].real
    r = fit('table+freq', {**synthetic(), 'y': pack(f, u)})
    assert np.allclose(r['theta'][:3], K, rtol=1e-4)
    assert r['theta'][3] == pytest.approx(0.04, abs=1e-4)


def test_apparent_stiffness():
    from run_moving_base import apparent_stiffness
    for f in (4.0, 15.0, 28.0):
        assert np.allclose(apparent_stiffness(K, f), K, rtol=2e-3)
    # rotation of the base lowers force / drift most at low frequency
    low, high = (apparent_stiffness(K, f, c_rock=6e-6)[2] for f in (4.0, 28.0))
    assert low < 0.99 * K[2] and low < high


def test_both_data_files_agree():
    import os
    from run_moving_base import DATA, DATA_2, STATES, load, state_data
    here = os.path.join(os.path.dirname(__file__), '..')
    a, b = (load(os.path.join(here, d)) for d in (DATA, DATA_2))
    for state in STATES.values():
        x, y = state_data(a, *state), state_data(b, *state)
        assert np.allclose(x['f'], y['f'], rtol=1.5e-3)
        assert np.allclose(x['y'][3:], y['y'][3:], atol=0.01)


def test_all_model_classes_run():
    for name in MODELS:
        assert np.isfinite(fit(name, synthetic(seed=2))['chi2'])
