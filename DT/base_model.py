"""
Forward model with a moving base.

forward_model.py assumes that the columns are fixed to a point that does not
move. The table channel shows that this is not the case: the table follows the
frame during the free decay. Here the base may translate and rotate.

Notation (one mode, all quantities vary as exp(i*w*t)):
    u       total floor displacements, 3 values
    x0      base translation, p = x0 / u_ref  (measured with the table sensor)
    theta   base rotation = c_rock * M_base   (not measured, one unknown)
    h       floor heights above the base

Storey drift:      d_i = u_i - u_(i-1) - (h_i - h_(i-1)) * theta,  u_0 = x0
Frame on its base: u   = w^2 * F * M * u + 1 * x0
Flexibility:       F   = K^-1 + c_rock * h * h^T

The influence vectors 1 (translation) and h (rotation) are the ones in
Chopra (2012), Sections 9.4.1 and 9.4.3.
"""
import numpy as np
from scipy.linalg import eig

# floor used to normalise each mode (the one that moves most): 3, 1, 2
REF = (2, 0, 1)


def stiffness(k_vec):
    """Stiffness matrix of the shear frame on a fixed base (N/m)."""
    k1, k2, k3 = k_vec
    return np.array([[k1 + k2, -k2, 0.0],
                     [-k2, k2 + k3, -k3],
                     [0.0, -k3, k3]])


def solve_moving_base(k_vec, masses, base_ratio=(0, 0, 0), heights=None,
                      c_rock=0.0):
    """
    Modes of the frame when the base motion is known from measurement.

    base_ratio[n] = x0 / u_ref in mode n. It may be complex: the real part
    changes the frequency, the imaginary part exchanges energy with the table.
    A base that lags behind the floor (negative imaginary part) adds damping.

    Returns frequencies (Hz), damping ratios caused by the base motion alone,
    and mode shapes in columns with u_ref = 1.
    """
    F = np.linalg.inv(stiffness(k_vec))
    if c_rock:
        h = np.asarray(heights, float)
        F = F + c_rock * np.outer(h, h)
    FM = F @ np.diag(np.asarray(masses, float))
    freqs, zeta, shapes = np.zeros(3), np.zeros(3), np.zeros((3, 3), complex)
    for n, ref in enumerate(REF):
        # (I - 1 * p * e_ref^T) u = w^2 F M u
        A = np.eye(3, dtype=complex)
        A[:, ref] -= base_ratio[n]
        w2, u = eig(A, FM)
        j = np.argsort(w2.real)[n]
        w = np.sqrt(w2[j])
        freqs[n] = abs(w) / (2 * np.pi)
        zeta[n] = w.imag / abs(w)
        shapes[:, n] = u[:, j] / u[ref, j]
    return freqs, zeta, shapes


def frequencies_batch(k, masses, base_ratio):
    """
    Frequencies (Hz) of many stiffness vectors at once on the measured base motion,
    without rotation. k has the shape (N, 3). Same equation as solve_moving_base,
    written as M^-1 (K - k1 e1 p e_ref^T) u = w^2 u.
    """
    k = np.atleast_2d(np.asarray(k, float))
    m = np.asarray(masses, float)
    K = np.zeros((len(k), 3, 3), complex)
    K[:, 0, 0], K[:, 1, 1], K[:, 2, 2] = k[:, 0] + k[:, 1], k[:, 1] + k[:, 2], k[:, 2]
    K[:, 0, 1] = K[:, 1, 0] = -k[:, 1]
    K[:, 1, 2] = K[:, 2, 1] = -k[:, 2]
    out = np.zeros((len(k), 3))
    for n, ref in enumerate(REF):
        A = K.copy()
        A[:, 0, ref] -= k[:, 0] * base_ratio[n]
        w2 = np.linalg.eigvals(A / m[:, None])
        order = np.argsort(w2.real, axis=1)[:, n]
        out[:, n] = np.sqrt(np.abs(w2[np.arange(len(k)), order])) / (2 * np.pi)
    return out


def solve_with_table(k_vec, masses, m_table, k_table, c_table=0.0,
                     heights=None, c_rock=0.0):
    """
    Same frame, but the table is a degree of freedom: mass m_table on a spring
    k_table and a damper c_table. No measured base motion is needed, so this is
    the version to use for prediction.

    Returns frequencies (Hz), damping ratios and shapes of the oscillating
    modes in ascending order, rows = floors 1-3 and table.
    """
    F = np.linalg.inv(stiffness(k_vec))
    if c_rock:
        h = np.asarray(heights, float)
        F = F + c_rock * np.outer(h, h)
    K_f = np.linalg.inv(F)
    one = np.ones(3)
    K = np.zeros((4, 4))
    K[:3, :3] = K_f
    K[:3, 3] = K[3, :3] = -K_f @ one
    K[3, 3] = one @ K_f @ one + k_table
    C = np.diag([0.0, 0.0, 0.0, c_table])
    m = np.r_[np.asarray(masses, float), m_table][:, None]
    # first-order form, s = -zeta*w + i*w*sqrt(1 - zeta^2)
    A = np.block([[np.zeros((4, 4)), np.eye(4)], [-K / m, -C / m]])
    s, v = eig(A)
    keep = np.flatnonzero(s.imag > 1e-6 * np.abs(s))
    keep = keep[np.argsort(np.abs(s[keep]))]
    s, v = s[keep], v[:4, keep]
    return np.abs(s) / (2 * np.pi), -s.real / np.abs(s), v


def participation(shape, masses):
    """G = sum(m u) / sum(m u^2), modal participation factor for base motion."""
    u, m = np.real(shape), np.asarray(masses, float)
    return (m @ u) / (m @ u**2)


def fixed_base_frequency(freq, base_ratio, shape, masses):
    """
    Hand check: frequency the frame would have on a base that does not move.
    First order in p:  f = f_fixed * sqrt(1 - G * p)
    """
    return freq / np.sqrt(1.0 - participation(shape, masses) * np.real(base_ratio))


def stiffness_from_shape(freq, shape, masses, base_ratio=0.0):
    """
    Hand check: storey stiffnesses from one measured mode.
    Storey shear = inertia forces above, k_i = shear_i / drift_i.
    Unreliable where the drift is close to zero.
    """
    u = np.real(shape)
    force = np.asarray(masses, float) * (2 * np.pi * freq)**2 * u
    shear = np.cumsum(force[::-1])[::-1]
    return shear / np.diff(np.r_[np.real(base_ratio), u])
