"""
Nested sets without a prior or a likelihood, after de Angelis et al. (2023),
Mech. Syst. Signal Process. 186, 109877 (numbers of sections and equations below).

    peel      data depth: smallest box, remove the points on it, repeat (Sec. 2.7)
    alpha     lower probability of a box from its support points (Eq. 7)
    invert    three frequencies -> three stiffnesses on a fixed base

The paper maps boxes back with about 1e6 random stiffness samples. Here a box of
frequencies is inverted directly, because it is far too small to be hit by
samples from a wide range of stiffness (see run_nested_sets.py).
"""
import itertools
import numpy as np
from scipy.special import gammaln
from base_model import REF, solve_moving_base, stiffness

BETA = 0.01     # the statements hold with confidence 1 - BETA, as in the paper


def alpha(n, j, beta=BETA):
    """
    Eq. 7: with j of n points used up, a new point falls inside the box with
    probability >= alpha. Zero when no point is left inside.
    """
    if j >= n:
        return 0.0
    m = np.arange(j, n + 1)

    def log_binom(a, b):
        return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)
    c = log_binom(m, j) - log_binom(n, j)

    def g(a):       # Eq. 7 divided by its second term, falls with a
        return beta / (n + 1) * np.exp(np.minimum(c + (m - n) * np.log(a), 700)).sum() - 1
    lo, hi = 1e-9, 1 - 1e-12
    if g(lo) < 0:
        return 0.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(mid) > 0 else (lo, mid)
    return lo


def peel(y, beta=BETA):
    """Nested boxes from the outside in. y has one row per test."""
    y = np.atleast_2d(np.asarray(y, float))
    left, used, levels = y, 0, []
    while len(left):
        lo, hi = left.min(0), left.max(0)
        on = ((left == lo) | (left == hi)).any(1)
        used += on.sum()
        levels.append({'lo': lo, 'hi': hi, 'support': int(on.sum()),
                       'alpha': alpha(len(y), used, beta)})
        left = left[~on]
    return levels


def frequencies(k, masses):
    """Fixed-base frequencies (Hz) for many stiffness vectors, k in N/m."""
    k = np.atleast_2d(k)
    r = 1 / np.sqrt(np.asarray(masses, float))
    K = np.array([stiffness(v) for v in k]) * np.outer(r, r)
    return np.sqrt(np.linalg.eigvalsh(K)) / (2 * np.pi)


def invert(f, masses, start=(52e3, 57e3, 67e3)):
    """
    Stiffness (N/m) with exactly these frequencies, by Newton steps in log k.
    The result is the root on the side of `start`; a second root exists.
    """
    f = np.atleast_2d(f)
    x = np.tile(np.log(start), (len(f), 1))
    h = 1e-6
    for _ in range(60):
        r = np.log(frequencies(np.exp(x), masses)) - np.log(f)
        if np.abs(r).max() < 1e-11:
            return np.exp(x)
        J = np.stack([(np.log(frequencies(np.exp(x + h * e), masses))
                       - np.log(f) - r) / h for e in np.eye(3)], axis=2)
        x = x - np.clip(np.linalg.solve(J, r[:, :, None])[:, :, 0], -0.3, 0.3)
    raise RuntimeError('no stiffness found for these frequencies')


def box_points(lo, hi, n=7):
    """Regular grid over a box, corners included."""
    return np.array(list(itertools.product(*np.linspace(lo, hi, n).T)))


def stiffness_set(level, masses, **kw):
    """Range of each stiffness that puts the frequencies inside the box."""
    k = invert(box_points(level['lo'], level['hi']), masses, **kw)
    return k.min(0), k.max(0), k


def shape_ratios(k, masses, base_ratio=(0, 0, 0)):
    """Six floor ratios of the model, floors divided by the reference floor."""
    u = solve_moving_base(k, masses, base_ratio)[2].real
    return np.concatenate([np.delete(u[:, n], REF[n]) for n in range(3)])


def shape_misfit(k_set, u_lo, u_hi, masses, base_ratio=(0, 0, 0)):
    """
    Smallest widening of the box of measured floor ratios that lets at least one
    stiffness of k_set in. Zero means that the model explains the data.
    Returns the widening and the best stiffness.
    """
    miss = [np.maximum(np.maximum(u_lo - s, s - u_hi), 0).max()
            for s in (shape_ratios(k, masses, base_ratio) for k in k_set)]
    i = int(np.argmin(miss))
    return miss[i], k_set[i]
