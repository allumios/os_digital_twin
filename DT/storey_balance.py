"""
Bounds on the storey stiffnesses from the force balance of each storey.

In mode n the storey above cut i carries the inertia of all floors above it:

    V_in = w_n^2 * sum_{j>=i} m_j phi_jn  =  k_i * (phi_in - phi_(i-1)n)

phi_0 is the measured table motion, so the base may move and needs no model.
Three modes give three separate estimates of every k_i. If the shear-frame model
were exact they would agree. Their disagreement measures the model error.

The result is a set, not a distribution. A vector k belongs to it if some floor
masses and sensor gains inside their intervals satisfy all nine equations

    | V_in(m, g) - k_i * drift_in(g) |  <=  (eps_i + tau_in(alpha)) * F_in

F_in    sum of the absolute inertia forces above the cut (scale of equation in)
eps_i   model tolerance, 2 x the smallest value that makes the modes agree
tau_in  half-width of the Student-t confidence interval of the test mean
"""
import csv
import os
import numpy as np
from scipy.optimize import linprog
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
MODES_CSV = os.path.join(HERE, 'data', 'storey_balance_modes.csv')

# --- floor mass, kg ---------------------------------------------------------
PLATE = 5.36                                    # written on the plates, bare plate
LEG = 0.1239                                    # written on the columns, one 22 in column
COLUMNS = 4 * LEG / 22.0 * np.array([7.0, 7.0, 4.0])   # by tributary length of the 7 in storeys
CLAMPS = (0.18, 0.24)                           # four clamp plates with bolts, same parts on every floor
SENSOR = (0.045, 0.305)                         # accelerometer (not weighed) and plate rounding, each floor
M_MID = PLATE + COLUMNS + np.mean(CLAMPS) + np.mean(SENSOR)

# --- sensors ----------------------------------------------------------------
GAIN = np.array([1.0, 0.955, 1.024, 1.028])     # relative to the table sensor, slow motion
GAIN_TOL = 0.005                                # covers the seven calibrations in data/storey_balance_gains.csv

# --- records ----------------------------------------------------------------
STATES = ('Dec', 'Jan1', 'Jan2')                # in time order; Dec is 'Session 2' of the dissertation
CALIBRATION = ('Jan1', 'Jan2')                  # 'Session 1'; eps and the test scatter come from here only
MIN_AMP = (0.30, 0.15, 0.15)                    # weaker modes are not used, sensor units
REF = (3, 1, 2)                                 # floor used to normalise each mode


def load_modes(path=MODES_CSV):
    """{state: [mode 1, 2, 3]}, each a list of (test, frequency, phi_0..phi_3), gains not yet applied."""
    out = {s: [[], [], []] for s in STATES}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            n = int(r['mode']) - 1
            if int(r['clipped']) or float(r['amplitude']) < MIN_AMP[n]:
                continue
            phi = np.array([float(r[f'phi{j}']) for j in range(4)])
            out[r['state']][n].append((r['test'], float(r['f_hz']), phi))
    return out


def balance_terms(modes, gain=GAIN):
    """Per mode: w^2 * phi of the floors and storey drifts, one row per test."""
    out = []
    for n, tests in enumerate(modes):
        W, D = [], []
        for _, f, phi in tests:
            a = phi / gain
            a = a / (phi[REF[n]] / GAIN[REF[n]])    # fixed scale, so a gain change stays visible
            W.append((2 * np.pi * f) ** 2 * a[1:])
            D.append(np.diff(a))
        out.append((np.array(W), np.array(D)))
    return out


def _above(x):
    """Sum over the floors above each cut: x_i + x_(i+1) + ..."""
    return np.cumsum(x[..., ::-1], axis=-1)[..., ::-1]


def apparent_stiffness(modes, mass=M_MID, gain=GAIN):
    """k_i from every mode and test, N/m. List over modes of arrays (tests, storeys)."""
    return [_above(W * mass) / D for W, D in balance_terms(modes, gain)]


def model_tolerance(modes, mass=M_MID, gain=GAIN):
    """
    Smallest eps_i for which one k_i satisfies all modes to within eps_i * F_in,
    and that k_i. No scatter term: test means are used.
    """
    k, eps = np.zeros(3), np.zeros(3)
    terms = [(W.mean(0), D.mean(0)) for W, D in balance_terms(modes, gain)]
    for i in range(3):
        v = np.array([_above(w * mass)[i] / _above(np.abs(w) * mass)[i] for w, _ in terms])
        q = np.array([d[i] / _above(np.abs(w) * mass)[i] for w, d in terms])
        q *= 1e4                                              # k in units of 10 kN/m
        A = np.r_[np.c_[-q, -np.ones(3)], np.c_[q, -np.ones(3)]]
        x = linprog([0, 1], A_ub=A, b_ub=np.r_[-v, v], bounds=[(0, None)] * 2).x
        k[i], eps[i] = x[0] * 1e4, x[1]
    return k, eps


def test_scatter(states):
    """Pooled standard deviation of the normalised residual between tests, and its degrees of freedom."""
    ss, dof = np.zeros((3, 3)), np.zeros(3)
    for modes in states:
        k, _ = model_tolerance(modes)
        for n, (W, D) in enumerate(balance_terms(modes)):
            e = (_above(W * M_MID) - k * D) / _above(np.abs(W) * M_MID)
            ss[n] += ((e - e.mean(0)) ** 2).sum(0)
            dof[n] += len(e) - 1
    return np.sqrt(ss / dof[:, None]), dof


def calibrate(states, factor=2.0):
    """eps, scatter and degrees of freedom from the calibration states."""
    eps = factor * np.max([model_tolerance(m)[1] for m in states], axis=0)
    sd, dof = test_scatter(states)
    return {'eps': eps, 'sd': sd, 'dof': dof}


def _constraints(modes, cal, alpha, free_mass, gain_tol):
    """
    Linear programme A x <= b, x = (k1 k2 k3 in 10 kN/m, clamps, s1 s2 s3 in kg, d1 d2 d3).
    d are relative errors of the floor sensor gains. Their product with k and m is
    linearised at the centre; the neglected term is below 0.1 % of k.
    """
    A, b = [], []
    fixed = PLATE + COLUMNS
    k0 = model_tolerance(modes)[0]
    for n, (W, D) in enumerate(balance_terms(modes)):
        w, d = W.mean(0), D.mean(0)
        a = w / np.mean([(2 * np.pi * f) ** 2 for _, f, _ in modes[n]])       # floor motion
        F = _above(np.abs(w) * M_MID)
        tq = student_t.ppf(1 - alpha / 18, cal['dof'][n]) if alpha < 1 else 0.0
        tol = cal['eps'] + tq * cal['sd'][n] / np.sqrt(len(W))
        for i in range(3):
            row = np.zeros(10)
            row[i] = -d[i] * 1e4
            row[3] = w[i:].sum()
            row[4 + i:7] = w[i:]
            row[7 + i:] = -w[i:] * M_MID[i:]
            row[7 + i] += k0[i] * a[i]
            if i:
                row[6 + i] = -k0[i] * a[i - 1]
            row, const = row / F[i], (w * fixed)[i:].sum() / F[i]
            A += [row, -row]
            b += [tol[i] - const, tol[i] + const]
    c_box = CLAMPS if free_mass else (np.mean(CLAMPS),) * 2
    s_box = SENSOR if free_mass else (np.mean(SENSOR),) * 2
    return np.array(A), np.array(b), [(0, None)] * 3 + [c_box] + [s_box] * 3 + [(-gain_tol, gain_tol)] * 3


def _extreme(cost, A, b, bounds):
    r = linprog(np.r_[cost, np.zeros(3)], A_ub=A, b_ub=b, bounds=bounds, method='highs')
    return (r.x[:3] * 1e4, PLATE + COLUMNS + r.x[3] + r.x[4:7]) if r.status == 0 else None


def stiffness_set(modes, cal, alpha=0.05, free_mass=True, gain_tol=GAIN_TOL):
    """
    Lower and upper bounds of k (N/m) at level alpha, one linear programme per bound.

    The t quantile is split over the nine two-sided equations (Bonferroni), so the
    confidence 1 - alpha is joint. alpha = 1 removes the scatter term.
    Bounds are (inf, -inf) when no k satisfies the equations.
    """
    lp = _constraints(modes, cal, alpha, free_mass, gain_tol)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for i in range(3):
        cost = np.zeros(7)
        cost[i] = 1.0
        low, high = _extreme(cost, *lp), _extreme(-cost, *lp)
        if low is not None:
            lo[i], hi[i] = low[0][i], high[0][i]
    return lo, hi


def base_compliance(modes):
    """Table motion per unit base shear in every mode, m/N, in-phase part."""
    out = []
    for W, D in balance_terms(modes):
        w = W.mean(0)
        n = len(out)
        phi0 = np.mean([p[0] / (p[REF[n]] / GAIN[REF[n]]) for _, _, p in modes[n]])
        out.append(phi0 / (w * M_MID).sum())
    return np.array(out)


def frequencies(k, m, base=(0.0, 0.0, 0.0)):
    """
    Natural frequencies of the shear frame, Hz. base: compliance of the table in
    each mode; it acts in series with storey 1.
    """
    out = np.zeros(3)
    for n, c in enumerate(base):
        k1 = 1.0 / (1.0 / k[0] + c)
        K = np.array([[k1 + k[1], -k[1], 0], [-k[1], k[1] + k[2], -k[2]], [0, -k[2], k[2]]])
        out[n] = np.sqrt(np.linalg.eigvalsh(K / np.sqrt(np.outer(m, m)))[n]) / (2 * np.pi)
    return out


def frequency_range(modes, cal, alpha=0.05, free_mass=True, gain_tol=GAIN_TOL):
    """
    Range of the three frequencies over the same set. The search direction is the
    gradient at the centre; the frequency itself is then computed exactly.
    """
    base = base_compliance(modes)
    k0, m0 = model_tolerance(modes)[0], M_MID
    f0 = frequencies(k0, m0, base)
    gk = np.array([frequencies(k0 + 10.0 * e, m0, base) - f0 for e in np.eye(3)]) / 10.0 * 1e4
    gm = np.array([frequencies(k0, m0 + 1e-3 * e, base) - f0 for e in np.eye(3)]) / 1e-3
    lp = _constraints(modes, cal, alpha, free_mass, gain_tol)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for n in range(3):
        cost = np.r_[gk[:, n], gm[:, n].sum(), gm[:, n]]
        low, high = _extreme(cost, *lp), _extreme(-cost, *lp)
        if low is not None:
            lo[n], hi[n] = frequencies(*low, base)[n], frequencies(*high, base)[n]
    return lo, hi


def stiffness_ratio(modes_a, modes_b, conf=0.95):
    """
    k_i(a) / k_i(b) from modes 1 and 2, mode by mode (lower, upper), 95 % t interval.
    Mass, gain and model errors are the same in both states and nearly cancel.
    Mode 3 is left out: its base shear is a small difference of large forces.
    """
    lo, hi = [], []
    ka, kb = apparent_stiffness(modes_a), apparent_stiffness(modes_b)
    for a, b in zip(ka[:2], kb[:2]):
        la, lb = np.log(a), np.log(b)
        dof = len(la) + len(lb) - 2
        s2 = (((la - la.mean(0)) ** 2).sum(0) + ((lb - lb.mean(0)) ** 2).sum(0)) / dof
        h = student_t.ppf(0.5 + conf / 2, dof) * np.sqrt(s2 * (1 / len(la) + 1 / len(lb)))
        r = la.mean(0) - lb.mean(0)
        lo.append(np.exp(r - h))
        hi.append(np.exp(r + h))
    return np.min(lo, axis=0), np.max(hi, axis=0)
