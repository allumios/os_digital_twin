"""
Updating of the storey stiffnesses with a moving base.

Data for one state of the frame: three frequencies and six floor-to-floor
amplitude ratios from the early free decay (9 values), plus the measured table
motion in each mode. Seven model classes are compared on the same data:

    fixed        k1 k2 k3                 base does not move (dissertation)
    table        k1 k2 k3                 measured table translation
    table+rock   k1 k2 k3 c_rock          and a small rotation of the base
    table+soft   k1 k2 k3 s               and all storeys softer by s in mode 1
                                          only, cause left open
    table+freq   k1 k2 k3 b               and stiffness that grows with
                                          frequency, k = k20 * (f / 20 Hz)^b
    table+mass   k1 k2 k3 r2 r3           and unequal floor masses,
                                          r2 = m2/m1, r3 = m3/m1
    fixed+mass   k1 k2 k3 r2 r3           base fixed, floor masses unequal

The four table+ classes are rival explanations of what the measured table
motion leaves over. fixed+mass is a rival of the moving base itself.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln
from scipy.stats import chi2
from base_model import REF, solve_moving_base

# prior ranges, uniform. K range as in config.py
PRIOR = {
    'k1': (20e3, 150e3), 'k2': (20e3, 150e3), 'k3': (20e3, 150e3),
    'c_rock': (0.0, 20e-6),           # rad / (N m)
    's': (-0.10, 0.10),               # relative softening in mode 1
    'b': (-0.10, 0.15),               # exponent of the frequency dependence
    'r2': (0.8, 1.25), 'r3': (0.8, 1.25),   # m2/m1, m3/m1
}
MODELS = {
    'fixed':      ['k1', 'k2', 'k3'],
    'table':      ['k1', 'k2', 'k3'],
    'table+rock': ['k1', 'k2', 'k3', 'c_rock'],
    'table+soft': ['k1', 'k2', 'k3', 's'],
    'table+freq': ['k1', 'k2', 'k3', 'b'],
    'table+mass': ['k1', 'k2', 'k3', 'r2', 'r3'],
    'fixed+mass': ['k1', 'k2', 'k3', 'r2', 'r3'],
}
F_NOMINAL = np.array([7.1, 20.9, 30.4])     # Hz, only for the class table+freq
START = {'k1': 57e3, 'k2': 57e3, 'k3': 57e3, 'c_rock': 2e-6, 's': 0.0, 'b': 0.0,
         'r2': 1.0, 'r3': 1.0}


def pack(freqs, ratios):
    """9-vector: three frequencies, then the six ratios that are not 1."""
    return np.r_[freqs, [ratios[i, n] for n in range(3) for i in range(3)
                         if i != REF[n]]]


def predict(model, theta, base_ratio, masses, heights, gain=(1, 1, 1)):
    """Predicted 9-vector. gain = floor sensor gains relative to the table."""
    par = dict(zip(MODELS[model], theta))
    k = np.array([par['k1'], par['k2'], par['k3']])
    m = np.asarray(masses, float) * [1, par.get('r2', 1), par.get('r3', 1)]
    g = np.asarray(gain, float)
    # measured ratio table/floor contains the gain of the reference floor
    p = np.asarray(base_ratio) * g[list(REF)]
    if model.startswith('fixed'):
        p = np.zeros(3)
    c = par.get('c_rock', 0.0)
    f, _, u = solve_moving_base(k, m, p, heights, c)
    factor = (F_NOMINAL / 20.0)**par.get('b', 0.0)
    factor[0] -= par.get('s', 0.0)
    for n in np.flatnonzero(factor != 1.0):     # own stiffness in each mode
        fn, _, un = solve_moving_base(k * factor[n], m, p, heights, c)
        f[n], u[:, n] = fn[n], un[:, n]
    u = np.real(u) * g[:, None]
    return pack(f, u / u[REF, range(3)])


def residual_cov(model, theta, data):
    """
    Covariance of the residuals. Sensor gains and table ratios are not known
    exactly and act on several residuals at once, so they add correlated terms.
    """
    p, args = data['p'], (data['masses'], data['heights'])
    y0 = predict(model, theta, p, *args)
    C = np.diag(data['sd']**2)
    for i in range(3):
        g = np.ones(3)
        g[i] += data['sd_gain']
        d = predict(model, theta, p, *args, gain=g) - y0
        C += np.outer(d, d)
        q = np.array(p)
        q[i] += data['sd_p'][i]
        d = predict(model, theta, q, *args) - y0
        C += np.outer(d, d)
    return C


def fit(model, data):
    """Maximum likelihood fit inside the prior box, with chi-square and dof."""
    names = MODELS[model]
    lo, hi = np.array([PRIOR[n] for n in names]).T
    x = np.array([START[n] for n in names])
    scale = np.where(np.abs(x) > 1, x, 0.05)
    scale[[n == 'c_rock' for n in names]] = 2e-6
    for _ in range(3):      # covariance is frozen during each fit
        L = np.linalg.cholesky(residual_cov(model, x, data))
        def res(z):
            y = predict(model, z * scale, data['p'], data['masses'],
                        data['heights'])
            return np.linalg.solve(L, data['y'] - y)
        r = least_squares(res, x / scale, bounds=(lo / scale, hi / scale),
                          x_scale='jac', diff_step=1e-6)
        x = r.x * scale
    dof = len(data['y']) - len(names)
    cov = np.linalg.pinv(r.jac.T @ r.jac) * np.outer(scale, scale)
    return {'model': model, 'names': names, 'theta': x, 'cov': cov, 'L': L,
            'chi2': 2 * r.cost, 'dof': dof, 'p': chi2.sf(2 * r.cost, dof),
            'res': r.fun}


def joint_fit(model, states):
    """
    One fit to several states of the same frame. Stiffnesses may differ from
    state to state, the extra parameters (c_rock, s, r2, r3) are shared: a mass
    or a support does not change because a test is repeated.
    """
    single = [fit(model, d) for d in states]
    extra = np.mean([r['theta'][3:] for r in single], axis=0)
    unit = np.array([2e-6 if n == 'c_rock' else 0.05 for n in MODELS[model][3:]])
    x0 = np.r_[np.concatenate([r['theta'][:3] for r in single]) / 1e4,
               extra / unit]
    n_k = 3 * len(states)

    def res(x):
        out = []
        for i, (d, r) in enumerate(zip(states, single)):
            theta = np.r_[x[3 * i:3 * i + 3] * 1e4, x[n_k:] * unit]
            y = predict(model, theta, d['p'], d['masses'], d['heights'])
            out.append(np.linalg.solve(r['L'], d['y'] - y))
        return np.concatenate(out)
    r = least_squares(res, x0, diff_step=1e-6)
    dof = len(r.fun) - len(x0)
    return {'k': r.x[:n_k].reshape(-1, 3) * 1e4, 'extra': r.x[n_k:] * unit,
            'chi2': 2 * r.cost, 'dof': dof, 'p': chi2.sf(2 * r.cost, dof)}


def posterior(fitted, data, n=20000, nu=5, seed=42):
    """
    Posterior by importance sampling from a Student-t centred at the fit.
    Returns samples, weights, log evidence and the effective sample size.
    """
    rng = np.random.default_rng(seed)
    names, x0, L = fitted['names'], fitted['theta'], fitted['L']
    lo, hi = np.array([PRIOR[q] for q in names]).T
    d = len(x0)
    sd = np.sqrt(np.diag(fitted['cov']))
    R = np.linalg.cholesky(fitted['cov'] / np.outer(sd, sd) + 1e-10 * np.eye(d))
    e = rng.standard_normal((n, d))
    t = e / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
    x = x0 + 1.2 * (t @ R.T) * sd
    log_q = (gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi)
             - np.log(np.diag(R)).sum() - np.log(1.2 * sd).sum()
             - (nu + d) / 2 * np.log1p((t**2).sum(1) / nu))
    ok = ((x >= lo) & (x <= hi)).all(1)
    log_l = np.full(n, -np.inf)
    const = -np.log(np.diag(L)).sum() - len(data['y']) / 2 * np.log(2 * np.pi)
    for i in np.flatnonzero(ok):
        y = predict(fitted['model'], x[i], data['p'], data['masses'],
                    data['heights'])
        log_l[i] = const - 0.5 * np.sum(np.linalg.solve(L, data['y'] - y)**2)
    log_w = log_l - np.log(hi - lo).sum() - log_q
    top = log_w.max()
    w = np.exp(log_w - top)
    return {'x': x, 'w': w / w.sum(), 'log_ev': top + np.log(w.mean()),
            'ess': w.sum()**2 / (w**2).sum()}


def summary(post):
    """Weighted mean, standard deviation and 95 % interval per parameter."""
    x, w = post['x'], post['w']
    mean = w @ x
    sd = np.sqrt(w @ (x - mean)**2)
    q = []
    for col in x.T:
        o = np.argsort(col)
        q.append(np.interp([0.025, 0.975], np.cumsum(w[o]), col[o]))
    return mean, sd, np.array(q)
