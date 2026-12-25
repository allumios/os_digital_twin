"""
Does the k1 / k3 shift disappear when the base is allowed to move?

Reads the modal values of the early free decay, fits the model classes of
base_updating.py to every state of the frame and prints the comparison.

Run from the DT folder:  python run_moving_base.py      (about 30 s)
"""
import csv
import os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, least_squares
from base_model import REF, solve_moving_base, solve_with_table, stiffness
from base_updating import MODELS, fit, joint_fit, pack, posterior, summary

DATA = 'data/identified_modes.csv'                  # signal processing, 25 Dec 2026
DATA_2 = 'data/storey_balance_modes.csv'            # same records, other routine
EARTHQUAKE = 'data/storey_balance_eq.csv'           # storey force / drift by band
FIG = 'figures'
# floor mid-planes above the table, m. From the drawings, not checked on the frame
HEIGHTS = [0.1970, 0.3748, 0.5526]
# Floor mass, kg. 5.36 is written on the plates and is the bare plate. Added:
# columns 124 g each, clamps 0.21 and sensor 0.175 (the last two are estimates)
PLATE = 5.36
MASSES = PLATE + 4 * 0.1239 / 22 * np.array([7, 7, 4]) + 0.21 + 0.175
GAIN = np.array([0.955, 1.024, 1.028])      # floor sensors against the table one
SD_GAIN = 0.01      # relative sensor gain
TOL_F = 0.0015      # smallest relative error given to a frequency
TOL_U = 0.004       # smallest error given to an amplitude ratio
TOL_P = 0.002       # smallest error given to a table ratio
MIN_AMP = 0.15      # weaker modes are not used (sensor units)
# state of the frame: session, repeat (None = all). In order of the file dates
STATES = {'Dec': ('dec', None), 'Jan, repeat 1': ('jan', 1),
          'Jan, repeat 2': ('jan', 2)}


def load(path=DATA):
    """One row per test and mode, sensor gains corrected. Both data files."""
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            n = int(r['mode']) - 1
            if 'fl1_re' in r:
                pairs = [(r[f'{c}_re'], r[f'{c}_im'])
                         for c in ('table', 'fl1', 'fl2', 'fl3')]
                zeta, use = float(r['zeta']), r['used_in_mean'] == '1'
            else:
                pairs = [(r[f'phi{i}'], r[f'im{i}']) for i in range(4)]
                zeta, use = float(r['zeta_pct']) / 100, float(r['clipped']) == 0
            a = np.array([complex(float(x), float(y)) for x, y in pairs])
            a[1:] /= GAIN
            a /= a[1 + REF[n]]
            rows.append({'session': 'dec' if r['state'] == 'Dec' else 'jan',
                         'rep': float(r['rep']), 'test': r['test'],
                         'mode': n + 1, 'f': float(r['f_hz']), 'zeta': zeta,
                         'use': use, 'amp': float(r['amplitude']),
                         'p': a[0], 'u': a[1:]})
    return rows


def weighted(x, w):
    """Weighted mean and its standard error, real and imaginary part apart."""
    w = w / w.sum()
    mean = w @ x
    n_eff = 1 / np.sum(w**2)
    dof = max(n_eff - 1, 0.5)
    se = np.sqrt(w @ np.real(x - mean)**2 / dof)
    return mean, se, np.sqrt(w @ np.imag(x - mean)**2 / dof)


def state_data(rows, session, rep=None, skip=None, masses=MASSES,
               heights=HEIGHTS, sd_gain=SD_GAIN, tol=1.0, min_amp=MIN_AMP):
    """
    Average of the tests of one state. The noise of a ratio is inversely
    proportional to the amplitude, so ratios are weighted with amplitude^2.
    Records with saturated sensors are left out.
    """
    f, zeta, p = np.zeros(3), np.zeros(3), np.zeros(3, complex)
    sd_f, sd_p, sd_pi = np.zeros(3), np.zeros(3), np.zeros(3)
    u, sd_u = np.zeros((3, 3), complex), np.zeros((3, 3))
    for n in range(3):
        sel = [r for r in rows if r['session'] == session
               and rep in (None, r['rep']) and r['mode'] == n + 1
               and r['use'] and r['amp'] >= min_amp
               and r['test'] != skip]
        w = np.array([r['amp'] for r in sel])**2
        fr = np.array([r['f'] for r in sel])
        f[n], sd_f[n] = fr.mean(), fr.std(ddof=1) / np.sqrt(len(fr))
        zeta[n] = np.mean([r['zeta'] for r in sel])
        p[n], sd_p[n], sd_pi[n] = weighted(np.array([r['p'] for r in sel]), w)
        for i in range(3):
            u[i, n], sd_u[i, n], _ = weighted(
                np.array([r['u'][i] for r in sel]), w)
    sd = np.maximum(pack(sd_f, sd_u),
                    tol * np.r_[TOL_F * f, np.full(6, TOL_U)])
    return {'y': pack(f, u.real), 'sd': sd, 'p': p,
            'sd_p': np.maximum(sd_p, TOL_P), 'sd_p_im': sd_pi,
            'sd_gain': sd_gain, 'masses': np.array(masses, float),
            'heights': np.array(heights), 'f': f, 'zeta': zeta, 'u': u}


def from_frequencies(d, base_ratio):
    """Three frequencies -> three stiffnesses, as in the dissertation."""
    def gap(k):
        return solve_moving_base(k * 1e3, d['masses'], base_ratio)[0] - d['f']
    return fsolve(gap, [55.0, 58.0, 62.0]) * 1e3


def fit_table(states, k_all, c_all):
    """
    Mass, stiffness and damping of the table that reproduce the measured table
    ratios of all states at once. First approximation, one table for all.
    """
    def predict_state(x, d, k, c):
        f, z, v = solve_with_table(k, d['masses'], *np.exp(x), d['heights'], c)
        share = np.abs(v[3]) / np.linalg.norm(v[:3], axis=0)
        j = np.sort(np.argsort(share)[:3])
        return f[j], z[j], v[3, j] / v[REF, j]

    def res(x):
        r = [predict_state(x, d, k, c)[2] - d['p']
             for d, k, c in zip(states, k_all, c_all)]
        r = np.concatenate(r) / 0.005
        return np.r_[r.real, r.imag]
    x = least_squares(res, np.log([60, 3e5, 1e4])).x
    return np.exp(x), [predict_state(x, d, k, c)
                       for d, k, c in zip(states, k_all, c_all)]


def report(name, d, n_samples=2000):
    """Fit all model classes to one state and print the comparison."""
    print(f'\n{name}: f = {d["f"].round(3)} Hz')
    print(f'  table / largest floor = {d["p"].round(4)}')
    zero = np.zeros(3)
    fixed3, moving3 = from_frequencies(d, zero), from_frequencies(d, d['p'])
    print('  k in kN/m             k1    k2    k3   k3/k1    chi2 dof   ln ev')
    for lab, k in (('3 freq., fixed', fixed3), ('3 freq., table', moving3)):
        print(f'  {lab:15s}  ' + ' '.join(f'{v:5.1f}' for v in k / 1e3)
              + f'   {k[2] / k[0]:.2f}')
    out = {'3 freq., fixed': fixed3, '3 freq., table': moving3}
    for model in MODELS:
        r = fit(model, d)
        post = posterior(r, d, n=n_samples)
        r['mean'], r['sd'], r['q'] = summary(post)
        r['log_ev'], r['ess'] = post['log_ev'], post['ess']
        out[model] = r
        extra = '  '.join(f'{n}={v:.3g}' for n, v in
                          zip(r['names'][3:], r['mean'][3:]))
        k = r['mean'][:3]
        print(f'  {model:15s}  ' + ' '.join(f'{v:5.1f}' for v in k / 1e3)
              + f'   {k[2] / k[0]:.2f}  {r["chi2"]:6.1f}  {r["dof"]}'
              + f'  {r["log_ev"]:7.1f}   {extra}')
    # damping was not used in any fit, so it is an independent check
    best = out['table+rock']
    _, z, u = solve_moving_base(best['theta'][:3], d['masses'], d['p'],
                                d['heights'], best['theta'][3])
    _, z1, _ = solve_moving_base(best['theta'][:3], d['masses'],
                                 d['p'] - 1j * d['sd_p_im'], d['heights'],
                                 best['theta'][3])
    out['zeta_base'], out['zeta_sd'] = z, np.abs(z1 - z)
    print(f'  damping measured  {100 * d["zeta"].round(4)} %')
    print(f'  from table motion {100 * z.round(4)} %, '
          f'+/- {100 * out["zeta_sd"].round(4)}')
    return out


def compare_jointly(states, label):
    """All states at once, extra parameters shared between the states."""
    print(f'\nAll states together, {label}')
    out = {}
    for model in MODELS:
        r = out[model] = joint_fit(model, states)
        extra = '  '.join(f'{n}={v:.3g}' for n, v in
                          zip(MODELS[model][3:], r['extra']))
        print(f'  {model:11s} chi2 {r["chi2"]:7.1f}  dof {r["dof"]}  '
              f'p = {r["p"]:.1e}   ' + '  |  '.join(
                  ' '.join(f'{v:5.1f}' for v in k) for k in r['k'] / 1e3)
              + '   k3/k1 ' + ' '.join(f'{k[2] / k[0]:.2f}' for k in r['k'])
              + f'   {extra}')
    return out


def apparent_stiffness(k, f, c_rock=0.0, b=0.0):
    """
    Storey force / drift that the model shows at frequency f when the table
    shakes the frame. Equals k only if the base does not rotate and b = 0.
    A loss factor of 1.2 % keeps the solution finite at resonance.
    """
    F = np.linalg.inv(stiffness(k * (f / 20.0)**b)) * (1 - 0.012j)
    F = F + c_rock * np.outer(HEIGHTS, HEIGHTS)
    w2 = (2 * np.pi * f)**2
    u = np.linalg.solve(np.eye(3) - w2 * F @ np.diag(MASSES), np.ones(3))
    shear = np.cumsum((MASSES * w2 * u)[::-1])[::-1]
    return np.real(shear / np.diff(np.r_[1.0, u]))


def earthquake_check(path=EARTHQUAKE, min_coherence=0.95):
    """
    The same question asked to the earthquake records, which were not used
    above: does force / drift depend on the frequency band, and how?
    """
    with open(path, newline='') as fh:
        rows = [(('Dec', 'Jan1', 'Jan2').index(r['state']),
                 int(r['storey']) - 1, (float(r['f_lo']) + float(r['f_hi'])) / 2,
                 float(r['k_apparent'])) for r in csv.DictReader(fh)
                if float(r['coherence']) >= min_coherence]
    print(f'\nEarthquake records, {len(rows)} band values, k in kN/m')
    out = {}
    for lab, n_x in (('table', 0), ('table+rock', 1), ('table+freq', 1)):
        def res(x):
            k = x[:9].reshape(3, 3) * 1e4
            kw = {'table+rock': {'c_rock': x[-1] * 5e-6},
                  'table+freq': {'b': x[-1] * 0.05}}.get(lab, {})
            cache = {(i, f): apparent_stiffness(k[i], f, **kw)
                     for i, _, f, _ in rows}
            return [cache[i, f][j] / ka - 1 for i, j, f, ka in rows]
        r = least_squares(res, np.r_[np.full(9, 6.4), [1.0] * n_x])
        sd = np.sqrt(2 * r.cost / (len(rows) - 9 - n_x))
        k = out[lab] = r.x[:9].reshape(3, 3) * 10
        extra = {'table+rock': f'c_rock={r.x[-1] * 5e-6:.2g}',
                 'table+freq': f'b={r.x[-1] * 0.05:.3f}'}.get(lab, '')
        print(f'  {lab:11s} scatter {100 * sd:.1f} %   ' + '  |  '.join(
            ' '.join(f'{v:5.1f}' for v in q) for q in k)
            + '   k3/k1 ' + ' '.join(f'{q[2] / q[0]:.2f}' for q in k)
            + f'   {extra}')
    return out


def amplitude_check(rows, results):
    """
    Mode 1 of every January test, largest amplitude first. The January
    earthquake records end with a small free decay that no fit has used.
    softer: how much all storeys must lose, against the table+rock stiffness of
    the same repetition without its rotation, to give the frequency of the test.
    """
    print('\nMode 1 against amplitude, January')
    print('  repeat  test        amp    f, Hz  table ratio      softer, %  '
          'zeta, %  from table')
    out = []
    for rep in (1, 2):
        k = results[f'Jan, repeat {rep}']['table+rock']['theta'][:3]
        # 19 Hz tests are left out: their table ratio is not yet that of mode 1
        sel = [r for r in rows if r['session'] == 'jan' and r['rep'] == rep
               and r['mode'] == 1 and (r['use'] or r['test'] == 'eq')
               and r['test'] != 'sine_19hz']
        for r in sorted(sel, key=lambda r: -r['amp']):
            p = np.array([r['p'], 0, 0])
            f, z, _ = solve_moving_base(k, MASSES, p, HEIGHTS)
            soft = 1 - (r['f'] / f[0])**2       # f^2 is proportional to k
            out.append((rep, r['test'], r['amp'], r['f'], soft, r['zeta'], z[0]))
            print(f'  {rep}       {r["test"]:9s} {r["amp"]:6.3f}  {r["f"]:.3f}  '
                  f'{r["p"]:.3f}   {100 * soft:5.1f}     {100 * r["zeta"]:5.2f}'
                  f'     {100 * z[0]:5.2f}')
    return out


def sensitivity(rows, model='table+rock'):
    """Change one assumption at a time and refit."""
    tests = ['free_vib', 'sine_7hz', 'sine_19hz', 'impact']
    cases = {'reference': {}, 'tolerances x 2': {'tol': 2.0},
             'tolerances x 0.5': {'tol': 0.5}, 'gain sd 2 %': {'sd_gain': 0.02},
             'heights -5 %': {'heights': np.array(HEIGHTS) * 0.95},
             'bare plates 5.36 kg': {'masses': np.full(3, PLATE)},
             'floor 1 lighter by 2 %': {'masses': MASSES * [0.98, 1, 1]},
             'amplitude > 0.2': {'min_amp': 0.2}}
    cases.update({f'without {t}': {'skip': t} for t in tests})
    print(f'\nSensitivity of {model}, k1 k2 k3 in kN/m')
    table = {}
    for case, kw in cases.items():
        line = []
        for s in STATES.values():
            line.append(fit(model, state_data(rows, *s, **kw))['theta'][:3] / 1e3)
        table[case] = np.array(line)
        print(f'  {case:24s}' + '  |  '.join(
            ' '.join(f'{v:5.1f}' for v in k) for k in line))
    return table


def plot(results, joint, fname='moving_base_stiffness.png'):
    """
    k1, k2, k3 of every state: as in the dissertation, with the measured table
    motion, and the range of three table+ classes when shapes are added. The
    class table+mass is left out: the known weights do not support its ratio.
    """
    ink, muted = '#191919', '#666666'
    lines = [('3 freq., fixed', '3 frequencies, fixed base (dissertation)',
              '#257de0', 'o'),
             ('3 freq., table', '3 frequencies, measured table motion',
              '#00b894', 's')]
    fig, axes = plt.subplots(1, len(results), figsize=(10, 4.4), sharey=True)
    x = np.arange(3)
    for i, (ax, (name, out)) in enumerate(zip(axes, results.items())):
        k = np.array([joint[m]['k'][i] for m in
                      ('table+rock', 'table+soft', 'table+freq')]) / 1e3
        ax.vlines(x + 0.17, k.min(0), k.max(0), color='#f47230', lw=8,
                  zorder=2, label='table motion, mode shapes, equal masses')
        for key, lab, col, mk in lines:
            ax.plot(x, out[key] / 1e3, color=col, marker=mk, ms=8, lw=2,
                    mec='white', mew=1.5, label=lab, zorder=3)
        for a, v in enumerate(out['3 freq., fixed'] / 1e3):
            ax.annotate(f'{v:.1f}', (a, v), xytext=(0, 9 if a == 2 else -17),
                        textcoords='offset points', ha='center', color=muted,
                        fontsize=9, zorder=1.9,
                        bbox=dict(fc='white', ec='none', pad=1))
        ax.set_title(name, fontsize=11, loc='left', color=ink)
        ax.set_xticks(x, ['k1\nbottom', 'k2', 'k3\ntop'])
        ax.set_xlim(-0.4, 2.4)
        ax.grid(axis='x', visible=False)
        ax.grid(axis='y', color='#e8e8e8', lw=0.8, alpha=1)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#bdbdbd')
        ax.tick_params(length=0, colors=muted)
    axes[0].set_ylim(51, 78)
    axes[0].set_ylabel('storey stiffness, kN/m', color=muted)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center',
               ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, fname), dpi=200)
    plt.close(fig)


def main():
    rows = load()
    states = {name: state_data(rows, *s) for name, s in STATES.items()}
    results = {name: report(name, d) for name, d in states.items()}
    x, pred = fit_table(list(states.values()),
                        [r['table+rock']['theta'][:3] for r in results.values()],
                        [r['table+rock']['theta'][3] for r in results.values()])
    print(f'\nTable as a degree of freedom: m = {x[0]:.0f} kg, '
          f'k = {x[1] / 1e3:.0f} kN/m, c = {x[2] / 1e3:.1f} kN s/m')
    for (name, d), (f, z, p) in zip(states.items(), pred):
        print(f'  {name:14s} f predicted / measured - 1 = '
              f'{(100 * (f / d["f"] - 1)).round(1)} %,  '
              f'damping {(100 * z).round(2)} %')
    joint = compare_jointly(list(states.values()), 'gain sd 1 %')
    for label, path in (('', DATA), ('other routine, ', DATA_2)):
        compare_jointly([state_data(load(path), *s, sd_gain=0.005)
                         for s in STATES.values()], label + 'gain sd 0.5 %')
    amplitude_check(rows, results)
    earthquake_check()
    for model in ('table+rock', 'table+freq'):
        sensitivity(rows, model)
    plot(results, joint)
    return states, results, joint


if __name__ == '__main__':
    main()
