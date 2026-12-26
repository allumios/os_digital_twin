"""
Does the prior-free method of de Angelis et al. (2023) see the drop of k1, and
does it see that the model is wrong? Real frame, 13 free decays in 3 states.

Run from the DT folder:  python run_nested_sets.py      (under a minute)
"""
import itertools
import os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from base_model import REF
from nested_sets import (alpha, frequencies, invert, peel, shape_misfit,
                         shape_ratios, stiffness_set)
from run_moving_base import FIG, MIN_AMP, from_frequencies, load

STATES = {'Dec': ('dec', None), 'Jan r1': ('jan', 1), 'Jan r2': ('jan', 2)}
PLATES = np.full(3, 5.36)       # masses of the dissertation
TOL_GAIN = 0.01                 # sensor gains are not known better than this
COLOURS = {'Dec': '#0d7680', 'Jan r1': '#cc7a00', 'Jan r2': '#990f3d'}


def collect(rows):
    """Tests of every state: frequencies, floor ratios, table ratios."""
    out = {}
    for name, (session, rep) in STATES.items():
        sel = [r for r in rows if r['session'] == session and r['use']
               and rep in (None, r['rep'])]
        tests = sorted({(r['test'], r['rep']) for r in sel})
        get = {(r['test'], r['rep'], r['mode']): r for r in sel}
        f = np.array([[get[(*t, m)]['f'] for m in (1, 2, 3)] for t in tests])
        # a weak mode has noisy ratios, so it is left out as in run_moving_base
        u = [[np.delete(get[(*t, m)]['u'].real, REF[m - 1]) for t in tests
              if get[(*t, m)]['amp'] >= MIN_AMP] for m in (1, 2, 3)]
        p = [np.mean([get[(*t, m)]['p'].real for t in tests
                      if get[(*t, m)]['amp'] >= MIN_AMP]) for m in (1, 2, 3)]
        out[name] = {'tests': tests, 'f': f, 'p': np.array(p),
                     'u_lo': np.concatenate([np.min(a, 0) for a in u]),
                     'u_hi': np.concatenate([np.max(a, 0) for a in u])}
    return out


def split_p(a, b):
    """
    Exact chance that two groups separate completely in either direction when
    nothing has changed. None if they overlap.
    """
    if a.min() > b.max() or b.min() > a.max():
        n = len(a) + len(b)
        return 2 / len(list(itertools.combinations(range(n), len(a))))
    return None


def check_method(rng):
    """Known answer: does the promised probability hold? Correct model."""
    print('\n1. Synthetic check, known answer')
    k_mean, sd = np.array([52e3, 57e3, 67e3]), 0.01
    big = frequencies(k_mean * (1 + sd * rng.standard_normal((20000, 3))), PLATES)
    for n in (5, 20, 200):
        ok, inside, promise = 0, [], []
        for _ in range(400):
            f = frequencies(k_mean * (1 + sd * rng.standard_normal((n, 3))), PLATES)
            box = peel(f)[0]
            cov = ((big >= box['lo']) & (big <= box['hi'])).all(1).mean()
            ok += cov >= box['alpha']
            inside.append(cov)
            promise.append(box['alpha'])
        print(f'  n = {n:3d}: promised >= {np.mean(promise):.2f}, true share '
              f'{np.mean(inside):.2f}, promise kept in {ok / 4:.1f} % of 400 runs')
    print('  tests needed for a promise of 50 / 80 / 90 % (box with 6 support points): '
          + ' / '.join(str(next(n for n in range(7, 2000) if alpha(n, 6) >= a))
                       for a in (0.5, 0.8, 0.9)))


def states_apart(data):
    print('\n2. Largest box of every state, fixed base, bare plates 5.36 kg')
    for name, d in data.items():
        levels = peel(d['f'])
        lo, hi, d['k_set'] = stiffness_set(levels[0], PLATES)
        d['box'], d['k_lo'], d['k_hi'] = levels[0], lo, hi
        print(f'  {name:7s} n = {len(d["f"])}, support points {levels[0]["support"]}, '
              f'promise for a new test >= {levels[0]["alpha"]:.2f}')
        print('          k (kN/m) ' + '   '.join(
            f'{a:.1f}-{b:.1f}' for a, b in zip(lo / 1e3, hi / 1e3)))
        k = invert(d['f'], PLATES)
        d['k'] = k
    print('  one frequency at a time, promise with 2 support points: '
          f'n = 5: {alpha(5, 2):.2f}, n = 4: {alpha(4, 2):.2f}')
    # how many random samples would hit the box, as the paper does it
    d = data['Dec']
    J = np.linalg.det(np.array([(frequencies(d['k'].mean(0) + e, PLATES)
                                 - frequencies(d['k'].mean(0), PLATES))[0]
                                for e in np.eye(3)]))
    vol = np.prod(d['box']['hi'] - d['box']['lo']) / abs(J)
    print(f'  samples of k from 20-150 kN/m that hit the December box: '
          f'{1e6 * vol / 130e3**3:.2f} of 1 000 000')


def detect(data):
    print('\n3. Is the change seen?')
    names = list(data)
    for a, b in itertools.combinations(names, 2):
        print(f'  {a} against {b}')
        for lab, key in (('f', 'f'), ('k', 'k')):
            for i in range(3):
                x, y = data[a][key][:, i], data[b][key][:, i]
                p = split_p(x, y)
                shift = 100 * (y.mean() / x.mean() - 1)
                print(f'    {lab}{i + 1}: {shift:+5.2f} %  '
                      + ('overlap' if p is None else f'separate, p = {p:.3f}'))
        ka, kb = data[a], data[b]
        apart = (ka['k_lo'] > kb['k_hi']) | (kb['k_lo'] > ka['k_hi'])
        print('    whole boxes mapped to k separate in: '
              + (', '.join(f'k{i + 1}' for i in np.flatnonzero(apart)) or 'none'))

    # signal proposed in the paper: the set grows although data are added
    f = np.vstack([data[n]['f'] for n in names])
    size = [len(data[n]['f']) for n in names]
    print('  growth of the largest set as tests arrive in time order')
    widths = {}
    for n in np.cumsum(size):
        lo, hi, _ = stiffness_set(peel(f[:n])[0], PLATES)
        widths[int(n)] = (hi - lo) / 1e3
        print(f'    first {n:2d} tests: promise >= {peel(f[:n])[0]["alpha"]:.2f}, '
              'width of k1, k2, k3 = '
              + ', '.join(f'{w:.1f}' for w in widths[int(n)]) + ' kN/m')
    # the same growth if the order did not matter: all choices of the first 5
    x = f[:, 0]
    first = np.ptp(x[:size[0]])
    r = [np.ptp(x[list(c)]) for c in itertools.combinations(range(len(x)), size[0])]
    print(f'    f1 range of the first {size[0]} tests is {first:.3f} Hz, of all 13 '
          f'{np.ptp(x):.3f} Hz; a random choice of {size[0]} tests is as narrow in '
          f'{100 * np.mean(np.array(r) <= first + 1e-9):.2f} % of cases')
    # paired by excitation: same test before and after
    pairs = []
    for t in ('sine_7hz', 'sine_19hz', 'impact', 'free_vib'):
        row = [np.mean([d['f'][i, 0] for i, k in enumerate(d['tests']) if k[0] == t])
               for d in data.values()]
        pairs.append(100 * (np.array(row) / row[0] - 1))
    print('  f1 change from December for the same excitation, %: r1 '
          + ', '.join(f'{p[1]:.2f}' for p in pairs) + ';  r2 '
          + ', '.join(f'{p[2]:.2f}' for p in pairs))


def power(data, rng):
    print('\n4. How small a drop of k1 can be seen with 5 + 4 tests? (4000 runs)')
    k = data['Dec']['k'].mean(0)
    f0 = frequencies(k, PLATES)[0]
    for name, s_ref in (('scatter as in Jan r1', data['Jan r1']), ('scatter as in Jan r2', data['Jan r2'])):
        s = s_ref['f'].std(0, ddof=1)
        for drop in (0, 0.005, 0.01, 0.02, 0.03, 0.05):
            f1 = frequencies(k * [1 - drop, 1, 1], PLATES)[0]
            hit = np.mean([split_p(f0[0] + s[0] * rng.standard_normal(5),
                                   f1[0] + s[0] * rng.standard_normal(4)) is not None
                           for _ in range(4000)])
            print(f'    {name}: k1 -{100 * drop:.1f} %: f1 separates in {100 * hit:.0f} %')


def wrong_model(data, rng):
    print('\n5. Is the wrong model seen?')
    print('  frequencies only: every box above has a non-empty set of k, so no')
    second = invert(data['Jan r1']['f'].mean(0), PLATES, start=(155e3, 32e3, 41e3))[0]
    print('  second frame with the same frequencies: '
          + ' / '.join(f'{v:.1f}' for v in second / 1e3) + ' kN/m')
    print('  with floor ratios added (largest miss, share of the largest floor):')
    miss = {}
    for name, d in data.items():
        lo = d['u_lo'] - TOL_GAIN * np.abs(d['u_lo'])
        hi = d['u_hi'] + TOL_GAIN * np.abs(d['u_hi'])
        fixed = shape_misfit(d['k_set'], lo, hi, PLATES)[0]
        km = from_frequencies({'masses': PLATES, 'f': d['f'].mean(0)}, d['p'])
        moving = shape_misfit([km], lo, hi, PLATES, d['p'])[0]
        d['k_moving'] = km
        k2 = invert(d['f'].mean(0), PLATES, start=(155e3, 32e3, 41e3))
        other = shape_misfit(k2, lo, hi, PLATES)[0]
        miss[name] = fixed, other
        print(f'    {name:7s} fixed base {fixed:.3f}, measured table motion '
              f'{moving:.3f}, second frame {other:.3f}')
    ref_f, ref_m = data['Dec']['k'].mean(0), data['Dec']['k_moving']
    print('  where is the change from December, % of k1, k2, k3?')
    for name in ('Jan r1', 'Jan r2'):
        a = 100 * (data[name]['k'].mean(0) / ref_f - 1)
        b = 100 * (data[name]['k_moving'] / ref_m - 1)
        print(f'    {name}: fixed base ' + ' / '.join(f'{v:+.1f}' for v in a)
              + ',  measured table motion ' + ' / '.join(f'{v:+.1f}' for v in b))
    # control: the same check on simulated tests of a frame that fits the model
    bad = 0
    d = data['Jan r1']
    k0 = d['k'].mean(0)
    half = (d['u_hi'] - d['u_lo']) / 2
    for _ in range(100):
        f = frequencies(k0, PLATES) + d['f'].std(0, ddof=1) * rng.standard_normal((4, 3))
        gain = 1 + rng.uniform(-TOL_GAIN, TOL_GAIN, 3) / 2
        s = shape_ratios(k0, PLATES)
        g = np.concatenate([np.delete(gain / gain[REF[n]], REF[n]) for n in range(3)])
        lo, hi = s * g - half, s * g + half
        k_set = stiffness_set(peel(f)[0], PLATES)[2]
        m = shape_misfit(k_set, lo - TOL_GAIN * np.abs(lo), hi + TOL_GAIN * np.abs(hi), PLATES)[0]
        bad += m > 0
    print(f'    control, correct model: false alarm in {bad} of 100 simulated states')
    return miss


def figure(data, path):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for i, a in enumerate(ax):
        a.use_sticky_edges = False      # keep a gap beside the longest bar
        for y, (name, d) in enumerate(data.items()):
            a.barh(-y, (d['k_hi'] - d['k_lo'])[i] / 1e3, left=d['k_lo'][i] / 1e3,
                   height=0.42, color=COLOURS[name], alpha=0.35)
            a.plot(d['k'][:, i] / 1e3, np.full(len(d['k']), -y), 'o', ms=5,
                   color=COLOURS[name])
        a.set_title(f'k{i + 1}, kN/m')
        a.spines[['top', 'right']].set_visible(False)
        a.grid(axis='x', alpha=0.25)
        a.set_ylim(-2.5, 0.5)
    ax[0].set_yticks([0, -1, -2], list(data))
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == '__main__':
    os.makedirs(FIG, exist_ok=True)
    rng = np.random.default_rng(1)
    data = collect(load())
    check_method(rng)
    states_apart(data)
    detect(data)
    power(data, rng)
    wrong_model(data, rng)
    figure(data, f'{FIG}/nested_sets_stiffness.png')
