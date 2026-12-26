"""
Stiffness from the force balance of each storey, with 95 % bounds that include the
model error, the floor mass and the sensor gains. Two checks: December against the
January bounds, and simulated frames with a known stiffness.

    python run_stiffness_bounds.py        (about a minute, most of it the simulation)

Needs output/identified_modes.csv (run_digital_twin.py) and
output/earthquake_balance.csv (sensor_checks.py).
"""
import csv
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t
import coverage_study
import storey_balance as sb
from config import STATE_LABELS
from sensor_checks import EARTHQUAKE_CSV

COHERENCE = 0.98
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'


def earthquake():
    """{state: rows of (storey, band centre, k)} for bands with high coherence."""
    out = {s: [] for s in sb.STATES}
    with open(EARTHQUAKE_CSV, newline='') as fh:
        for r in csv.DictReader(fh):
            if float(r['coherence']) >= COHERENCE:
                out[r['state']].append((int(r['storey']) - 1, (float(r['f_lo']) + float(r['f_hi'])) / 2,
                                        float(r['k_apparent'])))
    return {s: np.array(v) for s, v in out.items()}


def inside(x, lo, hi):
    return int(((x >= lo) & (x <= hi)).sum())


def fmt(lo, hi, scale=1e3, digits=1):
    return ' '.join(f'[{a / scale:.{digits}f}, {b / scale:.{digits}f}]' for a, b in zip(lo, hi))


def envelope(intervals):
    """One interval that holds both January repetitions."""
    return np.min([i[0] for i in intervals], axis=0), np.max([i[1] for i in intervals], axis=0)


def december_check(data, sets, sharp, cal, eq):
    """How many December values lie inside intervals found from January only."""
    rows = []
    f_dec = [np.array([x[1] for x in t]) for t in data['Dec']]
    f_jan = [np.array([x[1] for s in sb.CALIBRATION for x in data[s][n]]) for n in range(3)]

    def t_interval(x):
        h = student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) * np.sqrt(1 + 1 / len(x))
        return x.mean() - h, x.mean() + h

    for name, (lo, hi) in (('t interval for one more test', np.array([t_interval(x) for x in f_jan]).T),
                           ('set', envelope([sb.frequency_range(data[s], cal) for s in sb.CALIBRATION]))):
        rows.append((name, 'frequency', sum(inside(v, a, b) for v, a, b in zip(f_dec, lo, hi)),
                     sum(map(len, f_dec)), fmt(lo, hi, 1, 2) + ' Hz'))
    k = np.array([a.mean(0) for a in sb.apparent_stiffness(data['Dec'])])
    band = eq['Dec']
    for name, chosen in (('set', sets), ('set, mass and gain fixed', sharp)):
        lo, hi = envelope([chosen[s] for s in sb.CALIBRATION])
        rows.append((name, 'k from the three modes', sum(inside(k[:, i], lo[i], hi[i]) for i in range(3)), 9,
                     fmt(lo, hi) + ' kN/m'))
        rows.append((name, 'k from the earthquake record',
                     sum(inside(band[band[:, 0] == i, 2], lo[i], hi[i]) for i in range(3)), len(band), ''))
    return rows


def style(ax):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def figure_bounds(path, data, sets, sharp):
    """Intervals per storey in the three states, with the value from every mode."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, sharex=True)
    for i, ax in enumerate(axes):
        for q, s in enumerate(sb.STATES):
            first = q == 0
            ax.plot(np.array([sets[s][0][i], sets[s][1][i]]) / 1e3, [q, q], color='#b9d5f7', lw=9,
                    solid_capstyle='butt', label='95 % bounds' if first else None)
            ax.plot(np.array([sharp[s][0][i], sharp[s][1][i]]) / 1e3, [q, q], color=BLUE, lw=4,
                    solid_capstyle='butt', label='same, mass and gain known' if first else None)
            for n, a in enumerate(sb.apparent_stiffness(data[s])):
                ax.plot(a.mean(0)[i] / 1e3, q - 0.3, marker='os^'[n], ms=6, color=INK, mec='white', mew=0.8,
                        ls='none', label=f'mode {n + 1}' if first else None)
        ax.set_title(f'Storey {i + 1}', loc='left')
        ax.set_xlabel('stiffness, kN/m')
        ax.grid(axis='x', color=GRID, lw=0.8)
        style(ax)
    axes[0].set_yticks(range(3), [STATE_LABELS[s].replace(', ', ',\n') for s in sb.STATES])
    axes[0].set_ylim(2.5, -0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_model_error(path, data, sharp, eq):
    """Storey force / drift against frequency. A perfect shear frame gives a horizontal line."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True)
    for i, ax in enumerate(axes):
        for s, colour in (('Dec', AQUA), ('Jan r1', BLUE)):
            e = eq[s][eq[s][:, 0] == i]
            ax.plot(e[:, 1], e[:, 2] / 1e3, 'o', ms=5, mfc='white', mec=colour, mew=1.4,
                    label=f'{STATE_LABELS[s]}: earthquake record')
            f = [np.mean([x[1] for x in t]) for t in data[s]]
            ax.plot(f, [x.mean(0)[i] / 1e3 for x in sb.apparent_stiffness(data[s])], 'D', ms=7, color=colour,
                    mec='white', mew=0.8, label=f'{STATE_LABELS[s]}: free decay')
        ax.axhspan(sharp['Jan r1'][0][i] / 1e3, sharp['Jan r1'][1][i] / 1e3, color=BLUE, alpha=0.12, lw=0,
                   label='bounds, January, repetition 1, mass and gain known')
        ax.set_title(f'Storey {i + 1}', loc='left')
        ax.set_xlabel('frequency, Hz')
        ax.grid(axis='y', color=GRID, lw=0.8)
        style(ax)
    axes[0].set_ylabel('storey force / drift, kN/m')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(simulate=True):
    os.makedirs('figures', exist_ok=True)
    data, eq = sb.load_modes(), earthquake()
    cal = sb.calibrate([data[s] for s in sb.CALIBRATION])
    sets = {s: sb.stiffness_set(data[s], cal) for s in sb.STATES}
    sharp = {s: sb.stiffness_set(data[s], cal, free_mass=False, gain_tol=0) for s in sb.STATES}

    print('Stiffness from every mode, kN/m (storeys 1 to 3)')
    for s in sb.STATES:
        a = [x.mean(0) / 1e3 for x in sb.apparent_stiffness(data[s])]
        print(f'  {STATE_LABELS[s]:24s}' + '   '.join(
            f'mode {n + 1}: ' + ' / '.join(f'{v:.1f}' for v in x) for n, x in enumerate(a)))

    print('\nBounds, kN/m (joint 95 %, storeys 1 to 3)')
    for s in sb.STATES:
        print(f'  {STATE_LABELS[s]:24s}{fmt(*sets[s])}   mass and gain known: {fmt(*sharp[s])}')
    print(f'  {"January, both":24s}{fmt(*envelope([sets[s] for s in sb.CALIBRATION]))}')
    print('  model tolerance 2 eps0, %: ' + ' / '.join(f'{100 * e:.1f}' for e in cal['eps']))
    with open('output/stiffness_bounds.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['state', 'storey', 'low', 'high', 'low_mass_and_gain_known', 'high_mass_and_gain_known'])
        for s in sb.STATES:
            for i in range(3):
                w.writerow([s, i + 1] + [f'{v[i]:.0f}' for v in (*sets[s], *sharp[s])])

    half = lambda b: ' / '.join(f'{100 * v:.1f}' for v in (b[1] - b[0]) / (b[1] + b[0]))
    print('\nWhat makes the bounds wide, half-width in %, January, repetition 1')
    for name, kw in (('model error', dict(alpha=1.0, free_mass=False, gain_tol=0)),
                     ('+ test scatter', dict(free_mass=False, gain_tol=0)),
                     ('+ sensor gain', dict(free_mass=False)), ('+ floor mass', {})):
        print(f'  {name:16s}' + half(sb.stiffness_set(data['Jan r1'], cal, **kw)))

    print('\nChoice of the model tolerance (factor on eps0), January, repetition 1')
    for factor in (1, 2, 3):
        b = sb.stiffness_set(data['Jan r1'], sb.calibrate([data[s] for s in sb.CALIBRATION], factor))
        print(f'  factor {factor}  {half(b)} %   {fmt(*b)} kN/m')

    print('\nChoice of the gain tolerance, January, both repetitions, kN/m')
    for tol in (0.005, 0.01, 0.02):
        print(f'  +/- {100 * tol:.1f} %  '
              + fmt(*envelope([sb.stiffness_set(data[s], cal, gain_tol=tol) for s in sb.CALIBRATION])))

    print('\nChange of k between states, % (95 % t interval, modes 1 and 2)')
    for a, b in (('Jan r1', 'Dec'), ('Jan r2', 'Jan r1'), ('Jan r2', 'Dec')):
        lo, hi = sb.stiffness_ratio(data[a], data[b])
        print(f'  {b} to {a}: ' + ' '.join(f'[{100 * x - 100:+.1f}, {100 * y - 100:+.1f}]' for x, y in zip(lo, hi)))

    print('\nDecember values inside intervals found from January')
    for name, what, n, total, bounds in december_check(data, sets, sharp, cal, eq):
        print(f'  {name}, {what}: {n} of {total}   {bounds}')

    figure_bounds('figures/fig_stiffness_bounds.png', data, sets, sharp)
    figure_model_error('figures/fig_force_over_drift.png', data, sharp, eq)
    print('\n  saved output/stiffness_bounds.csv, fig_stiffness_bounds.png, fig_force_over_drift.png')

    if simulate:
        print('\nSimulated frames with a known answer')
        print('\n'.join('  ' + line for line in coverage_study.report(*coverage_study.study())))


if __name__ == '__main__':
    main(simulate='--quick' not in sys.argv)
