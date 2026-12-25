"""
Stiffness bounds of the three-storey frame, check on Session 2 and figures.

    python run_stiffness_bounds.py [output folder]

Reads the CSV files in data/ (written by decay_modes.py). Takes about a minute;
most of it is the simulated coverage study.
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

# Published twin: posterior mean and 95 % interval (N/m), 95 % frequency intervals (Hz)
TWIN_K = np.array([[49.7, 52.5, 55.3], [52.9, 57.0, 61.0], [61.9, 66.8, 71.7]]) * 1e3
TWIN_F = np.array([[7.01, 7.36], [20.87, 21.06], [30.32, 30.53]])
# Spectrum peaks of the dissertation: Session 1 (calibration, 5 tests) and Session 2 (validation, 3 tests), Hz
TABLE_53 = np.array([[7.19, 7.23, 7.18, 7.08, 7.33], [20.89, 21.00, 21.00, 21.00, 20.92], [30.52, 30.46, 30.36, 30.42, 30.42]])
TABLE_54 = np.array([[7.24, 7.17, 7.29], [21.10, 21.00, 21.14], [30.57, 30.67, 30.57]])
TWIN_MASS = 5.36
COHERENCE = 0.98
LABEL = {'Dec': 'December (Session 2)', 'Jan1': 'January, repeat 1', 'Jan2': 'January, repeat 2'}

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, MUTED, GRID = '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': INK, 'text.color': INK, 'axes.titlesize': 10,
                     'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'figure.dpi': 200})


def earthquake():
    """{state: rows of (storey, band centre, k)} for bands with high coherence."""
    out = {s: [] for s in sb.STATES}
    with open(os.path.join(sb.HERE, 'data', 'storey_balance_eq.csv')) as fh:
        for r in csv.DictReader(fh):
            if float(r['coherence']) >= COHERENCE:
                out[r['state']].append((int(r['storey']) - 1, (float(r['f_lo']) + float(r['f_hi'])) / 2, float(r['k_apparent'])))
    return {s: np.array(v) for s, v in out.items()}


def inside(x, lo, hi):
    return int(((x >= lo) & (x <= hi)).sum())


def fmt(lo, hi, scale=1e3, digits=1):
    return ' '.join(f'[{a / scale:.{digits}f}, {b / scale:.{digits}f}]' for a, b in zip(lo, hi))


def envelope(intervals):
    """One interval that holds both January repeats."""
    return np.min([i[0] for i in intervals], axis=0), np.max([i[1] for i in intervals], axis=0)


def session_2(data, sets, sharp, cal, eq):
    """How many Session 2 values lie inside intervals found from Session 1 only."""
    rows = []
    f2 = [np.array([x[1] for x in t]) for t in data['Dec']]
    fits = [np.array([x[1] for s in sb.CALIBRATION for x in data[s][n]]) for n in range(3)]

    def t_interval(x):
        h = student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) * np.sqrt(1 + 1 / len(x))
        return x.mean() - h, x.mean() + h

    def freq(name, what, values, lo, hi):
        rows.append((name, what, sum(inside(v, a, b) for v, a, b in zip(values, lo, hi)), sum(map(len, values)), fmt(lo, hi, 1, 2)))

    new = envelope([sb.frequency_range(data[s], cal) for s in sb.CALIBRATION])
    peaks, decay = 'frequency, spectrum peaks', 'frequency, decay fit'
    freq('published twin', peaks, TABLE_54, *TWIN_F.T)
    freq('t interval for one new test', peaks, TABLE_54, *np.array([t_interval(x) for x in TABLE_53]).T)
    freq('new set', peaks, TABLE_54, *new)
    freq('published twin', decay, f2, *TWIN_F.T)
    freq('t interval for one new test', decay, f2, *np.array([t_interval(x) for x in fits]).T)
    freq('new set', decay, f2, *new)

    modes = lambda mass: np.array([a.mean(0) for a in sb.apparent_stiffness(data['Dec'], mass)])
    band = eq['Dec']

    def stiff(name, lo, hi, mass=sb.M_MID):
        w, scale = modes(mass), mass.mean() / sb.M_MID.mean()    # earthquake values are stored for the mid mass
        rows.append((name, 'k from free decay, 3 modes', sum(inside(w[:, i], lo[i], hi[i]) for i in range(3)), 9, fmt(lo, hi)))
        n = sum(inside(band[band[:, 0] == i, 2] * scale, lo[i], hi[i]) for i in range(3))
        rows.append((name, 'k from the earthquake record', n, len(band), ''))

    full, fixed = envelope([sets[s] for s in sb.CALIBRATION]), envelope([sharp[s] for s in sb.CALIBRATION])
    stiff('published twin (plate mass on both sides)', TWIN_K[:, 0], TWIN_K[:, 2], np.full(3, TWIN_MASS))
    rel = (full[1] - full[0]) / (full[1] + full[0])
    centre = TWIN_K[:, 1] * sb.M_MID / TWIN_MASS
    stiff('published centre, floor mass, width of the new set', centre * (1 - rel), centre * (1 + rel))
    stiff('new set', *full)
    stiff('new set, mass and gain fixed', *fixed)
    return rows


def style(ax):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def figure_bounds(path, data, sets, sharp):
    """Intervals per storey: published twin and new set in the three states, with the value from every mode."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True, sharex=True)
    names = ['Published twin', 'Published twin,\nfull floor mass'] + [LABEL[s].replace(' (', '\n(').replace(', ', ',\n') for s in sb.STATES]
    for i, ax in enumerate(axes):
        for q, scale in enumerate((1.0, sb.M_MID[i] / TWIN_MASS)):
            lo, mid, hi = TWIN_K[i] * scale / 1e3
            ax.plot([lo, hi], [q, q], color=ORANGE, lw=6, solid_capstyle='round', label='published 95 % interval' if q == 0 else None)
            ax.plot(mid, q, 'o', ms=6, color='white', mec=ORANGE, mew=1.5)
        for q, s in enumerate(sb.STATES, 2):
            ax.plot(np.array([sets[s][0][i], sets[s][1][i]]) / 1e3, [q, q], color='#b9d5f7', lw=9, solid_capstyle='round',
                    label='new 95 % set' if q == 2 else None)
            ax.plot(np.array([sharp[s][0][i], sharp[s][1][i]]) / 1e3, [q, q], color=BLUE, lw=4, solid_capstyle='round',
                    label='same, mass and gain known' if q == 2 else None)
            for n, a in enumerate(sb.apparent_stiffness(data[s])):
                ax.plot(a.mean(0)[i] / 1e3, q - 0.32, marker='os^'[n], ms=6, color=INK, mec='white', mew=0.8, ls='none',
                        label=f'value from mode {n + 1}' if q == 2 else None)
        ax.set_title(f'Storey {i + 1}')
        ax.set_xlabel('stiffness, kN/m')
        ax.grid(axis='x', color=GRID, lw=0.8)
        style(ax)
    axes[0].set_yticks(range(5), names)
    axes[0].set_ylim(4.5, -0.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=6, frameon=False, fontsize=8, handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def figure_model_error(path, data, sharp, eq):
    """Apparent stiffness against frequency. A perfect shear frame would give a horizontal line."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True)
    for i, ax in enumerate(axes):
        for s, colour in (('Dec', AQUA), ('Jan1', BLUE)):
            e = eq[s][eq[s][:, 0] == i]
            ax.plot(e[:, 1], e[:, 2] / 1e3, 'o', ms=5, mfc='white', mec=colour, mew=1.4, label=f'{LABEL[s]}: earthquake record')
            a = sb.apparent_stiffness(data[s])
            f = [np.mean([x[1] for x in t]) for t in data[s]]
            ax.plot(f, [x.mean(0)[i] / 1e3 for x in a], 'D', ms=7, color=colour, mec='white', mew=0.8, label=f'{LABEL[s]}: free decay')
        ax.axhspan(sharp['Jan1'][0][i] / 1e3, sharp['Jan1'][1][i] / 1e3, color=BLUE, alpha=0.12, lw=0,
                   label='95 % set, January, repeat 1, mass and gain known')
        ax.set_title(f'Storey {i + 1}')
        ax.set_xlabel('frequency, Hz')
        ax.grid(axis='y', color=GRID, lw=0.8)
        style(ax)
    axes[0].set_ylabel('storey shear / drift, kN/m')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=8, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def figure_nested(path, data, cal):
    """Nested sets: significance level against k, with the published posterior scaled to a peak of 1."""
    levels = np.r_[1.0, 0.7, 0.4, 0.2, 0.1, 0.05, 0.02, 0.005]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True, sharex=True)
    nested = [sb.stiffness_set(data['Jan1'], cal, a) for a in levels]
    for i, ax in enumerate(axes):
        lo, hi = np.array([n[0][i] for n in nested]) / 1e3, np.array([n[1][i] for n in nested]) / 1e3
        x, y = np.r_[lo[::-1], hi], np.r_[levels[::-1], levels]
        ax.fill_between(x, 0, y, color=BLUE, alpha=0.12, lw=0)
        ax.plot(x, y, color=BLUE, lw=2, label='new nested sets, January, repeat 1')
        z = np.linspace(42, 90, 400)
        for scale, dash in ((1.0, '-'), (sb.M_MID[i] / TWIN_MASS, '--')):
            mean, sd = TWIN_K[i, 1] * scale / 1e3, (TWIN_K[i, 2] - TWIN_K[i, 0]) * scale / 3.92e3
            ax.plot(z, np.exp(-0.5 * ((z - mean) / sd) ** 2), color=ORANGE, lw=1.6, ls=dash,
                    label='published posterior' + (', full floor mass' if scale > 1 else ''))
        ax.axhline(0.05, color=MUTED, lw=0.8, ls=':')
        ax.set_title(f'Storey {i + 1}')
        ax.set_xlabel('stiffness, kN/m')
        style(ax)
        ax.grid(axis='y', color=GRID, lw=0.8)
    axes[0].set_xlim(45, 85)
    axes[0].set_xticks(range(50, 85, 10))
    axes[0].set_ylabel('level alpha / posterior, peak = 1')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main(folder, simulate=True):
    os.makedirs(folder, exist_ok=True)
    data = sb.load_modes()
    cal = sb.calibrate([data[s] for s in sb.CALIBRATION])
    eq = earthquake()
    sets = {s: sb.stiffness_set(data[s], cal) for s in sb.STATES}
    sharp = {s: sb.stiffness_set(data[s], cal, free_mass=False, gain_tol=0) for s in sb.STATES}

    out = ['Stiffness bounds, kN/m (joint 95 %, storeys 1 to 3)']
    for s in sb.STATES:
        out.append(f'{LABEL[s]:22s} {fmt(*sets[s])}   mass and gain fixed: {fmt(*sharp[s])}')
    out.append(f'{"January, both repeats":22s} {fmt(*envelope([sets[s] for s in sb.CALIBRATION]))}')
    out.append('model tolerance 2 eps0, %: ' + ' / '.join(f'{100 * e:.1f}' for e in cal['eps']))

    out += ['', 'What makes the interval wide, half-width in %, January repeat 1']
    for name, kw in (('model error', dict(alpha=1.0, free_mass=False, gain_tol=0)), ('+ test scatter', dict(free_mass=False, gain_tol=0)),
                     ('+ sensor gain', dict(free_mass=False)), ('+ floor mass', {})):
        lo, hi = sb.stiffness_set(data['Jan1'], cal, **kw)
        out.append(f'{name:16s} ' + ' / '.join(f'{100 * v:.1f}' for v in (hi - lo) / (hi + lo)))

    out += ['', 'Choice of the model tolerance (factor on eps0), half-width in %, January repeat 1']
    for factor in (1, 2, 3):
        c = sb.calibrate([data[s] for s in sb.CALIBRATION], factor)
        lo, hi = sb.stiffness_set(data['Jan1'], c)
        out.append(f'factor {factor}  ' + ' / '.join(f'{100 * v:.1f}' for v in (hi - lo) / (hi + lo)) + '   ' + fmt(lo, hi))

    out += ['', 'Choice of the sensor gain tolerance, January, both repeats, kN/m']
    for tol in (0.005, 0.01, 0.02):
        both = envelope([sb.stiffness_set(data[s], cal, gain_tol=tol) for s in sb.CALIBRATION])
        out.append(f'+/- {100 * tol:.1f} %  ' + fmt(*both))

    out += ['', 'Change of stiffness between states, % (95 %, modes 1 and 2)']
    for a, b in (('Jan1', 'Dec'), ('Jan2', 'Jan1'), ('Jan2', 'Dec')):
        lo, hi = sb.stiffness_ratio(data[a], data[b])
        out.append(f'{b} to {a}: ' + ' '.join(f'[{100 * x - 100:+.1f}, {100 * y - 100:+.1f}]' for x, y in zip(lo, hi)))

    out += ['', 'Session 2 inside intervals found from Session 1: interval | quantity | inside | bounds']
    for name, what, n, total, bounds in session_2(data, sets, sharp, cal, eq):
        out.append(f'{name} | {what} | {n} of {total} | {bounds}')

    figure_bounds(os.path.join(folder, 'stiffness_bounds.png'), data, sets, sharp)
    figure_model_error(os.path.join(folder, 'stiffness_model_error.png'), data, sharp, eq)
    figure_nested(os.path.join(folder, 'stiffness_nested_sets.png'), data, cal)

    if simulate:
        out += ["", "Simulated frames with a known answer"] + coverage_study.report(*coverage_study.study())
    text = '\n'.join(out)
    with open(os.path.join(folder, 'stiffness_bounds.txt'), 'w') as fh:
        fh.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(sb.HERE, 'output', 'stiffness_bounds'))
