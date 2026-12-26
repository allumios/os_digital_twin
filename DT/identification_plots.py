"""Figures for the identification step (module M1)."""
import os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import DECAY_LENGTH, DECAY_START, SAMPLING_RATE, SENSOR_SIGN
from signal_processing import correct_channels

FD = "figures"
os.makedirs(FD, exist_ok=True)
STATE_COLOURS = {'Dec': 'C0', 'Jan r1': 'C1', 'Jan r2': 'C2'}
MARKERS = {'free_vib': 'o', 'sine_7hz': 's', 'sine_19hz': '^', 'sine_30hz': 'D',
           'impact': 'v', 'eq': 'x'}


def save(fig, fname):
    fig.savefig(os.path.join(FD, fname), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {fname}")


def plot_windows(records, results, fname):
    """Floor 3 of every record with the end of the table motion and the decay window."""
    names = [n for n in records if not n.startswith('eq')]
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 1.7 * len(names)), sharex=True)
    for ax, name in zip(axes, names):
        a, r = records[name], results[name]
        t = a[:, 0] - r['t_stop']
        q = (t > -1.5) & (t < 4)
        ax.plot(t[q], SENSOR_SIGN[3] * a[q, 4], color='0.3', lw=0.4)
        ax.axvspan(DECAY_START, DECAY_START + DECAY_LENGTH, alpha=0.15,
                   color='C3' if r['clipped'] else 'C2')
        ax.axvline(0, color='C0', lw=0.8)
        ax.set_title(f"{name}{' (sensor saturated, not used)' if r['clipped'] else ''}", fontsize=9)
        ax.set_ylabel('floor 3')
    axes[-1].set_xlabel('Time after the table stops (s)')
    fig.tight_layout()
    save(fig, fname)


def plot_frequencies(results, summary, fname):
    """Every usable frequency with its own uncertainty, and the mean of each state."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for m, ax in enumerate(axes):
        x, ticks = 0, []
        for state, tests in results.items():
            c, x0 = STATE_COLOURS[state], x
            for name, r in tests.items():
                if not r['used'][m]:
                    continue
                ax.errorbar(x, r['f'][m], 2 * r['u_f'][m], fmt=MARKERS[name[:-3]], color=c,
                            ms=5, lw=0.8, mfc='none' if name.startswith('eq') else c,
                            label=name[:-3] if name[:-3] not in ax.get_legend_handles_labels()[1] else None)
                x += 1
            q = summary[state]
            ax.fill_between([x0 - 0.4, x - 0.6], q['f'][m] - q['u'][m], q['f'][m] + q['u'][m],
                            color=c, alpha=0.25, lw=0)
            ax.plot([x0 - 0.4, x - 0.6], [q['f'][m]] * 2, color=c, lw=1)
            ticks.append(((x0 + x - 1) / 2, state))
            x += 1
        ax.set_xticks([p for p, _ in ticks])
        ax.set_xticklabels([s for _, s in ticks])
        ax.set_ylabel('Frequency (Hz)')
        ax.set_title(f'Mode {m + 1}')
    axes[0].legend(fontsize=7)
    fig.suptitle('Frequencies from the free decay. Band: mean and its standard uncertainty.\n'
                 'Open crosses: small decay after the earthquake record, not in the mean', fontsize=10)
    fig.tight_layout()
    save(fig, fname)


def plot_damping(records, results, fname):
    """Measured free decay of one record against the fitted sum of three modes."""
    name = 'impact_r1'
    r, a = results[name], records[name]
    fs = SAMPLING_RATE
    i = int((r['t_stop'] + DECAY_START) * fs)
    n = int(DECAY_LENGTH * fs)
    t = np.arange(n) / fs
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    for j, ax in enumerate(axes):
        y = correct_channels(a[i:i + n])[:, j + 1]
        fit = sum((r['amp'][m, j + 1] * np.exp((1j * np.sqrt(1 - z**2) - z) * 2 * np.pi * f * t)).real
                  for m, (f, z) in enumerate(zip(r['f'], r['zeta'])))
        ax.plot(t + DECAY_START, y - y.mean(), color='0.6', lw=1.2, label='measured')
        ax.plot(t + DECAY_START, fit, color='C3', lw=0.6, label='three decaying modes')
        ax.set_ylabel(f'Floor {j + 1}')
    axes[0].legend(fontsize=8)
    axes[0].set_title(f'{name}: ' + ', '.join(f'zeta{m + 1} = {100 * z:.2f} %'
                                              for m, z in enumerate(r['zeta'])), fontsize=10)
    axes[-1].set_xlabel('Time after the table stops (s)')
    fig.tight_layout()
    save(fig, fname)


def plot_modes(phi_exp, phi_mod, freqs, macs, fname):
    """Measured shapes (rows) against model shapes (columns), scaled to the largest floor."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True)
    for m, ax in enumerate(axes):
        mod = phi_mod[:, m] * np.sign(phi_mod[:, m] @ phi_exp[m])
        ax.plot(np.r_[0, mod / np.abs(mod).max()], range(4), 'o-', color='C0', lw=1.5, label='Model')
        ax.plot(np.r_[0, phi_exp[m] / np.abs(phi_exp[m]).max()], range(4), 's--', color='C3',
                lw=1.2, label='Experimental')
        ax.axvline(0, color='0.6', lw=0.4, ls=':')
        ax.set_xlim([-1.3, 1.3])
        ax.set_xlabel('Normalised displacement')
        ax.set_title(f'Mode {m + 1}, f = {freqs[m]:.1f} Hz\nMAC = {macs[m]:.3f}', fontsize=10)
        ax.set_yticks(range(4))
        ax.set_yticklabels(['Base', 'Floor 1', 'Floor 2', 'Floor 3'])
    axes[0].legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    save(fig, fname)
