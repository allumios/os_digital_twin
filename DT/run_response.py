"""
Validation on the earthquake records: the floor response is computed from the
measured table acceleration and compared with the floor sensors.

The stiffness comes from the free decays only (output/posterior.csv), so these
records were not used to find it. The measured table acceleration already holds
the push of the frame on the table. The right stiffness is therefore the one that
was found with the table motion taken into account, and the right damping is that
of the frame alone: the damping measured in the free decay is mostly energy lost
to the table.

    a_floor(w) = sum_n  phi_n G_n (w_n^2 + 2i z w_n w) / (w_n^2 - w^2 + 2i z w_n w)  a_table(w)

    python run_response.py
"""
import csv
import os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.signal import resample_poly
from config import FRAME_DAMPING, MASSES, SAMPLING_RATE, STATE_LABELS
from forward_model import solve_eigen
from signal_processing import correct_channels, load_states

STEP = 16                               # 2048 Hz -> 128 Hz
FS = SAMPLING_RATE / STEP
BAND = (0.5, 45.0)                      # Hz, compared band
POSTERIOR_CSV = 'output/posterior.csv'
DECAY_CSV = 'output/state_frequencies.csv'
RESULT_CSV = 'output/earthquake_response.csv'


def response(k, zeta, table):
    """Absolute floor accelerations by modal superposition in the frequency domain."""
    f, phi = solve_eigen(k, MASSES)
    G = (MASSES @ phi) / (MASSES @ phi**2)
    n = 4 * len(table)                  # zero padding, so the end does not leak into the start
    w = 2 * np.pi * np.fft.rfftfreq(n, 1 / FS)
    H = np.zeros((len(w), 3), complex)
    for wn, z, g, shape in zip(2 * np.pi * f, np.broadcast_to(zeta, 3), G, phi.T):
        damper = 2j * z * wn * w
        H += np.outer(g * (wn**2 + damper) / (wn**2 - w**2 + damper), shape)
    return np.fft.irfft(H * np.fft.rfft(table, n)[:, None], n, axis=0)[:len(table)]


def prepare(record):
    """Table and floors at 128 Hz, signs and gains corrected, limited to BAND."""
    x = resample_poly(correct_channels(record), 1, STEP, axis=0)
    F = np.fft.rfft(x - x.mean(axis=0), axis=0)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    F[(f < BAND[0]) | (f > BAND[1])] = 0
    x = np.fft.irfft(F, len(x), axis=0)
    return x[:, 0], x[:, 1:]


def compare(model, measured):
    """Per floor: energy of the error / energy of the signal, ratio of the rms, ratio of the peaks."""
    return {'error': ((model - measured)**2).sum(axis=0) / (measured**2).sum(axis=0),
            'rms': model.std(axis=0) / measured.std(axis=0),
            'peak': np.abs(model).max(axis=0) / np.abs(measured).max(axis=0)}


def best_fit(table, floors, k0):
    """Stiffness and damping fitted to the earthquake record itself: how good can the model get?"""
    scale = floors.std(axis=0) * np.sqrt(len(floors))

    def misfit(q):
        return ((response(np.exp(q[:3]) * 1e4, np.exp(q[3:]), table) - floors) / scale).ravel()
    q = least_squares(misfit, np.r_[np.log(np.asarray(k0) / 1e4), np.log([FRAME_DAMPING] * 3)]).x
    return np.exp(q[:3]) * 1e4, np.exp(q[3:])


def read_inputs():
    """Posterior means {(state, base): k} and mean damping of the free decays {state: zeta}."""
    k, zeta = {}, {}
    with open(POSTERIOR_CSV, newline='') as fh:
        for r in csv.DictReader(fh):
            k.setdefault((r['state'], r['base']), np.zeros(3))[int(r['storey']) - 1] = float(r['mean'])
    with open(DECAY_CSV, newline='') as fh:
        for r in csv.DictReader(fh):
            zeta.setdefault(r['state'], np.zeros(3))[int(r['mode']) - 1] = float(r['zeta_mean'])
    return k, zeta


def figure(path, t, measured, good, poor, label):
    """Floor 3: the whole record and three seconds around the strongest motion."""
    i = np.abs(measured[:, 2]).argmax()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5))
    for ax, half in zip(axes, (None, 1.5)):
        ax.plot(t, measured[:, 2], color='0.25', lw=1.4, label='measured')
        ax.plot(t, poor[:, 2], color='#f47230', lw=0.8, ls='--', label='predicted, k from the fixed-base model')
        ax.plot(t, good[:, 2], color='#257de0', lw=0.9, label='predicted, k with the measured table motion')
        ax.set_xlim(*((0, 50) if half is None else (t[i] - half, t[i] + half)))
        ax.set_ylabel('floor 3 (sensor units)')
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc='upper right')
    axes[1].set_xlabel('time (s)')
    fig.suptitle(f'Response to the earthquake record, {label}', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    k, zeta = read_inputs()
    rows = []
    pct = lambda v: ' / '.join(f'{100 * x:.0f}' for x in v)
    num = lambda v: ' / '.join(f'{x:.2f}' for x in v)
    print('Floor response to the earthquake record, floors 1 / 2 / 3')
    for state, records in load_states().items():
        (name, record), = [(n, a) for n, a in records.items() if n.startswith('eq')]
        table, floors = prepare(record)
        moving, fixed = k[state, 'measured table motion'], k[state, 'fixed base']
        cases = [('table motion', moving, z) for z in (0.002, 0.003, FRAME_DAMPING, 0.005, 0.006)]
        cases += [('table motion', moving, zeta[state]), ('fixed base', fixed, FRAME_DAMPING),
                  ('fixed base', fixed, zeta[state])]
        print(f'\n  {STATE_LABELS[state]}')
        print(f'  {"stiffness":14s}{"damping, %":20s}{"error energy, %":18s}{"rms ratio":22s}peak ratio')
        shown = {}
        for base, kv, z in cases:
            y = response(kv, z, table)
            c = compare(y, floors)
            shown[base, np.ndim(z), float(np.mean(z))] = y
            text = f'{100 * z:.1f}, all modes' if np.ndim(z) == 0 else num(100 * z)
            print(f'  {base:14s}{text:20s}{pct(c["error"]):18s}{num(c["rms"]):22s}{num(c["peak"])}')
            for i in range(3):
                rows.append([state, base, text, i + 1] + [f'{c[q][i]:.4f}' for q in ('error', 'rms', 'peak')])
        kb, zb = best_fit(table, floors, moving)
        c = compare(response(kb, zb, table), floors)
        print(f'  fitted to this record: k = {" / ".join(f"{v / 1e3:.1f}" for v in kb)} kN/m, '
              f'damping {num(100 * zb)} %, error {pct(c["error"])} %')
        figure(f'figures/fig_earthquake_{state.lower().replace(" ", "_")}.png', np.arange(len(table)) / FS, floors,
               shown['table motion', 0, FRAME_DAMPING], shown['fixed base', 0, FRAME_DAMPING], STATE_LABELS[state])
    with open(RESULT_CSV, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['state', 'stiffness_from', 'damping_percent', 'floor', 'error_energy', 'rms_ratio', 'peak_ratio'])
        w.writerows(rows)
    print(f'\n  saved {RESULT_CSV} and fig_earthquake_*.png')


if __name__ == '__main__':
    os.makedirs('figures', exist_ok=True)
    main()
