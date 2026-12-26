"""
Two checks of the sensors that do not use the free decay.

  gains        floors against the table sensor in slow motion: the steady 2 Hz sine
               of the free vibration tests and the 1 to 3 Hz band of the earthquake
  earthquake   storey force / storey drift in frequency bands of the earthquake
               records; a perfect shear frame gives the same value in every band

    python sensor_checks.py      writes output/sensor_gains.csv, output/earthquake_balance.csv
"""
import csv
import os
import numpy as np
from scipy.signal import csd, welch
from config import COMMAND_LENGTH, MASSES, SAMPLING_RATE, SENSOR_GAIN, SENSOR_GAIN_TOL, SENSOR_SIGN
from signal_processing import correct_channels, load_states, table_times

FS = SAMPLING_RATE
GAINS_CSV = 'output/sensor_gains.csv'
EARTHQUAKE_CSV = 'output/earthquake_balance.csv'
K_OVER_M = (10400.0, 10850.0, 10800.0)      # storeys 1 to 3, 1/s^2, from mode 1 (storey_balance.py)
BANDS = [(3, 5), (5, 6.5), (6.5, 7.7), (7.7, 9), (9, 11), (19.5, 20.5), (20.5, 21.5),
         (21.5, 23), (27, 29), (29, 30), (30, 31), (31, 33)]        # Hz


def slow_motion(f):
    """
    Floor / table motion well below resonance. It is not 1: at 2 Hz the frame
    already amplifies by 4 to 9 %. Only k/m enters.
    """
    a, b, c = K_OVER_M
    K = np.array([[a + b, -b, 0], [-b, b + c, -c], [0, -c, c]])
    return np.linalg.solve(K - (2 * np.pi * f)**2 * np.eye(3), K @ np.ones(3))


def gains_from_sine(x, t_start, t_stop):
    """Steady part of the 2 Hz sine, signs corrected, gains not."""
    s = x[int((t_start + 3) * FS):int((t_stop - 2) * FS)]
    e = np.exp(-4j * np.pi * np.arange(len(s)) / FS) * np.hanning(len(s))
    r = (s * e[:, None]).sum(axis=0)
    return (r[1:] / r[0]).real / slow_motion(2.0)


def gains_from_earthquake(x):
    """Regression of the floors on the table between 1 and 3 Hz."""
    n = int(10 * FS)
    f, pxx = welch(x[:, 0], FS, nperseg=n)
    q = (f >= 1.0) & (f <= 3.0)
    T = np.array([slow_motion(v) for v in f[q]])
    return np.array([(csd(x[:, 0], x[:, j + 1], FS, nperseg=n)[1].real[q] * T[:, j]).sum()
                     / (pxx[q] * T[:, j]**2).sum() for j in range(3)])


def band_balance(x):
    """Rows (storey, band, force / drift, coherence). x: corrected table and floors."""
    n = int(8 * FS)
    rows = []
    for i in range(3):
        drift = x[:, i + 1] - x[:, i]
        force = (MASSES[i:] * x[:, i + 1:]).sum(axis=1)     # times -w^2 after integration
        f, pdd = welch(drift, FS, nperseg=n)
        pff, pdf = welch(force, FS, nperseg=n)[1], csd(drift, force, FS, nperseg=n)[1]
        w2 = (2 * np.pi * f)**2
        for lo, hi in BANDS:
            q = (f >= lo) & (f < hi)
            rows.append([i + 1, lo, hi, (w2 * pdf.real)[q].sum() / pdd[q].sum(),
                         abs(pdf[q].sum())**2 / pdd[q].sum() / pff[q].sum()])
    return rows


def write(path, header, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main():
    os.makedirs('output', exist_ok=True)
    gains, balance = [], []
    for state, records in load_states().items():
        for name, a in records.items():
            raw = (a[:, 1:] - a[:, 1:].mean(axis=0)) * SENSOR_SIGN
            if name.startswith('free_vib'):
                g = gains_from_sine(raw, *table_times(a[:, 1], COMMAND_LENGTH[name[:-3]]))
                gains.append([state, name, '2 Hz'] + [f'{v:.4f}' for v in g])
            if name.startswith('eq'):
                gains.append([state, name, '1-3 Hz'] + [f'{v:.4f}' for v in gains_from_earthquake(raw)])
                x = correct_channels(a)
                balance += [[state, s, lo, hi, f'{k:.1f}', f'{c:.4f}']
                            for s, lo, hi, k, c in band_balance(x - x.mean(axis=0))]
    write(GAINS_CSV, ['state', 'record', 'range', 'floor1', 'floor2', 'floor3'], gains)
    write(EARTHQUAKE_CSV, ['state', 'storey', 'f_lo', 'f_hi', 'k_apparent', 'coherence'], balance)

    print('Sensor gains relative to the table sensor, floors 1 to 3')
    for r in gains:
        print(f'  {r[0]:7s} {r[1]:12s} {r[2]:7s} ' + '  '.join(r[3:]))
    g = np.array([[float(v) for v in r[3:]] for r in gains])
    print('  mean                         ' + '  '.join(f'{v:.4f}' for v in g.mean(axis=0)))
    worst = np.abs(g / np.array(SENSOR_GAIN[1:]) - 1).max()
    print(f'  largest difference from config.py {100 * worst:.2f} %, tolerance {100 * SENSOR_GAIN_TOL:.1f} %')
    print(f'  saved {GAINS_CSV}, {EARTHQUAKE_CSV}')


if __name__ == '__main__':
    main()
